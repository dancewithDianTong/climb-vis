#!/usr/bin/env python3
"""
annotate_climb.py — Annotate a climbing video with a wall-stabilized motion-skeleton.

Usage examples:
  # Standard overlay on a climbing video (.mp4 / .mov):
  .venv/bin/python3 annotate_climb.py my_climb.mov -o my_climb_skeleton.mp4

  # Side-by-side split view (annotated video + dark telemetry motion-skeleton):
  .venv/bin/python3 annotate_climb.py my_climb.mov --mode split --export-json telemetry.json

  # Generate a synthetic climbing video and annotate it end-to-end:
  .venv/bin/python3 annotate_climb.py --demo
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from climb_skeleton import COCO_KEYPOINT_NAMES
from climb_skeleton.backends import VitPoseTopDownBackend, build_backend
from climb_skeleton.cv_tricks import (
    BiomechanicalAnalyzer,
    ClimberTracker,
    WallStabilizer,
     _torso_center_and_scale,
    apply_affine,
    refine_trajectory_bidirectional,
)
from climb_skeleton.renderer import MotionSkeletonRenderer


def open_video_writer(path: Path, fps: float, size_wh: Tuple[int, int]) -> cv2.VideoWriter:
    """
    Prefer H.264 ('avc1') on macOS so output .mp4 plays natively in QuickTime,
    Finder QuickLook, and browsers; gracefully fall back to 'mp4v'.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(path), fourcc, fps, size_wh)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Could not open VideoWriter for {path}")


def maybe_rotate(frame: np.ndarray, degrees: int) -> np.ndarray:
    if degrees == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if degrees == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if degrees == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def compute_downscaled_wh(w: int, h: int, max_dim: int) -> Tuple[int, int]:
    """Return even-pixel (w, h) scaled down so max(w, h) <= max_dim."""
    if max_dim <= 0 or max(w, h) <= max_dim:
        # Still ensure even dimensions for H.264 compatibility
        return max(2, (w // 2) * 2), max(2, (h // 2) * 2)
    scale = max_dim / float(max(w, h))
    nw = max(2, int(round(w * scale / 2.0)) * 2)
    nh = max(2, int(round(h * scale / 2.0)) * 2)
    return nw, nh


def pretranscode_large_video(
    input_path: Path,
    temp_dir: Path,
    max_dim: int,
    max_fps: float,
    max_size_mb: float,
    rotate_override: Optional[int],
) -> Optional[Path]:
    """
    Pre-transcode ultra-large (>1080p 4K/8K or huge file size) videos to <=1080p
    using hardware VideoToolbox (/usr/bin/avconvert on macOS) or ffmpeg so top-down
    ViTPose+ still crops climber limbs at full 1080p detail before output frames are
    downscaled to max_dim (e.g. 540x960) for compact output file size.
    """
    if max_dim <= 0 or not input_path.exists():
        return None

    size_mb = input_path.stat().st_size / (1024.0 * 1024.0)
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        return None
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()

    # Keep at least 1080p for neural pose cropping; only hardware-transcode >1920px (4K/8K) or >90MB files
    crop_cap_dim = max(1920, max_dim)
    needs_transcode = (max(src_w, src_h) > crop_cap_dim) or (size_mb > max(90.0, max_size_mb * 6.0))
    if not needs_transcode:
        return None

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        reduced_path = temp_dir / "prereduced_1080p.mp4"
        vf_parts = [f"scale='if(gt(iw,ih),min({crop_cap_dim},iw),-2)':'if(gt(iw,ih),-2,min({crop_cap_dim},ih))'"]
        if max_fps > 0 and src_fps > max_fps * 1.08:
            vf_parts.append(f"fps={max_fps:.2f}")
        cmd = [
            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(input_path),
            "-vf", ",".join(vf_parts),
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            str(reduced_path),
        ]
        print(f"[climb-vis] Pre-reducing 4K/large video ({src_w}x{src_h}, {size_mb:.1f} MB) -> {crop_cap_dim}px for pose crop...")
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode == 0 and reduced_path.exists() and reduced_path.stat().st_size > 0:
            return reduced_path

    avconvert_bin = shutil.which("avconvert")
    if avconvert_bin is not None and rotate_override is None:
        reduced_path = temp_dir / "prereduced_1080p.mp4"
        print(
            f"[climb-vis] Pre-reducing 4K/large video ({src_w}x{src_h}, {size_mb:.1f} MB) "
            f"via macOS hardware avconvert (Preset1920x1080)..."
        )
        cmd = [
            avconvert_bin,
            "--source", str(input_path),
            "--preset", "Preset1920x1080",
            "--output", str(reduced_path),
            "--replace",
        ]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode == 0 and reduced_path.exists() and reduced_path.stat().st_size > 0:
            return reduced_path

    return None


def generate_synthetic_climbing_video(out_path: Path, duration_sec: float = 4.5, fps: float = 30.0) -> Path:
    """
    Synthesizes a textured bouldering wall with holds, simulated handheld camera pan,
    and an articulated photographic human climber (piecewise-affine limb-warped from
    Ultralytics' bundled sample photo) ascending hold-by-hold, including static lock-offs
    and a fast deadpoint move so YOLO-Pose + WallStabilizer + HoldLock can be verified end-to-end.
    """
    import ultralytics

    w, h = 720, 960
    world_h = 1400
    n_frames = int(round(duration_sec * fps))

    assets_dir = Path(ultralytics.__file__).parent / "assets"
    src_photo = cv2.imread(str(assets_dir / "bus.jpg"))
    if src_photo is None:
        raise RuntimeError("Could not load bundled sample photo for demo generation.")

    boot_backend, _ = build_backend("yolo", conf_thres=0.4, roi_refine=False)
    src_person = boot_backend.infer(src_photo)[0]
    src_kp = src_person.keypoints[:, :2].astype(np.float32)
    src_sh_mid = 0.5 * (src_kp[5] + src_kp[6])
    src_hip_mid = 0.5 * (src_kp[11] + src_kp[12])

    def warp_capsule_patch(
        dst_img: np.ndarray,
        sa: np.ndarray,
        sb: np.ndarray,
        da: np.ndarray,
        db: np.ndarray,
        half_w_src: float,
        half_w_dst: float,
    ) -> None:
        sv = sb - sa
        sl = max(1.0, float(np.linalg.norm(sv)))
        su = sv / sl
        sn = np.array([-su[1], su[0]], dtype=np.float32)

        dv = db - da
        dl = max(1.0, float(np.linalg.norm(dv)))
        du = dv / dl
        dn = np.array([-du[1], du[0]], dtype=np.float32)

        src_tri = np.array(
            [
                sa - 0.15 * sv + sn * half_w_src,
                sa - 0.15 * sv - sn * half_w_src,
                sb + 0.15 * sv + sn * half_w_src,
            ],
            dtype=np.float32,
        )
        dst_tri = np.array(
            [
                da - 0.15 * dv + dn * half_w_dst,
                da - 0.15 * dv - dn * half_w_dst,
                db + 0.15 * dv + dn * half_w_dst,
            ],
            dtype=np.float32,
        )
        mat = cv2.getAffineTransform(src_tri, dst_tri)

        # Compute tight bounding ROI for fast per-limb compositing
        pad = int(half_w_dst + 16)
        x1 = max(0, int(min(da[0], db[0])) - pad)
        y1 = max(0, int(min(da[1], db[1])) - pad)
        x2 = min(dst_img.shape[1], int(max(da[0], db[0])) + pad)
        y2 = min(dst_img.shape[0], int(max(da[1], db[1])) + pad)
        if x2 <= x1 or y2 <= y1:
            return

        mat_roi = mat.copy()
        mat_roi[0, 2] -= x1
        mat_roi[1, 2] -= y1
        roi_w, roi_h = x2 - x1, y2 - y1

        warped = cv2.warpAffine(
            src_photo,
            mat_roi,
            (roi_w, roi_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
        cv2.line(
            mask,
            (int(round(da[0] - x1)), int(round(da[1] - y1))),
            (int(round(db[0] - x1)), int(round(db[1] - y1))),
            255,
            int(round(half_w_dst * 2)),
            cv2.LINE_AA,
        )
        mask_f = cv2.GaussianBlur(mask, (7, 7), 2.0).astype(np.float32)[:, :, None] / 255.0
        dst_roi = dst_img[y1:y2, x1:x2].astype(np.float32)
        dst_img[y1:y2, x1:x2] = (warped.astype(np.float32) * mask_f + dst_roi * (1.0 - mask_f)).astype(np.uint8)

    rng = np.random.default_rng(42)
    wall = np.full((world_h, w, 3), (62, 66, 74), dtype=np.uint8)
    noise = rng.integers(-10, 11, size=(world_h // 2, w // 2, 1), dtype=np.int16)
    noise_up = cv2.resize(noise.astype(np.float32), (w, world_h))[:, :, None]
    wall = np.clip(wall.astype(np.float32) + noise_up, 0, 255).astype(np.uint8)

    # Panel seams & t-nut bolt grid (realistic static wall features for optical flow)
    for y in range(0, world_h, 160):
        cv2.line(wall, (0, y), (w, y), (48, 52, 58), 2)
    for y in range(40, world_h, 80):
        for x in range(45, w, 80):
            cv2.circle(wall, (x, y), 2, (42, 45, 50), -1)

    holds = [
        (285, 1180, (70, 195, 240)),
        (430, 1130, (70, 195, 240)),
        (265, 980, (70, 195, 240)),
        (445, 910, (70, 195, 240)),
        (290, 760, (70, 195, 240)),
        (435, 675, (70, 195, 240)),
        (315, 510, (70, 195, 240)),
        (415, 420, (70, 195, 240)),
        (140, 1050, (190, 90, 180)),
        (580, 990, (90, 200, 110)),
        (150, 790, (90, 200, 110)),
        (570, 720, (190, 90, 180)),
        (165, 560, (190, 90, 180)),
        (560, 490, (90, 200, 110)),
    ]
    for hx, hy, hcol in holds:
        pts = np.array(
            [[hx - 18, hy + 6], [hx - 8, hy - 14], [hx + 16, hy - 10], [hx + 20, hy + 10], [hx, hy + 14]],
            dtype=np.int32,
        )
        cv2.fillPoly(wall, [pts], hcol, cv2.LINE_AA)
        cv2.polylines(wall, [pts], True, (35, 38, 44), 2, cv2.LINE_AA)

    writer = open_video_writer(out_path, fps, (w, h))

    def smoothstep(t: float) -> float:
        t = float(np.clip(t, 0.0, 1.0))
        return t * t * (3.0 - 2.0 * t)

    def move_hold(p_start: Tuple[float, float], p_end: Tuple[float, float], t0: float, t1: float, t: float) -> np.ndarray:
        u = smoothstep((t - t0) / max(1e-4, t1 - t0))
        arc_x = -14.0 * math.sin(math.pi * u) if p_end[0] < p_start[0] else 14.0 * math.sin(math.pi * u)
        x = p_start[0] + u * (p_end[0] - p_start[0]) + arc_x
        y = p_start[1] + u * (p_end[1] - p_start[1])
        return np.array([x, y], dtype=np.float32)

    def ik_2bone(root: np.ndarray, target: np.ndarray, l1: float, l2: float, bend_sign: float) -> np.ndarray:
        d_vec = target - root
        d = float(np.linalg.norm(d_vec))
        d_clamped = float(np.clip(d, abs(l1 - l2) + 4.0, l1 + l2 - 2.0))
        if d < 1e-3:
            return root + np.array([bend_sign * l1, 0.0], dtype=np.float32)
        u = d_vec / d
        perp = np.array([-u[1], u[0]], dtype=np.float32) * bend_sign
        cos_a = (l1 * l1 + d_clamped * d_clamped - l2 * l2) / (2.0 * l1 * d_clamped)
        cos_a = float(np.clip(cos_a, -1.0, 1.0))
        sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
        return root + l1 * (cos_a * u + sin_a * perp)

    for fi in range(n_frames):
        t = fi / max(1, n_frames - 1)

        lh = move_hold((265, 980), (290, 760), 0.12, 0.30, t)
        if t > 0.60:
            lh = move_hold((290, 760), (315, 510), 0.60, 0.72, t)  # fast deadpoint!

        rh = move_hold((445, 910), (435, 675), 0.36, 0.54, t)
        if t > 0.76:
            rh = move_hold((435, 675), (415, 420), 0.76, 0.90, t)

        lf = move_hold((285, 1180), (265, 980), 0.24, 0.42, t)
        if t > 0.68:
            lf = move_hold((265, 980), (290, 760), 0.68, 0.82, t)

        rf = move_hold((430, 1130), (445, 910), 0.46, 0.62, t)

        hand_mid_y = 0.5 * (lh[1] + rh[1])
        foot_mid_y = 0.5 * (lf[1] + rf[1])
        hip_center = np.array(
            [
                0.25 * (lh[0] + rh[0] + lf[0] + rf[0]) + 8.0 * math.sin(2 * math.pi * t),
                0.34 * hand_mid_y + 0.66 * foot_mid_y + 18.0,
            ],
            dtype=np.float32,
        )
        sh_center = hip_center + np.array([0.0, -135.0], dtype=np.float32)

        # Simulated handheld camera panning upward + subtle sway
        cam_y = int(round(360.0 * (1.0 - smoothstep(t)) + 4.0 * math.sin(0.18 * fi)))
        cam_y = int(np.clip(cam_y, 0, world_h - h))
        frame = wall[cam_y : cam_y + h].copy()
        offset = np.array([0.0, -float(cam_y)], dtype=np.float32)

        lh_s, rh_s, lf_s, rf_s = lh + offset, rh + offset, lf + offset, rf + offset
        hip_s, sh_s = hip_center + offset, sh_center + offset

        l_sh = sh_s + np.array([-36.0, 0.0], dtype=np.float32)
        r_sh = sh_s + np.array([36.0, 0.0], dtype=np.float32)
        l_hip = hip_s + np.array([-25.0, 0.0], dtype=np.float32)
        r_hip = hip_s + np.array([25.0, 0.0], dtype=np.float32)

        l_elb = ik_2bone(l_sh, lh_s, 78.0, 76.0, -1.0)
        r_elb = ik_2bone(r_sh, rh_s, 78.0, 76.0, 1.0)
        l_knee = ik_2bone(l_hip, lf_s, 96.0, 94.0, 1.0)
        r_knee = ik_2bone(r_hip, rf_s, 96.0, 94.0, -1.0)
        head_top = sh_s + np.array([0.0, -76.0], dtype=np.float32)

        dst = {
            5: l_sh,
            6: r_sh,
            7: l_elb,
            8: r_elb,
            9: lh_s,
            10: rh_s,
            11: l_hip,
            12: r_hip,
            13: l_knee,
            14: r_knee,
            15: lf_s,
            16: rf_s,
        }

        # Composite photographic limbs onto the climbing wall
        for a, b_idx, ws, wd in [(11, 13, 22, 22), (13, 15, 18, 18), (12, 14, 22, 22), (14, 16, 18, 18)]:
            warp_capsule_patch(frame, src_kp[a], src_kp[b_idx], dst[a], dst[b_idx], ws, wd)
        warp_capsule_patch(frame, src_sh_mid, src_hip_mid, sh_s, hip_s, 46, 46)
        for a, b_idx, ws, wd in [(5, 7, 16, 16), (7, 9, 14, 14), (6, 8, 16, 16), (8, 10, 14, 14)]:
            warp_capsule_patch(frame, src_kp[a], src_kp[b_idx], dst[a], dst[b_idx], ws, wd)
        warp_capsule_patch(
            frame,
            src_sh_mid + np.array([0.0, -75.0], dtype=np.float32),
            src_sh_mid + np.array([0.0, 10.0], dtype=np.float32),
            head_top,
            sh_s + np.array([0.0, 10.0], dtype=np.float32),
            34,
            34,
        )

        writer.write(frame)

    writer.release()
    return out_path


def process_video(
    input_path: Path,
    output_path: Path,
    mode: str = "overlay",
    backend_name: str = "auto",
    weights: Optional[str] = None,
    device: str = "auto",
    conf_thres: float = 0.25,
    roi_refine: bool = True,
    stabilize_wall: bool = True,
    target_point: Optional[Tuple[float, float]] = None,
    trail_sec: float = 4.5,
    show_ghosts: bool = True,
    show_angles: bool = True,
    show_contacts: bool = True,
    show_hud: bool = True,
    rotate_deg: Optional[int] = None,
    max_dim: int = 960,
    max_fps: float = 30.0,
    max_size_mb: float = 15.0,
    flip_tta: bool = True,
    det_interval: int = 5,
    export_json: Optional[Path] = None,
) -> Dict[str, Any]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input video does not exist: {input_path}")

    input_size_mb = round(input_path.stat().st_size / (1024.0 * 1024.0), 2)

    # Probe original upright resolution before optional hardware pre-reduction
    probe_cap = cv2.VideoCapture(str(input_path))
    if not probe_cap.isOpened():
        raise FileNotFoundError(f"Unable to open input video: {input_path}")
    raw_w = int(probe_cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    raw_h = int(probe_cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    probe_meta_deg = int(round(probe_cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0)) % 360
    probe_auto = probe_cap.get(cv2.CAP_PROP_ORIENTATION_AUTO)
    probe_cap.release()
    eff_init_rot = rotate_deg if rotate_deg is not None else (probe_meta_deg if (probe_auto == 0.0 and probe_meta_deg in (90, 180, 270)) else 0)
    orig_upright_w, orig_upright_h = (raw_h, raw_w) if eff_init_rot in (90, 270) else (raw_w, raw_h)

    with tempfile.TemporaryDirectory(prefix="climb_vis_") as tmp_dir_str:
        prereduced = pretranscode_large_video(
            input_path=input_path,
            temp_dir=Path(tmp_dir_str),
            max_dim=max_dim,
            max_fps=max_fps,
            max_size_mb=max_size_mb,
            rotate_override=rotate_deg,
        )
        active_source = prereduced if prereduced is not None else input_path

        cap = cv2.VideoCapture(str(active_source))
        if not cap.isOpened():
            raise FileNotFoundError(f"Unable to open video source: {active_source}")

        # Auto-apply QuickTime / iPhone .mov rotation metadata when OpenCV backend didn't auto-rotate
        if rotate_deg is None:
            auto_prop = cap.get(cv2.CAP_PROP_ORIENTATION_AUTO)
            meta_deg = int(round(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0)) % 360
            if auto_prop == 0.0 and meta_deg in (90, 180, 270):
                eff_rotate_deg = meta_deg
                print(f"[climb-vis] Auto-rotating {eff_rotate_deg} deg clockwise from container orientation metadata.")
            else:
                eff_rotate_deg = 0
        else:
            eff_rotate_deg = rotate_deg

        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not (1.0 <= src_fps <= 240.0):
            src_fps = 30.0
        total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Cap working frame rate for high-FPS (60/120fps) clips
        if max_fps > 0 and src_fps > max_fps * 1.08:
            fps = float(max_fps)
            frame_stride = src_fps / fps
            print(f"[climb-vis] Subsampling frame rate {src_fps:.1f} fps -> {fps:.1f} fps.")
        else:
            fps = src_fps
            frame_stride = 1.0

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            cap.release()
            raise RuntimeError(f"Input video {input_path} contained no readable frames.")
        first_frame = maybe_rotate(first_frame, eff_rotate_deg)
        dec_h, dec_w = first_frame.shape[:2]
        w, h = compute_downscaled_wh(dec_w, dec_h, max_dim)
        need_stream_resize = (w != dec_w) or (h != dec_h)
        if need_stream_resize:
            print(f"[climb-vis] Downscaling frames {dec_w}x{dec_h} -> {w}x{h} before annotation.")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        scaled_target: Optional[Tuple[float, float]] = None
        if target_point is not None and orig_upright_w > 0 and orig_upright_h > 0:
            scaled_target = (
                target_point[0] * (w / float(orig_upright_w)),
                target_point[1] * (h / float(orig_upright_h)),
            )

        out_w = w * 2 + 3 if mode == "split" else w
        out_h = h

        backend, backend_label = build_backend(
            backend_name=backend_name,
            weights=weights,
            device=device,
            conf_thres=conf_thres,
            roi_refine=roi_refine,
            flip_tta=flip_tta,
        )
        stabilizer = WallStabilizer()
        tracker = ClimberTracker(target_point=scaled_target)
        analyzer = BiomechanicalAnalyzer(fps=fps, trail_seconds=trail_sec, min_conf=conf_thres)
        renderer = MotionSkeletonRenderer(
            min_conf=conf_thres,
            show_ghosts=show_ghosts,
            show_angles=show_angles,
            show_contacts=show_contacts,
            show_hud=show_hud,
            backend_label=backend_label,
        )

        dt = 1.0 / fps
        telemetry_frames: List[Dict[str, Any]] = []

        est_out_frames = int(round(total_src_frames / frame_stride)) if total_src_frames > 0 else 0
        t_start = time.perf_counter()

        # Scale factors between working resolution (w, h) and full-res crop frame (dec_w, dec_h)
        sx_to_full = dec_w / float(w)
        sy_to_full = dec_h / float(h)
        sx_to_work = w / float(dec_w)
        sy_to_work = h / float(dec_h)

        def refine_on_full_frame(
            full_img: np.ndarray,
            work_box: np.ndarray,
            det_score: float = 0.9,
            pad_factor: float = 1.28,
        ) -> Tuple[np.ndarray, np.ndarray, float]:
            full_box = np.array(
                [
                    work_box[0] * sx_to_full,
                    work_box[1] * sy_to_full,
                    work_box[2] * sx_to_full,
                    work_box[3] * sy_to_full,
                ],
                dtype=np.float32,
            )
            if isinstance(backend, VitPoseTopDownBackend):
                fine = backend.refine_box(full_img, full_box, det_score=det_score, padding_factor=pad_factor)
            else:
                fine = backend.refine_box(full_img, full_box, det_score=det_score)
            kp_work = fine.keypoints.copy()
            kp_work[:, 0] *= sx_to_work
            kp_work[:, 1] *= sy_to_work
            box_work = np.array(
                [
                    fine.bbox[0] * sx_to_work,
                    fine.bbox[1] * sy_to_work,
                    fine.bbox[2] * sx_to_work,
                    fine.bbox[3] * sy_to_work,
                ],
                dtype=np.float32,
            )
            body_conf = float(kp_work[5:, 2].mean())
            return kp_work, box_work, body_conf

        # --- PASS 1: Full-resolution Top-Down Pose Extraction + Wall Optical-Flow Tracking ---
        raw_kps: List[Optional[np.ndarray]] = []
        raw_bboxes: List[Optional[np.ndarray]] = []
        wall_affines: List[np.ndarray] = []
        prev_person_boxes: List[np.ndarray] = []
        last_body_conf: float = 0.0

        pbar1 = tqdm(
            total=est_out_frames if est_out_frames > 0 else None,
            desc="Pass 1/2 (Pose & Wall Flow)",
            unit="frame",
        )
        frame_idx = 0
        src_idx = 0
        next_keep_src = 0.0
        try:
            while True:
                if frame_stride > 1.0 and src_idx < int(next_keep_src):
                    if not cap.grab():
                        break
                    src_idx += 1
                    continue

                ok, full_frame = cap.read()
                if not ok or full_frame is None:
                    break
                src_idx += 1
                next_keep_src += frame_stride

                full_frame = maybe_rotate(full_frame, eff_rotate_deg)
                work_frame = (
                    cv2.resize(full_frame, (w, h), interpolation=cv2.INTER_AREA)
                    if need_stream_resize
                    else full_frame
                )

                # Estimate wall camera motion first using known person masks
                mask_boxes = list(prev_person_boxes)
                if tracker.locked_bbox is not None:
                    mask_boxes.append(tracker.locked_bbox)
                wall_affine = (
                    stabilizer.step(work_frame, mask_boxes)
                    if stabilize_wall
                    else WallStabilizer.IDENTITY.copy()
                )
                wall_affines.append(wall_affine)

                need_detector = (
                    (not backend.supports_topdown_box)
                    or (tracker.locked_bbox is None)
                    or (frame_idx % max(1, det_interval) == 0)
                    or (last_body_conf < 0.52)
                )

                frame_kp: Optional[np.ndarray] = None
                frame_box: Optional[np.ndarray] = None

                if need_detector:
                    candidates = backend.infer(work_frame, roi_hint=tracker.locked_bbox)
                    prev_person_boxes = [c.bbox for c in candidates]
                    climber = tracker.update(candidates, work_frame.shape[:2], wall_affine)
                    if climber is not None:
                        if backend.supports_topdown_box:
                            exp_box = VitPoseTopDownBackend.expand_box_with_keypoints(
                                climber.bbox, climber.keypoints, work_frame.shape[:2]
                            )
                            frame_kp, frame_box, last_body_conf = refine_on_full_frame(
                                full_frame, exp_box, det_score=climber.score, pad_factor=1.28
                            )
                            tracker.locked_bbox = frame_box.copy()
                            center, _ = _torso_center_and_scale(frame_kp, frame_box)
                            tracker.locked_center = center
                        else:
                            frame_kp = climber.keypoints.copy()
                            frame_box = climber.bbox.copy()
                            last_body_conf = float(frame_kp[5:, 2].mean())
                else:
                    # Pose-guided bounding-box propagation between YOLO keyframes
                    assert tracker.locked_bbox is not None
                    corners = np.array(
                        [
                            [tracker.locked_bbox[0], tracker.locked_bbox[1]],
                            [tracker.locked_bbox[2], tracker.locked_bbox[3]],
                        ],
                        dtype=np.float32,
                    )
                    warped = apply_affine(corners, wall_affine) + 0.5 * tracker.velocity
                    prop_box = np.array(
                        [warped[0, 0], warped[0, 1], warped[1, 0], warped[1, 1]],
                        dtype=np.float32,
                    )
                    frame_kp, frame_box, last_body_conf = refine_on_full_frame(
                        full_frame, prop_box, det_score=0.90, pad_factor=1.34
                    )

                    # Immediate detector recovery if climber made a sudden jump out of crop
                    if last_body_conf < 0.42:
                        candidates = backend.infer(work_frame, roi_hint=prop_box)
                        prev_person_boxes = [c.bbox for c in candidates]
                        climber = tracker.update(candidates, work_frame.shape[:2], wall_affine)
                        if climber is not None:
                            exp_box = VitPoseTopDownBackend.expand_box_with_keypoints(
                                climber.bbox, climber.keypoints, work_frame.shape[:2]
                            )
                            frame_kp, frame_box, last_body_conf = refine_on_full_frame(
                                full_frame, exp_box, det_score=climber.score, pad_factor=1.30
                            )
                        else:
                            frame_kp = None
                            frame_box = None

                    if frame_kp is not None and frame_box is not None:
                        new_center, _ = _torso_center_and_scale(frame_kp, frame_box)
                        if tracker.locked_center is not None:
                            prev_c = apply_affine(tracker.locked_center[None, :], wall_affine)[0]
                            tracker.velocity = 0.65 * tracker.velocity + 0.35 * np.clip(new_center - prev_c, -40.0, 40.0)
                        tracker.locked_bbox = frame_box.copy()
                        tracker.locked_center = new_center
                        prev_person_boxes = [frame_box]

                raw_kps.append(frame_kp)
                raw_bboxes.append(frame_box)
                frame_idx += 1
                pbar1.update(1)
        finally:
            pbar1.close()
            cap.release()

        # --- GLOBAL KINEMATIC REFINEMENT: L/R Swap Guard + Outlier Gate + Bidirectional Zero-Phase 1-Euro ---
        refined_kps = refine_trajectory_bidirectional(
            raw_kps=raw_kps,
            wall_affines=wall_affines,
            fps=fps,
            min_conf=conf_thres,
        )

        # --- PASS 2: Biomechanical Analysis & High-Contrast Rendering ---
        cap2 = cv2.VideoCapture(str(active_source))
        writer = open_video_writer(output_path, fps, (out_w, out_h))
        frames_detected = 0
        peak_speed = 0.0
        torso_scale_ema = 85.0

        pbar2 = tqdm(total=len(refined_kps), desc="Pass 2/2 (Render Skeleton)", unit="frame")
        r_idx = 0
        src_idx = 0
        next_keep_src = 0.0
        try:
            while r_idx < len(refined_kps):
                if frame_stride > 1.0 and src_idx < int(next_keep_src):
                    if not cap2.grab():
                        break
                    src_idx += 1
                    continue

                ok, full_frame = cap2.read()
                if not ok or full_frame is None:
                    break
                src_idx += 1
                next_keep_src += frame_stride

                full_frame = maybe_rotate(full_frame, eff_rotate_deg)
                work_frame = (
                    cv2.resize(full_frame, (w, h), interpolation=cv2.INTER_AREA)
                    if need_stream_resize
                    else full_frame
                )

                smoothed_kp = refined_kps[r_idx]
                f_box = raw_bboxes[r_idx]
                w_aff = wall_affines[r_idx]

                if smoothed_kp is not None:
                    frames_detected += 1
                    ref_box = f_box if f_box is not None else np.array([0, 0, w, h], dtype=np.float32)
                    _, inst_scale = _torso_center_and_scale(smoothed_kp, ref_box)
                    torso_scale_ema = 0.85 * torso_scale_ema + 0.15 * inst_scale

                analysis = analyzer.step(
                    kp=smoothed_kp,
                    bbox=f_box,
                    torso_scale=torso_scale_ema,
                    dt=dt,
                    wall_affine=w_aff,
                )
                peak_speed = max(peak_speed, analysis.com_speed_norm)

                rendered = renderer.render(work_frame, analysis, mode=mode)
                writer.write(rendered)

                if export_json is not None:
                    rec: Dict[str, Any] = {
                        "frame": r_idx,
                        "time_sec": round(r_idx * dt, 4),
                        "detected": smoothed_kp is not None,
                        "com": list(np.round(analysis.com, 2)) if analysis.com is not None else None,
                        "com_speed_body_per_sec": round(analysis.com_speed_norm, 4),
                        "is_dynamic_move": analysis.is_dynamic_move,
                        "locked_holds": [c.label for c in analysis.contacts if c.locked],
                        "joint_angles_deg": {k: round(v, 1) for k, v in analysis.joint_angles.items()},
                    }
                    if smoothed_kp is not None:
                        rec["keypoints"] = {
                            COCO_KEYPOINT_NAMES[i]: [
                                round(float(smoothed_kp[i, 0]), 2),
                                round(float(smoothed_kp[i, 1]), 2),
                                round(float(smoothed_kp[i, 2]), 3),
                            ]
                            for i in range(17)
                        }
                    telemetry_frames.append(rec)

                r_idx += 1
                pbar2.update(1)
        finally:
            pbar2.close()
            cap2.release()
            writer.release()

        frame_idx = r_idx

    elapsed = max(1e-3, time.perf_counter() - t_start)
    output_size_mb = round(output_path.stat().st_size / (1024.0 * 1024.0), 2) if output_path.exists() else 0.0
    summary = {
        "input": str(input_path),
        "input_resolution": f"{orig_upright_w}x{orig_upright_h}",
        "input_size_mb": input_size_mb,
        "working_resolution": f"{w}x{h}",
        "working_fps": round(fps, 2),
        "output": str(output_path),
        "output_size_mb": output_size_mb,
        "backend": backend_label,
        "mode": mode,
        "frames_processed": frame_idx,
        "frames_with_skeleton": frames_detected,
        "detection_rate_pct": round(100.0 * frames_detected / max(1, frame_idx), 1),
        "peak_com_speed_body_per_sec": round(peak_speed, 2),
        "processing_fps": round(frame_idx / elapsed, 1),
    }

    if export_json is not None:
        export_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary": summary, "frames": telemetry_frames}
        export_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return summary


def parse_target_point(raw: Optional[str]) -> Optional[Tuple[float, float]]:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("--target must be 'x,y' in pixel coordinates (e.g. '640,500')")
    return float(parts[0]), float(parts[1])


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Annotate a climbing video with a wall-stabilized biomechanical motion-skeleton.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", nargs="?", help="Path to input climbing video (.mp4, .mov, .avi, ...)")
    p.add_argument("-o", "--output", help="Output video path (defaults to <input>_skeleton.mp4)")
    p.add_argument(
        "--mode",
        choices=("overlay", "skeleton", "split"),
        default="overlay",
        help="Render style: 'overlay' on video, 'skeleton' on dark telemetry grid, or side-by-side 'split'",
    )
    p.add_argument(
        "--backend",
        choices=("auto", "vitpose", "yolo", "mediapipe"),
        default="auto",
        help="Pose backend ('vitpose' top-down Vision Transformer + FlipTTA + DARK default for highest accuracy)",
    )
    p.add_argument("--no-flip-tta", action="store_true", help="Disable horizontal-flip test-time augmentation in ViTPose+")
    p.add_argument("--weights", default=None, help="Custom YOLO-Pose weights path (default: models/yolo11s-pose.pt)")
    p.add_argument("--device", default="auto", help="Compute device: auto, mps, cuda, or cpu")
    p.add_argument("--conf", type=float, default=0.25, help="Minimum keypoint/detection confidence")
    p.add_argument(
        "--target",
        type=parse_target_point,
        default=None,
        help="Optional initial pixel 'x,y' to lock onto a specific climber in a crowded gym",
    )
    p.add_argument("--trail-sec", type=float, default=4.5, help="Duration (seconds) of the wall-stabilized CoM trail")
    p.add_argument("--no-roi-refine", action="store_true", help="Disable high-res crop refinement for small/distant climbers")
    p.add_argument("--no-stabilize", action="store_true", help="Disable optical-flow RANSAC wall stabilization")
    p.add_argument("--no-ghosts", action="store_true", help="Hide stroboscopic ghost skeletons along route")
    p.add_argument("--no-angles", action="store_true", help="Hide elbow/knee flexion angle labels")
    p.add_argument("--no-contacts", action="store_true", help="Hide planted hold lock rings and support polygon")
    p.add_argument("--no-hud", action="store_true", help="Hide top-left telemetry HUD")
    p.add_argument(
        "--rotate",
        type=int,
        choices=(0, 90, 180, 270),
        default=None,
        help="Override clockwise frame rotation (default: auto-read .mov/.mp4 orientation metadata)",
    )
    p.add_argument(
        "--max-dim",
        type=int,
        default=960,
        help="Max long-edge resolution in pixels to shrink large videos before annotation (0 = keep original)",
    )
    p.add_argument(
        "--max-fps",
        type=float,
        default=30.0,
        help="Cap working frame rate for high-FPS (60/120fps) videos before annotation (0 = keep original)",
    )
    p.add_argument(
        "--max-size-mb",
        type=float,
        default=15.0,
        help="File size threshold (MB) above which hardware pre-transcoding is triggered",
    )
    p.add_argument("--no-reduce", action="store_true", help="Disable pre-annotation video downscaling & FPS capping")
    p.add_argument("--export-json", type=Path, default=None, help="Optional JSON path to save per-frame motion telemetry")
    p.add_argument("--demo", action="store_true", help="Generate a synthetic climbing clip and annotate it as a self-test")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.demo:
        demo_dir = Path("demo_output")
        demo_in = demo_dir / "synthetic_climb_raw.mp4"
        print(f"[climb-vis] Generating synthetic climbing video -> {demo_in}")
        generate_synthetic_climbing_video(demo_in)
        in_path = demo_in
        out_path = Path(args.output) if args.output else demo_dir / f"synthetic_climb_{args.mode}.mp4"
        json_path = args.export_json or (demo_dir / "synthetic_climb_telemetry.json")
    else:
        if not args.input:
            parser.error("Please provide an input video path (or pass --demo to run a self-test).")
        in_path = Path(args.input)
        out_path = Path(args.output) if args.output else in_path.with_name(f"{in_path.stem}_skeleton.mp4")
        json_path = args.export_json

    summary = process_video(
        input_path=in_path,
        output_path=out_path,
        mode=args.mode,
        backend_name=args.backend,
        weights=args.weights,
        device=args.device,
        conf_thres=args.conf,
        roi_refine=not args.no_roi_refine,
        stabilize_wall=not args.no_stabilize,
        target_point=args.target,
        trail_sec=args.trail_sec,
        show_ghosts=not args.no_ghosts,
        show_angles=not args.no_angles,
        show_contacts=not args.no_contacts,
        show_hud=not args.no_hud,
        rotate_deg=args.rotate,
        max_dim=0 if args.no_reduce else args.max_dim,
        max_fps=0.0 if args.no_reduce else args.max_fps,
        max_size_mb=args.max_size_mb,
        flip_tta=not args.no_flip_tta,
        export_json=json_path,
    )

    print("\n[climb-vis] Done!")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    if json_path is not None:
        print(f"  telemetry_json: {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
