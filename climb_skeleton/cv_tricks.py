"""
Computer-Vision & Biomechanical tricks tailored specifically for climbing videos:

1. WallStabilizer: Masks out people and tracks static wall/rock texture with
   Pyramidal Lucas-Kanade optical flow + forward-backward consistency + RANSAC
   partial-affine estimation, keeping motion trails pinned to the climbing wall
   even during handheld camera pans, tilts, and zooms.
2. ClimberTracker: Locks onto the active climber in crowded gym scenes and ignores
   belayers or spectators walking through frame.
3. OneEuroSkeletonFilter: Torso-normalized 1-Euro adaptive low-pass filter with
   kinematic outlier gating and wall-stabilized short-occlusion coasting.
4. BiomechanicalAnalyzer: Segment-weighted anthropometric Center of Mass (CoM),
   wall-relative CoM speed, planted-hold contact detection, and joint angles.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import CLIMB_EXTREMITIES, KP_IDX
from .backends import PoseCandidate


def apply_affine(pts: np.ndarray, mat_2x3: np.ndarray) -> np.ndarray:
    """Apply a 2x3 affine matrix to an (N, 2) array of 2D points."""
    if pts.size == 0:
        return pts
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    hom = np.hstack([pts.astype(np.float32), ones])
    return hom @ mat_2x3.T


def apply_affine_point(pt: Tuple[float, float], mat_2x3: np.ndarray) -> Tuple[float, float]:
    arr = np.array([[pt[0], pt[1]]], dtype=np.float32)
    out = apply_affine(arr, mat_2x3)[0]
    return float(out[0]), float(out[1])


def _to_hom3x3(mat_2x3: np.ndarray) -> np.ndarray:
    m = np.eye(3, dtype=np.float64)
    m[:2, :] = mat_2x3.astype(np.float64)
    return m


def refine_trajectory_bidirectional(
    raw_kps: List[Optional[np.ndarray]],
    wall_affines: List[np.ndarray],
    fps: float,
    min_conf: float = 0.25,
    max_interp_gap_sec: float = 0.65,
) -> List[Optional[np.ndarray]]:
    """
    Two-pass offline kinematic refinement in global wall-stabilized coordinates:
      1. Embeds all frames into a static wall coordinate frame using cumulative RANSAC
         homographies so camera pan/tilt/shake is factored out.
      2. Detects & un-swaps transient Left/Right limb-chain flips during crossovers.
      3. Rejects single-frame anatomical bone-length spikes / teleports.
      4. Performs bidirectional confidence-weighted gap interpolation across brief
         self-occlusions (e.g. hand passing behind torso from Hold A to Hold B).
      5. Applies zero-phase (forward + backward) velocity-adaptive 1-Euro smoothing
         so static holds have zero jitter and fast dynos have zero phase lag.
    """
    n_frames = len(raw_kps)
    if n_frames == 0:
        return []

    # 1. Build frame_t <-> wall transforms: C_t maps frame t coords -> canonical wall_0 coords
    frame_to_wall: List[np.ndarray] = [np.eye(3, dtype=np.float64)]
    wall_to_frame: List[np.ndarray] = [np.eye(3, dtype=np.float64)]
    for t in range(1, n_frames):
        a_t = _to_hom3x3(wall_affines[t])  # maps frame t-1 -> frame t
        try:
            a_inv = np.linalg.inv(a_t)
        except np.linalg.LinAlgError:
            a_inv = np.eye(3, dtype=np.float64)
        c_t = frame_to_wall[-1] @ a_inv
        frame_to_wall.append(c_t)
        try:
            wall_to_frame.append(np.linalg.inv(c_t))
        except np.linalg.LinAlgError:
            wall_to_frame.append(np.eye(3, dtype=np.float64))

    # Embed into (T, 17, 3) wall array
    w_xy = np.zeros((n_frames, 17, 2), dtype=np.float64)
    conf = np.zeros((n_frames, 17), dtype=np.float64)
    has_person = np.zeros(n_frames, dtype=bool)

    for t, kp in enumerate(raw_kps):
        if kp is None:
            continue
        has_person[t] = True
        pts_h = np.hstack([kp[:, :2].astype(np.float64), np.ones((17, 1), dtype=np.float64)])
        w_xy[t] = (pts_h @ frame_to_wall[t].T)[:, :2]
        conf[t] = kp[:, 2].astype(np.float64)

    if not np.any(has_person):
        return [None] * n_frames

    # Estimate robust median torso scale in wall coordinates
    torso_lengths: List[float] = []
    for t in range(n_frames):
        if has_person[t] and conf[t, 5] > 0.45 and conf[t, 6] > 0.45 and conf[t, 11] > 0.45 and conf[t, 12] > 0.45:
            sh_m = 0.5 * (w_xy[t, 5] + w_xy[t, 6])
            hp_m = 0.5 * (w_xy[t, 11] + w_xy[t, 12])
            d = float(np.linalg.norm(sh_m - hp_m))
            if d > 15.0:
                torso_lengths.append(d)
    med_torso = float(np.median(torso_lengths)) if torso_lengths else 95.0

    # 2. Symmetric Left/Right distal limb-chain swap guard (arms: [7,9]<->[8,10], legs: [13,15]<->[14,16])
    limb_chains = [
        (5, 6, [7, 9], [8, 10], 1.75 * med_torso),
        (11, 12, [13, 15], [14, 16], 2.15 * med_torso),
    ]
    for l_root, r_root, l_chain, r_chain, max_reach in limb_chains:
        prev_valid_t = -1
        for t in range(n_frames):
            if not has_person[t]:
                continue
            l_dist, r_dist = l_chain[-1], r_chain[-1]
            if conf[t, l_dist] >= min_conf and conf[t, r_dist] >= min_conf:
                if prev_valid_t >= 0 and (t - prev_valid_t) <= 3:
                    cost_keep = (
                        np.linalg.norm(w_xy[t, l_dist] - w_xy[prev_valid_t, l_dist])
                        + np.linalg.norm(w_xy[t, r_dist] - w_xy[prev_valid_t, r_dist])
                    )
                    cost_swap = (
                        np.linalg.norm(w_xy[t, r_dist] - w_xy[prev_valid_t, l_dist])
                        + np.linalg.norm(w_xy[t, l_dist] - w_xy[prev_valid_t, r_dist])
                    )
                    if cost_keep > 0.85 * med_torso and cost_keep > 2.25 * (cost_swap + 1e-3):
                        # Verify swapped wrists/ankles remain within anatomical reach of roots
                        ok_l = conf[t, l_root] < min_conf or np.linalg.norm(w_xy[t, r_dist] - w_xy[t, l_root]) <= max_reach
                        ok_r = conf[t, r_root] < min_conf or np.linalg.norm(w_xy[t, l_dist] - w_xy[t, r_root]) <= max_reach
                        if ok_l and ok_r:
                            for la, ra in zip(l_chain, r_chain):
                                w_xy[t, [la, ra]] = w_xy[t, [ra, la]]
                                conf[t, [la, ra]] = conf[t, [ra, la]]
                prev_valid_t = t

    # 3. Single-frame teleport spike & impossible bone-stretch outlier rejection
    bone_pairs = [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)]
    p95_bone: Dict[Tuple[int, int], float] = {}
    for pa, pb in bone_pairs:
        good = has_person & (conf[:, pa] > 0.60) & (conf[:, pb] > 0.60)
        if int(good.sum()) >= 10:
            dists = np.linalg.norm(w_xy[good, pa] - w_xy[good, pb], axis=1)
            p95_bone[(pa, pb)] = float(np.percentile(dists, 95))
        else:
            p95_bone[(pa, pb)] = 1.25 * med_torso

    for pa, pb in bone_pairs:
        max_allowed = max(1.55 * p95_bone[(pa, pb)], 0.75 * med_torso)
        for t in range(n_frames):
            if has_person[t] and conf[t, pa] >= min_conf and conf[t, pb] >= min_conf:
                if np.linalg.norm(w_xy[t, pa] - w_xy[t, pb]) > max_allowed:
                    if conf[t, pb] < 0.58 and conf[t, pb] < conf[t, pa]:
                        conf[t, pb] = 0.0

    for k in range(17):
        for t in range(1, n_frames - 1):
            if conf[t, k] >= min_conf and conf[t - 1, k] >= 0.45 and conf[t + 1, k] >= 0.45:
                mid = 0.5 * (w_xy[t - 1, k] + w_xy[t + 1, k])
                neighbor_step = float(np.linalg.norm(w_xy[t + 1, k] - w_xy[t - 1, k]))
                spike_dev = float(np.linalg.norm(w_xy[t, k] - mid))
                if spike_dev > 0.85 * med_torso and neighbor_step < 0.45 * med_torso and conf[t, k] < 0.72:
                    conf[t, k] = 0.0

    # 4. Bidirectional gap interpolation across brief occlusions + zero-phase 1-Euro smoothing
    max_gap = max(3, int(round(max_interp_gap_sec * fps)))
    dt = 1.0 / max(1.0, fps)
    refined_w = w_xy.copy()
    refined_c = conf.copy()

    for k in range(17):
        valid_idx = np.where(has_person & (refined_c[:, k] >= min_conf))[0]
        if len(valid_idx) == 0:
            refined_c[:, k] = 0.0
            continue

        # Interpolate internal gaps <= max_gap frames
        for gi in range(len(valid_idx) - 1):
            t0, t1 = int(valid_idx[gi]), int(valid_idx[gi + 1])
            gap = t1 - t0 - 1
            if 1 <= gap <= max_gap:
                p0, p1 = refined_w[t0, k], refined_w[t1, k]
                c_end = min(refined_c[t0, k], refined_c[t1, k])
                for t in range(t0 + 1, t1):
                    if has_person[t]:
                        u = (t - t0) / float(t1 - t0)
                        # Smooth cubic Hermite ease across hold-to-hold occlusion
                        u_smooth = u * u * (3.0 - 2.0 * u)
                        refined_w[t, k] = (1.0 - u_smooth) * p0 + u_smooth * p1
                        refined_c[t, k] = max(min_conf + 0.04, 0.75 * c_end)

        # Short edge hold (up to 4 frames) at sequence boundaries if needed
        active_mask = has_person & (refined_c[:, k] >= min_conf)
        # Apply zero-phase forward-backward velocity-adaptive 1-Euro smoothing over contiguous spans
        t = 0
        while t < n_frames:
            if not active_mask[t]:
                t += 1
                continue
            seg_end = t
            while seg_end < n_frames and active_mask[seg_end]:
                seg_end += 1
            seg_len = seg_end - t
            if seg_len >= 3:
                seg_pts = refined_w[t:seg_end, k]  # (L, 2)
                fwd = np.zeros_like(seg_pts)
                bwd = np.zeros_like(seg_pts)
                fx_f = _ScalarOneEuro(min_cutoff=1.55, beta=0.055)
                fy_f = _ScalarOneEuro(min_cutoff=1.55, beta=0.055)
                fx_b = _ScalarOneEuro(min_cutoff=1.55, beta=0.055)
                fy_b = _ScalarOneEuro(min_cutoff=1.55, beta=0.055)
                for i in range(seg_len):
                    fwd[i, 0] = fx_f.filter(float(seg_pts[i, 0]), dt, norm_scale=med_torso)
                    fwd[i, 1] = fy_f.filter(float(seg_pts[i, 1]), dt, norm_scale=med_torso)
                for i in range(seg_len - 1, -1, -1):
                    bwd[i, 0] = fx_b.filter(float(seg_pts[i, 0]), dt, norm_scale=med_torso)
                    bwd[i, 1] = fy_b.filter(float(seg_pts[i, 1]), dt, norm_scale=med_torso)
                refined_w[t:seg_end, k] = 0.5 * (fwd + bwd)
            t = seg_end

    # 5. Project refined wall-space trajectories back into each frame's pixel coordinates
    out_kps: List[Optional[np.ndarray]] = []
    for t in range(n_frames):
        if not has_person[t] or not np.any(refined_c[t] >= min_conf):
            out_kps.append(None)
            continue
        pts_h = np.hstack([refined_w[t], np.ones((17, 1), dtype=np.float64)])
        img_xy = (pts_h @ wall_to_frame[t].T)[:, :2]
        frame_kp = np.zeros((17, 3), dtype=np.float32)
        frame_kp[:, :2] = img_xy.astype(np.float32)
        frame_kp[:, 2] = np.where(refined_c[t] >= min_conf, refined_c[t], 0.0).astype(np.float32)
        out_kps.append(frame_kp)

    return out_kps


class WallStabilizer:
    """
    Estimates frame-to-frame camera motion M_{t-1 -> t} on the static climbing wall
    by masking out detected people and fitting a RANSAC similarity transform.
    """

    IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    def __init__(self, max_corners: int = 350, min_inliers: int = 10) -> None:
        self.max_corners = max_corners
        self.min_inliers = min_inliers
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_mask: Optional[np.ndarray] = None

    @staticmethod
    def _build_bg_mask(shape_hw: Tuple[int, int], bboxes: List[np.ndarray]) -> np.ndarray:
        h, w = shape_hw
        mask = np.full((h, w), 255, dtype=np.uint8)
        for box in bboxes:
            x1, y1, x2, y2 = box
            pad_x = 0.18 * (x2 - x1)
            pad_y = 0.15 * (y2 - y1)
            ix1 = max(0, int(x1 - pad_x))
            iy1 = max(0, int(y1 - pad_y))
            ix2 = min(w, int(x2 + pad_x))
            iy2 = min(h, int(y2 + pad_y))
            mask[iy1:iy2, ix1:ix2] = 0
        return mask

    def step(self, frame_bgr: np.ndarray, person_bboxes: List[np.ndarray]) -> np.ndarray:
        """Return 2x3 transform M mapping previous-frame wall coords into current frame."""
        full_h, full_w = frame_bgr.shape[:2]
        work_scale = min(1.0, 960.0 / max(full_h, full_w))
        gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if work_scale < 0.99:
            gray = cv2.resize(
                gray_full,
                (int(round(full_w * work_scale)), int(round(full_h * work_scale))),
                interpolation=cv2.INTER_AREA,
            )
            scaled_bboxes = [b * work_scale for b in person_bboxes]
        else:
            work_scale = 1.0
            gray = gray_full
            scaled_bboxes = person_bboxes

        curr_mask = self._build_bg_mask(gray.shape[:2], scaled_bboxes)

        if self.prev_gray is None:
            self.prev_gray = gray
            self.prev_mask = curr_mask
            return self.IDENTITY.copy()

        combined_prev_mask = (
            cv2.bitwise_and(self.prev_mask, curr_mask)
            if self.prev_mask is not None
            else curr_mask
        )

        p0 = cv2.goodFeaturesToTrack(
            self.prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=0.015,
            minDistance=14,
            blockSize=7,
            mask=combined_prev_mask,
        )

        mat = self.IDENTITY.copy()
        if p0 is not None and len(p0) >= self.min_inliers:
            lk_params = dict(
                winSize=(21, 21),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01),
            )
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, **lk_params)
            p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, **lk_params)

            if p1 is not None and p0_back is not None:
                fb_err = np.linalg.norm(p0.reshape(-1, 2) - p0_back.reshape(-1, 2), axis=1)
                valid = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 1.5)

                pts_prev = p0.reshape(-1, 2)[valid]
                pts_curr = p1.reshape(-1, 2)[valid]

                # Ensure destination points also lie inside static background
                if len(pts_curr) >= self.min_inliers:
                    h, w = gray.shape[:2]
                    cx = np.clip(pts_curr[:, 0].astype(int), 0, w - 1)
                    cy = np.clip(pts_curr[:, 1].astype(int), 0, h - 1)
                    bg_ok = curr_mask[cy, cx] > 0
                    pts_prev = pts_prev[bg_ok]
                    pts_curr = pts_curr[bg_ok]

                if len(pts_prev) >= self.min_inliers:
                    est, inliers = cv2.estimateAffinePartial2D(
                        pts_prev,
                        pts_curr,
                        method=cv2.RANSAC,
                        ransacReprojThreshold=3.0,
                        maxIters=1500,
                        confidence=0.99,
                    )
                    if est is not None and inliers is not None and int(inliers.sum()) >= self.min_inliers:
                        scale = math.hypot(float(est[0, 0]), float(est[1, 0]))
                        rot_rad = abs(math.atan2(float(est[1, 0]), float(est[0, 0])))
                        # Sanity clamp against degenerate matches on featureless walls
                        if 0.90 <= scale <= 1.10 and rot_rad < math.radians(12.0):
                            mat = est.astype(np.float32)
                            mat[0, 2] /= work_scale
                            mat[1, 2] /= work_scale

        self.prev_gray = gray
        self.prev_mask = curr_mask
        return mat


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(1.0, float(a[2] - a[0]) * float(a[3] - a[1]))
    area_b = max(1.0, float(b[2] - b[0]) * float(b[3] - b[1]))
    return inter / (area_a + area_b - inter + 1e-6)


def _torso_center_and_scale(kp: np.ndarray, bbox: np.ndarray) -> Tuple[np.ndarray, float]:
    torso_ids = [KP_IDX["left_shoulder"], KP_IDX["right_shoulder"], KP_IDX["left_hip"], KP_IDX["right_hip"]]
    vis = [i for i in torso_ids if kp[i, 2] > 0.25]
    if len(vis) >= 2:
        center = kp[vis, :2].mean(axis=0)
    else:
        center = np.array([(bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5], dtype=np.float32)

    sh_ok = kp[5, 2] > 0.25 and kp[6, 2] > 0.25
    hip_ok = kp[11, 2] > 0.25 and kp[12, 2] > 0.25
    if sh_ok and hip_ok:
        sh_mid = 0.5 * (kp[5, :2] + kp[6, :2])
        hip_mid = 0.5 * (kp[11, :2] + kp[12, :2])
        scale = float(np.linalg.norm(sh_mid - hip_mid))
        if scale > 12.0:
            return center.astype(np.float32), scale

    box_diag = math.hypot(float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1]))
    return center.astype(np.float32), max(25.0, 0.32 * box_diag)


class ClimberTracker:
    """
    Selects and maintains identity lock on the primary climber across frames,
    compensating for camera panning via WallStabilizer's affine matrix.
    """

    def __init__(
        self,
        target_point: Optional[Tuple[float, float]] = None,
        max_lost_frames: int = 30,
    ) -> None:
        self.target_point = target_point
        self.max_lost_frames = max_lost_frames
        self.locked_bbox: Optional[np.ndarray] = None
        self.locked_center: Optional[np.ndarray] = None
        self.velocity: np.ndarray = np.zeros(2, dtype=np.float32)
        self.lost_count: int = 0

    def update(
        self,
        candidates: List[PoseCandidate],
        frame_shape: Tuple[int, int],
        wall_affine: np.ndarray,
    ) -> Optional[PoseCandidate]:
        h, w = frame_shape
        frame_area = float(h * w)

        # Propagate previous lock with background wall motion + damped velocity
        if self.locked_bbox is not None and self.locked_center is not None:
            corners = np.array(
                [
                    [self.locked_bbox[0], self.locked_bbox[1]],
                    [self.locked_bbox[2], self.locked_bbox[3]],
                ],
                dtype=np.float32,
            )
            warped_corners = apply_affine(corners, wall_affine) + self.velocity
            self.locked_bbox = np.array(
                [
                    warped_corners[0, 0],
                    warped_corners[0, 1],
                    warped_corners[1, 0],
                    warped_corners[1, 1],
                ],
                dtype=np.float32,
            )
            self.locked_center = apply_affine(self.locked_center[None, :], wall_affine)[0] + self.velocity

        if not candidates:
            self.lost_count += 1
            self.velocity *= 0.8
            if self.lost_count > self.max_lost_frames:
                self.locked_bbox = None
                self.locked_center = None
            return None

        # Initial lock acquisition
        if self.locked_bbox is None or self.locked_center is None:
            best_cand = None
            best_init_score = -1e9
            for c in candidates:
                center, _ = _torso_center_and_scale(c.keypoints, c.bbox)
                if self.target_point is not None:
                    dist = math.hypot(
                        float(center[0] - self.target_point[0]),
                        float(center[1] - self.target_point[1]),
                    )
                    init_score = -dist
                else:
                    area = max(1.0, float((c.bbox[2] - c.bbox[0]) * (c.bbox[3] - c.bbox[1])))
                    rel_area = min(1.0, math.sqrt(area / frame_area) * 2.5)
                    # Climbers are typically near horizontal center and off the bottom spectator edge
                    nx = abs(float(center[0]) / w - 0.5)
                    center_bonus = max(0.25, 1.0 - 1.1 * nx)
                    kp_vis_frac = float((c.keypoints[:, 2] > 0.3).mean())
                    init_score = c.score * (0.45 * rel_area + 0.30 * center_bonus + 0.25 * kp_vis_frac)

                if init_score > best_init_score:
                    best_init_score = init_score
                    best_cand = c

            if best_cand is not None:
                center, _ = _torso_center_and_scale(best_cand.keypoints, best_cand.bbox)
                self.locked_bbox = best_cand.bbox.copy()
                self.locked_center = center
                self.velocity[:] = 0.0
                self.lost_count = 0
                # Clear one-shot target hint after locking on
                self.target_point = None
            return best_cand

        # Match against active lock (handles duplicate ROI-refined vs full-frame detections too)
        box_diag = max(
            40.0,
            math.hypot(
                float(self.locked_bbox[2] - self.locked_bbox[0]),
                float(self.locked_bbox[3] - self.locked_bbox[1]),
            ),
        )
        best_cand = None
        best_match_score = -1.0
        for c in candidates:
            center, _ = _torso_center_and_scale(c.keypoints, c.bbox)
            iou = _bbox_iou(self.locked_bbox, c.bbox)
            dist = float(np.linalg.norm(center - self.locked_center))
            prox = math.exp(-dist / (0.65 * box_diag))
            kp_vis = float((c.keypoints[:, 2] > 0.35).mean())

            # Reject far-away bystanders while lock is still fresh
            if iou < 0.02 and dist > 1.35 * box_diag:
                continue

            match_score = 0.42 * iou + 0.38 * prox + 0.20 * (0.5 * c.score + 0.5 * kp_vis)
            if match_score > best_match_score:
                best_match_score = match_score
                best_cand = c

        if best_cand is None or best_match_score < 0.16:
            self.lost_count += 1
            self.velocity *= 0.8
            if self.lost_count > self.max_lost_frames:
                self.locked_bbox = None
                self.locked_center = None
            return None

        new_center, _ = _torso_center_and_scale(best_cand.keypoints, best_cand.bbox)
        inst_vel = new_center - self.locked_center
        self.velocity = 0.65 * self.velocity + 0.35 * np.clip(inst_vel, -40.0, 40.0)
        self.locked_bbox = best_cand.bbox.copy()
        self.locked_center = new_center
        self.lost_count = 0
        return best_cand


class _ScalarOneEuro:
    """Single-axis 1-Euro adaptive low-pass filter (Casiez et al., CHI 2012)."""

    def __init__(self, min_cutoff: float = 1.4, beta: float = 0.04, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: Optional[float] = None
        self.dx_prev: float = 0.0

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
        return 1.0 / (1.0 + tau / max(1e-4, dt))

    def shift(self, x_shifted: float) -> None:
        self.x_prev = x_shifted

    def filter(self, x: float, dt: float, norm_scale: float = 100.0) -> float:
        if self.x_prev is None:
            self.x_prev = x
            self.dx_prev = 0.0
            return x

        # Normalize derivative by climber torso scale so beta is resolution-independent
        dx = (x - self.x_prev) / max(1e-4, dt)
        a_d = self._alpha(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        norm_speed = abs(dx_hat) / max(20.0, norm_scale)
        cutoff = self.min_cutoff + self.beta * norm_speed * 100.0
        a = self._alpha(dt, cutoff)
        x_hat = a * x + (1.0 - a) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


class OneEuroSkeletonFilter:
    """
    Applies wall-motion-compensated 1-Euro filtering to 17 keypoints,
    with anatomical spike gating and brief occlusion coasting.
    """

    def __init__(
        self,
        min_conf: float = 0.28,
        min_cutoff: float = 1.45,
        beta: float = 0.045,
        coasting_frames: int = 7,
    ) -> None:
        self.min_conf = min_conf
        self.coasting_frames = coasting_frames
        self.fx = [_ScalarOneEuro(min_cutoff=min_cutoff, beta=beta) for _ in range(17)]
        self.fy = [_ScalarOneEuro(min_cutoff=min_cutoff, beta=beta) for _ in range(17)]
        self.last_kp: Optional[np.ndarray] = None
        self.missing_age = np.full(17, 999, dtype=np.int32)
        self.torso_scale_ema: float = 90.0

    def step(
        self,
        candidate: Optional[PoseCandidate],
        dt: float,
        wall_affine: np.ndarray,
    ) -> Optional[np.ndarray]:
        # Shift prior filter states with background wall motion first!
        if self.last_kp is not None:
            shifted_xy = apply_affine(self.last_kp[:, :2], wall_affine)
            self.last_kp[:, :2] = shifted_xy
            for i in range(17):
                if self.fx[i].x_prev is not None and self.fy[i].x_prev is not None:
                    sx, sy = apply_affine_point((self.fx[i].x_prev, self.fy[i].x_prev), wall_affine)
                    self.fx[i].shift(sx)
                    self.fy[i].shift(sy)

        if candidate is None:
            if self.last_kp is None:
                return None
            self.missing_age += 1
            coasted = self.last_kp.copy()
            for i in range(17):
                if self.missing_age[i] <= self.coasting_frames:
                    coasted[i, 2] *= 0.80
                else:
                    coasted[i, 2] = 0.0
            self.last_kp = coasted
            return coasted.copy() if np.any(coasted[:, 2] >= self.min_conf) else None

        raw = candidate.keypoints
        _, inst_scale = _torso_center_and_scale(raw, candidate.bbox)
        self.torso_scale_ema = 0.85 * self.torso_scale_ema + 0.15 * inst_scale

        out = np.zeros((17, 3), dtype=np.float32)
        if self.last_kp is None:
            self.last_kp = raw.copy()

        for i in range(17):
            rx, ry, rc = float(raw[i, 0]), float(raw[i, 1]), float(raw[i, 2])
            if rc >= self.min_conf and rx > 0 and ry > 0:
                # Kinematic spike gate: damp single-frame low-confidence limb teleports
                if self.missing_age[i] <= 2 and self.fx[i].x_prev is not None:
                    jump = math.hypot(rx - self.fx[i].x_prev, ry - self.fy[i].x_prev)
                    if jump > 1.65 * self.torso_scale_ema and rc < 0.68:
                        blend = 0.25
                        rx = self.fx[i].x_prev + blend * (rx - self.fx[i].x_prev)
                        ry = self.fy[i].x_prev + blend * (ry - self.fy[i].x_prev)

                out[i, 0] = self.fx[i].filter(rx, dt, norm_scale=self.torso_scale_ema)
                out[i, 1] = self.fy[i].filter(ry, dt, norm_scale=self.torso_scale_ema)
                out[i, 2] = rc
                self.missing_age[i] = 0
            else:
                self.missing_age[i] += 1
                if self.missing_age[i] <= self.coasting_frames and self.fx[i].x_prev is not None:
                    out[i, 0] = float(self.fx[i].x_prev)
                    out[i, 1] = float(self.fy[i].x_prev)
                    out[i, 2] = max(self.min_conf * 0.9, float(self.last_kp[i, 2]) * 0.82)
                else:
                    out[i, 2] = 0.0

        self.last_kp = out.copy()
        return out


@dataclass
class HoldContact:
    kp_idx: int
    label: str
    side: str
    pos: Tuple[float, float]
    locked: bool
    stability: float  # 0..1 (1 = rock-solid planted on hold)


@dataclass
class FrameAnalysis:
    keypoints: Optional[np.ndarray]          # (17, 3) smoothed keypoints or None
    bbox: Optional[np.ndarray]               # (4,) climber bbox or None
    com: Optional[Tuple[float, float]]       # Anthropometric Center of Mass (x, y)
    com_speed_norm: float                    # Wall-relative CoM speed in torso-lengths / sec
    is_dynamic_move: bool                    # True during deadpoints / dynos
    torso_scale: float                       # Estimated torso length in pixels
    contacts: List[HoldContact] = field(default_factory=list)
    joint_angles: Dict[str, float] = field(default_factory=dict)  # e.g. {"L_elbow": 112.0, ...}
    com_trail: List[Tuple[float, float, float]] = field(default_factory=list)  # [(x, y, speed_norm), ...]
    limb_trails: Dict[int, List[Tuple[float, float]]] = field(default_factory=dict)
    ghost_skeletons: List[np.ndarray] = field(default_factory=list)


def _interior_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle ABC in degrees at vertex B."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-3 or n2 < 1e-3:
        return 180.0
    cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_t))


def compute_biomechanical_com(kp: np.ndarray, min_conf: float = 0.25) -> Optional[Tuple[float, float]]:
    """
    Anthropometric segment-weighted Center of Mass (Winter's body segment parameters).
    Gracefully re-normalizes across visible segments when limbs are occluded behind the climber.
    """
    segments: List[Tuple[np.ndarray, float]] = []

    def vis(idx: int) -> bool:
        return float(kp[idx, 2]) >= min_conf

    # Head & neck (~8.1%)
    head_pts = [kp[i, :2] for i in (0, 1, 2, 3, 4) if vis(i)]
    if head_pts:
        segments.append((np.mean(head_pts, axis=0), 0.081))

    # Trunk (~49.7%)
    sh_pts = [kp[i, :2] for i in (5, 6) if vis(i)]
    hip_pts = [kp[i, :2] for i in (11, 12) if vis(i)]
    if sh_pts and hip_pts:
        sh_mid = np.mean(sh_pts, axis=0)
        hip_mid = np.mean(hip_pts, axis=0)
        # Trunk CoM sits ~44% from shoulder midpoint toward hip midpoint
        trunk_com = sh_mid + 0.54 * (hip_mid - sh_mid)
        segments.append((trunk_com, 0.497))
    elif hip_pts:
        segments.append((np.mean(hip_pts, axis=0), 0.497))

    # Upper arms (2 x 2.8%), forearms+hands (2 x 2.2%), thighs (2 x 10.0%), shanks+feet (2 x 6.1%)
    limb_specs = [
        (5, 7, 0.436, 0.028),   # L upper arm
        (6, 8, 0.436, 0.028),   # R upper arm
        (7, 9, 0.682, 0.022),   # L forearm + hand
        (8, 10, 0.682, 0.022),  # R forearm + hand
        (11, 13, 0.433, 0.100), # L thigh
        (12, 14, 0.433, 0.100), # R thigh
        (13, 15, 0.606, 0.061), # L shank + foot
        (14, 16, 0.606, 0.061), # R shank + foot
    ]
    for prox, dist, ratio, weight in limb_specs:
        if vis(prox) and vis(dist):
            seg_com = kp[prox, :2] + ratio * (kp[dist, :2] - kp[prox, :2])
            segments.append((seg_com, weight))

    if not segments:
        return None

    total_w = sum(w for _, w in segments)
    if total_w < 0.15:
        return None

    com = sum(pt * (w / total_w) for pt, w in segments)
    return float(com[0]), float(com[1])


class BiomechanicalAnalyzer:
    """
    Maintains wall-stabilized motion trails, CoM velocity, planted-hold contact state,
    joint angles, and periodic motion-skeleton "ghost" snapshots.
    """

    def __init__(
        self,
        fps: float,
        trail_seconds: float = 4.5,
        limb_trail_seconds: float = 1.6,
        ghost_interval_sec: float = 0.85,
        max_ghosts: int = 5,
        min_conf: float = 0.25,
    ) -> None:
        self.fps = max(1.0, fps)
        self.min_conf = min_conf
        self.max_com_len = max(15, int(round(trail_seconds * self.fps)))
        self.max_limb_len = max(8, int(round(limb_trail_seconds * self.fps)))
        self.contact_win_len = max(5, int(round(0.28 * self.fps)))
        self.ghost_every_n = max(6, int(round(ghost_interval_sec * self.fps)))
        self.max_ghosts = max_ghosts

        self.com_trail: Deque[Tuple[float, float, float]] = deque(maxlen=self.max_com_len)
        self.limb_trails: Dict[int, Deque[Tuple[float, float]]] = {
            idx: deque(maxlen=self.max_limb_len) for idx, _, _ in CLIMB_EXTREMITIES
        }
        self.contact_windows: Dict[int, Deque[Tuple[float, float]]] = {
            idx: deque(maxlen=self.contact_win_len) for idx, _, _ in CLIMB_EXTREMITIES
        }
        self.ghosts: Deque[np.ndarray] = deque(maxlen=self.max_ghosts)

        self.prev_com: Optional[Tuple[float, float]] = None
        self.speed_ema: float = 0.0
        self.frame_idx: int = 0

    def _warp_histories(self, wall_affine: np.ndarray) -> None:
        if self.prev_com is not None:
            self.prev_com = apply_affine_point(self.prev_com, wall_affine)

        if self.com_trail:
            pts = np.array([[x, y] for x, y, _ in self.com_trail], dtype=np.float32)
            speeds = [s for _, _, s in self.com_trail]
            warped = apply_affine(pts, wall_affine)
            self.com_trail = deque(
                [(float(warped[i, 0]), float(warped[i, 1]), speeds[i]) for i in range(len(speeds))],
                maxlen=self.max_com_len,
            )

        for idx, dq in self.limb_trails.items():
            if dq:
                pts = np.array(list(dq), dtype=np.float32)
                warped = apply_affine(pts, wall_affine)
                self.limb_trails[idx] = deque(
                    [(float(p[0]), float(p[1])) for p in warped],
                    maxlen=self.max_limb_len,
                )

        for idx, dq in self.contact_windows.items():
            if dq:
                pts = np.array(list(dq), dtype=np.float32)
                warped = apply_affine(pts, wall_affine)
                self.contact_windows[idx] = deque(
                    [(float(p[0]), float(p[1])) for p in warped],
                    maxlen=self.contact_win_len,
                )

        if self.ghosts:
            new_ghosts: Deque[np.ndarray] = deque(maxlen=self.max_ghosts)
            for g in self.ghosts:
                gw = g.copy()
                gw[:, :2] = apply_affine(gw[:, :2], wall_affine)
                new_ghosts.append(gw)
            self.ghosts = new_ghosts

    def step(
        self,
        kp: Optional[np.ndarray],
        bbox: Optional[np.ndarray],
        torso_scale: float,
        dt: float,
        wall_affine: np.ndarray,
    ) -> FrameAnalysis:
        self.frame_idx += 1
        self._warp_histories(wall_affine)

        if kp is None:
            self.speed_ema *= 0.85
            return FrameAnalysis(
                keypoints=None,
                bbox=bbox,
                com=None,
                com_speed_norm=self.speed_ema,
                is_dynamic_move=False,
                torso_scale=torso_scale,
                com_trail=list(self.com_trail),
                limb_trails={k: list(v) for k, v in self.limb_trails.items()},
                ghost_skeletons=list(self.ghosts),
            )

        com = compute_biomechanical_com(kp, min_conf=self.min_conf)
        if com is not None:
            if self.prev_com is not None:
                disp = math.hypot(com[0] - self.prev_com[0], com[1] - self.prev_com[1])
                inst_speed_norm = (disp / max(1e-4, dt)) / max(25.0, torso_scale)
                self.speed_ema = 0.65 * self.speed_ema + 0.35 * min(6.0, inst_speed_norm)
            self.prev_com = com
            self.com_trail.append((com[0], com[1], self.speed_ema))

        # Extremity contact ("planted hold") detection in wall-stabilized coordinates
        contacts: List[HoldContact] = []
        lock_radius = 0.115 * max(30.0, torso_scale)
        for idx, label, side in CLIMB_EXTREMITIES:
            if float(kp[idx, 2]) >= self.min_conf:
                pt = (float(kp[idx, 0]), float(kp[idx, 1]))
                self.limb_trails[idx].append(pt)
                self.contact_windows[idx].append(pt)
                win = np.array(list(self.contact_windows[idx]), dtype=np.float32)
                if len(win) >= max(4, self.contact_win_len // 2):
                    med = np.median(win, axis=0)
                    spread = float(np.percentile(np.linalg.norm(win - med, axis=1), 85))
                    stability = float(np.clip(1.0 - spread / (2.2 * lock_radius), 0.0, 1.0))
                    locked = spread <= lock_radius
                    anchor = (float(med[0]), float(med[1])) if locked else pt
                else:
                    stability = 0.0
                    locked = False
                    anchor = pt
                contacts.append(
                    HoldContact(
                        kp_idx=idx,
                        label=label,
                        side=side,
                        pos=anchor,
                        locked=locked,
                        stability=stability,
                    )
                )
            else:
                self.contact_windows[idx].clear()

        # Interior flexion angles at elbows and knees
        angles: Dict[str, float] = {}
        angle_triplets = [
            ("L_elbow", 5, 7, 9),
            ("R_elbow", 6, 8, 10),
            ("L_knee", 11, 13, 15),
            ("R_knee", 12, 14, 16),
        ]
        for name, ia, ib, ic in angle_triplets:
            if kp[ia, 2] >= self.min_conf and kp[ib, 2] >= self.min_conf and kp[ic, 2] >= self.min_conf:
                angles[name] = _interior_angle_deg(kp[ia, :2], kp[ib, :2], kp[ic, :2])

        # Capture periodic stroboscopic ghost skeleton when climber has moved meaningfully
        if self.frame_idx % self.ghost_every_n == 0:
            should_push = True
            if self.ghosts:
                prev_g = self.ghosts[-1]
                both_vis = (prev_g[:, 2] >= self.min_conf) & (kp[:, 2] >= self.min_conf)
                if np.any(both_vis):
                    mean_disp = float(np.linalg.norm(kp[both_vis, :2] - prev_g[both_vis, :2], axis=1).mean())
                    should_push = mean_disp > 0.22 * torso_scale
            if should_push:
                self.ghosts.append(kp.copy())

        return FrameAnalysis(
            keypoints=kp,
            bbox=bbox,
            com=com,
            com_speed_norm=self.speed_ema,
            is_dynamic_move=self.speed_ema >= 1.35,
            torso_scale=torso_scale,
            contacts=contacts,
            joint_angles=angles,
            com_trail=list(self.com_trail),
            limb_trails={k: list(v) for k, v in self.limb_trails.items()},
            ghost_skeletons=list(self.ghosts),
        )
