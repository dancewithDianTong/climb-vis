"""
Pose estimation backends returning canonical COCO-17 keypoints.

Backends:
1. VitPoseTopDownBackend ('vitpose', default for 'auto'):
   Two-stage top-down pose estimator combining YOLO person detection/tracking with
   ViTPose+ (Vision Transformer trained on COCO + AIC + MPII + CrowdPose + OCHuman),
   full-resolution native-frame climber cropping, Heatmap Horizontal-Flip Test-Time
   Augmentation (Flip-TTA), and DARK 2nd-order log-Taylor sub-pixel heatmap decoding.
2. YoloPoseBackend ('yolo'):
   Fast single-stage Ultralytics YOLO11-Pose detector.
3. MediaPipePoseBackend ('mediapipe'):
   Fallback single-person BlazePose detector mapped to COCO-17.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class PoseCandidate:
    """Single detected person and their 17 COCO keypoints."""

    bbox: np.ndarray       # shape (4,) -> [x1, y1, x2, y2] in pixels
    score: float           # person detection confidence in [0, 1]
    keypoints: np.ndarray  # shape (17, 3) -> [x, y, conf] in pixels


class BasePoseBackend:
    supports_topdown_box: bool = False

    def infer(
        self,
        frame_bgr: np.ndarray,
        roi_hint: Optional[np.ndarray] = None,
    ) -> List[PoseCandidate]:
        raise NotImplementedError

    def refine_box(self, frame_bgr: np.ndarray, bbox_xyxy: np.ndarray, det_score: float = 0.9) -> PoseCandidate:
        """Estimate high-precision keypoints inside a known climber bounding box."""
        cands = self.infer(frame_bgr, roi_hint=bbox_xyxy)
        return cands[0] if cands else PoseCandidate(bbox=bbox_xyxy, score=0.0, keypoints=np.zeros((17, 3), np.float32))


def _resolve_torch_device(device: Optional[str] = None) -> str:
    import torch

    if device is None or device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device


class YoloPoseBackend(BasePoseBackend):
    """Ultralytics YOLO11-Pose backend (also serves as fast multi-person detector for ViTPose+)."""

    def __init__(
        self,
        weights: Optional[str] = None,
        device: Optional[str] = None,
        conf_thres: float = 0.25,
        imgsz: int = 640,
        roi_refine: bool = True,
    ) -> None:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
        os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/yolo")
        from ultralytics import YOLO

        if weights is None:
            local_default = Path(__file__).resolve().parent.parent / "models" / "yolo11s-pose.pt"
            local_default.parent.mkdir(parents=True, exist_ok=True)
            weights = str(local_default)

        self.device = _resolve_torch_device(device)
        self.conf_thres = conf_thres
        self.imgsz = imgsz
        self.roi_refine = roi_refine
        self.model = YOLO(weights)

    def _predict_raw(self, img_bgr: np.ndarray) -> List[PoseCandidate]:
        try:
            results = self.model.predict(
                img_bgr,
                conf=self.conf_thres,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
        except Exception:
            self.device = "cpu"
            results = self.model.predict(
                img_bgr,
                conf=self.conf_thres,
                imgsz=self.imgsz,
                device="cpu",
                verbose=False,
            )

        candidates: List[PoseCandidate] = []
        if not results:
            return candidates

        res = results[0]
        if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            return candidates

        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        boxes_conf = res.boxes.conf.cpu().numpy()
        kps_xy = res.keypoints.xy.cpu().numpy()
        if res.keypoints.conf is not None:
            kps_conf = res.keypoints.conf.cpu().numpy()
        else:
            kps_conf = np.ones((len(boxes_xyxy), 17), dtype=np.float32)

        for i in range(len(boxes_xyxy)):
            kp = np.concatenate([kps_xy[i], kps_conf[i][:, None]], axis=-1).astype(np.float32)
            candidates.append(
                PoseCandidate(
                    bbox=boxes_xyxy[i].astype(np.float32),
                    score=float(boxes_conf[i]),
                    keypoints=kp,
                )
            )
        return candidates

    def infer(
        self,
        frame_bgr: np.ndarray,
        roi_hint: Optional[np.ndarray] = None,
    ) -> List[PoseCandidate]:
        h, w = frame_bgr.shape[:2]
        candidates = self._predict_raw(frame_bgr)

        if self.roi_refine and roi_hint is not None:
            rx1, ry1, rx2, ry2 = roi_hint
            box_h = max(1.0, float(ry2 - ry1))
            box_w = max(1.0, float(rx2 - rx1))
            if box_h < 0.45 * h:
                side = int(round(min(min(w, h), max(160.0, 1.8 * max(box_w, box_h)))))
                cx_mid = 0.5 * (rx1 + rx2)
                cy_mid = 0.5 * (ry1 + ry2)
                cx1 = int(np.clip(round(cx_mid - 0.5 * side), 0, max(0, w - side)))
                cy1 = int(np.clip(round(cy_mid - 0.5 * side), 0, max(0, h - side)))
                cx2 = min(w, cx1 + side)
                cy2 = min(h, cy1 + side)

                if (cx2 - cx1) >= 128 and (cy2 - cy1) >= 128:
                    crop = frame_bgr[cy1:cy2, cx1:cx2]
                    crop_cands = self._predict_raw(crop)
                    for cc in crop_cands:
                        offset_box = cc.bbox + np.array([cx1, cy1, cx1, cy1], dtype=np.float32)
                        offset_kp = cc.keypoints.copy()
                        offset_kp[:, 0] += cx1
                        offset_kp[:, 1] += cy1
                        # Replace overlapping coarse full-frame candidate so high-res crop wins
                        candidates = [
                            c for c in candidates
                            if _quick_iou(c.bbox, offset_box) < 0.45
                        ]
                        candidates.append(
                            PoseCandidate(
                                bbox=offset_box,
                                score=min(1.0, cc.score + 0.08),
                                keypoints=offset_kp,
                            )
                        )
        return candidates


def _quick_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(1.0, float((a[2] - a[0]) * (a[3] - a[1])))
    ab = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
    return inter / (aa + ab - inter + 1e-6)


class VitPoseTopDownBackend(BasePoseBackend):
    """
    High-accuracy two-stage Top-Down Pose Backend:
      1. Uses YOLO11-Pose for fast multi-person candidate detection (plus coarse extremity
         envelope expansion so outstretched arms/legs on holds are never clipped).
      2. Runs ViTPose+ (usyd-community/vitpose-plus-base) on a dedicated 192x256 affine crop
         taken directly from the full-resolution frame, with Heatmap Horizontal-Flip Test-Time
         Augmentation (Flip-TTA) and DARK 2nd-order log-Taylor sub-pixel peak decoding.
    """

    supports_topdown_box = True

    # COCO-17 left/right swap permutation for Horizontal-Flip TTA
    FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, None, :]
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, None, :]
    IN_W = 192
    IN_H = 256
    HM_W = 48
    HM_H = 64

    def __init__(
        self,
        model_id: str = "usyd-community/vitpose-plus-base",
        yolo_weights: Optional[str] = None,
        device: Optional[str] = None,
        conf_thres: float = 0.25,
        flip_tta: bool = True,
    ) -> None:
        import torch
        from transformers import VitPoseForPoseEstimation

        self.torch = torch
        self.device = _resolve_torch_device(device)
        self.conf_thres = conf_thres
        self.flip_tta = flip_tta

        cache_dir = Path(__file__).resolve().parent.parent / "models" / "hf_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        use_fp16 = self.device in ("mps", "cuda")
        dtype = torch.float16 if use_fp16 else torch.float32
        self.dtype = dtype

        # Load locally cached weights offline-first if already downloaded
        try:
            self.vitpose = VitPoseForPoseEstimation.from_pretrained(
                model_id,
                cache_dir=str(cache_dir),
                torch_dtype=dtype,
                local_files_only=True,
            )
        except Exception:
            self.vitpose = VitPoseForPoseEstimation.from_pretrained(
                model_id,
                cache_dir=str(cache_dir),
                torch_dtype=dtype,
            )
        self.vitpose.to(self.device).eval()

        # Coarse detector for multi-person gym candidate proposals (no double ROI pass needed)
        self.detector = YoloPoseBackend(
            weights=yolo_weights,
            device=self.device,
            conf_thres=max(0.20, conf_thres * 0.85),
            roi_refine=False,
        )

    @staticmethod
    def expand_box_with_keypoints(
        bbox_xyxy: np.ndarray,
        coarse_kp: Optional[np.ndarray],
        frame_hw: Tuple[int, int],
    ) -> np.ndarray:
        """
        Ensure outstretched climbing hands/feet outside a tight torso detector box
        are included inside the top-down ViTPose crop.
        """
        h, w = frame_hw
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        if coarse_kp is not None:
            vis = coarse_kp[:, 2] >= 0.25
            if np.any(vis):
                kx = coarse_kp[vis, 0]
                ky = coarse_kp[vis, 1]
                x1 = min(x1, float(kx.min()))
                y1 = min(y1, float(ky.min()))
                x2 = max(x2, float(kx.max()))
                y2 = max(y2, float(ky.max()))
        return np.array(
            [max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)],
            dtype=np.float32,
        )

    def infer(
        self,
        frame_bgr: np.ndarray,
        roi_hint: Optional[np.ndarray] = None,
    ) -> List[PoseCandidate]:
        """Detect person candidates with YOLO (coarse keypoints used for ClimberTracker selection)."""
        return self.detector.infer(frame_bgr, roi_hint=None)

    def refine_box(
        self,
        frame_bgr: np.ndarray,
        bbox_xyxy: np.ndarray,
        det_score: float = 0.9,
        padding_factor: float = 1.28,
    ) -> PoseCandidate:
        """
        Run top-down ViTPose+ with Flip-TTA and DARK sub-pixel heatmap decoding
        on a dedicated full-resolution crop around bbox_xyxy.
        """
        torch = self.torch
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bw = max(24.0, x2 - x1)
        bh = max(24.0, y2 - y1)

        aspect = self.IN_W / float(self.IN_H)  # 0.75
        if bw > aspect * bh:
            bh = bw / aspect
        elif bw < aspect * bh:
            bw = bh * aspect

        w_pad = bw * padding_factor
        h_pad = bh * padding_factor

        src_tri = np.array(
            [
                [cx - 0.5 * w_pad, cy - 0.5 * h_pad],
                [cx + 0.5 * w_pad, cy - 0.5 * h_pad],
                [cx - 0.5 * w_pad, cy + 0.5 * h_pad],
            ],
            dtype=np.float32,
        )
        dst_tri = np.array(
            [[0.0, 0.0], [float(self.IN_W), 0.0], [0.0, float(self.IN_H)]],
            dtype=np.float32,
        )
        mat = cv2.getAffineTransform(src_tri, dst_tri)
        crop_bgr = cv2.warpAffine(
            frame_bgr,
            mat,
            (self.IN_W, self.IN_H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        norm = ((crop_rgb - self.MEAN) / self.STD).transpose(2, 0, 1)

        pv = torch.from_numpy(norm).unsqueeze(0).to(device=self.device, dtype=self.dtype)
        if self.flip_tta:
            batch = torch.cat([pv, torch.flip(pv, dims=[3])], dim=0)
            ds_idx = torch.zeros(2, dtype=torch.long, device=self.device)
            with torch.no_grad():
                out = self.vitpose(pixel_values=batch, dataset_index=ds_idx)
                hm = 0.5 * (out.heatmaps[0] + torch.flip(out.heatmaps[1][self.FLIP_IDX], dims=[2]))
        else:
            ds_idx = torch.zeros(1, dtype=torch.long, device=self.device)
            with torch.no_grad():
                out = self.vitpose(pixel_values=pv, dataset_index=ds_idx)
                hm = out.heatmaps[0]

        hm_np = hm.float().cpu().numpy()  # (17, 64, 48)
        kp_out = self._decode_dark_heatmaps(hm_np, cx, cy, w_pad, h_pad)

        # Update tight bounding box around high-confidence refined keypoints
        vis = kp_out[:, 2] >= 0.30
        if int(vis.sum()) >= 5:
            kx, ky = kp_out[vis, 0], kp_out[vis, 1]
            span_w = max(24.0, float(kx.max() - kx.min()))
            span_h = max(32.0, float(ky.max() - ky.min()))
            refined_box = np.array(
                [
                    max(0.0, float(kx.min() - 0.12 * span_w)),
                    max(0.0, float(ky.min() - 0.12 * span_h)),
                    min(float(frame_bgr.shape[1]), float(kx.max() + 0.12 * span_w)),
                    min(float(frame_bgr.shape[0]), float(ky.max() + 0.10 * span_h)),
                ],
                dtype=np.float32,
            )
        else:
            refined_box = bbox_xyxy.astype(np.float32)

        pose_score = float(0.5 * det_score + 0.5 * np.clip(kp_out[5:, 2].mean(), 0.0, 1.0))
        return PoseCandidate(bbox=refined_box, score=pose_score, keypoints=kp_out)

    @classmethod
    def _decode_dark_heatmaps(
        cls,
        hm_np: np.ndarray,
        cx: float,
        cy: float,
        w_pad: float,
        h_pad: float,
    ) -> np.ndarray:
        """
        DARK (Distribution-Aware Coordinate Representation, CVPR 2020) sub-pixel
        heatmap peak decoder using Gaussian modulation + 2nd-order log-Taylor expansion.
        """
        kp_out = np.zeros((17, 3), dtype=np.float32)
        H, W = cls.HM_H, cls.HM_W
        origin_x = cx - 0.5 * w_pad
        origin_y = cy - 0.5 * h_pad

        for k in range(17):
            h_raw = hm_np[k]
            max_val = float(h_raw.max())
            if max_val <= 1e-5:
                continue

            h_blur = cv2.GaussianBlur(h_raw, (7, 7), 0.8)
            b_max = float(h_blur.max())
            if b_max > 1e-7:
                h_blur = h_blur * (max_val / b_max)

            idx_flat = int(np.argmax(h_blur))
            py, px = divmod(idx_flat, W)
            fx, fy = float(px), float(py)

            if 1 < px < W - 2 and 1 < py < H - 2:
                log_h = np.log(np.maximum(h_blur, 1e-10))
                dx = 0.5 * (log_h[py, px + 1] - log_h[py, px - 1])
                dy = 0.5 * (log_h[py + 1, px] - log_h[py - 1, px])
                dxx = log_h[py, px + 1] - 2.0 * log_h[py, px] + log_h[py, px - 1]
                dyy = log_h[py + 1, px] - 2.0 * log_h[py, px] + log_h[py - 1, px]
                dxy = 0.25 * (
                    log_h[py + 1, px + 1]
                    - log_h[py + 1, px - 1]
                    - log_h[py - 1, px + 1]
                    + log_h[py - 1, px - 1]
                )
                det = dxx * dyy - dxy * dxy
                if det > 1e-6 and dxx < 0.0:
                    off_x = -(dyy * dx - dxy * dy) / det
                    off_y = -(-dxy * dx + dxx * dy) / det
                    fx += float(np.clip(off_x, -0.5, 0.5))
                    fy += float(np.clip(off_y, -0.5, 0.5))
                else:
                    fx += 0.25 * float(np.sign(h_raw[py, px + 1] - h_raw[py, px - 1]))
                    fy += 0.25 * float(np.sign(h_raw[py + 1, px] - h_raw[py - 1, px]))

            img_x = origin_x + ((fx + 0.5) / W) * w_pad
            img_y = origin_y + ((fy + 0.5) / H) * h_pad
            # Convert raw Gaussian peak amplitude to calibrated [0, 1] confidence
            conf = float(np.clip(max_val * 1.05, 0.0, 1.0))
            kp_out[k] = [img_x, img_y, conf]

        return kp_out


class MediaPipePoseBackend(BasePoseBackend):
    """Fallback single-person pose backend using MediaPipe BlazePose mapped to COCO-17."""

    MP_TO_COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

    def __init__(self, model_complexity: int = 2, min_conf: float = 0.4) -> None:
        import mediapipe as mp

        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            smooth_landmarks=False,
            min_detection_confidence=min_conf,
            min_tracking_confidence=min_conf,
        )

    def infer(
        self,
        frame_bgr: np.ndarray,
        roi_hint: Optional[np.ndarray] = None,
    ) -> List[PoseCandidate]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.pose.process(rgb)
        if not res.pose_landmarks:
            return []

        lms = res.pose_landmarks.landmark
        kp = np.zeros((17, 3), dtype=np.float32)
        for coco_i, mp_i in enumerate(self.MP_TO_COCO):
            lm = lms[mp_i]
            kp[coco_i, 0] = lm.x * w
            kp[coco_i, 1] = lm.y * h
            kp[coco_i, 2] = float(np.clip(lm.visibility, 0.0, 1.0))

        vis = kp[:, 2] > 0.25
        if not np.any(vis):
            return []

        xs, ys = kp[vis, 0], kp[vis, 1]
        pad = 20.0
        bbox = np.array(
            [
                max(0.0, float(xs.min() - pad)),
                max(0.0, float(ys.min() - pad)),
                min(float(w), float(xs.max() + pad)),
                min(float(h), float(ys.max() + pad)),
            ],
            dtype=np.float32,
        )
        score = float(np.mean(kp[vis, 2]))
        return [PoseCandidate(bbox=bbox, score=score, keypoints=kp)]


def build_backend(
    backend_name: str = "auto",
    weights: Optional[str] = None,
    device: str = "auto",
    conf_thres: float = 0.25,
    imgsz: int = 640,
    roi_refine: bool = True,
    flip_tta: bool = True,
) -> Tuple[BasePoseBackend, str]:
    """Instantiate the requested pose backend ('vitpose' default for highest accuracy)."""
    if backend_name in ("auto", "vitpose"):
        try:
            backend = VitPoseTopDownBackend(
                yolo_weights=weights,
                device=device,
                conf_thres=conf_thres,
                flip_tta=flip_tta,
            )
            tta_tag = "+FlipTTA+DARK" if flip_tta else "+DARK"
            return backend, f"ViTPose+{tta_tag} ({backend.device})"
        except Exception as exc:
            if backend_name == "vitpose":
                raise
            print(f"[climb-vis] ViTPose+ unavailable ({exc}); falling back to YOLO-Pose...")

    if backend_name in ("auto", "yolo"):
        try:
            backend = YoloPoseBackend(
                weights=weights,
                device=device,
                conf_thres=conf_thres,
                imgsz=imgsz,
                roi_refine=roi_refine,
            )
            return backend, f"YOLO-Pose ({backend.device})"
        except Exception as exc:
            if backend_name == "yolo":
                raise
            print(f"[climb-vis] YOLO backend unavailable ({exc}); trying MediaPipe...")

    if backend_name in ("auto", "mediapipe"):
        backend = MediaPipePoseBackend()
        return backend, "MediaPipe-Pose"

    raise ValueError(f"Unknown backend: {backend_name!r}")
