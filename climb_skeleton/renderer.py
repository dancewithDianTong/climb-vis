"""
High-contrast, resolution-adaptive motion-skeleton renderer for climbing videos.

Supports three output modes:
  - 'overlay': Annotated motion-skeleton, wall-stabilized CoM trail, hold locks,
               support polygon, and HUD overlaid on the video.
  - 'skeleton': Clean dark telemetry grid canvas showing only the motion-skeleton & trails.
  - 'split': Side-by-side annotated video + dark telemetry canvas.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import CLIMB_EXTREMITIES, SKELETON_EDGES
from .cv_tricks import FrameAnalysis, HoldContact

# BGR Palette — high contrast on both dark gym walls and bright outdoor rock
PALETTE_BGR: Dict[str, Tuple[int, int, int]] = {
    "left": (245, 200, 55),     # Electric Cyan-Blue
    "right": (75, 130, 255),    # Warm Coral-Orange
    "center": (220, 245, 220),  # Crisp Mint-White
    "locked": (120, 245, 110),  # Emerald Hold-Lock Green
    "com": (80, 240, 255),      # Gold-Yellow CoM Crosshair
    "plumb": (190, 225, 255),   # Soft Gold Plumb Line
    "halo": (18, 20, 24),       # Dark outline for contrast
}


def speed_to_bgr(speed_norm: float) -> Tuple[int, int, int]:
    """
    Map torso-normalized CoM speed (0..2.2 torso/sec) to a smooth BGR ramp:
    Cool Cyan/Green (static/controlled) -> Amber -> Hot Red-Magenta (dynamic move/dyno).
    """
    t = float(np.clip(speed_norm / 2.0, 0.0, 1.0))
    if t < 0.5:
        u = t * 2.0
        # Emerald-Cyan (190, 235, 65) -> Amber (55, 210, 255)
        b = int(190 + u * (55 - 190))
        g = int(235 + u * (210 - 235))
        r = int(65 + u * (255 - 65))
    else:
        u = (t - 0.5) * 2.0
        # Amber (55, 210, 255) -> Hot Coral-Red (85, 65, 255)
        b = int(55 + u * (85 - 55))
        g = int(210 + u * (65 - 210))
        r = 255
    return (b, g, r)


def _draw_dashed_line(
    img: np.ndarray,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 1,
    dash_len: int = 8,
    gap_len: int = 6,
) -> None:
    dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if dist < 2.0:
        return
    vx = (p2[0] - p1[0]) / dist
    vy = (p2[1] - p1[1]) / dist
    pos = 0.0
    step = dash_len + gap_len
    while pos < dist:
        end = min(dist, pos + dash_len)
        a = (int(round(p1[0] + vx * pos)), int(round(p1[1] + vy * pos)))
        b = (int(round(p1[0] + vx * end)), int(round(p1[1] + vy * end)))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
        pos += step


class MotionSkeletonRenderer:
    def __init__(
        self,
        min_conf: float = 0.25,
        show_trails: bool = True,
        show_limb_trails: bool = True,
        show_ghosts: bool = True,
        show_contacts: bool = True,
        show_angles: bool = True,
        show_hud: bool = True,
        backend_label: str = "YOLO-Pose",
    ) -> None:
        self.min_conf = min_conf
        self.show_trails = show_trails
        self.show_limb_trails = show_limb_trails
        self.show_ghosts = show_ghosts
        self.show_contacts = show_contacts
        self.show_angles = show_angles
        self.show_hud = show_hud
        self.backend_label = backend_label

    @staticmethod
    def _make_dark_grid_canvas(shape_hw: Tuple[int, int]) -> np.ndarray:
        h, w = shape_hw
        canvas = np.full((h, w, 3), (22, 24, 30), dtype=np.uint8)
        step = max(36, min(w, h) // 14)
        for x in range(0, w, step):
            cv2.line(canvas, (x, 0), (x, h), (34, 38, 46), 1)
        for y in range(0, h, step):
            cv2.line(canvas, (0, y), (w, y), (34, 38, 46), 1)
        return canvas

    @staticmethod
    def _cranial_center(kp: np.ndarray, min_conf: float) -> Optional[Tuple[int, int]]:
        """
        Compute a unified confidence-weighted head center from cranial landmarks (0..4)
        so back-to-camera climbing views render a clean head/neck node rather than
        spurious eye dots on the back of the climber's hair.
        """
        head_ids = [i for i in (0, 1, 2, 3, 4) if float(kp[i, 2]) >= min_conf]
        if not head_ids:
            return None
        weights = np.array([float(kp[i, 2]) for i in head_ids], dtype=np.float32)
        pts = kp[head_ids, :2]
        center = (pts * weights[:, None]).sum(axis=0) / max(1e-5, float(weights.sum()))
        return int(round(float(center[0]))), int(round(float(center[1])))

    def _draw_scene_layers(
        self,
        canvas: np.ndarray,
        analysis: FrameAnalysis,
        dim_bg: float = 0.0,
        draw_hud_override: Optional[bool] = None,
    ) -> np.ndarray:
        out = canvas.copy()
        if dim_bg > 0.0:
            out = (out.astype(np.float32) * (1.0 - dim_bg)).astype(np.uint8)

        h, w = out.shape[:2]
        scale_px = max(1.0, min(w, h) / 720.0)
        bone_thick = max(2, int(round(3.2 * scale_px)))
        joint_rad = max(3, int(round(4.8 * scale_px)))

        # 1. Stroboscopic Ghost Skeletons (past motion-skeleton snapshots pinned to wall)
        if self.show_ghosts and analysis.ghost_skeletons:
            n_g = len(analysis.ghost_skeletons)
            for gi, g_kp in enumerate(analysis.ghost_skeletons):
                alpha = 0.14 + 0.18 * ((gi + 1) / max(1, n_g))
                layer = out.copy()
                for ia, ib, side in SKELETON_EDGES:
                    if ia <= 4 or ib <= 4:
                        continue
                    if g_kp[ia, 2] >= self.min_conf and g_kp[ib, 2] >= self.min_conf:
                        pa = (int(round(g_kp[ia, 0])), int(round(g_kp[ia, 1])))
                        pb = (int(round(g_kp[ib, 0])), int(round(g_kp[ib, 1])))
                        col = PALETTE_BGR[side]
                        cv2.line(layer, pa, pb, col, max(1, bone_thick - 1), cv2.LINE_AA)
                g_head = self._cranial_center(g_kp, self.min_conf)
                if g_head is not None and g_kp[5, 2] >= self.min_conf and g_kp[6, 2] >= self.min_conf:
                    g_sh = (int(round(0.5 * (g_kp[5, 0] + g_kp[6, 0]))), int(round(0.5 * (g_kp[5, 1] + g_kp[6, 1]))))
                    cv2.line(layer, g_sh, g_head, PALETTE_BGR["center"], max(1, bone_thick - 1), cv2.LINE_AA)
                out = cv2.addWeighted(layer, alpha, out, 1.0 - alpha, 0.0)

        # 2. Support Polygon between planted holds + Gravity Plumb Line
        locked_contacts: List[HoldContact] = [c for c in analysis.contacts if c.locked]
        if self.show_contacts and len(locked_contacts) >= 2:
            pts = np.array([[c.pos[0], c.pos[1]] for c in locked_contacts], dtype=np.int32)
            poly_layer = out.copy()
            if len(pts) >= 3:
                hull = cv2.convexHull(pts)
                cv2.fillConvexPoly(poly_layer, hull, (85, 190, 95))
                out = cv2.addWeighted(poly_layer, 0.13, out, 0.87, 0.0)
                cv2.polylines(out, [hull], True, (110, 225, 115), max(1, int(round(1.4 * scale_px))), cv2.LINE_AA)
            else:
                _draw_dashed_line(
                    out,
                    (int(pts[0, 0]), int(pts[0, 1])),
                    (int(pts[1, 0]), int(pts[1, 1])),
                    (110, 225, 115),
                    thickness=max(1, int(round(1.4 * scale_px))),
                )

        # 3. Limb Reach Ribbons (subtle hand/foot paths)
        if self.show_limb_trails:
            side_by_idx = {idx: side for idx, _, side in CLIMB_EXTREMITIES}
            for idx, trail in analysis.limb_trails.items():
                if len(trail) < 2:
                    continue
                base_col = PALETTE_BGR[side_by_idx[idx]]
                n_pts = len(trail)
                for i in range(1, n_pts):
                    fade = (i / n_pts) ** 1.5
                    p1 = (int(round(trail[i - 1][0])), int(round(trail[i - 1][1])))
                    p2 = (int(round(trail[i][0])), int(round(trail[i][1])))
                    col = tuple(int(c * (0.35 + 0.65 * fade)) for c in base_col)
                    if fade > 0.35:
                        cv2.line(out, p1, p2, col, max(1, int(round(1.6 * scale_px * fade))), cv2.LINE_AA)

        # 4. Wall-Stabilized Velocity-Colored CoM Trajectory
        if self.show_trails and len(analysis.com_trail) >= 2:
            n_t = len(analysis.com_trail)
            for i in range(1, n_t):
                x0, y0, _ = analysis.com_trail[i - 1]
                x1, y1, spd = analysis.com_trail[i]
                age_frac = i / n_t
                th = max(2, int(round((1.6 + 2.8 * age_frac) * scale_px)))
                p0 = (int(round(x0)), int(round(y0)))
                p1 = (int(round(x1)), int(round(y1)))
                col = speed_to_bgr(spd)
                if age_frac > 0.35:
                    cv2.line(out, p0, p1, PALETTE_BGR["halo"], th + 2, cv2.LINE_AA)
                cv2.line(out, p0, p1, col, th, cv2.LINE_AA)

        # 5. Live Articulated Skeleton + Spine Axis + Clean Cranial Node
        kp = analysis.keypoints
        if kp is not None:
            head_pt = self._cranial_center(kp, self.min_conf)
            sh_ok = kp[5, 2] >= self.min_conf and kp[6, 2] >= self.min_conf
            hip_ok = kp[11, 2] >= self.min_conf and kp[12, 2] >= self.min_conf

            if sh_ok and hip_ok:
                sh_mid = 0.5 * (kp[5, :2] + kp[6, :2])
                hip_mid = 0.5 * (kp[11, :2] + kp[12, :2])
                p_sh = (int(round(sh_mid[0])), int(round(sh_mid[1])))
                p_hip = (int(round(hip_mid[0])), int(round(hip_mid[1])))
                cv2.line(out, p_sh, p_hip, PALETTE_BGR["halo"], bone_thick + 2, cv2.LINE_AA)
                cv2.line(out, p_sh, p_hip, PALETTE_BGR["center"], max(1, bone_thick - 1), cv2.LINE_AA)
                if head_pt is not None:
                    cv2.line(out, p_sh, head_pt, PALETTE_BGR["halo"], bone_thick + 2, cv2.LINE_AA)
                    cv2.line(out, p_sh, head_pt, PALETTE_BGR["center"], max(1, bone_thick - 1), cv2.LINE_AA)

            # Draw body & limb bones (indices 5..16) with high-contrast dark halo
            for ia, ib, side in SKELETON_EDGES:
                if ia <= 4 or ib <= 4:
                    continue
                if kp[ia, 2] >= self.min_conf and kp[ib, 2] >= self.min_conf:
                    pa = (int(round(kp[ia, 0])), int(round(kp[ia, 1])))
                    pb = (int(round(kp[ib, 0])), int(round(kp[ib, 1])))
                    col = PALETTE_BGR[side]
                    cv2.line(out, pa, pb, PALETTE_BGR["halo"], bone_thick + 3, cv2.LINE_AA)
                    cv2.line(out, pa, pb, col, bone_thick, cv2.LINE_AA)

            # Draw body & limb joints (5..16) + unified cranial head node
            if head_pt is not None:
                hr = max(4, joint_rad + 1)
                cv2.circle(out, head_pt, hr + 2, PALETTE_BGR["halo"], -1, cv2.LINE_AA)
                cv2.circle(out, head_pt, hr, PALETTE_BGR["center"], 2, cv2.LINE_AA)
                cv2.circle(out, head_pt, max(1, hr - 3), (250, 250, 250), -1, cv2.LINE_AA)

            for idx in range(5, 17):
                conf = float(kp[idx, 2])
                if conf < self.min_conf:
                    continue
                pt = (int(round(kp[idx, 0])), int(round(kp[idx, 1])))
                side = "left" if idx % 2 == 1 else "right"
                cv2.circle(out, pt, joint_rad + 2, PALETTE_BGR["halo"], -1, cv2.LINE_AA)
                cv2.circle(out, pt, joint_rad, PALETTE_BGR[side], -1, cv2.LINE_AA)
                cv2.circle(out, pt, max(1, joint_rad - 2), (250, 250, 250), -1, cv2.LINE_AA)

        # 6. Planted Hold Contact Rings ("Hold Lock")
        if self.show_contacts:
            ring_r = max(9, int(round(12.0 * scale_px)))
            font_s = 0.42 * scale_px
            for c in analysis.contacts:
                px, py = int(round(c.pos[0])), int(round(c.pos[1]))
                if c.locked:
                    cv2.circle(out, (px, py), ring_r + 1, PALETTE_BGR["halo"], 3, cv2.LINE_AA)
                    cv2.circle(out, (px, py), ring_r, PALETTE_BGR["locked"], 2, cv2.LINE_AA)
                    cv2.putText(
                        out,
                        c.label,
                        (px + ring_r + 3, py + 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.36, font_s),
                        PALETTE_BGR["halo"],
                        3,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        out,
                        c.label,
                        (px + ring_r + 3, py + 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.36, font_s),
                        PALETTE_BGR["locked"],
                        1,
                        cv2.LINE_AA,
                    )

        # 7. Center of Mass (CoM) Crosshair + Gravity Plumb Line
        if analysis.com is not None:
            cx, cy = int(round(analysis.com[0])), int(round(analysis.com[1]))
            # Drop plumb line down to lowest foot/hold level
            plumb_y = min(h - 12, int(round(cy + 1.55 * analysis.torso_scale)))
            if locked_contacts:
                lowest_hold_y = max(int(round(c.pos[1])) for c in locked_contacts)
                plumb_y = max(plumb_y, min(h - 10, lowest_hold_y + 12))
            _draw_dashed_line(
                out,
                (cx, cy + 8),
                (cx, plumb_y),
                PALETTE_BGR["plumb"],
                thickness=max(1, int(round(1.3 * scale_px))),
            )

            cr = max(6, int(round(7.5 * scale_px)))
            com_col = speed_to_bgr(analysis.com_speed_norm)
            cv2.circle(out, (cx, cy), cr + 2, PALETTE_BGR["halo"], -1, cv2.LINE_AA)
            cv2.circle(out, (cx, cy), cr, com_col, 2, cv2.LINE_AA)
            cv2.line(out, (cx - cr - 3, cy), (cx + cr + 3, cy), PALETTE_BGR["com"], 1, cv2.LINE_AA)
            cv2.line(out, (cx, cy - cr - 3), (cx, cy + cr + 3), PALETTE_BGR["com"], 1, cv2.LINE_AA)

        # 8. On-Joint Flexion Angles (Elbows & Knees)
        if self.show_angles and kp is not None and analysis.torso_scale >= 42:
            joint_lookup = {"L_elbow": 7, "R_elbow": 8, "L_knee": 13, "R_knee": 14}
            fs = max(0.35, 0.40 * scale_px)
            for name, deg in analysis.joint_angles.items():
                j_idx = joint_lookup[name]
                jx, jy = int(round(kp[j_idx, 0])), int(round(kp[j_idx, 1]))
                dx = -34 if name.startswith("L_") else 10
                txt = f"{int(round(deg))}deg"
                cv2.putText(out, txt, (jx + dx, jy - 6), cv2.FONT_HERSHEY_SIMPLEX, fs, PALETTE_BGR["halo"], 3, cv2.LINE_AA)
                cv2.putText(out, txt, (jx + dx, jy - 6), cv2.FONT_HERSHEY_SIMPLEX, fs, (235, 240, 245), 1, cv2.LINE_AA)

        # 9. Compact Glassmorphic Telemetry HUD
        should_hud = self.show_hud if draw_hud_override is None else draw_hud_override
        if should_hud:
            self._draw_hud(out, analysis, scale_px)

        return out

    def _draw_hud(self, img: np.ndarray, analysis: FrameAnalysis, scale_px: float) -> None:
        pad = int(round(12 * scale_px))
        box_w = int(round(255 * scale_px))
        box_h = int(round(94 * scale_px))
        x1, y1 = pad, pad
        x2, y2 = min(img.shape[1] - pad, x1 + box_w), min(img.shape[0] - pad, y1 + box_h)

        roi = img[y1:y2, x1:x2]
        dark = np.full_like(roi, (18, 20, 26))
        img[y1:y2, x1:x2] = cv2.addWeighted(dark, 0.72, roi, 0.28, 0.0)
        cv2.rectangle(img, (x1, y1), (x2, y2), (75, 85, 100), 1, cv2.LINE_AA)

        fs_title = max(0.38, 0.44 * scale_px)
        fs_body = max(0.35, 0.40 * scale_px)

        if analysis.keypoints is None:
            state_txt = "SEARCHING CLIMBER..."
            state_col = (140, 160, 180)
        elif analysis.is_dynamic_move:
            state_txt = "DYNAMIC / DEADPOINT"
            state_col = (85, 95, 255)
        elif analysis.com_speed_norm < 0.35:
            state_txt = "STATIC / LOCK-OFF"
            state_col = (130, 240, 120)
        else:
            state_txt = "CONTROLLED CLIMB"
            state_col = (245, 210, 80)

        ty1 = y1 + int(round(22 * scale_px))
        cv2.putText(img, state_txt, (x1 + 10, ty1), cv2.FONT_HERSHEY_SIMPLEX, fs_title, state_col, 1, cv2.LINE_AA)

        ty2 = y1 + int(round(46 * scale_px))
        spd_txt = f"CoM Speed: {analysis.com_speed_norm:.2f} body/s"
        cv2.putText(img, spd_txt, (x1 + 10, ty2), cv2.FONT_HERSHEY_SIMPLEX, fs_body, (225, 230, 235), 1, cv2.LINE_AA)

        # Contact badges: LH RH LF RF
        ty3 = y1 + int(round(75 * scale_px))
        locked_labels = {c.label for c in analysis.contacts if c.locked}
        cv2.putText(img, "Holds:", (x1 + 10, ty3), cv2.FONT_HERSHEY_SIMPLEX, fs_body, (175, 185, 195), 1, cv2.LINE_AA)

        bx = x1 + int(round(64 * scale_px))
        step_x = int(round(44 * scale_px))
        for _, label, _ in CLIMB_EXTREMITIES:
            is_on = label in locked_labels
            bg_col = (55, 135, 60) if is_on else (42, 46, 56)
            fg_col = (235, 255, 235) if is_on else (120, 128, 140)
            bw = int(round(36 * scale_px))
            bh = int(round(20 * scale_px))
            cv2.rectangle(img, (bx, ty3 - int(round(15 * scale_px))), (bx + bw, ty3 + bh - int(round(15 * scale_px))), bg_col, -1)
            cv2.putText(
                img,
                label,
                (bx + int(round(6 * scale_px)), ty3),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.32, 0.37 * scale_px),
                fg_col,
                1,
                cv2.LINE_AA,
            )
            bx += step_x

    def render(self, frame_bgr: np.ndarray, analysis: FrameAnalysis, mode: str = "overlay") -> np.ndarray:
        if mode == "overlay":
            return self._draw_scene_layers(frame_bgr, analysis, dim_bg=0.10)

        dark_canvas = self._make_dark_grid_canvas(frame_bgr.shape[:2])
        skel_only = self._draw_scene_layers(dark_canvas, analysis, dim_bg=0.0)
        if mode == "skeleton":
            return skel_only

        if mode == "split":
            overlay = self._draw_scene_layers(frame_bgr, analysis, dim_bg=0.08)
            skel_clean = self._draw_scene_layers(dark_canvas, analysis, dim_bg=0.0, draw_hud_override=False)
            sep = np.full((frame_bgr.shape[0], 3, 3), (70, 80, 95), dtype=np.uint8)
            return np.hstack([overlay, sep, skel_clean])

        raise ValueError(f"Unsupported render mode: {mode!r}")
