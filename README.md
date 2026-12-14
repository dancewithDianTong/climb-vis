# climb-vis — Climbing Motion-Skeleton Video Annotator

`climb-vis` takes a video of a person climbing (bouldering, lead, or top-rope) and outputs a compact H.264 `.mp4` annotated with an articulated **motion-skeleton**, **wall-stabilized Center-of-Mass (CoM) trajectory**, **planted-hold contact locks**, **support polygon**, **gravity plumb line**, and **live joint flexion angles**.

Unlike generic pose overlays, `climb-vis` is engineered specifically for real-world climbing videos (back-to-camera views, folded lock-offs, heel hooks, crossovers, handheld camera panning, and large 1080p/4K phone `.mov` files).

![Climbing Motion-Skeleton Progression](assets/demo_progression.jpg)

### Side-by-Side Split Telemetry Mode (`--mode split`)

![Split Overlay and Dark Telemetry Grid](assets/demo_split.jpg)

---

## Installation

```bash
git clone https://github.com/dancewithDianTong/climb-vis.git
cd climb-vis
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

*(Pretrained `YOLO11s-pose` and `ViTPose+-base` weights are downloaded automatically into `models/` on first run. Hardware acceleration is enabled automatically on Apple Silicon `mps` and NVIDIA `cuda`.)*

---

## Quick Start

```bash
# 1. Annotate any climbing video (.mp4, .mov, etc. — auto-rotates & shrinks output size):
.venv/bin/python3 annotate_climb.py /path/to/climb.mov -o outputs/climb_skeleton.mp4

# 2. Side-by-side split view (annotated video + dark telemetry skeleton grid) + JSON telemetry:
.venv/bin/python3 annotate_climb.py /path/to/climb.mov -o outputs/climb_split.mp4 --mode split --export-json outputs/climb_metrics.json

# 3. Motion-skeleton only on a dark telemetry grid canvas:
.venv/bin/python3 annotate_climb.py /path/to/climb.mov -o outputs/climb_grid.mp4 --mode skeleton

# 4. Customize output resolution / FPS cap (or pass --no-reduce to keep full 1080p/4K):
.venv/bin/python3 annotate_climb.py /path/to/climb.mov --max-dim 1280 --max-fps 30

# 5. Run a built-in synthetic climbing self-test:
.venv/bin/python3 annotate_climb.py --demo --mode split
```

---

## Climbing-Specific CV Pipeline

```mermaid
flowchart LR
    A["Input Climbing Video (.mov / .mp4)"] --> B["Auto-Orientation & Full-Res Decode"]
    B --> C["Pass 1: YOLO Person Lock + Wall RANSAC Optical Flow"]
    C --> D["Full-Res Native Climber Crop -> ViTPose+ (Flip-TTA + DARK)"]
    D --> E["Global Wall-Space Bidirectional Refinement & Zero-Phase 1-Euro"]
    E --> F["Pass 2: CoM Biomechanics, Hold Locks, Support Polygon & H.264 Render"]
```

1. **Two-Stage Full-Resolution Top-Down `ViTPose+` + Flip-TTA + DARK Sub-Pixel Decoding (`climb_skeleton/backends.py`)**
   - Uses `YOLO11s-pose` for fast multi-person detection (with extremity envelope expansion and pose-guided bounding-box propagation between keyframes).
   - Crops the tracked climber **directly from the full-resolution camera frame** *before* downscaling the output video (`--max-dim 960`), preserving full finger, wrist, and climbing-shoe detail while keeping output `.mp4` files compact (`~2–3 MB`).
   - Runs **`ViTPose+-base`** (trained on COCO + AIC + MPII + CrowdPose + OCHuman) with **Heatmap Horizontal-Flip Test-Time Augmentation (`Flip-TTA`)** and **DARK 2nd-order log-Taylor sub-pixel peak decoding**.
2. **Two-Pass Bidirectional Wall-Space Kinematic Refinement (`climb_skeleton/cv_tricks.py`)**
   - Embeds all frames into a static wall coordinate frame using cumulative RANSAC optical-flow homographies, corrects transient Left/Right limb-chain flips during crossovers, rejects impossible bone-stretch spikes, interpolates smoothly across brief body/chalk occlusions, and applies **zero-phase (forward + backward) velocity-adaptive 1€ smoothing**.
3. **RANSAC Optical-Flow Wall Stabilization (`WallStabilizer`)**
   - Masks out detected people and tracks static wall holds/features via Pyramidal Lucas–Kanade optical flow with forward–backward consistency gating (`< 1.5 px`) and `cv2.estimateAffinePartial2D(..., RANSAC)`, keeping CoM trails and ghost skeletons pinned to the climbing wall during handheld camera pans.
4. **Multi-Person Active Climber Lock-On (`ClimberTracker`)**
   - Maintains identity lock on the climber across camera movement and ignores belayers or bystanders walking across the gym floor (or pass `--target x,y` to select a specific climber in frame 1).
5. **Biomechanical CoM, Planted-Hold Locks & Gravity Plumb Line (`BiomechanicalAnalyzer` & `MotionSkeletonRenderer`)**
   - Segment-weighted anthropometric Center of Mass (Winter's body segment parameters) with a velocity-colored trail (emerald/cyan = static lock-off → coral-red = dynamic move/dyno).
   - Unified cranial head node (avoiding spurious facial dots on back-to-camera views).
   - Detects planted hands and feet (`LH`, `RH`, `LF`, `RF`) in wall-stabilized coordinates, draws the active **Support Polygon**, drops a **Gravity Plumb Line** from the CoM, and labels interior elbow and knee flexion angles.

---

## CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-o, --output` | `<input>_skeleton.mp4` | Output H.264 `.mp4` path |
| `--mode` | `overlay` | `overlay`, `skeleton` (dark grid), or `split` (side-by-side) |
| `--backend` | `auto` | `auto` / `vitpose` (highest accuracy), `yolo` (fast), or `mediapipe` |
| `--max-dim` | `960` | Max long-edge output resolution in pixels (`0` = keep original) |
| `--max-fps` | `30.0` | Cap working frame rate for `60/120fps` clips (`0` = keep original) |
| `--no-reduce` | `False` | Keep original resolution and frame rate |
| `--target x,y` | `None` | Initial pixel `x,y` to lock onto a specific climber |
| `--trail-sec` | `4.5` | Duration (seconds) of the wall-stabilized CoM trajectory |
| `--export-json` | `None` | Export per-frame keypoints, CoM, speeds, hold locks, and joint angles |
| `--no-flip-tta` | `False` | Disable horizontal-flip test-time augmentation in `ViTPose+` |
| `--no-stabilize` | `False` | Disable background wall optical-flow stabilization |
| `--no-ghosts` | `False` | Hide stroboscopic ghost skeletons along the route |
| `--no-angles` | `False` | Hide elbow and knee flexion angle labels |
| `--no-contacts` | `False` | Hide planted-hold lock rings and support polygon |
| `--no-hud` | `False` | Hide top-left telemetry HUD |

## License

[MIT](LICENSE)
