"""
climb_skeleton — Computer-vision motion-skeleton annotator tailored for climbing videos.
"""

COCO_KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

KP_IDX = {name: i for i, name in enumerate(COCO_KEYPOINT_NAMES)}

# Limb connections: (idx_a, idx_b, side) where side in {"left", "right", "center"}
SKELETON_EDGES = [
    # Head / neck cue
    (0, 1, "left"),
    (0, 2, "right"),
    (1, 3, "left"),
    (2, 4, "right"),
    # Torso box
    (5, 6, "center"),
    (11, 12, "center"),
    (5, 11, "left"),
    (6, 12, "right"),
    # Arms
    (5, 7, "left"),
    (7, 9, "left"),
    (6, 8, "right"),
    (8, 10, "right"),
    # Legs
    (11, 13, "left"),
    (13, 15, "left"),
    (12, 14, "right"),
    (14, 16, "right"),
]

# Climbing contact extremities: (kp_idx, short_label, side)
CLIMB_EXTREMITIES = [
    (9, "LH", "left"),    # Left Hand (wrist)
    (10, "RH", "right"),  # Right Hand (wrist)
    (15, "LF", "left"),   # Left Foot (ankle)
    (16, "RF", "right"),  # Right Foot (ankle)
]
