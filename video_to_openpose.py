"""
Extract 2D pose keypoints from video using MediaPipe and output OpenPose-compatible JSON.

Drop-in replacement for CMU OpenPose that works natively on macOS (including Apple Silicon).
Produces JSON files in the exact format expected by AnimationData2D.from_openpose_json().

Usage:
    source venv/bin/activate
    python video_to_openpose.py --video path/to/video.mp4 --output_dir path/to/output/json_dir

The output directory will contain one JSON file per frame (000.json, 001.json, ...).
These can be passed directly to style_transfer/test.py via --style_src.

Example end-to-end:
    python video_to_openpose.py --video my_walk.mp4 --output_dir style_transfer/data/my_style
    python style_transfer/test.py --content_src style_transfer/data/xia_test/neutral_01_000.bvh \\
                                  --style_src style_transfer/data/my_style \\
                                  --output_dir style_transfer/demo_results/my_result
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_POSE_MODEL = SCRIPT_DIR / "models" / "pose_landmarker_heavy.task"
DEFAULT_HAND_MODEL = SCRIPT_DIR / "models" / "hand_landmarker.task"

# MediaPipe Pose (33 landmarks) -> OpenPose BODY_25 (25 keypoints)
# Values are lists of MP indices; multiple indices are averaged (e.g. neck = midpoint of shoulders)
BODY25_FROM_MP = {
    0: [0],           # Nose
    1: [11, 12],      # Neck (midpoint of shoulders)
    2: [12],          # RShoulder
    3: [14],          # RElbow
    4: [16],          # RWrist
    5: [11],          # LShoulder
    6: [13],          # LElbow
    7: [15],          # LWrist
    8: [23, 24],      # MidHip (midpoint of hips)
    9: [24],          # RHip
    10: [26],         # RKnee
    11: [28],         # RAnkle
    12: [23],         # LHip
    13: [25],         # LKnee
    14: [27],         # LAnkle
    15: [5],          # REye
    16: [2],          # LEye
    17: [8],          # REar
    18: [7],          # LEar
    19: [31],         # LBigToe
    20: [31],         # LSmallToe (approx)
    21: [29],         # LHeel
    22: [32],         # RBigToe
    23: [32],         # RSmallToe (approx)
    24: [30],         # RHeel
}


def pose_landmarks_to_body25(landmarks, w, h):
    """Convert PoseLandmarker results to OpenPose BODY_25 flat list [x,y,conf, x,y,conf, ...]."""
    keypoints = []
    for op_idx in range(25):
        mp_indices = BODY25_FROM_MP[op_idx]
        if len(mp_indices) == 1:
            lm = landmarks[mp_indices[0]]
            x, y, conf = lm.x * w, lm.y * h, lm.visibility
        else:
            xs = [landmarks[i].x * w for i in mp_indices]
            ys = [landmarks[i].y * h for i in mp_indices]
            confs = [landmarks[i].visibility for i in mp_indices]
            x, y, conf = float(np.mean(xs)), float(np.mean(ys)), float(np.mean(confs))
        keypoints.extend([float(x), float(y), float(conf)])
    return keypoints


def hand_landmarks_to_openpose(landmarks, w, h):
    """Convert HandLandmarker results to OpenPose hand format.
    Both use the same 21-keypoint ordering."""
    keypoints = []
    for lm in landmarks:
        keypoints.extend([float(lm.x * w), float(lm.y * h), 1.0])
    return keypoints


def empty_hand():
    return [0.0] * (21 * 3)


def assign_hands_to_sides(hand_results, pose_landmarks, w):
    """Match detected hands to left/right using proximity to pose wrist landmarks."""
    left_kp = empty_hand()
    right_kp = empty_hand()

    if not hand_results or not hand_results.hand_landmarks:
        return left_kp, right_kp

    for i, hand_lms in enumerate(hand_results.hand_landmarks):
        kp = hand_landmarks_to_openpose(hand_lms, w, 1)  # h not needed, already pixel coords below

        if hand_results.handedness and i < len(hand_results.handedness):
            label = hand_results.handedness[i][0].category_name
            # MediaPipe labels are from camera's perspective (mirrored), so flip
            if label == "Right":
                left_kp = hand_landmarks_to_openpose(hand_lms, w, 1)
            else:
                right_kp = hand_landmarks_to_openpose(hand_lms, w, 1)
        elif pose_landmarks:
            hand_wrist_x = hand_lms[0].x * w
            l_wrist_x = pose_landmarks[15].x * w
            r_wrist_x = pose_landmarks[16].x * w
            if abs(hand_wrist_x - l_wrist_x) < abs(hand_wrist_x - r_wrist_x):
                left_kp = hand_landmarks_to_openpose(hand_lms, w, 1)
            else:
                right_kp = hand_landmarks_to_openpose(hand_lms, w, 1)

    return left_kp, right_kp


def process_video(video_path, output_dir, pose_model_path, hand_model_path):
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video '{video_path}'")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"Video: {video_path}")
    print(f"Resolution: {w}x{h}, FPS: {fps:.1f}, Frames: {total_frames}")
    print(f"Output: {output_dir}")

    pose_options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(pose_model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    hand_options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    pose_landmarker = vision.PoseLandmarker.create_from_options(pose_options)
    hand_landmarker = vision.HandLandmarker.create_from_options(hand_options)

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(frame_idx * 1000 / fps) if fps > 0 else frame_idx * 33

            pose_result = pose_landmarker.detect_for_video(mp_image, timestamp_ms)
            hand_result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)

            people = []
            if pose_result.pose_landmarks and len(pose_result.pose_landmarks) > 0:
                pose_lms = pose_result.pose_landmarks[0]
                body_kp = pose_landmarks_to_body25(pose_lms, w, h)
                left_hand_kp, right_hand_kp = assign_hands_to_sides(hand_result, pose_lms, w)

                # Hand landmarks are in normalized coords; need to scale to pixels
                if hand_result and hand_result.hand_landmarks:
                    for i, hand_lms in enumerate(hand_result.hand_landmarks):
                        kp = hand_landmarks_to_openpose(hand_lms, w, h)
                        if hand_result.handedness and i < len(hand_result.handedness):
                            label = hand_result.handedness[i][0].category_name
                            if label == "Right":
                                left_hand_kp = kp
                            else:
                                right_hand_kp = kp

                people.append({
                    "person_id": [-1],
                    "pose_keypoints_2d": body_kp,
                    "face_keypoints_2d": [],
                    "hand_left_keypoints_2d": left_hand_kp,
                    "hand_right_keypoints_2d": right_hand_kp,
                    "pose_keypoints_3d": [],
                    "face_keypoints_3d": [],
                    "hand_left_keypoints_3d": [],
                    "hand_right_keypoints_3d": [],
                })

            result = {"version": 1.3, "people": people}
            out_path = os.path.join(output_dir, f"{frame_idx:03d}.json")
            with open(out_path, "w") as f:
                json.dump(result, f)

            frame_idx += 1
            if frame_idx % 30 == 0:
                pct = frame_idx / total_frames * 100 if total_frames > 0 else 0
                print(f"  Frame {frame_idx}/{total_frames} ({pct:.0f}%)")

    finally:
        cap.release()
        pose_landmarker.close()
        hand_landmarker.close()

    print(f"Done. Wrote {frame_idx} frames to {output_dir}")
    return frame_idx


def main():
    parser = argparse.ArgumentParser(
        description="Extract OpenPose-compatible JSON from video using MediaPipe"
    )
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--output_dir", required=True, help="Directory for output JSON files")
    parser.add_argument("--pose_model", default=str(DEFAULT_POSE_MODEL),
                        help="Path to pose_landmarker .task model")
    parser.add_argument("--hand_model", default=str(DEFAULT_HAND_MODEL),
                        help="Path to hand_landmarker .task model")
    args = parser.parse_args()

    if not os.path.exists(args.pose_model):
        print(f"Error: Pose model not found at '{args.pose_model}'")
        print("Download it with:")
        print('  curl -L -o models/pose_landmarker_heavy.task '
              '"https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"')
        sys.exit(1)
    if not os.path.exists(args.hand_model):
        print(f"Error: Hand model not found at '{args.hand_model}'")
        print("Download it with:")
        print('  curl -L -o models/hand_landmarker.task '
              '"https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"')
        sys.exit(1)

    process_video(args.video, args.output_dir, args.pose_model, args.hand_model)


if __name__ == "__main__":
    main()
