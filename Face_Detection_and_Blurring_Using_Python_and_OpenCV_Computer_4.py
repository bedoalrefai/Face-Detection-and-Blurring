
import os
import time
import argparse
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp


# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "output"
MODEL_PATH = BASE_DIR / "blaze_face_short_range.tflite"

MODEL_URL = (
    "https://huggingface.co/litert-community/"
    "MediaPipe-FaceDetector-BlazeFace-Short-Range/"
    "resolve/main/blaze_face_short_range.tflite"
)

OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. Download Face Detection Model
# ==========================================

if not MODEL_PATH.exists():
    print("Downloading MediaPipe Face Detection Model...")

    urllib.request.urlretrieve(
        MODEL_URL,
        MODEL_PATH
    )

    print("Model downloaded successfully!")


# ==========================================
# 3. MediaPipe Tasks Configuration
# ==========================================

BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
RunningMode = mp.tasks.vision.RunningMode


# ==========================================
# 4. Process Image and Blur Faces
# ==========================================

def process_img(img, face_detector, running_mode, timestamp_ms=None):

    H, W = img.shape[:2]

    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Create MediaPipe Image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=img_rgb
    )

    # Detect faces using the correct running mode
    if running_mode == RunningMode.IMAGE:
        result = face_detector.detect(mp_image)

    else:
        result = face_detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

    face_count = 0

    # Process detected faces
    for detection in result.detections:

        bbox = detection.bounding_box

        x1 = max(0, bbox.origin_x)
        y1 = max(0, bbox.origin_y)

        x2 = min(W, bbox.origin_x + bbox.width)
        y2 = min(H, bbox.origin_y + bbox.height)

        if x2 <= x1 or y2 <= y1:
            continue

        # Blur detected face
        face_region = img[y1:y2, x1:x2]

        img[y1:y2, x1:x2] = cv2.blur(
            face_region,
            (30, 30)
        )

        # Detection confidence
        score = detection.categories[0].score

        cv2.putText(
            img,
            f"Face: {score:.2f}",
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        face_count += 1

    return img, face_count


# ==========================================
# 5. Command Line Arguments
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--mode",
    default="webcam",
    choices=["webcam", "image", "video"]
)

parser.add_argument(
    "--filePath",
    default=None
)

parser.add_argument(
    "--camera",
    type=int,
    default=0
)

args = parser.parse_args()


# ==========================================
# 6. Webcam Mode
# ==========================================

if args.mode == "webcam":

    options = FaceDetectorOptions(
        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=RunningMode.VIDEO,
        min_detection_confidence=0.5
    )

    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera {args.camera}. Try another camera index."
        )

    last_timestamp = -1

    try:
        with FaceDetector.create_from_options(options) as detector:

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                timestamp_ms = max(
                    last_timestamp + 1,
                    int(time.monotonic() * 1000)
                )

                last_timestamp = timestamp_ms

                frame, face_count = process_img(
                    frame,
                    detector,
                    RunningMode.VIDEO,
                    timestamp_ms
                )

                cv2.putText(
                    frame,
                    f"Faces detected: {face_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.imshow("MediaPipe Face Detection", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()


# ==========================================
# 7. Image Mode
# ==========================================

elif args.mode == "image":

    if not args.filePath:
        raise ValueError("Please provide --filePath")

    img = cv2.imread(args.filePath)

    if img is None:
        raise FileNotFoundError(
            f"Cannot read image: {args.filePath}"
        )

    options = FaceDetectorOptions(
        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=RunningMode.IMAGE,
        min_detection_confidence=0.5
    )

    with FaceDetector.create_from_options(options) as detector:

        img, face_count = process_img(
            img,
            detector,
            RunningMode.IMAGE
        )

    output_path = OUTPUT_DIR / "output.png"

    cv2.imwrite(str(output_path), img)

    print(f"Faces detected: {face_count}")
    print(f"Saved image: {output_path}")


# ==========================================
# 8. Video Mode
# ==========================================

elif args.mode == "video":

    if not args.filePath:
        raise ValueError("Please provide --filePath")

    cap = cv2.VideoCapture(args.filePath)

    if not cap.isOpened():
        raise FileNotFoundError(
            f"Cannot open video: {args.filePath}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path = OUTPUT_DIR / "output.mp4"

    output_video = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (W, H)
    )

    options = FaceDetectorOptions(
        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=RunningMode.VIDEO,
        min_detection_confidence=0.5
    )

    frame_index = 0

    try:
        with FaceDetector.create_from_options(options) as detector:

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                timestamp_ms = int(frame_index * 1000 / fps)

                frame, face_count = process_img(
                    frame,
                    detector,
                    RunningMode.VIDEO,
                    timestamp_ms
                )

                output_video.write(frame)

                frame_index += 1

    finally:
        cap.release()
        output_video.release()

    print(f"Saved video: {output_path}")
