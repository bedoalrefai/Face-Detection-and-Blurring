import time
import argparse
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
MODEL_PATH = BASE_DIR / "blaze_face_short_range.tflite"
MODEL_URL = (
    "https://huggingface.co/litert-community/"
    "MediaPipe-FaceDetector-BlazeFace-Short-Range/"
    "resolve/main/blaze_face_short_range.tflite"
)

BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
RunningMode = mp.tasks.vision.RunningMode


def download_model(model_path: Path, model_url: str) -> None:
    if model_path.exists():
        return

    print("Downloading MediaPipe Face Detection Model...")
    temp_path = model_path.with_suffix(".tmp")

    try:
        urllib.request.urlretrieve(model_url, temp_path)
        temp_path.replace(model_path)
        print("Model downloaded successfully!")
    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink()
        raise RuntimeError(f"Failed to download model: {exc}") from exc


def create_detector_options(
    model_path: Path,
    running_mode: RunningMode,
    min_confidence: float,
) -> FaceDetectorOptions:
    return FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=running_mode,
        min_detection_confidence=min_confidence,
    )


def get_unique_output_path(output_dir: Path, input_path: str, ext: str) -> Path:
    stem = Path(input_path).stem
    candidate = output_dir / f"{stem}_blurred{ext}"

    if candidate.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = output_dir / f"{stem}_blurred_{timestamp}{ext}"

    return candidate


def apply_dynamic_blur(face_region, blur_factor: float):
    h, w = face_region.shape[:2]
    kx = max(3, int(w * blur_factor) | 1)
    ky = max(3, int(h * blur_factor) | 1)
    return cv2.GaussianBlur(face_region, (kx, ky), 0)


def process_img(
    img,
    face_detector,
    running_mode: RunningMode,
    timestamp_ms: int | None = None,
    blur_factor: float = 0.35,
):
    H, W = img.shape[:2]
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

    if running_mode == RunningMode.IMAGE:
        result = face_detector.detect(mp_image)
    else:
        result = face_detector.detect_for_video(mp_image, timestamp_ms)

    face_count = 0

    for detection in result.detections:
        bbox = detection.bounding_box
        x1 = max(0, bbox.origin_x)
        y1 = max(0, bbox.origin_y)
        x2 = min(W, bbox.origin_x + bbox.width)
        y2 = min(H, bbox.origin_y + bbox.height)

        if x2 <= x1 or y2 <= y1:
            continue

        face_region = img[y1:y2, x1:x2]
        img[y1:y2, x1:x2] = apply_dynamic_blur(face_region, blur_factor)

        score = detection.categories[0].score
        cv2.putText(
            img,
            f"Face: {score:.2f}",
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        face_count += 1

    return img, face_count


def run_webcam(
    model_path: Path,
    camera_index: int,
    min_confidence: float,
    blur_factor: float,
) -> None:
    options = create_detector_options(model_path, RunningMode.VIDEO, min_confidence)
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera {camera_index}. Try another camera index."
        )

    last_timestamp = -1

    try:
        with FaceDetector.create_from_options(options) as detector:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                timestamp_ms = max(last_timestamp + 1, int(time.monotonic() * 1000))
                last_timestamp = timestamp_ms

                frame, face_count = process_img(
                    frame,
                    detector,
                    RunningMode.VIDEO,
                    timestamp_ms,
                    blur_factor,
                )

                cv2.putText(
                    frame,
                    f"Faces detected: {face_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

                cv2.imshow("MediaPipe Face Detection", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def run_image(
    model_path: Path,
    file_path: str,
    output_dir: Path,
    min_confidence: float,
    blur_factor: float,
) -> None:
    if not file_path:
        raise ValueError("Please provide --filePath for image mode.")

    img = cv2.imread(file_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {file_path}")

    options = create_detector_options(model_path, RunningMode.IMAGE, min_confidence)

    with FaceDetector.create_from_options(options) as detector:
        img, face_count = process_img(
            img,
            detector,
            RunningMode.IMAGE,
            blur_factor=blur_factor,
        )

    output_path = get_unique_output_path(output_dir, file_path, ".png")
    if not cv2.imwrite(str(output_path), img):
        raise IOError(f"Failed to save image to: {output_path}")

    print(f"Faces detected: {face_count}")
    print(f"Saved image: {output_path}")


def run_video(
    model_path: Path,
    file_path: str,
    output_dir: Path,
    min_confidence: float,
    blur_factor: float,
) -> None:
    if not file_path:
        raise ValueError("Please provide --filePath for video mode.")

    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {file_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path = get_unique_output_path(output_dir, file_path, ".mp4")
    output_video = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (W, H),
    )

    if not output_video.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to initialize VideoWriter for: {output_path}")

    options = create_detector_options(model_path, RunningMode.VIDEO, min_confidence)
    frame_index = 0

    try:
        with FaceDetector.create_from_options(options) as detector:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                timestamp_ms = int(frame_index * 1000 / fps)
                frame, _ = process_img(
                    frame,
                    detector,
                    RunningMode.VIDEO,
                    timestamp_ms,
                    blur_factor,
                )

                output_video.write(frame)
                frame_index += 1
    finally:
        cap.release()
        output_video.release()

    print(f"Saved video: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MediaPipe Face Blurring CLI")
    parser.add_argument(
        "--mode",
        default="webcam",
        choices=["webcam", "image", "video"],
    )
    parser.add_argument("--filePath", default=None)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--blur", type=float, default=0.35)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUT_DIR.mkdir(exist_ok=True)
    download_model(MODEL_PATH, MODEL_URL)

    if args.mode == "webcam":
        run_webcam(MODEL_PATH, args.camera, args.confidence, args.blur)
    elif args.mode == "image":
        run_image(MODEL_PATH, args.filePath, OUTPUT_DIR, args.confidence, args.blur)
    elif args.mode == "video":
        run_video(MODEL_PATH, args.filePath, OUTPUT_DIR, args.confidence, args.blur)


if __name__ == "__main__":
    main()