# Face Detection and Blurring using Python, OpenCV, and MediaPipe

## Overview

A modular Python CLI tool that detects faces in images, video files, or a live webcam stream and applies a dynamic Gaussian blur to each detected face. **MediaPipe Tasks** handles real-time face detection, while **OpenCV** handles media I/O, rendering, and blurring.

> **Note:** This project performs **face detection** (locating faces), not face recognition (identifying individuals).

## Key Features

- **3 Operating Modes:** Supports live `webcam`, single `image`, and `video` file processing.
- **Dynamic Gaussian Blur:** Automatically scales the blur kernel size based on each detected face's dimensions, ensuring consistent anonymization across different resolutions and distances.
- **Safe Automatic Model Download:** Downloads the MediaPipe BlazeFace (`.tflite`) model automatically on the first run using a temporary file to prevent corrupted downloads.
- **Non-Destructive Output Saving:** Saves processed files using the original filename with a `_blurred` suffix, appending a timestamp if the file already exists so previous outputs are never overwritten.
- **Configurable CLI:** Adjust detection confidence, blur intensity, and camera index directly from the command line.

## How It Works

1. Parse CLI arguments and verify/download the MediaPipe `.tflite` face detection model.
2. Read an image, video frame, or webcam frame using OpenCV.
3. Convert the frame from `BGR` to `RGB` and wrap it as a MediaPipe `Image`.
4. Run the MediaPipe Face Detector (`IMAGE` mode for photos, `VIDEO` mode with monotonic timestamps for streams/videos).
5. Clamp each bounding box to frame boundaries and apply a face-proportional `cv2.GaussianBlur`.
6. Overlay confidence scores and face counts, then display the live feed or save the processed output to the `output/` directory.

## Technologies

- Python 3.10+
- OpenCV (`opencv-python` / `opencv-contrib-python`)
- MediaPipe Tasks (`mediapipe`)

## Requirements

Install the required packages in your active environment:

```bash
pip install mediapipe opencv-python
```

The `blaze_face_short_range.tflite` model is downloaded automatically on the first run into the project directory.

## Usage

Replace `v.py` with your script filename if different.

### CLI Arguments

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--mode` | `webcam` | Operating mode: `webcam`, `image`, or `video` |
| `--filePath` | `None` | Path to the input image or video (required for `image` and `video` modes) |
| `--camera` | `0` | Webcam device index (used in `webcam` mode) |
| `--confidence` | `0.5` | Minimum detection confidence threshold (`0.0` to `1.0`) |
| `--blur` | `0.35` | Dynamic blur strength relative to face size (higher = stronger blur) |

### Examples

**Webcam Mode** (press `q` to exit):
```bash
python v.py --mode webcam
```

**Webcam Mode with custom confidence and blur:**
```bash
python v.py --mode webcam --camera 0 --confidence 0.7 --blur 0.45
```

**Image Mode:**
```bash
python v.py --mode image --filePath "path/to/image.jpg"
```

**Video Mode:**
```bash
python v.py --mode video --filePath "path/to/video.mp4" --confidence 0.6
```

## Expected Result

- **Webcam:** Opens a live window showing blurred faces, individual confidence scores, and the total number of detected faces.
- **Image / Video:** Saves the processed file inside the `output/` folder (e.g., `output/photo_blurred.png` or `output/clip_blurred.mp4`) without overwriting existing files.

## Important Notes

- OpenCV's `VideoWriter` processes video frames only; audio tracks from input videos are not preserved in the output file.
- Detection accuracy depends on lighting, camera angle, resolution, and face distance.
- If the default webcam fails to open, try passing a different index via `--camera 1`.
