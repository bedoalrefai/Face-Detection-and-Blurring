# Face Detection and Blurring using Python, OpenCV, and MediaPipe

## Overview

This project detects faces in images, video files, or a live webcam stream, then blurs the detected face regions. **MediaPipe** is used for face detection, while **OpenCV** handles image and video processing and applies the blur.

This project performs **face detection**, not face recognition. It locates face regions but does not identify who a person is.

## How It Works

1. Read an image, video frame, or webcam frame with OpenCV.
2. Convert the frame from BGR to RGB before passing it to MediaPipe.
3. Run the MediaPipe Face Detector to obtain face bounding boxes.
4. Convert each bounding box into pixel coordinates within the frame.
5. Apply an OpenCV blur operation to each detected face region.
6. Display the processed webcam frames or save the processed image/video.

## Technologies

- Python
- OpenCV
- MediaPipe Tasks

## Concepts Practiced

- Face detection
- BGR and RGB color conversion
- Bounding boxes and image coordinates
- Image blurring
- Image and video processing
- Real-time webcam input

## Requirements

Install the Python packages in your active environment:

```bash
pip install mediapipe opencv-contrib-python
```

The project also uses a MediaPipe face-detector model file (`.tflite`). The script may download it on first run if the model-download code is included; otherwise, place the model at the path configured in the script.

## Run

For the Tasks API version of the example, the webcam mode can be started with:

```bash
python v.py --mode webcam
```

To process an image:

```bash
python v.py --mode image --filePath "path/to/image.jpg"
```

To process a video:

```bash
python v.py --mode video --filePath "path/to/video.mp4"
```

Replace `v.py` with your actual Python filename if it is different. Press **Q** to exit webcam mode if the script uses the keyboard-exit condition.

## Expected Result

Detected faces are covered with a blur effect. For image and video modes, the processed output is saved to the output directory when the save operations are enabled in the script.

## Important Notes

- This project detects face locations; it does not create face embeddings or identify people.
- Detection quality can change with lighting, camera angle, image resolution, and face size.
- Make sure the selected webcam index is correct for your computer.
