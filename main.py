import time
import cv2
from ultralytics import YOLO


def main() -> None:
    model = YOLO("yolov8n.pt")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam not found!")
        return

    print("Real-Time Object Detector Started! Press 'q' to quit.")
    prev_time = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from webcam.")
                break

            results = model(frame, conf=0.40)
            output = results[0].plot()
            boxes = results[0].boxes
            object_count = len(boxes)

            cv2.putText(
                output,
                f"Total Objects: {object_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            for box in boxes:
                confidence = float(box.conf[0]) * 100
                class_id = int(box.cls[0])
                label = model.names[class_id]
                print(f"{label}: {confidence:.1f}%")

            current_time = time.time()
            fps = 1.0 / (current_time - prev_time) if prev_time > 0 else 0.0
            prev_time = current_time

            cv2.putText(
                output,
                f"FPS: {fps:.1f}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            cv2.imshow("Real-Time AI Object Detector", output)

            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Detector stopped!")


if __name__ == "__main__":
    main()
```[cite: 4]

#### 2. `requirements.txt`
```text
ultralytics
opencv-python
numpy
```[cite: 6]

#### 3. `README.md`
```markdown
# Real-Time Object Detection

A real-time webcam object detection application built with Python, Ultralytics YOLOv8, and OpenCV.

## Features
- Live webcam feed capture
- Real-time object detection and classification (`yolov8n.pt`)
- Bounding boxes and confidence scores
- Live object count and FPS overlay

## Tech Stack
- Python
- Ultralytics YOLO
- OpenCV
- NumPy

## Setup and Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt