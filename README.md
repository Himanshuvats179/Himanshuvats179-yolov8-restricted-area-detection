# Basic AI Deployment Pipeline using YOLOv8

## Problem Statement
Build a simple system that:
- Takes a video or webcam stream
- Detects people
- Draws bounding boxes
- Triggers an alert when a person enters a restricted ROI

## Technologies Used
- Python
- OpenCV
- YOLOv8 (Ultralytics pretrained model)

## Features
- Real-time frame processing
- Person detection
- Bounding box visualization
- ROI-based intrusion detection
- Alert trigger system

## Setup Steps

### 1. Install dependencies
pip install -r requirements.txt

### 2. Run the application
python app.py

## Approach
1. Read video frames using OpenCV.
2. Run YOLOv8 object detection on each frame.
3. Filter detections to keep only persons.
4. Draw bounding boxes.
5. Calculate center point of each detected person.
6. Check whether the person enters the ROI.
7. Trigger alert if intrusion occurs.

## Limitations
- ROI is hardcoded.
- Alert system only prints a message.
- No tracking between frames.
- Performance depends on hardware.

## Output
When a person enters the ROI:
ALERT: Person in restricted area

Colab Version Notes
-------------------
If you run in Google Colab:
- cv2.imshow() will not work properly.
- Use cv2_imshow() from google.colab.patches instead.
- Upload the video file and use the uploaded filename exactly.

Sample Colab Detection Snippet
------------------------------
import cv2
from ultralytics import YOLO
from google.colab.patches import cv2_imshow

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("test_video.mp4")

ROI_X1, ROI_Y1 = 0, 0
ROI_X2, ROI_Y2 = 2000, 2000

ret, frame = cap.read()
if ret:
    results = model(frame, verbose=False)
    annotated_frame = results[0].plot()
    cv2_imshow(annotated_frame)

How YOLOv8 Works
----------------
YOLO means "You Only Look Once".

Flow:
Video/Webcam
 -> Frame extraction
 -> YOLOv8 detection
 -> Person filtering
 -> Bounding box drawing
 -> ROI check
 -> Alert trigger

Important Concepts
------------------
Frame:
- A single image inside a video.
- A video is made of many frames shown quickly.

ROI:
- Region of Interest.
- The restricted area you define in the frame.

Person class:
- In COCO dataset, class ID 0 represents person.
