import cv2
from ultralytics import YOLO

# Load pretrained YOLOv8 model
model = YOLO("yolov8n.pt")

# Open uploaded video or webcam
# Use 0 for webcam
video_path = "test_video.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {video_path}")

# Hardcoded ROI coordinates
ROI_X1, ROI_Y1 = 200, 150
ROI_X2, ROI_Y2 = 500, 450

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = model(frame, verbose=False)

    # Draw ROI
    cv2.rectangle(
        frame,
        (ROI_X1, ROI_Y1),
        (ROI_X2, ROI_Y2),
        (255, 0, 255),
        2
    )
    cv2.putText(
        frame,
        "RESTRICTED AREA",
        (ROI_X1, ROI_Y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 255),
        2
    )

    # Process detections
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])

            # COCO class 0 = person
            if class_id != 0:
                continue

            confidence = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Center point of the bounding box
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # Check if person is inside ROI
            inside_roi = (
                ROI_X1 <= cx <= ROI_X2 and
                ROI_Y1 <= cy <= ROI_Y2
            )

            color = (0, 255, 0)

            if inside_roi:
                color = (0, 0, 255)
                print("ALERT: Person in restricted area")

            # Draw bounding box and center point
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (cx, cy), 5, color, -1)

            cv2.putText(
                frame,
                f"person {confidence:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    cv2.imshow("Restricted Area Detection", frame)

    # Press q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
