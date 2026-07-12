# src/video_processing.py
# Usage: python src/video_processing.py path/to/video.mp4
import sys
import cv2
import numpy as np
from ultralytics import YOLO

# vehicle class ids for COCO: car=2, motorcycle=3, bus=5, truck=7
VEHICLE_CLASSES = [2, 3, 5, 7]

def process_video(video_path, model_path="yolov8n.pt", show=True, save_out=True):
    model = YOLO(model_path)  # will automatically download yolov8n.pt if missing
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Cannot open video:", video_path)
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_vid = None
    if save_out:
        import os
        os.makedirs("runs/detect", exist_ok=True)
        out_path = f"runs/detect/output_{__import__('os').path.basename(video_path)}"
        out_vid = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w,h))
        print("Saving annotated output to:", out_path)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # Run inference (fast; you can reduce imgsz if needed e.g., imgsz=640)
        results = model(frame, imgsz=640, conf=0.35)  # returns a Results object list
        r = results[0]

        # Count vehicles (filter by COCO class ids)
        vehicle_count = 0
        if r.boxes is not None and len(r.boxes) > 0:
            # r.boxes.cls is a tensor of class ids
            try:
                cls_ids = r.boxes.cls.cpu().numpy().astype(int)
            except Exception:
                # fallback if .cls doesn't exist in some versions
                cls_ids = np.array([int(x) for x in r.boxes[:, -1].cpu().numpy()]) if hasattr(r.boxes, "__len__") else np.array([])
            if len(cls_ids) > 0:
                vehicle_count = int(np.isin(cls_ids, VEHICLE_CLASSES).sum())

        # Annotated frame (Ultralytics provides a plotted image)
        try:
            annotated = r.plot()  # returns an image (numpy)
        except Exception:
            # fallback: draw simple boxes
            annotated = frame.copy()
            if r.boxes is not None:
                for box, cls in zip(r.boxes.xyxy.cpu().numpy(), getattr(r.boxes, "cls", [])):
                    x1,y1,x2,y2 = map(int, box[:4])
                    cv2.rectangle(annotated, (x1,y1), (x2,y2), (0,255,0), 2)
        # overlay stats
        cv2.putText(annotated, f"Frame: {frame_idx}", (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        cv2.putText(annotated, f"Vehicles: {vehicle_count}", (10,50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

        # TODO: send vehicle_count to AWS Kinesis (placeholder)
        # send_to_kinesis(vehicle_count)

        if show:
            cv2.imshow("Detections", annotated)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to stop early
                break

        if out_vid is not None:
            out_vid.write(annotated)

    cap.release()
    if out_vid is not None:
        out_vid.release()
    cv2.destroyAllWindows()
    print("Processing finished.")
    return

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/video_processing.py path/to/video.mp4")
        sys.exit(1)
    video_path = sys.argv[1]
    process_video(video_path)
