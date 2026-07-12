# pseudo_label_images_direct.py
# Runs Ultralytics YOLO on each image and writes a YOLO-format .txt
# file next to each image. If no detections, creates an empty .txt.
# Usage: conda activate carla37; python src/pseudo_label_images_direct.py

import os, glob, sys
from ultralytics import YOLO
from PIL import Image

ROOT = os.getcwd()
IMG_DIR = os.path.join(ROOT, "demo_train", "images")
LBL_DIR = os.path.join(ROOT, "demo_train", "labels")
os.makedirs(LBL_DIR, exist_ok=True)

# choose model - ultralytics will auto-download yolov8n.pt if missing
MODEL_NAME = "yolov8n.pt"

print("Loading model:", MODEL_NAME)
model = YOLO(MODEL_NAME)

img_files = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")))
print("Found", len(img_files), "images")

if len(img_files) == 0:
    print("No images found in", IMG_DIR)
    sys.exit(1)

def write_yolo_txt(txt_path, boxes, img_w, img_h):
    # boxes: iterable of (x1,y1,x2,y2,cls,conf)
    with open(txt_path, "w") as f:
        for (x1,y1,x2,y2,cls,conf) in boxes:
            # convert to x_center,y_center,width,height (normalized)
            xc = ((x1 + x2) / 2.0) / img_w
            yc = ((y1 + y2) / 2.0) / img_h
            w = (x2 - x1) / img_w
            h = (y2 - y1) / img_h
            # ensure values between 0 and 1
            xc = max(0.0, min(1.0, xc))
            yc = max(0.0, min(1.0, yc))
            w  = max(0.0, min(1.0, w))
            h  = max(0.0, min(1.0, h))
            f.write(f"{int(cls)} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

for i, img_path in enumerate(img_files):
    name = os.path.splitext(os.path.basename(img_path))[0]
    txt_path = os.path.join(LBL_DIR, name + ".txt")

    try:
        # open image to get dimensions
        im = Image.open(img_path)
        img_w, img_h = im.size

        # run model (one image); use verbose=False to avoid too much stdout
        results = model.predict(img_path, imgsz=640, conf=0.25, verbose=False)
        # results is a list-like; we take first result
        res = results[0]

        boxes = []
        # res.boxes: BoxList; may be empty
        if hasattr(res, "boxes") and len(res.boxes) > 0:
            for b in res.boxes:
                # get xyxy, cls
                xyxy = b.xyxy.cpu().numpy().tolist()[0] if hasattr(b.xyxy, "cpu") else list(b.xyxy[0])
                x1,y1,x2,y2 = xyxy[0], xyxy[1], xyxy[2], xyxy[3]
                cls = int(b.cls.cpu().numpy().tolist()[0]) if hasattr(b, "cls") and hasattr(b.cls, "cpu") else int(b.cls[0])
                conf = float(b.conf.cpu().numpy().tolist()[0]) if hasattr(b, "conf") and hasattr(b.conf, "cpu") else float(b.conf[0])
                boxes.append((x1,y1,x2,y2,cls,conf))

        # write file (even if boxes empty -> empty txt)
        write_yolo_txt(txt_path, boxes, img_w, img_h)
        print(f"[{i+1}/{len(img_files)}] {name}.jpg -> labels: {len(boxes)}")
    except Exception as e:
        print("ERROR on", img_path, e)
        # ensure an empty label file exists so training won't fail
        try:
            open(txt_path, "w").close()
        except Exception:
            pass

print("Done. Labels written to:", LBL_DIR)
