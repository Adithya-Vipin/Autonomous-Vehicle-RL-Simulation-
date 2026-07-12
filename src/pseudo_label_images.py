# pseudo_label_images.py
# Run ultralytics predict on all demo_train/images and save txt labels to demo_train/labels
import os, glob
from ultralytics import YOLO

IMG_DIR = os.path.join(os.getcwd(), "demo_train", "images")
OUT_DIR = os.path.join(os.getcwd(), "demo_train", "labels")
os.makedirs(OUT_DIR, exist_ok=True)

model = YOLO("yolov8n.pt")  # or 'yolov8n.pt' if present

img_files = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")))
print("Found", len(img_files), "images")

# Run predict and save labels (uses save_txt)
for img in img_files:
    # predict(save=True, save_txt=True) will create a folder 'runs/predict/exp...' by default.
    print("Predicting:", os.path.basename(img))
    model.predict(img, save=False, save_txt=True, save_crop=False, project=OUT_DIR, name="pred")
    # ultralytics writes labels into project/name/labels/*.txt
# Move generated labels to demo_train/labels (ultralytics path)
import shutil, glob
pred_folder = os.path.join(OUT_DIR, "pred", "labels")
if os.path.exists(pred_folder):
    for f in glob.glob(pred_folder + "/*.txt"):
        shutil.move(f, os.path.join(OUT_DIR, os.path.basename(f)))
    # cleanup extraneous folders
    for root, dirs, files in os.walk(OUT_DIR, topdown=False):
        for d in dirs:
            if d == "labels": shutil.rmtree(os.path.join(root, d), ignore_errors=True)
print("Labels saved into demo_train/labels")
