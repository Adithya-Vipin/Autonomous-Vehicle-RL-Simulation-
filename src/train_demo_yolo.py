from ultralytics import YOLO
m = YOLO('yolov8n.pt')
m.train(data=r'C:/AI Traffic/AI-Traffic-Optimization-System/demo_train/data.yaml', epochs=2, imgsz=320, batch=8, name='demo_run', project='demo_train/runs')
