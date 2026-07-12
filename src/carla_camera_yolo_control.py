# carla_camera_yolo_control.py
# Main demo: spawn a top/CCTV camera in CARLA, run YOLOv8, map detections to lane polygons,
# save aggregated counts and perform a naive traffic-light control (demo only).
#
# Prereqs:
#  - Start CarlaUE4.exe (CARLA server) first.
#  - Run save_carla_frame.py and lane_picker.py to create runs/lane_polygons.json before running this.
#  - Activate your conda env (carla37) that has ultralytics, torch, opencv installed.

import os, time, threading, json
import numpy as np
import cv2

try:
    from ultralytics import YOLO
except Exception as e:
    raise SystemExit("Ultralytics not found in this environment. Install with: pip install ultralytics") from e

try:
    import carla
except Exception as e:
    raise SystemExit("CARLA python API import failed. Make sure CARLA server is running and the python API is installed in this env.") from e

# ----------------- config -----------------
IMG_W, IMG_H = 1280, 720
FPS = 8                      # processing FPS (lower if slow)
CONF = 0.35                  # detection confidence
AGG_SECONDS = 5              # aggregate every N seconds
OUTDIR = "runs/carla_demo"
os.makedirs(OUTDIR, exist_ok=True)

# COCO vehicle classes (default YOLO): 2=car,3=motorbike,5=bus,7=truck (you can expand)
VEHICLE_COCO_IDS = {2, 3, 5, 7, 1, 4, 6}  # include person/bike if desired

LANE_POLYGONS_FILE = "runs/lane_polygons.json"
if not os.path.exists(LANE_POLYGONS_FILE):
    raise SystemExit(f"Lane polygon file missing: {LANE_POLYGONS_FILE}. Run lane_picker.py first.")

# ----------------- load lanes -----------------
with open(LANE_POLYGONS_FILE, "r") as f:
    raw_polys = json.load(f)
if not raw_polys:
    raise SystemExit("No polygons found in runs/lane_polygons.json")

# convert to named dict: lane_0, lane_1, ...
LANE_POLYGONS = {f"lane_{i}": poly for i, poly in enumerate(raw_polys)}

# ----------------- CARLA camera setup -----------------
client = carla.Client("localhost", 2000)
client.set_timeout(10.0)
world = client.get_world()
bp_lib = world.get_blueprint_library()
cam_bp = bp_lib.find("sensor.camera.rgb")
cam_bp.set_attribute("image_size_x", str(IMG_W))
cam_bp.set_attribute("image_size_y", str(IMG_H))
cam_bp.set_attribute("fov", "90")

# Default transform: tweak X,Y,Z and rotation to fit your intersection
# If your saved frame used a different transform, you can reuse that location.
cam_transform = carla.Transform(carla.Location(x=5, y=5, z=24),
                                carla.Rotation(pitch=-60, yaw=0))
camera = world.spawn_actor(cam_bp, cam_transform)
print("[INFO] Camera spawned. Listening...")

# shared state for frames
state = {"frame": None, "idx": 0}
def cam_callback(image):
    arr = np.frombuffer(image.raw_data, dtype=np.uint8)
    arr = arr.reshape((image.height, image.width, 4))
    rgb = arr[:, :, :3][:, :, ::-1]   # BGRA -> BGR
    state["frame"] = rgb
    state["idx"] = image.frame

camera.listen(lambda img: cam_callback(img))

# ----------------- YOLO model -----------------
print("[INFO] Loading YOLO model... (first-time may auto-download weights, be patient)")
yolo = YOLO("yolov8n")   # small/fast model; change to yolov8s or custom weights if you want

# ----------------- detection + aggregation -----------------
agg_lock = threading.Lock()
agg_buffer = []
last_flush = time.time()

def detect_and_aggregate():
    global agg_buffer, last_flush
    while True:
        if state["frame"] is None:
            time.sleep(0.02); continue
        frame = state["frame"].copy()

        # inference - ultralytics returns a Results object or list depending on version
        try:
            res = yolo(frame, imgsz=640, conf=CONF)[0]   # newer API
        except Exception:
            # try older API fallback
            results = yolo(frame)
            res = results[0]

        boxes = []
        classes = []
        confs = []
        # different ultralytics versions expose boxes differently
        if hasattr(res, "boxes") and len(res.boxes):
            for b in res.boxes:
                try:
                    xyxy = b.xyxy[0].cpu().numpy() if hasattr(b, "xyxy") else b.xyxy.cpu().numpy()
                    x1,y1,x2,y2 = map(int, xyxy[:4])
                    boxes.append((x1,y1,x2,y2))
                    cls = int(b.cls.cpu().numpy()[0]) if hasattr(b, "cls") else int(b.cls)
                    classes.append(cls)
                    confs.append(float(b.conf.cpu().numpy()[0]) if hasattr(b, "conf") else 0.0)
                except Exception:
                    pass
        else:
            # fallback: some results have .boxes.xyxy and .boxes.cls arrays
            try:
                xy = res.boxes.xyxy.cpu().numpy()
                cls_arr = res.boxes.cls.cpu().numpy()
                for i,xy_i in enumerate(xy):
                    x1,y1,x2,y2 = map(int, xy_i[:4])
                    boxes.append((x1,y1,x2,y2))
                    classes.append(int(cls_arr[i]))
                    confs.append(float(xy_i[4]) if xy_i.shape[0] > 4 else 0.0)
            except Exception:
                pass

        vis = frame.copy()
        centers = []
        # draw
        for (box, cls, conf) in zip(boxes, classes, confs):
            x1,y1,x2,y2 = box
            label = f"{cls}:{conf:.2f}"
            cv2.rectangle(vis, (x1,y1), (x2,y2), (0,255,0), 2)
            cx, cy = (x1+x2)//2, (y1+y2)//2
            centers.append((cx, cy, cls))
            cv2.circle(vis, (cx,cy), 3, (255,0,0), -1)
            cv2.putText(vis, f"{conf:.2f}", (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        # count per lane
        lane_counts = {k:0 for k in LANE_POLYGONS.keys()}
        for (cx,cy,cls) in centers:
            if cls in VEHICLE_COCO_IDS:
                for lane_name, poly in LANE_POLYGONS.items():
                    inside = cv2.pointPolygonTest(np.array(poly, np.int32), (cx,cy), False)
                    if inside >= 0:
                        lane_counts[lane_name] += 1

        # aggregate into buffer
        with agg_lock:
            agg_buffer.append(lane_counts)

        # flush every AGG_SECONDS
        if time.time() - last_flush >= AGG_SECONDS:
            with agg_lock:
                total = {k:0 for k in LANE_POLYGONS.keys()}
                for rec in agg_buffer:
                    for k,v in rec.items():
                        total[k] += v
                agg_buffer = []
            last_flush = time.time()
            t = time.strftime("%Y%m%d_%H%M%S")
            fname = os.path.join(OUTDIR, f"counts_{t}.json")
            with open(fname, "w") as f:
                json.dump({"time": t, "counts": total}, f)
            print("[AGG] wrote", fname, total)

        # overlay polygons and text
        for lane_name, poly in LANE_POLYGONS.items():
            pts = np.array(poly, np.int32)
            cv2.polylines(vis, [pts], True, (0,200,0), 2)
            cv2.putText(vis, f"{lane_name}:{lane_counts[lane_name]}", tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

        cv2.imshow("CARLA YOLO", vis)
        if cv2.waitKey(max(1, int(1000/FPS))) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

det_thread = threading.Thread(target=detect_and_aggregate, daemon=True)
det_thread.start()

# ----------------- naive traffic light controller (demo) -----------------
TL_THRESHOLD = 8   # aggregated vehicles count threshold to consider congested
def control_loop():
    tls = world.get_actors().filter("traffic.traffic_light*")
    if not tls:
        print("[CTRL] No traffic lights found in world.")
        return
    tl = tls[0]
    print("[CTRL] controlling TL actor id:", tl.id)
    while True:
        # read latest aggregated file
        files = sorted([f for f in os.listdir(OUTDIR) if f.startswith("counts_")])
        if files:
            with open(os.path.join(OUTDIR, files[-1]), "r") as f:
                js = json.load(f)
            counts = js.get("counts", {})
            congested = [k for k,v in counts.items() if v >= TL_THRESHOLD]
            if congested:
                try:
                    tl.set_state(carla.TrafficLightState.Green)
                    # set green longer (this is demo; real control requires setting timings/program)
                    print("[CTRL] congested lanes:", congested, "-> TL set GREEN")
                except Exception as e:
                    print("[CTRL] tl.set_state failed:", e)
            else:
                try:
                    tl.set_state(carla.TrafficLightState.Red)
                except:
                    pass
        time.sleep(AGG_SECONDS)

ctrl_thread = threading.Thread(target=control_loop, daemon=True)
ctrl_thread.start()

print("[INFO] Running. Press 'q' in the CARLA YOLO window to stop.")
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    pass

# cleanup
camera.stop()
camera.destroy()
print("Exiting.")
