# carla_camera_yolo_control_with_speed.py
# Adds actor->image projection matching and displays actor speed (m/s) on YOLO detections.
# Optionally triggers ANPR (EasyOCR) when speed > SPEED_LIMIT.
#
# Usage: conda activate carla37
#        python src/carla_camera_yolo_control_with_speed.py

import os, time, threading, json, math
import numpy as np
import cv2

try:
    from ultralytics import YOLO
except Exception as e:
    raise SystemExit("Install ultralytics in this environment: pip install ultralytics") from e

try:
    import carla
except Exception as e:
    raise SystemExit("CARLA import failed. Make sure CARLA server is running and python API installed in this env.") from e

# Optional ANPR
USE_ANPR = False   # set True to enable plate OCR (requires easyocr)
SPEED_LIMIT = 8.0  # m/s threshold to flag overspeeders (~28.8 km/h)

if USE_ANPR:
    import easyocr
    anpr_reader = easyocr.Reader(['en'], gpu=False)

# config
IMG_W, IMG_H = 1280, 720
FOV = 90.0
FPS = 8
CONF = 0.35
OUTDIR = "runs/carla_demo_speed"
os.makedirs(OUTDIR, exist_ok=True)

LANE_POLYGONS_FILE = "runs/lane_polygons.json"
if not os.path.exists(LANE_POLYGONS_FILE):
    raise SystemExit("Missing lane polygons: run lane_picker.py first.")
with open(LANE_POLYGONS_FILE, "r") as f:
    raw_polys = json.load(f)
LANE_POLYGONS = {f"lane_{i}": poly for i, poly in enumerate(raw_polys)}

# CARLA client + camera (same as before)
client = carla.Client("localhost", 2000)
client.set_timeout(10.0)
world = client.get_world()
bp_lib = world.get_blueprint_library()
cam_bp = bp_lib.find("sensor.camera.rgb")
cam_bp.set_attribute("image_size_x", str(IMG_W))
cam_bp.set_attribute("image_size_y", str(IMG_H))
cam_bp.set_attribute("fov", str(FOV))

cam_transform = carla.Transform(carla.Location(x=19.676, y=-132.130, z=55.329), carla.Rotation(pitch=-72.848, yaw=-178.339, roll=0.001))
camera = world.spawn_actor(cam_bp, cam_transform)
print("[INFO] Camera spawned")

state = {"frame": None, "idx": 0}
def cam_callback(image):
    arr = np.frombuffer(image.raw_data, dtype=np.uint8)
    arr = arr.reshape((image.height, image.width, 4))
    rgb = arr[:, :, :3][:, :, ::-1]
    state["frame"] = rgb
    state["idx"] = image.frame

camera.listen(lambda img: cam_callback(img))

# compute camera intrinsics
def get_intrinsic(img_w, img_h, fov_deg):
    fov_rad = math.radians(fov_deg)
    fx = img_w / (2.0 * math.tan(fov_rad / 2.0))
    fy = fx
    cx = img_w / 2.0
    cy = img_h / 2.0
    K = np.array([[fx, 0, cx],
                  [0, fy, cy],
                  [0,  0,  1]])
    return K

K = get_intrinsic(IMG_W, IMG_H, FOV)

# helper: transform world location to camera-image pixel
def world_to_image(location: carla.Location, cam_transform: carla.Transform, K):
    """
    Convert a world-space carla.Location to pixel coordinates in the camera image.

    CARLA 0.9.9 does NOT support Transform.get_matrix(), so we manually build the transform.
    """
    # --- camera extrinsic (world -> camera) matrix ---
    # camera translation
    cam_loc = cam_transform.location
    tx, ty, tz = cam_loc.x, cam_loc.y, cam_loc.z

    # camera rotation (degrees → radians)
    pitch = math.radians(cam_transform.rotation.pitch)
    yaw   = math.radians(cam_transform.rotation.yaw)
    roll  = math.radians(cam_transform.rotation.roll)

    # rotation matrices
    R_roll = np.array([
        [1, 0, 0],
        [0, math.cos(roll), -math.sin(roll)],
        [0, math.sin(roll),  math.cos(roll)]
    ])

    R_pitch = np.array([
        [ math.cos(pitch), 0, math.sin(pitch)],
        [0, 1, 0],
        [-math.sin(pitch), 0, math.cos(pitch)]
    ])

    R_yaw = np.array([
        [ math.cos(yaw), -math.sin(yaw), 0],
        [ math.sin(yaw),  math.cos(yaw), 0],
        [0, 0, 1]
    ])

    # CARLA uses these rotations applied in order: roll -> pitch -> yaw
    R = R_yaw.dot(R_pitch).dot(R_roll)

    # Build full extrinsic matrix world→camera (inverse of camera pose)
    # world_point_camera = R^T * (world_point - translation)
    world = np.array([location.x, location.y, location.z]) - np.array([tx, ty, tz])
    cam_point = R.T.dot(world)

    X, Y, Z = cam_point

    # must be in front of camera
    if Z <= 0.1:
        return None, None

    # --- project using intrinsics ---
    uv = K.dot(np.array([X, Y, Z]))
    u = uv[0] / uv[2]
    v = uv[1] / uv[2]

    # reject if out of screen
    if not (0 <= u < IMG_W and 0 <= v < IMG_H):
        return None, None

    return (int(u), int(v)), float(Z)


# load YOLO
print("[INFO] Loading YOLO model (yolov8n)...")
yolo = YOLO("yolov8n")

agg_lock = threading.Lock()
agg_buffer = []
last_flush = time.time()

def detect_loop():
    global last_flush, agg_buffer
    while True:
        if state["frame"] is None:
            time.sleep(0.01); continue
        frame = state["frame"].copy()
        res = yolo(frame, imgsz=640, conf=CONF)[0]
        boxes = []
        classes = []
        confs = []
        if hasattr(res, "boxes") and len(res.boxes):
            for b in res.boxes:
                try:
                    xy = b.xyxy[0].cpu().numpy()
                    x1,y1,x2,y2 = map(int, xy[:4])
                    boxes.append((x1,y1,x2,y2))
                    cls = int(b.cls[0].cpu().numpy()) if hasattr(b, "cls") else int(b.cls)
                    classes.append(cls)
                    confs.append(float(b.conf[0].cpu().numpy()) if hasattr(b, "conf") else 0.0)
                except Exception:
                    pass
        # prepare visualization
        vis = frame.copy()
        centers = []
        for (box, cls, conf) in zip(boxes, classes, confs):
            x1,y1,x2,y2 = box
            cx, cy = (x1+x2)//2, (y1+y2)//2
            centers.append((cx,cy,box,cls,conf))

        # get CARLA actors and project their positions
        actors = list(world.get_actors().filter("vehicle.*"))
        actor_projections = {}
        for a in actors:
            loc = a.get_location()
            imgpt, depth = world_to_image(loc, cam_transform, K)
            if imgpt is None:
                continue
            actor_projections[a.id] = {"u": imgpt[0], "v": imgpt[1], "depth": depth, "actor": a}

        # match each detection to nearest projected actor (within pixel threshold)
        det_matches = []  # tuples (box, cls, conf, matched_actor or None, speed_m_s)
        for (cx,cy,box,cls,conf) in centers:
            matched = None
            min_dist = 1e9
            for aid, info in actor_projections.items():
                du = cx - info["u"]
                dv = cy - info["v"]
                d = math.hypot(du, dv)
                if d < min_dist:
                    min_dist = d
                    matched = info
            # threshold (pixels)
            if matched and min_dist < 80:
                actor = matched["actor"]
                vel = actor.get_velocity()
                speed = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
                det_matches.append((box, cls, conf, actor, speed))
            else:
                det_matches.append((box, cls, conf, None, 0.0))

        lane_counts = {k:0 for k in LANE_POLYGONS.keys()}
        for (box,cls,conf,actor,speed) in det_matches:
            x1,y1,x2,y2 = box
            cx,cy = (x1+x2)//2,(y1+y2)//2
            if cls in {2,3,5,7,1,4,6}:
                for lane_name, poly in LANE_POLYGONS.items():
                    if cv2.pointPolygonTest(np.array(poly, np.int32), (cx,cy), False) >= 0:
                        lane_counts[lane_name] += 1

        # aggregate into buffer
        with agg_lock:
            agg_buffer.append(lane_counts)
        if time.time() - last_flush >= 5.0:
            with agg_lock:
                total = {k:0 for k in LANE_POLYGONS.keys()}
                for rec in agg_buffer:
                    for k,v in rec.items():
                        total[k] += v
                agg_buffer = []
            last_flush = time.time()
            t = time.strftime("%Y%m%d_%H%M%S")
            with open(os.path.join(OUTDIR, f"counts_{t}.json"), "w") as f:
                json.dump({"time": t, "counts": total}, f)
            print("[AGG] wrote counts", total)

        # visualize detections + speed overlay + overspeed mark
        for (box, cls, conf, actor, speed) in det_matches:
            x1,y1,x2,y2 = box
            color = (0,255,0)
            label = f"{cls}:{conf:.2f}"
            if actor:
                label = f"{actor.id} {speed:.1f} m/s"
                if speed > SPEED_LIMIT:
                    color = (0,0,255)
                    # optionally run ANPR if enabled
                    if USE_ANPR:
                        crop = frame[max(0,y1):min(IMG_H,y2), max(0,x1):min(IMG_W,x2)]
                        if crop.size != 0:
                            try:
                                res = anpr_reader.readtext(crop)
                                if res:
                                    txt = " ".join([r[1] for r in res])
                                    print("ANPR:", actor.id, txt)
                            except Exception as e:
                                print("ANPR error:", e)
            cv2.rectangle(vis, (x1,y1), (x2,y2), color, 2)
            cv2.putText(vis, label, (x1, max(0,y1-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # overlay lanes
        for lane_name, poly in LANE_POLYGONS.items():
            pts = np.array(poly, np.int32)
            cv2.polylines(vis, [pts], True, (0,200,0), 2)
            cv2.putText(vis, f"{lane_name}:{lane_counts[lane_name]}", tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

        cv2.imshow("CARLA YOLO SPEED", vis)
        if cv2.waitKey(max(1,int(1000/FPS))) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

det_thread = threading.Thread(target=detect_loop, daemon=True)
det_thread.start()

print("[INFO] Running. Press q in the window to stop.")
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    pass

camera.stop()
camera.destroy()
print("Exiting.")
