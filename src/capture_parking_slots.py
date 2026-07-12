# src/capture_parking_slots.py
"""
Interactive top-down parking slot capture tool.

- Launches a top-down camera (like autonomous_parking_auto).
- Left-click to mark a slot center (red dot).
- Press 's' to save the slot (writes JSON + cropped PNG).
- Press 'q' to exit.
"""
import os, sys, time, json, math
CARLA_PYTHONAPI_ROOT = r"C:\CARLA_0.9.9\WindowsNoEditor\PythonAPI"
sys.path.append(os.path.join(CARLA_PYTHONAPI_ROOT, "carla"))
import carla
import numpy as np
import cv2

OUT_JSON = os.path.join("data", "parking_slots.json")
OUT_IMG_DIR = os.path.join("data", "slots")
os.makedirs(OUT_IMG_DIR, exist_ok=True)
os.makedirs("data", exist_ok=True)

TOP_RES = 1200
TOP_Z = 120.0
TOP_FOV = 90.0
TOP_TICK = 0.05

picked_px = None
picked_world = None

def pixel_to_world(cam_tf: carla.Transform, image_w, image_h, fov, px, py, ground_z=0.0):
    # similar mapping used earlier
    f = image_w / (2.0 * math.tan(math.radians(fov) / 2.0))
    x_cam = (px - image_w/2.0) / f
    y_cam = (py - image_h/2.0) / f
    z_cam = 1.0
    local_point = carla.Location(x_cam, -y_cam, -z_cam)
    world_point_on_ray = cam_tf.transform(local_point)
    cam_loc = cam_tf.location
    dir_vec = world_point_on_ray - cam_loc
    if abs(dir_vec.z) < 1e-6:
        return None
    t = (ground_z - cam_loc.z) / dir_vec.z
    if t <= 0:
        return None
    return cam_loc + dir_vec * t

def mouse_cb(event, x, y, flags, param):
    global picked_px, picked_world
    cam_tf_fn, w, h, fov, world_obj = param
    if event == cv2.EVENT_LBUTTONDOWN:
        cam_tf = cam_tf_fn()
        # try mapping pixel to ground Z via nearby waypoint if possible
        # default ground_z = 0.0 (will be corrected below)
        world_pt = pixel_to_world(cam_tf, w, h, fov, x, y, ground_z=0.0)
        # If we can refine using map waypoint, do so
        try:
            wp = world_obj.get_map().get_waypoint(world_pt, project_to_road=True)
            ground_z = wp.transform.location.z
            world_pt2 = pixel_to_world(cam_tf, w, h, fov, x, y, ground_z=ground_z)
            if world_pt2 is not None:
                world_pt = world_pt2
        except Exception:
            pass
        if world_pt is None:
            print("Click couldn't be mapped to world. Try different point.")
            return
        picked_px = (int(x), int(y))
        picked_world = (world_pt.x, world_pt.y, world_pt.z)
        print(f"Picked pixel {picked_px} -> world {picked_world}")

def load_existing():
    if not os.path.exists(OUT_JSON):
        return []
    with open(OUT_JSON, "r") as f:
        try:
            return json.load(f)
        except:
            return []

def save_slot(label, px, world_coord, crop_img):
    entries = load_existing()
    entry = {"label": label,
             "pixel": {"x": int(px[0]), "y": int(px[1])},
             "world": {"x": float(world_coord[0]), "y": float(world_coord[1]), "z": float(world_coord[2])},
             "image": f"{label}.png"}
    entries.append(entry)
    with open(OUT_JSON, "w") as f:
        json.dump(entries, f, indent=2)
    outpath = os.path.join(OUT_IMG_DIR, f"{label}.png")
    cv2.imwrite(outpath, crop_img)
    print("Saved slot:", label, "->", outpath)

def main():
    global picked_px, picked_world
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    print("Connected to CARLA:", world.get_map().name)

    bp_lib = world.get_blueprint_library()
    top_bp = bp_lib.find("sensor.camera.rgb")
    top_bp.set_attribute("image_size_x", str(TOP_RES))
    top_bp.set_attribute("image_size_y", str(TOP_RES))
    top_bp.set_attribute("fov", str(TOP_FOV))
    try:
        top_bp.set_attribute("sensor_tick", "0")
    except:
        top_bp.set_attribute("sensor_tick", str(TOP_TICK))

    # place top camera roughly above map center
    spawn_points = world.get_map().get_spawn_points()
    if spawn_points:
        avg_x = sum(s.location.x for s in spawn_points) / len(spawn_points)
        avg_y = sum(s.location.y for s in spawn_points) / len(spawn_points)
    else:
        avg_x = 0; avg_y = 0
    top_tf = carla.Transform(carla.Location(x=avg_x, y=avg_y, z=TOP_Z), carla.Rotation(pitch=-90))
    cam = world.spawn_actor(top_bp, top_tf, attach_to=None)

    top_img = None
    def on_top(image):
        nonlocal top_img
        arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
        top_img = arr[:, :, :3].copy()
    cam.listen(on_top)

    win = "Top-Down Parking Capture (click to pick, s=save, q=quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 900, 900)
    cam_tf_fn = lambda: cam.get_transform()
    cv2.setMouseCallback(win, mouse_cb, (cam_tf_fn, TOP_RES, TOP_RES, TOP_FOV, world))

    print("Instructions: left-click a parking bay center. Press 's' to save (you'll be asked a label). Press 'q' to quit.")
    try:
        while True:
            world.tick()
            frame = None if top_img is None else top_img.copy()
            if frame is None:
                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    break
                continue
            # draw picked point
            if picked_px is not None:
                cv2.circle(frame, picked_px, 8, (0,0,255), -1)
                # draw a crop box preview (100x100)
                x,y = picked_px
                s = 80
                x0 = max(0, x-s); y0 = max(0, y-s); x1 = min(frame.shape[1]-1, x+s); y1 = min(frame.shape[0]-1, y+s)
                cv2.rectangle(frame, (x0,y0), (x1,y1), (0,255,0), 2)

            cv2.imshow(win, frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
            if k == ord('s'):
                if picked_px is None or picked_world is None:
                    print("No pick to save. Click first.")
                    continue
                label = input("Enter label for this slot (eg carpark_1): ").strip()
                if not label:
                    print("Empty label, aborted.")
                    continue
                # crop image around px
                x,y = picked_px
                s = 80
                x0 = max(0, x-s); y0 = max(0, y-s); x1 = min(frame.shape[1]-1, x+s); y1 = min(frame.shape[0]-1, y+s)
                crop = frame[y0:y1, x0:x1].copy()
                save_slot(label, picked_px, picked_world, crop)
                # reset pick
                picked_px = None
                picked_world = None
                time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            cam.stop(); cam.destroy()
        except:
            pass
        cv2.destroyAllWindows()
        print("Done.")

if __name__ == "__main__":
    main()
