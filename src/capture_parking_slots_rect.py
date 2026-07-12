# src/capture_parking_slots_rect.py
"""
Rectangle-based parking slot capture tool (Town05-proof).

Steps:
1) Left-click 4 corners of a parking slot (in order around the rectangle).
2) Press 's' → saves:
     - 4 pixel corners
     - pixel center
     - world center (stable mapping using waypoint fallback)
     - slot orientation
     - cropped image
     -> saved to data/parking_slots_rect.json

3) Press 'r' to reset corner selection.
4) Press 'q' to quit.
"""

import os, sys, json, time, math
CARLA_PYTHONAPI_ROOT = r"C:\CARLA_0.9.9\WindowsNoEditor\PythonAPI"
sys.path.append(os.path.join(CARLA_PYTHONAPI_ROOT, "carla"))
import carla
import numpy as np
import cv2

OUT_JSON = "data/parking_slots_rect.json"
OUT_DIR = "data/slot_rect_images"
os.makedirs("data", exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

TOP_RES = 1200
TOP_Z = 120
TOP_FOV = 90

corners = []       # pixel corners
last_image = None  # top-down image frame


# -----------------------------
# Pixel → World mapping helper
# -----------------------------
def pixel_to_world(cam_tf, img_w, img_h, fov, px, py, fallback_wp=True):
    f = img_w / (2 * math.tan(math.radians(fov)/2))
    x_cam = (px - img_w/2) / f
    y_cam = (py - img_h/2) / f
    z_cam = 1.0

    local_pt = carla.Location(x_cam, -y_cam, -z_cam)
    world_pt_on_ray = cam_tf.transform(local_pt)
    cam_loc = cam_tf.location

    d = world_pt_on_ray - cam_loc
    if abs(d.z) < 1e-6:
        return None

    t = (0 - cam_loc.z) / d.z
    if t <= 0:
        return None

    return cam_loc + d * t


# -----------------------------
# Mouse click callback
# -----------------------------
def mouse_cb(event, x, y, flags, param):
    global corners
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(corners) < 4:
            corners.append((x, y))
            print(f"Corner {len(corners)}/4: {x},{y}")
        else:
            print("Already 4 corners selected. Press 'r' to reset.")


# -----------------------------
# Compute center of rectangle
# -----------------------------
def compute_center(corner_list):
    xs = [p[0] for p in corner_list]
    ys = [p[1] for p in corner_list]
    return (int(sum(xs)/4), int(sum(ys)/4))


# -----------------------------
# Determine orientation
# -----------------------------
def compute_orientation(corner_list):
    pts = np.array(corner_list, dtype=float)
    max_d = -1
    best_pair = (pts[0], pts[1])

    for i in range(4):
        for j in range(i+1, 4):
            d = np.linalg.norm(pts[i] - pts[j])
            if d > max_d:
                max_d = d
                best_pair = (pts[i], pts[j])

    v = best_pair[1] - best_pair[0]
    ang = math.atan2(v[1], v[0])
    return float(ang)


# -----------------------------
# Save slot JSON + image
# -----------------------------
def save_slot(label, corners, world_center, pixel_center, orientation, crop_img):
    entry = {
        "label": label,
        "corners_px": corners,
        "pixel_center": {"x": pixel_center[0], "y": pixel_center[1]},
        "world_center": {
            "x": world_center.x,
            "y": world_center.y,
            "z": world_center.z
        },
        "orientation_rad": orientation,
        "image": f"{label}.png"
    }

    # Load old
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, "r") as f:
            data = json.load(f)
    else:
        data = []

    data.append(entry)

    with open(OUT_JSON, "w") as f:
        json.dump(data, f, indent=2)

    cv2.imwrite(os.path.join(OUT_DIR, f"{label}.png"), crop_img)

    print(f"[SAVED] Slot '{label}' recorded.")


# -----------------------------
# MAIN LOOP
# -----------------------------
def main():
    global last_image, corners

    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(10.0)
    world = client.get_world()

    print("Connected:", world.get_map().name)

    bp_lib = world.get_blueprint_library()
    bp = bp_lib.find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(TOP_RES))
    bp.set_attribute("image_size_y", str(TOP_RES))
    bp.set_attribute("fov", str(TOP_FOV))

    sp = world.get_map().get_spawn_points()
    avg_x = sum(s.location.x for s in sp) / len(sp)
    avg_y = sum(s.location.y for s in sp) / len(sp)

    cam_tf = carla.Transform(
        carla.Location(x=avg_x, y=avg_y, z=TOP_Z),
        carla.Rotation(pitch=-90)
    )

    cam = world.spawn_actor(bp, cam_tf)

    def on_img(image):
        global last_image
        arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
        last_image = arr[:, :, :3].copy()

    cam.listen(on_img)

    WIN = "Parking Slot Capture (4 corners)"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 900, 900)
    cv2.setMouseCallback(WIN, mouse_cb)

    print("\nControls:")
    print(" • Left-click 4 corners of a parking slot")
    print(" • Press 's' to save")
    print(" • Press 'r' to reset")
    print(" • Press 'q' to quit\n")

    try:
        while True:
            world.tick()

            if last_image is None:
                continue

            img = last_image.copy()

            # Draw selection
            for p in corners:
                cv2.circle(img, p, 6, (0,0,255), -1)

            if len(corners) == 4:
                cv2.polylines(img, [np.array(corners)], True, (0,255,0), 2)
                center = compute_center(corners)
                cv2.circle(img, center, 6, (255,0,0), -1)

            cv2.imshow(WIN, img)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

            if key == ord('r'):
                corners = []
                print("Corners reset.")

            if key == ord('s') and len(corners) == 4:
                center_px = compute_center(corners)
                cam_tf_now = cam.get_transform()

                world_pt = pixel_to_world(
                    cam_tf_now, TOP_RES, TOP_RES, TOP_FOV,
                    center_px[0], center_px[1]
                )

                if world_pt is None:
                    wp = world.get_map().get_waypoint(
                        cam_tf_now.location,
                        project_to_road=True
                    )
                    world_pt = wp.transform.location

                orientation = compute_orientation(corners)

                # Crop slot image
                xs = [p[0] for p in corners]
                ys = [p[1] for p in corners]
                x0, x1 = min(xs), max(xs)
                y0, y1 = min(ys), max(ys)
                crop = last_image[y0:y1, x0:x1].copy()

                label = input("Label (example: slot_A1): ").strip()
                if not label:
                    print("Invalid label.")
                    continue

                save_slot(label, corners, world_pt, center_px, orientation, crop)
                corners = []

    finally:
        try:
            cam.stop(); cam.destroy()
        except:
            pass
        cv2.destroyAllWindows()
        print("Done.")


if __name__ == "__main__":
    main()
