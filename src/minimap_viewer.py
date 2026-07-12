# src/minimap_viewer.py
import sys, os, time, threading
import numpy as np
import cv2
import math

CARLA_ROOT = r"C:\CARLA_0.9.9\WindowsNoEditor\PythonAPI"
sys.path.append(os.path.join(CARLA_ROOT, "carla"))
import carla

# CONFIG
SIZE = 300                # square frame size before mask (final circle diameter)
FOV = 90
SENSOR_TICK = 0.1         # 10 FPS
ALTITUDE = 80.0           # top-down height
WINDOW_NAME = "MINIMAP (drag over CARLA)"

def circle_mask(img):
    h,w = img.shape[:2]
    mask = np.zeros((h,w), dtype=np.uint8)
    cv2.circle(mask, (w//2,h//2), min(w,h)//2, 255, -1)
    # apply alpha-like border
    out = cv2.bitwise_and(img, img, mask=mask)
    # put slight translucent background for outside circle
    bg = np.full_like(img, 30)
    inv = cv2.bitwise_not(mask)
    bg = cv2.bitwise_and(bg, bg, mask=inv)
    out = out + bg
    return out

def world_to_img(world_loc, top_transform, pixels_per_meter, centre_xy):
    # world_loc: carla.Location
    dx = world_loc.x - top_transform.location.x
    dy = world_loc.y - top_transform.location.y
    # CARLA map coords -> image coords (y axis down)
    px = int(centre_xy + dx * pixels_per_meter)
    py = int(centre_xy - dy * pixels_per_meter)
    return px, py

def main(attach_to_ego=False, follow_ego=False, route_waypoints=None, pois=None):
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    bp_lib = world.get_blueprint_library()

    top_bp = bp_lib.find("sensor.camera.rgb")
    top_bp.set_attribute("image_size_x", str(SIZE))
    top_bp.set_attribute("image_size_y", str(SIZE))
    top_bp.set_attribute("fov", str(FOV))
    top_bp.set_attribute("sensor_tick", str(SENSOR_TICK))

    # choose center: map center or ego location
    if attach_to_ego:
        vehicles = world.get_actors().filter("vehicle.*")
        if len(vehicles) == 0:
            print("No vehicles found to attach. Exiting.")
            return
        ego = vehicles[0]
        center_loc = ego.get_location()
        top_tf = carla.Transform(carla.Location(center_loc.x, center_loc.y, ALTITUDE), carla.Rotation(pitch=-90))
        cam = world.spawn_actor(top_bp, top_tf, attach_to=ego)
    else:
        # static centered about map spawn average
        sps = world.get_map().get_spawn_points()
        if sps:
            avgx = sum([s.location.x for s in sps]) / len(sps)
            avgy = sum([s.location.y for s in sps]) / len(sps)
        else:
            avgx, avgy = 0.0, 0.0
        top_tf = carla.Transform(carla.Location(avgx, avgy, ALTITUDE), carla.Rotation(pitch=-90))
        cam = world.spawn_actor(top_bp, top_tf, attach_to=None)

    frame = None
    lock = threading.Lock()

    def on_img(image):
        nonlocal frame
        arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))[:, :, :3]
        with lock:
            frame = arr.copy()

    cam.listen(on_img)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, SIZE, SIZE)

    pixels_per_meter = SIZE / (ALTITUDE * 0.6)  # heuristic scale; tweak for zoom

    try:
        while True:
            # optionally recompute center if static->follow_ego True
            if follow_ego and attach_to_ego:
                try:
                    top_tf = cam.get_transform()
                except:
                    pass

            with lock:
                f = None if frame is None else frame.copy()
            if f is not None:
                # annotate ego + route + POIs
                img = f.copy()
                h,w = img.shape[:2]
                center = w//2
                # draw route waypoints if provided (list of carla.Waypoint tuples)
                if route_waypoints:
                    for wp,_ in route_waypoints:
                        px,py = world_to_img(wp.transform.location, top_tf, pixels_per_meter, center)
                        if 0 <= px < w and 0 <= py < h:
                            cv2.circle(img, (px,py), 2, (0,255,0), -1)
                # draw POIs (list of (label, carla.Location))
                if pois:
                    for lbl, loc in pois:
                        px,py = world_to_img(loc, top_tf, pixels_per_meter, center)
                        if 0 <= px < w and 0 <= py < h:
                            cv2.circle(img, (px,py), 5, (0,0,255), -1)
                            cv2.putText(img, lbl, (px+6,py-6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

                # draw ego center marker
                cv2.circle(img, (center, center), 6, (255,255,255), -1)
                # mask to circle
                circ = circle_mask(img)
                cv2.imshow(WINDOW_NAME, circ)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            cam.stop(); cam.destroy()
        except: pass
        cv2.destroyAllWindows()

if __name__ == "__main__":
    # run static minimap (not attached), you can pass attach_to_ego=True to attach
    main(attach_to_ego=False, follow_ego=False)
