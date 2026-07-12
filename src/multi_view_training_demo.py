"""
multi_view_training_demo.py
- Spawns (or reuses) N vehicles
- Attaches an RGB camera to each vehicle
- Shows each camera stream in its own OpenCV window (or tiled)
- Applies a very simple control policy (autopilot or throttle towards waypoints)
- Prints simple metrics (speed, collisions) to console

Run:
    conda activate carla37
    cd "C:\AI Traffic\AI-Traffic-Optimization-System"
    python src\multi_view_training_demo.py
Make sure CARLA server (Unreal) is running and listening on localhost:2000.
"""

import carla, time, math, threading, sys
import numpy as np
import cv2
from collections import deque

# number of views (windows)
N_VIEWS = 2
WINDOW_PREFIX = "CARLA_VIEW_"

# camera settings
CAM_W = 640
CAM_H = 360
FPS = 10  # preview FPS (lower to reduce CPU)

# simple helper: speed magnitude
def speed_m_s(vel):
    return math.sqrt(vel.x*vel.x + vel.y*vel.y + vel.z*vel.z)

# overlay utility
def draw_overlay(img, text_lines):
    y = 18
    for line in text_lines:
        cv2.putText(img, line, (8,y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)
        y += 18
    return img

class CameraView:
    def __init__(self, world, vehicle, idx):
        self.world = world
        self.vehicle = vehicle
        self.idx = idx
        self.frame = None
        self.lock = threading.Lock()
        self.queue = deque(maxlen=1)

        bp = world.get_blueprint_library().find('sensor.camera.rgb')
        bp.set_attribute('image_size_x', str(CAM_W))
        bp.set_attribute('image_size_y', str(CAM_H))
        bp.set_attribute('fov', '90')
        bp.set_attribute('sensor_tick', str(1.0 / FPS))

        # attach camera a little above hood
        cam_transform = carla.Transform(carla.Location(x=1.5, z=2.0))
        self.sensor = world.spawn_actor(bp, cam_transform, attach_to=self.vehicle)
        self.sensor.listen(self._on_img)

    def _on_img(self, image):
        # convert to numpy
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((image.height, image.width, 4))
        frame = array[:, :, :3][:, :, ::-1]  # BGRA -> BGR
        with self.lock:
            self.frame = frame

    def get_frame(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def destroy(self):
        if self.sensor is not None:
            try:
                self.sensor.stop()
                self.sensor.destroy()
            except Exception:
                pass

def spawn_n_vehicles(client, world, n):
    bp_lib = world.get_blueprint_library()
    vehicle_bps = bp_lib.filter('vehicle.*')
    spawn_points = world.get_map().get_spawn_points()
    spawned = []
    if len(spawn_points) == 0:
        raise RuntimeError("No spawn points found in map")

    # pick random spawn points (safe) but ensure enough
    import random
    random.shuffle(spawn_points)
    for i in range(min(n, len(spawn_points))):
        bp = random.choice(vehicle_bps)
        try:
            veh = world.try_spawn_actor(bp, spawn_points[i])
            if veh:
                spawned.append(veh)
        except Exception:
            continue
    return spawned

def main():
    client = carla.Client('localhost', 2000)
    client.set_timeout(5.0)
    world = client.get_world()

    # ensure traffic manager is available (optional)
    tm = None
    try:
        tm = client.get_trafficmanager(8000)
    except Exception:
        tm = None

    # spawn or collect N vehicles
    print("Finding/creating vehicles...")
    actors = list(world.get_actors().filter('vehicle.*'))
    vehicles = []
    if len(actors) >= N_VIEWS:
        vehicles = actors[:N_VIEWS]
        print(f"Re-using {len(vehicles)} existing vehicles")
    else:
        need = N_VIEWS - len(actors)
        vehicles = actors.copy()
        spawned = spawn_n_vehicles(client, world, need)
        vehicles += spawned
        print(f"Spawned {len(spawned)} new vehicles, total used = {len(vehicles)}")

    # set autopilot (to get them moving) and optionally use TrafficManager
    for v in vehicles:
        try:
            v.set_autopilot(True, tm.get_port() if tm else None)
        except Exception:
            try:
                v.set_autopilot(True)
            except Exception:
                pass

    # attach camera views
    views = []
    for i, v in enumerate(vehicles[:N_VIEWS]):
        cv = CameraView(world, v, i)
        views.append(cv)
        time.sleep(0.2)
        print("Camera attached to vehicle id=", v.id)

    # run main loop showing windows
    try:
        last_print = time.time()
        while True:
            for i, (v, view) in enumerate(zip(vehicles, views)):
                frame = view.get_frame()
                if frame is None:
                    # blank frame while waiting
                    frame = 255 * np.ones((CAM_H, CAM_W, 3), dtype=np.uint8)
                    cv2.putText(frame, "Waiting for camera...", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                # overlay info: id, speed, location
                vel = v.get_velocity()
                s = speed_m_s(vel)
                loc = v.get_location()
                text = [
                    f"veh id: {v.id}   type: {v.type_id}",
                    f"speed: {s:.2f} m/s",
                    f"loc: {loc.x:.1f},{loc.y:.1f},{loc.z:.1f}"
                ]
                frame = draw_overlay(frame, text)
                wnd = WINDOW_PREFIX + str(i)
                cv2.imshow(wnd, frame)

            # one keypress to stop
            k = cv2.waitKey(int(1000 / FPS)) & 0xFF
            if k == ord('q'):
                print("User pressed q. Exiting.")
                break

            # periodic print
            if time.time() - last_print > 2.0:
                info = []
                for v in vehicles[:N_VIEWS]:
                    vel = v.get_velocity(); s = speed_m_s(vel)
                    info.append(f"id={v.id} speed={s:.2f}")
                print("  |  ".join(info))
                last_print = time.time()

    except KeyboardInterrupt:
        print("Keyboard interrupt")
    finally:
        print("Cleaning up cameras...")
        for v in views:
            v.destroy()
        cv2.destroyAllWindows()
        # do not destroy vehicles: leave them in world so the rest of your CARLA session is unchanged
        print("Done. Exiting.")

if __name__ == "__main__":
    main()
