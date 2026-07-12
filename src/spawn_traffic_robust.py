# spawn_traffic_robust.py  (ENHANCED VERSION WITH CAMERA VIEWER)
# Spawns traffic + selects one demo vehicle + attaches camera viewer.
# Option A: DO NOT move the UE4 spectator, so the main CARLA window remains free for you to roam.

import carla, random, time, sys
import cv2
import numpy as np
import threading

NUM_VEHICLES = 100        
TM_PORT = 8000
MAX_ATTEMPTS = 6         

# Camera settings
CAM_W = 800
CAM_H = 450
CAM_FOV = 90
CAM_TICK = 0.08    # ~12 FPS

def is_four_wheeler(bp):
    if bp.has_attribute('number_of_wheels'):
        try:
            return int(bp.get_attribute('number_of_wheels')) >= 4
        except:
            return True
    return True

def main():
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)

    print("\nConnecting to CARLA server...")
    world = client.get_world()
    print("Connected. Map =", world.get_map().name)

    bp_lib = world.get_blueprint_library()
    vehicle_bps = [b for b in bp_lib.filter('vehicle.*') if is_four_wheeler(b)]
    spawn_points = world.get_map().get_spawn_points()

    if not vehicle_bps or not spawn_points:
        print("ERROR: Missing vehicle BPs or spawn points.")
        return
    
    random.shuffle(spawn_points)

    # Traffic Manager
    try:
        tm = client.get_trafficmanager(TM_PORT)
        tm.set_global_distance_to_leading_vehicle(2.0)
    except Exception:
        tm = None
        print("Warning: Traffic Manager not available on port", TM_PORT)

    print("\nSpawning vehicles...")
    spawned = []
    attempts = 0
    sp_index = 0

    while len(spawned) < NUM_VEHICLES and attempts < (len(spawn_points) * MAX_ATTEMPTS):
        sp = spawn_points[sp_index % len(spawn_points)]
        sp_index += 1
        attempts += 1

        yaw = sp.rotation.yaw + random.uniform(-10, 10)
        spawn_tf = carla.Transform(sp.location, carla.Rotation(yaw=yaw))

        bp = random.choice(vehicle_bps)

        try:
            v = world.try_spawn_actor(bp, spawn_tf)
            if v is None:
                continue

            # Traffic manager autopilot (best-effort)
            try:
                if tm is not None:
                    # API may vary: try a couple
                    if hasattr(tm, "vehicle_percentage_speed_difference"):
                        tm.vehicle_percentage_speed_difference(v, random.randint(-20, 10))
                    elif hasattr(tm, "set_percentage_speed_difference"):
                        tm.set_percentage_speed_difference(v, random.randint(-20, 10))
                # do not force lane change aggressively - use TM defaults
                try:
                    tm.force_lane_change(v, False)
                except:
                    pass
            except Exception:
                pass

            v.set_autopilot(True)
            spawned.append(v)

            print("Spawned:", v.type_id, "ID =", v.id)

        except Exception:
            # ignore spawn errors (occupied, physics)
            continue

    print(f"\nRequested {NUM_VEHICLES}, spawned {len(spawned)} vehicles.")
    if len(spawned) == 0:
        return

    # -------------------------------------------------------------
    # PICK DEMO VEHICLE (first in list)
    # -------------------------------------------------------------
    demo_vehicle = spawned[0]
    print(f"\nDemo vehicle selected: {demo_vehicle.type_id} (ID={demo_vehicle.id})")

    # Give it a bright color if possible
    try:
        if "color" in demo_vehicle.attributes:
            demo_vehicle.set_attribute("color", "255,0,0")  # attempt to set red
    except Exception:
        pass

    # -------------------------------------------------------------
    # ATTACH CAMERA SENSOR TO DEMO VEHICLE
    # -------------------------------------------------------------
    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", str(CAM_W))
    cam_bp.set_attribute("image_size_y", str(CAM_H))
    cam_bp.set_attribute("fov", str(CAM_FOV))
    cam_bp.set_attribute("sensor_tick", str(CAM_TICK))

    cam_transform = carla.Transform(
        carla.Location(x=-6.0, z=3.0),
        carla.Rotation(pitch=-10)
    )

    print("Attaching camera...")
    camera = world.spawn_actor(cam_bp, cam_transform, attach_to=demo_vehicle)

    frame_lock = threading.Lock()
    latest_frame = None

    def _on_cam(image):
        nonlocal latest_frame
        arr = np.frombuffer(image.raw_data, dtype=np.uint8)
        arr = arr.reshape((image.height, image.width, 4))
        rgb = arr[:, :, :3]
        with frame_lock:
            latest_frame = rgb.copy()

    camera.listen(_on_cam)

    # -------------------------------------------------------------
    # NOTE: Option A behaviour:
    # DO NOT change/move the UE4 spectator in this script.
    # This leaves the main CARLA window free for you to control / free-roam.
    # The demo camera is shown in a separate OpenCV window only.
    # -------------------------------------------------------------
    print("\nSpectator will NOT be moved by this script (main window remains free).")

    # -------------------------------------------------------------
    # DISPLAY WINDOW LOOP
    # -------------------------------------------------------------
    win = "Demo Vehicle Viewer (press Q to quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, CAM_W, CAM_H)

    print("\nViewer running. Press Q to quit.")
    print("Traffic continues running.\n")

    try:
        while True:
            # use world.tick() so this plays well with sync/async server modes
            world.tick()

            # Do NOT update spectator - leave it for manual control
            # (This is the key change for Option A. If you want follower later, reintroduce set_transform.)

            # Show camera frame
            with frame_lock:
                frame = None if latest_frame is None else latest_frame.copy()
            if frame is not None:
                cv2.imshow(win, frame)

            # handle keypresses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                print("Exiting viewer...")
                break

    except KeyboardInterrupt:
        print("Stopped by user.")

    finally:
        print("Cleaning up...")
        try:
            camera.stop()
            camera.destroy()
        except Exception:
            pass
        cv2.destroyAllWindows()
        print("Done.")

if __name__ == "__main__":
    main()
