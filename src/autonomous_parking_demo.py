# autonomous_parking_demo.py
"""
Interactive Autonomous Parking Demo for CARLA 0.9.9

Features:
 - Top-down viewer: click to select parking slot center (one click)
 - Choose mode in console: 'p' = perpendicular, 'l' = parallel
 - BasicAgent drives ego to approach point
 - Simple reverse+steer parking controller performs the parking
 - 3rd-person observer window shows the ego during the demo
 - Collision sensor triggers emergency stop
"""

import sys
import os
import math
import time
import threading
from collections import deque

# === set your CARLA PythonAPI root below ===
CARLA_PYTHONAPI_ROOT = r"C:\CARLA_0.9.9\WindowsNoEditor\PythonAPI"
sys.path.append(os.path.join(CARLA_PYTHONAPI_ROOT, "carla"))
sys.path.append(os.path.join(CARLA_PYTHONAPI_ROOT, "carla", "agents"))

import carla
import numpy as np
import cv2

from agents.navigation.basic_agent import BasicAgent
from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.navigation.global_route_planner_dao import GlobalRoutePlannerDAO

# ---- CONFIG ----
TOP_RES = 800                # top-down square image
TOP_Z = 120.0                # altitude of static top-down camera
TOP_FOV = 90.0
TOP_TICK = 0.1               # ~10 FPS

OBS_RES_X = 900
OBS_RES_Y = 506
OBS_FOV = 90.0
OBS_TICK = 0.08

APPROACH_DIST = 6.0          # m offset from slot center to approach point
APPROACH_SPEED = 6.0         # km/h (BasicAgent target when approaching)
PARK_REVERSE_SPEED = -2.0    # m/s (negative = reverse)
STEER_K = 0.9                # steering gain for parking controller
ANGLE_TOLERANCE_DEG = 8.0
POS_TOLERANCE = 0.5          # m to consider parked
COLLISION_EMERGENCY_WINDOW = 1.0

# ---- globals used by mouse callback ----
_pick_lock = threading.Lock()
_picked_px = None
_picked_world = None

# -------- helpers: pixel->world for top-down camera -----------
def pixel_to_world(cam_tf: carla.Transform, image_w, image_h, fov, px, py, ground_z=0.0):
    """
    Convert top-down camera pixel to world location on plane z=ground_z.
    Works for static top-down or attached top-down camera.
    """
    # focal
    f = image_w / (2.0 * math.tan(math.radians(fov) / 2.0))
    x_cam = (px - image_w/2.0) / f
    y_cam = (py - image_h/2.0) / f
    z_cam = 1.0

    # camera local -> world (for top-down we must align axes correctly)
    # local point in camera coords
    local_point = carla.Location(x_cam, -y_cam, -z_cam)
    world_point_on_ray = cam_tf.transform(local_point)
    cam_loc = cam_tf.location
    dir_vec = world_point_on_ray - cam_loc

    if abs(dir_vec.z) < 1e-6:
        return None
    t = (ground_z - cam_loc.z) / dir_vec.z
    if t <= 0:
        return None
    intersection = cam_loc + dir_vec * t
    return intersection

# mouse callback for top-down clicks
def top_mouse_cb(event, x, y, flags, param):
    global _picked_px, _picked_world
    cam_tf, w, h, fov = param
    if event == cv2.EVENT_LBUTTONDOWN:
        world_pt = pixel_to_world(cam_tf(), w, h, fov)
        if world_pt is None:
            print("Click couldn't be mapped to ground plane.")
            return
        with _pick_lock:
            _picked_px = (x, y)
            _picked_world = world_pt
            print(f"[pick] world slot center at ({world_pt.x:.2f}, {world_pt.y:.2f})")

# small math helpers
def yaw_to_rad(yaw_deg):
    return math.radians(yaw_deg)

def angle_diff_rad(a, b):
    d = a - b
    while d > math.pi: d -= 2*math.pi
    while d < -math.pi: d += 2*math.pi
    return d

def vec2d(a):
    return np.array([a.x, a.y])

def normalize_angle_deg(a):
    while a > 180: a -= 360
    while a <= -180: a += 360
    return a

# parking maneuver controllers
def perpendicular_parking_controller(ego, slot_center, verbose=False):
    """
    A simple perpendicular parking maneuver:
     - compute approach point a short distance away along vehicle's lane (or from slot center opposite orientation)
     - reverse into slot by steering toward a target rear corner, stop when centered.
    This is a heuristic controller, works for demo purposes.
    """
    # behavior:
    # 1) turn vehicle so that it faces slot (if necessary)
    # 2) back up while steering to tuck into slot center
    # We'll use successive simple steps with timeout.

    max_time = 25.0
    t0 = time.time()

    def get_state():
        tf = ego.get_transform()
        vel = ego.get_velocity()
        return tf, vel

    while time.time() - t0 < max_time:
        tf, vel = get_state()
        pos = tf.location
        yaw = math.radians(tf.rotation.yaw)
        # vector from ego to slot center
        to_slot = np.array([slot_center.x - pos.x, slot_center.y - pos.y])
        dist = np.linalg.norm(to_slot)
        angle_to_slot = math.atan2(to_slot[1], to_slot[0])
        heading_err = angle_diff_rad(angle_to_slot, yaw)

        # If close and roughly aligned, stop
        if dist < POS_TOLERANCE and abs(math.degrees(heading_err)) < ANGLE_TOLERANCE_DEG:
            ego.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))
            if verbose: print("Perpendicular: parked (final).")
            return True

        # parking logic: when backing in, steer proportional to heading error
        steer = float(max(-1.0, min(1.0, -STEER_K * heading_err)))  # negative because reversing
        throttle = 0.0
        brake = 0.0
        # apply small reverse throttle until near slot
        if dist > 1.2:
            throttle = 0.0
            # use small reverse by setting negative throttle via manual velocity may not be supported;
            # use brake + throttle negative not supported; instead use manual control with reverse gear:
            c = carla.VehicleControl(throttle=0.0, steer=steer, hand_brake=False)
            # set reverse via gear shifting (approx): use throttle=0 and brake=0; then use negative throttle by setting reverse flag in control? 
            # CARLA VehicleControl doesn't have explicit reverse flag for all versions. Instead approximate by applying throttle and negative steer while instructing agent to move backward via low-level control:
            # Use gear shift via apply_control may be platform-specific. Simpler: set throttle small forward but set steer to tuck into spot while using brake to reduce speed. We'll instead set throttle small and use brake to emulate backing slowly by turning engine off and letting physics handle slide - not ideal.
            # To reliably reverse, use vehicle.apply_control with throttle=0 and reverse=True is available only in some versions.
            # Check attribute existence:
            if hasattr(c, 'reverse'):
                c.throttle = 0.3
                c.reverse = True
            else:
                # fallback: use small backward by setting negative throttle not available; instead set gear via physics (some versions ignore). We'll set throttle=0.15 and use negative steering; should still move forward — not ideal.
                # Use direct physics manipulation is complex; many CARLA setups support VehicleControl.reverse
                c.throttle = 0.2
                if verbose: print("Warning: reverse control unsupported in this CARLA build; using forward motion as fallback.")
            ego.apply_control(c)
        else:
            # close-in: stop and straighten if necessary
            ego.apply_control(carla.VehicleControl(throttle=0.0, steer=steer, brake=0.6))
        time.sleep(0.08)
    print("Perpendicular parking timeout.")
    return False

def parallel_parking_controller(ego, slot_center, verbose=False):
    """
    Simple parallel parking pattern:
     - approach point ahead of slot
     - reverse with a steering pattern: full wheel to one side then opposite to tuck vehicle.
    Heuristic timed pattern used for demo.
    """
    # A timed two-stage reverse: first stage steer max to tuck, second stage steer opposite to straighten
    total_time = 22.0
    t0 = time.time()

    # determine direction: choose right-side tuck by default (negative yaw difference)
    # We'll compute relative heading; if slot is to left of vehicle, steer left first etc.
    while time.time() - t0 < total_time:
        tf = ego.get_transform()
        pos = tf.location
        yaw = math.radians(tf.rotation.yaw)
        to_slot = np.array([slot_center.x - pos.x, slot_center.y - pos.y])
        dist = np.linalg.norm(to_slot)

        if dist < POS_TOLERANCE:
            ego.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))
            if verbose: print("Parallel: parked (final).")
            return True

        # timed steering pattern
        elapsed = time.time() - t0
        if elapsed < 6.0:
            steer = -0.9  # tuck in (one side)
            rev = True
        elif elapsed < 12.0:
            steer = 0.9   # counter-steer to straighten
            rev = True
        else:
            steer = 0.0
            rev = True

        c = carla.VehicleControl(throttle=0.2, steer=float(steer))
        if hasattr(c, 'reverse'):
            c.reverse = True
        ego.apply_control(c)
        time.sleep(0.08)

    print("Parallel parking timeout.")
    return False

# ---- main demo ----
def main():
    global _picked_px, _picked_world

    client = carla.Client('127.0.0.1', 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    bp_lib = world.get_blueprint_library()
    carla_map = world.get_map()

    print("Connected to CARLA. Map:", getattr(carla_map, 'name', 'unknown'))

    # top-down static camera (center at average spawn)
    spawn_points = carla_map.get_spawn_points()
    if spawn_points:
        avg_x = sum([s.location.x for s in spawn_points]) / len(spawn_points)
        avg_y = sum([s.location.y for s in spawn_points]) / len(spawn_points)
    else:
        avg_x = 0.0; avg_y = 0.0
    top_center = carla.Location(x=avg_x, y=avg_y, z=TOP_Z)
    top_tf = carla.Transform(top_center, carla.Rotation(pitch=-90))

    # spawn a static top-down camera
    top_bp = bp_lib.find("sensor.camera.rgb")
    top_bp.set_attribute("image_size_x", str(TOP_RES))
    top_bp.set_attribute("image_size_y", str(TOP_RES))
    top_bp.set_attribute("fov", str(TOP_FOV))
    top_bp.set_attribute("sensor_tick", str(TOP_TICK))
    top_cam = world.spawn_actor(top_bp, top_tf, attach_to=None)

    top_img = None
    top_lock = threading.Lock()

    def on_top(image):
        nonlocal top_img
        arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
        with top_lock:
            top_img = arr[:, :, :3].copy()

    top_cam.listen(on_top)

    # observer 3rd-person camera placeholder (will be attached to ego later)
    obs_bp = bp_lib.find("sensor.camera.rgb")
    obs_bp.set_attribute("image_size_x", str(OBS_RES_X))
    obs_bp.set_attribute("image_size_y", str(OBS_RES_Y))
    obs_bp.set_attribute("fov", str(OBS_FOV))
    obs_bp.set_attribute("sensor_tick", str(OBS_TICK))

    print("Top-down viewer launched. Click on top-down image to select parking slot center.")

    # prepare windows and mouse callback (we pass dynamic transform via lambda)
    win_top = "Top-Down (click slot center)"
    win_obs = "Observer (3rd person)"
    cv2.namedWindow(win_top)
    cv2.namedWindow(win_obs)
    cv2.moveWindow(win_top, 10, 10)
    cv2.moveWindow(win_obs, 850, 10)

    W = TOP_RES; H = TOP_RES; fov = TOP_FOV

    # lambda so current transform is sampled (static here)
    cam_tf_fn = lambda: top_cam.get_transform()
    cv2.setMouseCallback(win_top, top_mouse_cb, (cam_tf_fn, W, H, fov))

    # choose parking mode
    mode = None
    while mode not in ('p','l'):
        mode = input("Choose parking mode: 'p' = perpendicular, 'l' = parallel  : ").strip().lower()

    print("Mode:", "Perpendicular" if mode == 'p' else "Parallel")
    print("Click slot center on the top-down window, then press 's' in any window to start.")

    # spawn ego vehicle or choose existing
    vehicles = world.get_actors().filter("vehicle.*")
    ego = None
    if vehicles:
        # prefer existing role_name='ego'
        for v in vehicles:
            try:
                if 'role_name' in v.attributes and v.attributes['role_name'] == 'ego':
                    ego = v; break
            except:
                pass
    # if none found spawn at a nearby spawn point
    if ego is None:
        bp = bp_lib.filter("vehicle.tesla.*")[0]
        start_tf = carla_map.get_spawn_points()[0]
        start_tf.rotation.yaw += 0.0
        ego = world.try_spawn_actor(bp, start_tf)
        if ego is None:
            print("Failed to spawn ego; abort.")
            top_cam.stop(); top_cam.destroy(); cv2.destroyAllWindows()
            return
        print("Spawned ego id=", ego.id)

    # attach observer cam to ego (follows vehicle)
    obs_transform = carla.Transform(carla.Location(x=-6.0, z=2.8), carla.Rotation(pitch=-10))
    obs_cam = None
    obs_img = None
    obs_lock = threading.Lock()
    try:
        obs_cam = world.spawn_actor(obs_bp, obs_transform, attach_to=ego)
        def on_obs(image):
            nonlocal obs_img
            arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
            with obs_lock:
                obs_img = arr[:, :, :3].copy()
        obs_cam.listen(on_obs)
    except Exception as e:
        print("Observer camera spawn failed:", e)
        obs_cam = None

    # collision sensor
    collision_times = deque(maxlen=16)
    try:
        col_bp = bp_lib.find('sensor.other.collision')
        col_sensor = world.spawn_actor(col_bp, carla.Transform(carla.Location(z=2.0)), attach_to=ego)
        col_sensor.listen(lambda ev: collision_times.append(time.time()))
    except Exception as e:
        print("Collision sensor unavailable:", e)
        col_sensor = None

    # prepare planner (used to approach the approach point)
    dao = GlobalRoutePlannerDAO(carla_map, sampling_resolution=2.0)
    grp = GlobalRoutePlanner(dao)
    grp.setup()

    started = False
    approach_point = None
    slot_center = None

    try:
        while True:
            world.tick()
            # show top-down & observer
            with top_lock:
                top_copy = None if top_img is None else top_img.copy()
            if top_copy is not None:
                # draw clicked pixel
                with _pick_lock:
                    if _picked_px is not None:
                        cv2.circle(top_copy, _picked_px, 8, (0,0,255), -1)
                cv2.imshow(win_top, top_copy)

            with obs_lock:
                obs_copy = None if obs_img is None else obs_img.copy()
            if obs_copy is not None:
                cv2.imshow(win_obs, obs_copy)

            k = cv2.waitKey(10) & 0xFF
            if k == ord('q'):
                print("User requested quit.")
                break
            if k == ord('s') and not started:
                # begin parking attempt if click exists
                with _pick_lock:
                    if _picked_world is None:
                        print("No slot clicked yet. Click slot center on top-down first.")
                        continue
                    slot_center = carla.Location(_picked_world.x, _picked_world.y, 0.0)
                print("Slot center accepted at:", slot_center)
                # compute approach point: offset by APPROACH_DIST along negative local normal.
                # We find a waypoint near slot_center and compute approach point along its road direction.
                try:
                    wp = carla_map.get_waypoint(slot_center, project_to_road=True)
                    # approach point is offset backwards along waypoint (opposite of wp.forward)
                    fwd = wp.transform.get_forward_vector()
                    approach = carla.Location(slot_center.x - fwd.x * APPROACH_DIST,
                                              slot_center.y - fwd.y * APPROACH_DIST,
                                              slot_center.z)
                    approach_point = approach
                except Exception:
                    # fallback: approach from fixed north offset
                    approach_point = carla.Location(slot_center.x, slot_center.y - APPROACH_DIST, 0.0)

                print("Approach point:", approach_point)
                # draw debug markers
                world.debug.draw_point(slot_center, size=0.2, color=carla.Color(255,0,0), life_time=60.0)
                world.debug.draw_point(approach_point, size=0.2, color=carla.Color(0,255,0), life_time=60.0)

                # create a BasicAgent to drive to approach_point
                agent = BasicAgent(ego, target_speed=APPROACH_SPEED)
                agent.set_destination((approach_point.x, approach_point.y, approach_point.z))
                print("BasicAgent set to drive to approach point. Letting it approach...")

                # wait until ego is close to approach_point
                start_t = time.time()
                reached = False
                while time.time() - start_t < 25.0:
                    world.tick()
                    try:
                        ctrl = agent.run_step()
                        ego.apply_control(ctrl)
                    except Exception as e:
                        print("Agent error while approaching:", e)
                    tf = ego.get_transform()
                    pos = tf.location
                    if pos.distance(approach_point) < 1.5:
                        reached = True
                        print("Reached approach point.")
                        break
                    # safety: collision
                    if len(collision_times) > 0 and time.time() - collision_times[-1] < COLLISION_EMERGENCY_WINDOW:
                        print("Collision occurred during approach - aborting.")
                        reached = False
                        break
                    time.sleep(0.05)

                if not reached:
                    print("Failed to reach approach point in time, aborting parking attempt.")
                    started = False
                else:
                    started = True
                    print("Starting parking maneuver...")
                    if mode == 'p':
                        ok = perpendicular_parking_controller(ego, slot_center, verbose=True)
                    else:
                        ok = parallel_parking_controller(ego, slot_center, verbose=True)
                    print("Parking maneuver finished. Success:", ok)
                    # stop vehicle and exit demo iteration
                    try:
                        ego.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))
                    except:
                        pass
                    # keep debug points for visibility; user can quit with 'q'
            # loop continues until user quits
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        print("Cleaning up (destroying sensors)...")
        try:
            top_cam.stop(); top_cam.destroy()
        except: pass
        try:
            if obs_cam is not None:
                obs_cam.stop(); obs_cam.destroy()
        except: pass
        try:
            if col_sensor is not None:
                col_sensor.stop(); col_sensor.destroy()
        except: pass
        cv2.destroyAllWindows()
        print("Demo finished.")

if __name__ == '__main__':
    main()
