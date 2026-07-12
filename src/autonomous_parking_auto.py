# autonomous_parking_auto.py  (updated to be more robust / avoid hangs)
"""
Automatic & interactive parking demo.

Improvements:
 - Explicitly manage synchronous mode (set at start, restore on exit).
 - Reduced top camera resolution/sensor tick to avoid heavy frame load.
 - More robust handling for destroyed ego, agent errors and approach waypoint fallback.
 - Debug draw lifetime set to 60s and cleared at end of each attempt.
 - Clear, informative console logging.
"""
import sys, os, math, time, threading
from collections import deque
import json

CARLA_PYTHONAPI_ROOT = r"C:\CARLA_0.9.9\WindowsNoEditor\PythonAPI"
sys.path.append(os.path.join(CARLA_PYTHONAPI_ROOT, "carla"))
sys.path.append(os.path.join(CARLA_PYTHONAPI_ROOT, "carla", "agents"))

import carla
import numpy as np
import cv2

from agents.navigation.basic_agent import BasicAgent
from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.navigation.global_route_planner_dao import GlobalRoutePlannerDAO

# === CONFIG ===
TOP_RES = 600           # reduced from 800 to reduce load
TOP_Z = 120.0
TOP_FOV = 90.0
TOP_TICK = 0.12         # non-zero tick (less frequent than world.tick)

OBS_RES_X = 900
OBS_RES_Y = 506
OBS_FOV = 90.0
OBS_TICK = 0.08

APPROACH_DIST = 6.0
APPROACH_SPEED = 6.0    # km/h for approach
PARK_REVERSE_SPEED = 0.18
STEER_K = 0.9
ANGLE_TOLERANCE_DEG = 8.0
POS_TOLERANCE = 0.6
COLLISION_EMERGENCY_WINDOW = 1.0

APPROACH_TIMEOUT = 40.0   # seconds
PARK_TIMEOUT = 28.0

DRAW_LIFETIME = 60.0      # reduced to 60 seconds

SCAN_RADIUS_FREE = 4.0
SCAN_FILTER_DIST = 8.0

OVERLAY_POS = (10, 28)
OVERLAY_COLOR = (255, 255, 255)
OVERLAY_FONT = cv2.FONT_HERSHEY_SIMPLEX
OVERLAY_SCALE = 0.6
OVERLAY_THICK = 1

SLOTS_JSON = os.path.join("data", "parking_slots_rect.json")

_pick_lock = threading.Lock()
_picked_px = None
_picked_world = None

# ---------- helpers ----------
def pixel_to_world(cam_tf: carla.Transform, image_w, image_h, fov, px, py, ground_z=0.0):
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

def top_mouse_cb(event, x, y, flags, param):
    global _picked_px, _picked_world
    cam_tf_fn, w, h, fov = param
    if event == cv2.EVENT_LBUTTONDOWN:
        try:
            cam_tf = cam_tf_fn()
            world_pt = pixel_to_world(cam_tf, w, h, fov, x, y)
            if world_pt is None:
                print("Click couldn't be mapped.")
                return
            with _pick_lock:
                _picked_px = (x, y)
                _picked_world = world_pt
                print(f"[pick] slot center at ({world_pt.x:.2f}, {world_pt.y:.2f})")
        except Exception as e:
            print("Mouse callback error:", e)

def angle_diff_rad(a, b):
    d = a - b
    while d > math.pi: d -= 2*math.pi
    while d < -math.pi: d += 2*math.pi
    return d

def draw_overlay(img, lines):
    h = 20 + 22 * len(lines)
    cv2.rectangle(img, (5,5), (300, 10+h), (0,0,0), -1)
    y = 25
    for line in lines:
        cv2.putText(img, line, (OVERLAY_POS[0], y), OVERLAY_FONT, OVERLAY_SCALE, OVERLAY_COLOR, OVERLAY_THICK, cv2.LINE_AA)
        y += 22

def is_actor_alive(actor, world):
    try:
        if actor is None:
            return False
        return world.get_actor(actor.id) is not None
    except Exception:
        return False

# ---------- parking primitives ----------
def apply_reverse_control(ego, throttle_mag, steer):
    ctrl = carla.VehicleControl()
    ctrl.steer = float(max(-1.0, min(1.0, steer)))
    if hasattr(ctrl, 'reverse'):
        ctrl.throttle = float(max(0.0, min(1.0, throttle_mag)))
        try:
            ctrl.reverse = True
        except:
            pass
        try:
            ego.apply_control(ctrl)
        except Exception:
            pass
    else:
        ctrl.throttle = float(max(0.0, min(1.0, throttle_mag)))
        try:
            ego.apply_control(ctrl)
        except Exception:
            pass

def perpendicular_parking(ego, slot_center, status_callback=None, world=None):
    t0 = time.time()
    while time.time() - t0 < PARK_TIMEOUT:
        if not is_actor_alive(ego, world):
            if status_callback: status_callback("Ego destroyed during parking -> abort")
            return False
        try:
            tf = ego.get_transform()
        except Exception:
            if status_callback: status_callback("Ego transform error -> abort")
            return False
        pos = tf.location
        yaw = math.radians(tf.rotation.yaw)
        to_slot = np.array([slot_center.x - pos.x, slot_center.y - pos.y])
        dist = np.linalg.norm(to_slot)
        angle_to_slot = math.atan2(to_slot[1], to_slot[0])
        heading_err = angle_diff_rad(angle_to_slot, yaw)
        if status_callback:
            status_callback(f"Reversing -> dist {dist:.2f}m  ang_err {math.degrees(heading_err):.1f}deg")
        if dist < POS_TOLERANCE and abs(math.degrees(heading_err)) < ANGLE_TOLERANCE_DEG:
            try:
                ego.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))
            except:
                pass
            if status_callback:
                status_callback("Parked (perpendicular)")
            return True
        steer = -STEER_K * heading_err
        steer = float(max(-1.0, min(1.0, steer)))
        apply_reverse_control(ego, PARK_REVERSE_SPEED, steer)
        time.sleep(0.06)
    if status_callback: status_callback("Perpendicular parking TIMEOUT")
    return False

def parallel_parking(ego, slot_center, status_callback=None, world=None):
    t0 = time.time()
    while time.time() - t0 < PARK_TIMEOUT:
        if not is_actor_alive(ego, world):
            if status_callback: status_callback("Ego destroyed during parking -> abort")
            return False
        try:
            tf = ego.get_transform()
            pos = tf.location
            to_slot = np.array([slot_center.x - pos.x, slot_center.y - pos.y])
            dist = np.linalg.norm(to_slot)
        except Exception:
            return False
        if status_callback:
            status_callback(f"Parallel reversing -> {dist:.2f}m")
        if dist < POS_TOLERANCE:
            try:
                ego.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))
            except:
                pass
            if status_callback:
                status_callback("Parked (parallel)")
            return True
        elapsed = time.time() - t0
        if elapsed < 5.5:
            steer = -0.95
        elif elapsed < 11.5:
            steer = 0.85
        else:
            steer = 0.0
        apply_reverse_control(ego, PARK_REVERSE_SPEED, steer)
        time.sleep(0.07)
    if status_callback: status_callback("Parallel parking TIMEOUT")
    return False

def find_candidate_slots_from_spawn_points(world, carla_map, existing_vehicles, radius_free=SCAN_RADIUS_FREE):
    spawn_points = carla_map.get_spawn_points()
    candidates = []
    for sp in spawn_points:
        loc = sp.location
        occupied = False
        for v in existing_vehicles:
            try:
                d = v.get_location().distance(loc)
                if d < radius_free:
                    occupied = True
                    break
            except:
                continue
        if not occupied:
            candidates.append(loc)
    return candidates

# ---------- robust spawn/attach helpers ----------
def safe_destroy(actor):
    try:
        if actor is not None:
            actor.destroy()
    except Exception:
        pass

def spawn_ego_and_sensors(world, bp_lib, carla_map):
    spawn_points = carla_map.get_spawn_points()
    if not spawn_points:
        return None, None, None, None, None
    sp = spawn_points[0]
    bp = bp_lib.filter("vehicle.tesla.*")[0]
    try:
        bp.set_attribute("role_name", "ego")
    except:
        pass
    ego = world.try_spawn_actor(bp, sp)
    if ego is None:
        # try a few other spawn points
        for sp_try in spawn_points[:8]:
            ego = world.try_spawn_actor(bp, sp_try)
            if ego is not None:
                break
    if ego is None:
        return None, None, None, None, None

    # observer camera
    obs_cam = None
    obs_img = None
    try:
        obs_bp = bp_lib.find("sensor.camera.rgb")
        obs_bp.set_attribute("image_size_x", str(OBS_RES_X))
        obs_bp.set_attribute("image_size_y", str(OBS_RES_Y))
        obs_bp.set_attribute("fov", str(OBS_FOV))
        obs_bp.set_attribute("sensor_tick", str(OBS_TICK))
        obs_transform = carla.Transform(carla.Location(x=-6.0, z=2.8), carla.Rotation(pitch=-10))
        obs_cam = world.spawn_actor(obs_bp, obs_transform, attach_to=ego)
        def on_obs(image):
            nonlocal obs_img
            arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
            obs_img = arr[:, :, :3].copy()
        obs_cam.listen(on_obs)
    except Exception:
        obs_cam = None
        obs_img = None

    # collision sensor
    col_sensor = None
    collision_times = deque(maxlen=16)
    try:
        col_bp = bp_lib.find('sensor.other.collision')
        col_sensor = world.spawn_actor(col_bp, carla.Transform(carla.Location(z=2.0)), attach_to=ego)
        col_sensor.listen(lambda ev: collision_times.append(time.time()))
    except Exception:
        col_sensor = None
        collision_times = deque(maxlen=16)

    # ensure autopilot OFF
    try:
        ego.set_autopilot(False)
    except:
        pass

    return ego, obs_cam, collision_times, obs_img, col_sensor

# ---------- MAIN ----------
def main():
    global _picked_px, _picked_world
    client = carla.Client('127.0.0.1', 2000)
    client.set_timeout(10.0)

    # Save & set synchronous mode explicitly to avoid tick mismatches
    original_settings = None
    try:
        original_settings = client.get_world().get_settings()
    except Exception:
        original_settings = None

    try:
        settings = carla.WorldSettings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        client.get_world().apply_settings(settings)
        print("[SYNC] Enabled synchronous mode (dt=0.05s).")
    except Exception as e:
        print("[SYNC] Could not set synchronous mode:", e)

    world = client.get_world()
    carla_map = world.get_map()
    bp_lib = world.get_blueprint_library()

    print("Connected to CARLA:", getattr(carla_map, 'name', 'unknown'))

    spawn_points = carla_map.get_spawn_points()
    if spawn_points:
        avg_x = sum([s.location.x for s in spawn_points]) / len(spawn_points)
        avg_y = sum([s.location.y for s in spawn_points]) / len(spawn_points)
    else:
        avg_x = 0.0; avg_y = 0.0

    top_center = carla.Location(x=avg_x, y=avg_y, z=TOP_Z)
    top_tf = carla.Transform(top_center, carla.Rotation(pitch=-90))
    top_bp = bp_lib.find("sensor.camera.rgb")
    top_bp.set_attribute("image_size_x", str(TOP_RES))
    top_bp.set_attribute("image_size_y", str(TOP_RES))
    top_bp.set_attribute("fov", str(TOP_FOV))
    top_bp.set_attribute("sensor_tick", str(TOP_TICK))

    try:
        top_cam = world.spawn_actor(top_bp, top_tf, attach_to=None)
    except Exception as e:
        print("Top cam spawn failed:", e)
        top_cam = None

    top_img = None
    top_lock = threading.Lock()
    def on_top(image):
        nonlocal top_img
        arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
        with top_lock:
            top_img = arr[:, :, :3].copy()
    if top_cam is not None:
        try:
            top_cam.listen(on_top)
        except Exception as e:
            print("top_cam.listen failed:", e)

    obs_bp = bp_lib.find("sensor.camera.rgb")
    obs_bp.set_attribute("image_size_x", str(OBS_RES_X))
    obs_bp.set_attribute("image_size_y", str(OBS_RES_Y))
    obs_bp.set_attribute("fov", str(OBS_FOV))
    obs_bp.set_attribute("sensor_tick", str(OBS_TICK))

    win_top = "Top-Down (click slot center)"
    win_obs = "Observer (press q to quit)"
    cv2.namedWindow(win_top)
    cv2.namedWindow(win_obs)
    cv2.moveWindow(win_top, 10, 10)
    cv2.moveWindow(win_obs, 850, 10)

    W = TOP_RES; H = TOP_RES; fov = TOP_FOV
    cam_tf_fn = lambda: top_cam.get_transform() if top_cam is not None else carla.Transform(carla.Location(0,0,TOP_Z), carla.Rotation(pitch=-90))
    cv2.setMouseCallback(win_top, top_mouse_cb, (cam_tf_fn, W, H, fov))

    # Load slots file if present
    slot_list = []
    if os.path.exists(SLOTS_JSON):
        try:
            with open(SLOTS_JSON, "r") as f:
                raw = json.load(f)
            for ent in raw:
                wc = ent.get("world_center")
                if wc and ("x" in wc and "y" in wc and "z" in wc):
                    slot_list.append(carla.Location(x=wc["x"], y=wc["y"], z=wc["z"]))
            print("Loaded slots from", SLOTS_JSON, "count=", len(slot_list))
        except Exception as e:
            print("Failed to load slots JSON:", e)

    mode = None
    while mode not in ('p','l','a'):
        mode = input("Choose parking mode: 'p' = perpendicular, 'l' = parallel, 'a' = automatic scanning : ").strip().lower()
    print("Mode:", mode)

    # try to reuse an actor with role_name 'ego'
    vehicles = world.get_actors().filter("vehicle.*")
    ego = None
    for v in vehicles:
        try:
            if 'role_name' in v.attributes and v.attributes['role_name'] == 'ego':
                ego = v; break
        except:
            pass

    obs_cam = None
    collision_times = deque(maxlen=16)
    col_sensor = None
    obs_img = None

    if not is_actor_alive(ego, world):
        print("No existing ego found -> spawning one.")
        resp = spawn_ego_and_sensors(world, bp_lib, carla_map)
        if resp is None:
            print("Failed to spawn ego. Exiting.")
            if top_cam is not None:
                try: top_cam.stop(); top_cam.destroy()
                except: pass
            cv2.destroyAllWindows()
            # restore settings
            try:
                if original_settings is not None: client.get_world().apply_settings(original_settings)
            except: pass
            return
        else:
            ego, obs_cam, collision_times, obs_img, col_sensor = resp
            print("Spawned ego id=", ego.id)

    print("Ego id=", ego.id)

    dao = GlobalRoutePlannerDAO(carla_map, sampling_resolution=2.0)
    grp = GlobalRoutePlanner(dao)
    grp.setup()

    scan_candidates = []
    attempted_slots = set()

    # If we have JSON slots and mode a: use them as candidates
    if mode == 'a' and slot_list:
        scan_candidates = slot_list.copy()
        print("AUTO mode: using saved slots (count=", len(scan_candidates), ")")

    status_text = "Idle"
    def status_cb(txt):
        nonlocal status_text
        status_text = txt

    start_parking = False
    interactive_slot = None

    try:
        while True:
            # use world.tick(); explicit sync ensures it returns
            try:
                world.tick()
            except Exception as e:
                # if a tick failed, log and try a short sleep then continue
                print("world.tick() error:", e)
                time.sleep(0.1)
                continue

            # draw top image
            with top_lock:
                top_copy = None if top_img is None else top_img.copy()
            if top_copy is not None:
                with _pick_lock:
                    if _picked_px is not None:
                        cv2.circle(top_copy, _picked_px, 8, (0,0,255), -1)
                cv2.imshow(win_top, top_copy)

            # observer
            obs_copy = None
            try:
                if obs_img is not None:
                    obs_copy = obs_img.copy()
            except Exception:
                obs_copy = None
            if obs_copy is not None:
                lines = [f"Mode: {'AUTO' if mode=='a' else ('Perp' if mode=='p' else 'Parallel')}",
                         f"Status: {status_text}"]
                draw_overlay(obs_copy, lines)
                cv2.imshow(win_obs, obs_copy)

            k = cv2.waitKey(10) & 0xFF
            if k == ord('q'):
                print("Quit requested.")
                break
            if k == ord('s'):
                with _pick_lock:
                    if _picked_world is not None:
                        interactive_slot = carla.Location(_picked_world.x, _picked_world.y, 0.0)
                        print("Interactive slot selected:", interactive_slot)
                        start_parking = True
                    else:
                        print("No slot clicked yet. Use the top-down window to click.")

            # auto selection behavior
            if mode == 'a' and not start_parking:
                if not scan_candidates:
                    # fallback to spawn-based candidates
                    vlist = world.get_actors().filter('vehicle.*')
                    scan_candidates = find_candidate_slots_from_spawn_points(world, carla_map, vlist)
                    time.sleep(0.2)
                    continue
                next_slot = None
                while scan_candidates:
                    cand = scan_candidates.pop(0)
                    key = (round(cand.x,2), round(cand.y,2))
                    if key in attempted_slots:
                        continue
                    attempted_slots.add(key)
                    next_slot = cand
                    break
                if next_slot is None:
                    status_cb("AUTO: no more candidates")
                    time.sleep(1.0)
                    continue
                interactive_slot = next_slot
                print("AUTO: attempting slot at", interactive_slot)
                start_parking = True

            # start parking attempt
            if start_parking and interactive_slot is not None:
                # if ego destroyed -> respawn
                if not is_actor_alive(ego, world):
                    print("Ego actor lost during attempt. Trying respawn...")
                    resp = spawn_ego_and_sensors(world, bp_lib, carla_map)
                    if resp is None:
                        print("Respawn failed; abort attempt.")
                        status_cb("Respawn failed")
                        start_parking = False
                        interactive_slot = None
                        continue
                    else:
                        ego, obs_cam, collision_times, obs_img, col_sensor = resp
                        print("Respawned ego id=", ego.id)
                        # small pause to let CARLA settle
                        time.sleep(0.2)

                # check recent collision
                if len(collision_times) > 0 and (time.time() - collision_times[-1]) < COLLISION_EMERGENCY_WINDOW:
                    print("Recent collision detected -> abort attempt.")
                    status_cb("Abort: recent collision")
                    start_parking = False
                    interactive_slot = None
                    try: world.debug.clear()
                    except: pass
                    continue

                # compute approach waypoint using map, with fallback
                approach = None
                try:
                    wp = carla_map.get_waypoint(interactive_slot, project_to_road=True)
                    fwd = wp.transform.get_forward_vector()
                    approach = carla.Location(interactive_slot.x - fwd.x * APPROACH_DIST,
                                              interactive_slot.y - fwd.y * APPROACH_DIST,
                                              interactive_slot.z)
                except Exception as e:
                    # fallback: simple offset behind slot
                    print("get_waypoint failed (fallback). Error:", e)
                    try:
                        approach = carla.Location(interactive_slot.x, interactive_slot.y - APPROACH_DIST, interactive_slot.z)
                    except:
                        approach = carla.Location(interactive_slot.x, interactive_slot.y, interactive_slot.z)

                # draw approach and slot markers (lifetime DRAW_LIFETIME)
                try:
                    world.debug.draw_point(interactive_slot, size=0.15, color=carla.Color(255,0,0), life_time=DRAW_LIFETIME)
                    world.debug.draw_point(approach, size=0.15, color=carla.Color(0,255,0), life_time=DRAW_LIFETIME)
                except Exception:
                    pass

                # approach with BasicAgent
                status_cb("Approach")
                agent = BasicAgent(ego, target_speed=APPROACH_SPEED)
                try:
                    agent.set_destination((approach.x, approach.y, approach.z))
                except Exception:
                    try:
                        agent.set_destination(approach)
                    except Exception as e:
                        print("Agent set_destination failed:", e)

                tstart = time.time()
                reached = False
                while time.time() - tstart < APPROACH_TIMEOUT:
                    try:
                        world.tick()
                    except Exception:
                        time.sleep(0.05)
                    # check ego alive
                    if not is_actor_alive(ego, world):
                        print("Ego destroyed during approach.")
                        status_cb("Ego destroyed during approach")
                        break
                    if len(collision_times) > 0 and (time.time() - collision_times[-1]) < COLLISION_EMERGENCY_WINDOW:
                        status_cb("Abort: collision during approach")
                        break
                    try:
                        ctrl = agent.run_step()
                        if ctrl is not None:
                            ego.apply_control(ctrl)
                    except Exception as e:
                        print("Agent run_step/approach error:", e)
                        break
                    try:
                        tf = ego.get_transform()
                        if tf.location.distance(approach) < 1.5:
                            reached = True
                            break
                    except Exception:
                        break
                    time.sleep(0.04)

                if not reached:
                    print("Failed to reach approach point. Aborting attempt.")
                    status_cb("Approach failed")
                    # clear drawings for this attempt
                    try: world.debug.clear()
                    except: pass
                    start_parking = False
                    interactive_slot = None
                    continue

                # perform parking
                if mode == 'p':
                    status_cb("Parking: perpendicular")
                    ok = perpendicular_parking(ego, interactive_slot, status_cb, world)
                else:
                    status_cb("Parking: parallel")
                    ok = parallel_parking(ego, interactive_slot, status_cb, world)

                if ok:
                    status_cb("Parked successfully")
                    print("Parking success at", interactive_slot)
                else:
                    status_cb("Parking failed")
                    print("Parking failed at", interactive_slot)

                # bring vehicle to full stop
                try:
                    ego.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))
                except:
                    pass

                # clear debug for this attempt
                try: world.debug.clear()
                except: pass

                if mode == 'a':
                    start_parking = False
                    interactive_slot = None
                    time.sleep(1.0)
                    continue
                else:
                    start_parking = False
                    interactive_slot = None
                    status_cb("Idle")
                    print("Interactive parking finished; waiting for user (press q to quit).")

            time.sleep(0.01)

    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        print("Cleaning up sensors & ego...")
        try:
            if top_cam is not None:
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
        try:
            if ego is not None and is_actor_alive(ego, world):
                print("Destroying ego-vehicle!")
                ego.destroy()
        except: pass
        try:
            world.debug.clear()
        except: pass
        cv2.destroyAllWindows()
        # restore original settings if possible
        try:
            if original_settings is not None:
                client.get_world().apply_settings(original_settings)
                print("[SYNC] Restored previous world settings.")
        except Exception as e:
            print("[SYNC] Could not restore settings:", e)
        print("Done. Exiting.")

if __name__ == '__main__':
    main()
