# route_navigation_demo_safe_tm.py
"""
Safe multi-stop route demo using CARLA BasicAgent + light safety wrapper + TrafficManager enforcement.

- Forces BasicAgent (no BehaviorAgent)
- Cone-based obstacle detection (no raycasts)
- Collision sensor + proximity braking
- Uses Traffic Manager (best-effort) to make NPCs follow lights/lanes
- Ego also respects nearby RED traffic lights (distance-gated)
- Separate observer window (OpenCV) so main UE4 window remains free
- Route debug lines remain until program ends, then cleared
"""

import sys
import os
import threading
import time
import math

# === Edit this path if your CARLA PythonAPI is elsewhere ===
CARLA_PYTHONAPI_ROOT = r"C:\CARLA_0.9.9\WindowsNoEditor\PythonAPI"

sys.path.append(os.path.join(CARLA_PYTHONAPI_ROOT, "carla"))
sys.path.append(os.path.join(CARLA_PYTHONAPI_ROOT, "carla", "agents"))

import carla
import numpy as np
import cv2

from agents.navigation.basic_agent import BasicAgent
from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.navigation.global_route_planner_dao import GlobalRoutePlannerDAO

# ---------------- CONFIG ----------------
NUM_PRESETS = 10
ROUTE_DEBUG_LIFETIME = 86400.0     # route visible while program runs
OBSERVER_RES_X = 900
OBSERVER_RES_Y = 506
OBSERVER_FOV = 90.0
OBSERVER_TICK = 0.08               # ~12 FPS
AGENT_TARGET_SPEED = 18            # km/h (safe default)
RENDER_EVERY = 2                   # update CV window every N ticks

# Safety params (cone-based)
SAFE_CONE_ANGLE_DEG = 50.0         # cone angle for "in-front" checks
SAFE_DISTANCE_LONG = 14.0          # start soft-slowing
SAFE_DISTANCE_NEAR = 6.0           # hard brake threshold
PEDESTRIAN_SAFE_DIST = 8.0         # m
COLLISION_EMERGENCY_WINDOW = 1.0   # seconds after collision to emergency brake

# Traffic Manager settings
TM_PORT = 8000                     # change if you use a different TM port
TM_SAFE_DISTANCE = 2.5
TM_SPEED_DIFF = 10.0               # percent speed difference
TM_IGNORE_LIGHTS_PERCENT = 0       # ensure NPCs do not ignore lights

# Ego traffic-light stop parameters
TL_STOP_DIST = 10.0                # meters from light to start slowing/stopping
TL_STOP_BRAKE_NEAR = 0.8
TL_STOP_BRAKE_FAR = 0.35
# -------------------------------------

def make_location_presets(carla_map):
    spawn_points = carla_map.get_spawn_points()
    presets = {}
    for i in range(min(NUM_PRESETS, len(spawn_points))):
        presets[f"Loc_{i}"] = spawn_points[i]
    return presets

def print_locations(presets):
    print("\nAvailable locations:")
    for idx, (name, tf) in enumerate(presets.items()):
        loc = tf.location
        print(f"  [{idx}] {name}  ->  (x={loc.x:.1f}, y={loc.y:.1f})")
    print()

def choose_multi_locations(presets):
    """User inputs indices e.g. '1 3 8' (at least two)."""
    names = list(presets.keys())
    while True:
        s = input("Enter indices in visit order (e.g. '1 3 8'): ").strip()
        parts = s.split()
        if len(parts) < 2:
            print("Please enter at least TWO indices (start and final).")
            continue
        try:
            indices = [int(p) for p in parts]
        except ValueError:
            print("Please enter only integers separated by spaces.")
            continue
        ok = True
        for idx in indices:
            if idx < 0 or idx >= len(names):
                print(f"Index {idx} is out of range, try again.")
                ok = False
                break
        if not ok:
            continue
        ordered = []
        for idx in indices:
            ordered.append((names[idx], presets[names[idx]]))
        return ordered

def draw_full_route(world, route):
    dbg = world.debug
    last_loc = None
    for wp, _ in route:
        loc = wp.transform.location
        dbg.draw_point(loc, size=0.12, color=carla.Color(0,255,0), life_time=ROUTE_DEBUG_LIFETIME)
        if last_loc is not None:
            dbg.draw_line(last_loc, loc, thickness=0.1, color=carla.Color(0,255,0), life_time=ROUTE_DEBUG_LIFETIME)
        last_loc = loc

# ---------- helpers ----------
def forward_vector(transform):
    return transform.get_forward_vector()

def in_front_cone(ego_loc, ego_fwd, other_loc, cone_angle_deg):
    dx = other_loc.x - ego_loc.x
    dy = other_loc.y - ego_loc.y
    vec = np.array([dx, dy, 0.0])
    fwd = np.array([ego_fwd.x, ego_fwd.y, 0.0])
    if np.linalg.norm(vec) < 1e-6 or np.linalg.norm(fwd) < 1e-6:
        return False
    vecn = vec / np.linalg.norm(vec)
    fwdn = fwd / np.linalg.norm(fwd)
    dot = np.dot(vecn, fwdn)
    dot = max(-1.0, min(1.0, dot))
    angle = math.degrees(math.acos(dot))
    return angle <= cone_angle_deg

# ---------- main ----------
def main():
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    carla_map = world.get_map()
    bp_lib = world.get_blueprint_library()

    print("Connected to CARLA")
    try:
        print(f"Loaded map: {carla_map.name}")
    except:
        pass

    # --- Traffic Manager setup (best-effort) ---
    tm = None
    try:
        tm = client.get_trafficmanager(TM_PORT)
    except Exception:
        try:
            tm = client.get_trafficmanager()
        except Exception:
            tm = None

    if tm is not None:
        print("Configuring Traffic Manager (best-effort)...")
        try:
            # set global distance to leading vehicle
            if hasattr(tm, "set_global_distance_to_leading_vehicle"):
                tm.set_global_distance_to_leading_vehicle(TM_SAFE_DISTANCE)
            elif hasattr(tm, "global_distance_to_leading_vehicle"):
                tm.global_distance_to_leading_vehicle(TM_SAFE_DISTANCE)
        except Exception:
            pass
        try:
            # set percentage speed difference
            if hasattr(tm, "set_percentage_speed_difference"):
                tm.set_percentage_speed_difference(TM_SPEED_DIFF)
            elif hasattr(tm, "global_percentage_speed_difference"):
                tm.global_percentage_speed_difference(TM_SPEED_DIFF)
            else:
                pass
        except Exception:
            pass
        try:
            # ensure vehicles do not ignore lights
            if hasattr(tm, "set_percentage_ignore_lights"):
                tm.set_percentage_ignore_lights(TM_IGNORE_LIGHTS_PERCENT)
            elif hasattr(tm, "set_percentage_ignore_lights") is False and hasattr(tm, "vehicle_percentage_ignore_lights"):
                tm.vehicle_percentage_ignore_lights(TM_IGNORE_LIGHTS_PERCENT)
        except Exception:
            pass
        print("Traffic Manager configured.")

    # presets
    presets = make_location_presets(carla_map)
    print_locations(presets)
    ordered_locs = choose_multi_locations(presets)
    loc_names = [n for (n, tf) in ordered_locs]
    loc_tfs   = [tf for (n, tf) in ordered_locs]

    print("\nSelected route:", " -> ".join(loc_names))

    # spawn ego
    veh_bp = bp_lib.filter("vehicle.tesla.*")[0]
    veh_bp.set_attribute("role_name", "ego")
    start_tf = loc_tfs[0]
    ego = world.try_spawn_actor(veh_bp, start_tf)
    if ego is None:
        print("Failed to spawn ego vehicle at that start point (occupied?). Exiting.")
        return
    print(f"Spawned ego id={ego.id} at {loc_names[0]}")

    # attach collision sensor for emergency detection
    collision_times = []
    try:
        col_bp = bp_lib.find('sensor.other.collision')
        col_sensor = world.spawn_actor(col_bp, carla.Transform(carla.Location(z=2.0)), attach_to=ego)
        col_sensor.listen(lambda ev: collision_times.append(time.time()))
    except Exception as e:
        col_sensor = None
        print("Warning: collision sensor unavailable:", e)

    # set other vehicles to autopilot via TM if possible (so they obey lights/lanes)
    try:
        all_vehicles = world.get_actors().filter('vehicle.*')
        for v in all_vehicles:
            if v.id == ego.id:
                continue
            try:
                if tm is not None:
                    v.set_autopilot(True, TM_PORT)
                    # assign TM parameters individually (best-effort)
                    try:
                        tm.update_vehicle_lights_threshold(v.id)  # example; many tm apis exist but vary
                    except:
                        pass
                else:
                    v.set_autopilot(True)
            except Exception:
                pass
    except Exception:
        pass

    # planner + draw
    dao = GlobalRoutePlannerDAO(carla_map, sampling_resolution=2.0)
    grp = GlobalRoutePlanner(dao)
    grp.setup()
    for i in range(len(loc_tfs)-1):
        route = grp.trace_route(loc_tfs[i].location, loc_tfs[i+1].location)
        draw_full_route(world, route)

    # BasicAgent (forced)
    agent = BasicAgent(ego, target_speed=AGENT_TARGET_SPEED)
    current_leg = 1
    target_tf = loc_tfs[current_leg]
    target_loc = target_tf.location
    try:
        agent.set_destination((target_loc.x, target_loc.y, target_loc.z))
    except Exception:
        try:
            agent.set_destination(target_loc)
        except Exception as e:
            print("Failed to set agent destination:", e)

    print("Agent prepared. Starting route demo (TM + safety layer).")

    # observer camera (attached to ego so it follows) -> separate window
    obs_bp = bp_lib.find("sensor.camera.rgb")
    obs_bp.set_attribute("image_size_x", str(OBSERVER_RES_X))
    obs_bp.set_attribute("image_size_y", str(OBSERVER_RES_Y))
    obs_bp.set_attribute("fov", str(OBSERVER_FOV))
    obs_bp.set_attribute("sensor_tick", str(OBSERVER_TICK))

    obs_transform = carla.Transform(carla.Location(x=-8.0, z=3.0), carla.Rotation(pitch=-10.0))
    observer_cam = None
    obs_img = None
    obs_lock = threading.Lock()

    def _on_obs(image):
        nonlocal obs_img
        arr = np.frombuffer(image.raw_data, dtype=np.uint8)
        arr = arr.reshape((image.height, image.width, 4))
        with obs_lock:
            obs_img = arr[:, :, :3].copy()

    try:
        observer_cam = world.spawn_actor(obs_bp, obs_transform, attach_to=ego)
        observer_cam.listen(_on_obs)
    except Exception as e:
        observer_cam = None
        print("Warning: observer camera spawn failed:", e)

    win_name = "Route Demo Viewer (separate) - press q to quit"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, OBSERVER_RES_X, OBSERVER_RES_Y)

    # Main loop
    try:
        tick = 0
        while True:
            world.tick()
            tick += 1

            # compute ego state
            try:
                ego_tf = ego.get_transform()
                ego_loc = ego_tf.location
                ego_fwd = ego_tf.get_forward_vector()
            except Exception:
                print("Ego lost (destroyed?). Breaking loop.")
                break

            # check progress to next waypoint/leg
            try:
                dist_to_target = ego_loc.distance(target_loc)
                if dist_to_target < 3.0:
                    print(f"Reached {loc_names[current_leg]} (dist {dist_to_target:.2f} m).")
                    current_leg += 1
                    if current_leg >= len(loc_tfs):
                        print("Final destination reached. Exiting.")
                        break
                    target_tf = loc_tfs[current_leg]
                    target_loc = target_tf.location
                    try:
                        agent.set_destination((target_loc.x, target_loc.y, target_loc.z))
                    except:
                        try:
                            agent.set_destination(target_loc)
                        except:
                            pass
                    print(f"Now heading to: {loc_names[current_leg]}")
            except Exception:
                pass

            # step the BasicAgent
            try:
                basic_ctrl = agent.run_step()
            except Exception as e:
                print("Agent run_step error:", e)
                try:
                    ego.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))
                except:
                    pass
                continue

            # ---------- safety wrapper (cone-based nearest actor) ----------
            emergency = False
            if len(collision_times) > 0 and (time.time() - collision_times[-1]) < COLLISION_EMERGENCY_WINDOW:
                emergency = True

            nearest_actor = None
            nearest_dist = None
            try:
                actors = world.get_actors().filter('vehicle.*') + world.get_actors().filter('walker.pedestrian.*')
                for a in actors:
                    if a.id == ego.id:
                        continue
                    try:
                        aloc = a.get_location()
                    except:
                        continue
                    if not in_front_cone(ego_loc, ego_fwd, aloc, SAFE_CONE_ANGLE_DEG):
                        continue
                    d = aloc.distance(ego_loc)
                    if nearest_dist is None or d < nearest_dist:
                        nearest_dist = d
                        nearest_actor = a
            except Exception:
                nearest_actor = None
                nearest_dist = None

            applied_control = False

            # emergency collision -> full brake
            if emergency:
                ego.apply_control(carla.VehicleControl(throttle=0.0, steer=basic_ctrl.steer, brake=1.0))
                applied_control = True
                print("Emergency braking due to recent collision.")

            # traffic-light check for ego (distance-gated)
            try:
                tl = ego.get_traffic_light()
                if tl is not None:
                    tl_state = tl.get_state()
                    # only act for explicit Red
                    if tl_state == carla.TrafficLightState.Red:
                        # use distance to traffic light transform
                        tl_loc = tl.get_transform().location
                        d_tl = ego_loc.distance(tl_loc)
                        if d_tl <= TL_STOP_DIST:
                            # if very near, hard brake; else gentle brake
                            br = TL_STOP_BRAKE_NEAR if d_tl < (TL_STOP_DIST/2.0) else TL_STOP_BRAKE_FAR
                            ego.apply_control(carla.VehicleControl(throttle=0.0, steer=basic_ctrl.steer, brake=br))
                            applied_control = True
                            if tick % 10 == 0:
                                print("Red traffic light detected — slowing/stopping.")
            except Exception:
                # ignore TL errors (API differences)
                pass

            # pedestrian priority
            if not applied_control and nearest_actor is not None and 'walker' in str(nearest_actor.type_id):
                if nearest_dist is not None and nearest_dist < PEDESTRIAN_SAFE_DIST:
                    br = 1.0 if nearest_dist < 3.0 else 0.7
                    ego.apply_control(carla.VehicleControl(throttle=0.0, steer=basic_ctrl.steer, brake=br))
                    applied_control = True
                    print(f"Pedestrian ahead at {nearest_dist:.1f} m — braking (brake={br}).")

            # vehicle ahead braking (soft -> hard)
            if not applied_control and nearest_actor is not None and 'vehicle' in str(nearest_actor.type_id):
                if nearest_dist is not None:
                    if nearest_dist < SAFE_DISTANCE_NEAR:
                        ego.apply_control(carla.VehicleControl(throttle=0.0, steer=basic_ctrl.steer, brake=1.0))
                        applied_control = True
                        print(f"Hard braking for close vehicle at {nearest_dist:.1f} m.")
                    elif nearest_dist < SAFE_DISTANCE_LONG:
                        br = max(0.12, (SAFE_DISTANCE_LONG - nearest_dist) / SAFE_DISTANCE_LONG)
                        ego.apply_control(carla.VehicleControl(throttle=0.0, steer=basic_ctrl.steer, brake=br))
                        applied_control = True
                        if tick % 20 == 0:
                            print(f"Slowing for vehicle ahead at {nearest_dist:.1f} m (brake={br:.2f}).")

            # default: no blocking obstacle -> apply BasicAgent control
            if not applied_control:
                ego.apply_control(basic_ctrl)

            # observer frame display
            if observer_cam is not None and (tick % RENDER_EVERY == 0):
                with obs_lock:
                    frame = None if obs_img is None else obs_img.copy()
                if frame is not None:
                    cv2.imshow(win_name, frame)
                    k = cv2.waitKey(1) & 0xFF
                    if k == ord('q'):
                        print("Viewer closed by user (q). Exiting.")
                        break

    except KeyboardInterrupt:
        print("User interrupted (Ctrl+C).")

    finally:
        print("Cleaning up: clearing debug overlays and destroying actors...")
        try:
            world.debug.clear()
        except:
            pass
        try:
            if observer_cam is not None:
                observer_cam.stop(); observer_cam.destroy()
        except:
            pass
        try:
            if col_sensor is not None:
                col_sensor.stop(); col_sensor.destroy()
        except:
            pass
        try:
            if ego is not None:
                print("Destroying ego-vehicle!")
                ego.destroy()
        except:
            pass
        cv2.destroyAllWindows()
        print("Done. Exiting.")

if __name__ == "__main__":
    main()
