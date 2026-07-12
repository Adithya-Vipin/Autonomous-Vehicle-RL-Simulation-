import sys
import os
import threading
import time
import math

# CARLA PythonAPI path (change if different)
carla_root = r"C:\CARLA_0.9.9\WindowsNoEditor\PythonAPI"
sys.path.append(os.path.join(carla_root, "carla"))
sys.path.append(os.path.join(carla_root, "carla", "agents"))

import carla
import numpy as np
import cv2

from agents.navigation.basic_agent import BasicAgent
from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.navigation.global_route_planner_dao import GlobalRoutePlannerDAO

# ---------------- CONFIG ----------------
NUM_PRESETS = 10
ROUTE_DEBUG_LIFETIME = 86400.0   # keep route visible while program runs
OBSERVER_RES_X = 800
OBSERVER_RES_Y = 450
OBSERVER_FOV = 90.0
OBSERVER_TICK = 0.08             # ~12 FPS for observer camera
AGENT_TARGET_SPEED = 18          # km/h (reduce for safety)
RENDER_EVERY = 2                 # show observer window every N ticks

# Traffic Manager port & tuning (best-effort)
TM_PORT = 8000
TM_SAFE_DISTANCE = 2.5
TM_SPEED_DIFF = 10.0

# Safety thresholds
SAFE_CONE_ANGLE_DEG = 50.0
SAFE_DISTANCE_LONG = 14.0       # m to begin soft slow
SAFE_DISTANCE_NEAR = 6.0        # m to hard brake
PEDESTRIAN_SAFE_DIST = 8.0      # m
RAYCAST_DISTANCE = 18.0         # m
OVERTAKE_ATTEMPT = True
OVERTAKE_YAW_OFFSET = 12.0      # degrees to nudge when overtaking
OVERTAKE_DURATION = 1.2         # seconds for lateral nudge
# ----------------------------------------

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

# ---------- Utility helpers ----------
def get_forward_vector(transform):
    v = transform.get_forward_vector()
    return v

def is_ahead(ego_loc, ego_fwd, other_loc, cone_angle_deg):
    dx = other_loc.x - ego_loc.x
    dy = other_loc.y - ego_loc.y
    vec = np.array([dx, dy, 0.0])
    fwd = np.array([ego_fwd.x, ego_fwd.y, 0.0])
    if np.linalg.norm(vec) < 1e-6 or np.linalg.norm(fwd) < 1e-6:
        return False
    vecn = vec / np.linalg.norm(vec)
    fwdn = fwd / np.linalg.norm(fwd)
    dot = np.dot(vecn, fwdn)
    angle = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
    return angle <= cone_angle_deg

def raycast_ahead(world, ego_transform, distance):
    """
    Raycast in front of the vehicle center to detect obstacles.
    Returns (hit_actor, hit_distance) or (None, None).
    """
    try:
        start = ego_transform.location + carla.Location(z=1.2)  # small offset
        fwd = ego_transform.get_forward_vector()
        end = start + carla.Location(x=fwd.x * distance, y=fwd.y * distance, z=fwd.z * distance)
        hit = world.cast_ray(start, end) if hasattr(world, "cast_ray") else None
        # NOTE: older CARLA versions might not have cast_ray, use physics_world.line_trace if available
        # We'll attempt physics debug ray as fallback
    except Exception:
        hit = None

    # Fallback using collision query via physics (best-effort)
    if hit is None:
        try:
            # world.get_spectator().get_world().debug.draw_line(...) is not helpful here
            # use deprecated ray cast via world.cast_ray (not always available) -> try using world.ray_cast if available
            # Ultimately, use simple entity nearest-in-cone if no ray API
            return None, None
        except Exception:
            return None, None

    # If hit is valid, extract actor; API differs across versions so guard
    try:
        if hit:
            # 'hit' format may vary; best-effort
            actor = getattr(hit, 'actor', None)
            hit_loc = getattr(hit, 'location', None)
            if actor is not None and hit_loc is not None:
                dist = hit_loc.distance(ego_transform.location)
                return actor, dist
    except Exception:
        pass
    return None, None

# ---------- main script ----------
def main():
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    carla_map = world.get_map()
    bp_lib = world.get_blueprint_library()

    print("Connected to CARLA")
    print(f"Loaded map: {carla_map.name}")

    # --- Traffic Manager best-effort setup ---
    tm = None
    try:
        tm = client.get_trafficmanager(TM_PORT)
    except Exception:
        try:
            tm = client.get_trafficmanager()
        except Exception:
            tm = None

    if tm is not None:
        try:
            tm.set_synchronous_mode(False)
        except:
            pass
        try:
            tm.set_global_distance_to_leading_vehicle(TM_SAFE_DISTANCE)
        except:
            pass
        try:
            # API differences: try both names
            if hasattr(tm, "global_percentage_speed_difference"):
                tm.global_percentage_speed_difference(TM_SPEED_DIFF)
            elif hasattr(tm, "set_percentage_speed_difference"):
                tm.set_percentage_speed_difference(TM_SPEED_DIFF)
            else:
                pass
        except:
            pass
        try:
            if hasattr(tm, "vehicle_percentage_ignore_lights"):
                tm.vehicle_percentage_ignore_lights(0)
            elif hasattr(tm, "set_percentage_ignore_lights"):
                tm.set_percentage_ignore_lights(0)
        except:
            pass
        print("Traffic Manager configured (best-effort).")

    # prepare locations
    presets = make_location_presets(carla_map)
    print_locations(presets)

    ordered_locs = choose_multi_locations(presets)
    loc_names = [n for (n, tf) in ordered_locs]
    loc_tfs   = [tf for (n, tf) in ordered_locs]

    print("Selected route:", " -> ".join(loc_names))

    # spawn ego
    veh_bp = bp_lib.filter("vehicle.tesla.*")[0]
    veh_bp.set_attribute("role_name", "ego")

    start_tf = loc_tfs[0]
    ego = world.try_spawn_actor(veh_bp, start_tf)
    if ego is None:
        print("Failed to spawn ego vehicle at that start point (occupied?).")
        return
    print(f"Spawned ego id={ego.id} at {loc_names[0]}")

    # set NPC autopilot to TM (best-effort) so they act properly
    try:
        vehicles = world.get_actors().filter('vehicle.*')
        for v in vehicles:
            if v.id == ego.id:
                continue
            try:
                v.set_autopilot(True, TM_PORT)
            except Exception:
                try:
                    v.set_autopilot(True)
                except:
                    pass
    except Exception as e:
        print("Warning: failed to set NPC autopilot:", e)

    # attach simple collision sensor to ego (we'll also rely on raycasts)
    collision_history = []
    try:
        col_bp = bp_lib.find('sensor.other.collision')
        collision_sensor = world.spawn_actor(col_bp, carla.Transform(carla.Location(z=2.0)), attach_to=ego)
        collision_sensor.listen(lambda event: collision_history.append(time.time()))
    except Exception:
        collision_sensor = None

    # planner + draw routes
    dao = GlobalRoutePlannerDAO(carla_map, sampling_resolution=2.0)
    grp = GlobalRoutePlanner(dao)
    grp.setup()
    for i in range(len(loc_tfs)-1):
        route = grp.trace_route(loc_tfs[i].location, loc_tfs[i+1].location)
        draw_full_route(world, route)

    # BasicAgent (forced)
    agent = BasicAgent(ego, target_speed=AGENT_TARGET_SPEED)
    # set first destination
    current_leg = 1
    target_tf = loc_tfs[current_leg]
    target_loc = target_tf.location
    try:
        agent.set_destination((target_loc.x, target_loc.y, target_loc.z))
    except Exception:
        try:
            agent.set_destination(target_loc)
        except:
            pass

    print("Agent ready. Starting multi-stop route with safety layer.")

    # observer camera (separate window)
    observer_bp = bp_lib.find("sensor.camera.rgb")
    observer_bp.set_attribute("image_size_x", str(OBSERVER_RES_X))
    observer_bp.set_attribute("image_size_y", str(OBSERVER_RES_Y))
    observer_bp.set_attribute("fov", str(OBSERVER_FOV))
    observer_bp.set_attribute("sensor_tick", str(OBSERVER_TICK))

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
        observer_cam = world.spawn_actor(observer_bp, obs_transform, attach_to=ego)
        observer_cam.listen(_on_obs)
    except Exception as e:
        print("Warning: observer camera spawn failed:", e)
        observer_cam = None

    win_name = "Route Demo Viewer (separate window) - press q to close"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, OBSERVER_RES_X, OBSERVER_RES_Y)

    # helper variables for overtaking
    overtake_state = {"active": False, "start_time": 0.0, "direction": 0}

    try:
        tick = 0
        while True:
            world.tick()
            tick += 1

            # update ego info
            try:
                ego_tf = ego.get_transform()
                ego_loc = ego_tf.location
                ego_fwd = ego_tf.get_forward_vector()
            except Exception:
                print("Ego lost (destroyed?). Exiting loop.")
                break

            # ---------- check route progression ----------
            try:
                dist_to_target = ego_loc.distance(target_loc)
                if dist_to_target < 3.0:
                    print(f"Reached {loc_names[current_leg]} (dist {dist_to_target:.2f} m).")
                    current_leg += 1
                    if current_leg >= len(loc_tfs):
                        print("Final destination reached.")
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

            # ---------- run BasicAgent to get nominal control ----------
            try:
                basic_ctrl = agent.run_step()
            except Exception as e:
                print("BasicAgent run_step error:", e)
                # emergency stop fallback
                try:
                    ego.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))
                except:
                    pass
                continue

            # ---------- safety checks (raycast + cone + pedestrians + lights) ----------
            # 1) collision sensor recent
            emergency = False
            if len(collision_history) > 0:
                if (time.time() - collision_history[-1]) < 1.0:
                    emergency = True
                    print("Emergency: collision sensor triggered.")

            # 2) raycast ahead (best-effort, use simple cone fallback if unavailable)
            ray_actor, ray_dist = None, None
            try:
                # try physics raycast if available
                # CARLA doesn't provide a unified raycast in all versions; we try using world.cast_ray if present.
                if hasattr(world, "cast_ray"):
                    # newer API (rare)
                    start = ego_tf.location + carla.Location(z=1.2)
                    end = start + ego_fwd * RAYCAST_DISTANCE
                    hit = world.cast_ray(start, end)
                    if hit and getattr(hit, "actor", None) is not None:
                        ray_actor = hit.actor
                        ray_dist = hit.distance if hasattr(hit, "distance") else start.distance(hit.location)
                else:
                    # fallback: search nearest actor in forward cone (approximate raycast)
                    actors = world.get_actors().filter("vehicle.*") + world.get_actors().filter("walker.*")
                    for a in actors:
                        if a.id == ego.id:
                            continue
                        aloc = a.get_location()
                        if not is_ahead(ego_loc, ego_fwd, aloc, SAFE_CONE_ANGLE_DEG):
                            continue
                        d = aloc.distance(ego_loc)
                        if d <= RAYCAST_DISTANCE:
                            # candidate
                            if ray_dist is None or d < ray_dist:
                                ray_actor = a
                                ray_dist = d
            except Exception:
                ray_actor, ray_dist = None, None

            # 3) pedestrian check (nearest pedestrian in cone)
            ped_ahead = None
            ped_dist = None
            try:
                walkers = world.get_actors().filter("walker.pedestrian.*")
                for w in walkers:
                    wloc = w.get_location()
                    if not is_ahead(ego_loc, ego_fwd, wloc, SAFE_CONE_ANGLE_DEG):
                        continue
                    d = wloc.distance(ego_loc)
                    if d < PEDESTRIAN_SAFE_DIST:
                        if ped_dist is None or d < ped_dist:
                            ped_ahead = w
                            ped_dist = d
            except Exception:
                ped_ahead, ped_dist = None, None

            # 4) traffic light check (best-effort)
            near_red_light = False
            try:
                tl = ego.get_traffic_light()
                if tl is not None:
                    state = tl.get_state()
                    if state == carla.TrafficLightState.Red:
                        near_red_light = True
            except Exception:
                pass

            # ---------- decide braking / overtaking ----------
            applied = False

            # Emergency if collision sensor or extremely close actor
            if emergency:
                ego.apply_control(carla.VehicleControl(throttle=0.0, steer=basic_ctrl.steer, brake=1.0))
                applied = True

            # Pedestrian priority: always brake strongly
            if not applied and ped_ahead is not None and ped_dist is not None:
                if ped_dist < PEDESTRIAN_SAFE_DIST:
                    br = 1.0 if ped_dist < 3.0 else 0.7
                    ego.apply_control(carla.VehicleControl(throttle=0.0, steer=basic_ctrl.steer, brake=br))
                    applied = True
                    # print once
                    print(f"Pedestrian ahead at {ped_dist:.1f} m — braking (brake={br}).")

            # Traffic light red: slow down / stop
            if not applied and near_red_light:
                # gentle stop: use distance to target to tune brake
                dist_to_tl = ego_loc.distance(target_loc) if target_loc is not None else 10.0
                br = 0.8 if dist_to_tl < 6.0 else 0.4
                ego.apply_control(carla.VehicleControl(throttle=0.0, steer=basic_ctrl.steer, brake=br))
                applied = True
                print("Red traffic light detected — slowing/stopping.")

            # Raycast or cone-detected vehicle ahead -> braking and optional overtake
            if not applied and ray_actor is not None and ray_dist is not None:
                # if actor is very close
                if ray_dist < SAFE_DISTANCE_NEAR:
                    ego.apply_control(carla.VehicleControl(throttle=0.0, steer=basic_ctrl.steer, brake=1.0))
                    applied = True
                    print(f"Hard braking for close obstacle at {ray_dist:.1f} m.")
                elif ray_dist < SAFE_DISTANCE_LONG:
                    # slow down proportionally
                    br = max(0.15, (SAFE_DISTANCE_LONG - ray_dist) / SAFE_DISTANCE_LONG)
                    ego.apply_control(carla.VehicleControl(throttle=0.0, steer=basic_ctrl.steer, brake=br))
                    applied = True
                    # attempt overtake if enabled and target is slow vehicle
                    try_overtake = False
                    try:
                        if OVERTAKE_ATTEMPT and 'vehicle' in str(ray_actor.type_id):
                            # if actor speed is significantly lower than our target, try overtake
                            try:
                                other_v = ray_actor.get_velocity()
                                other_speed = math.sqrt(other_v.x**2 + other_v.y**2 + other_v.z**2)
                                ego_v = ego.get_velocity()
                                ego_speed = math.sqrt(ego_v.x**2 + ego_v.y**2 + ego_v.z**2)
                                if other_speed < max(1.0, ego_speed * 0.8):
                                    try_overtake = True
                            except:
                                try_overtake = False
                    except:
                        try_overtake = False

                    if try_overtake and not overtake_state["active"]:
                        # quick lane nudge: pick left or right based on available space
                        left_ok = True
                        right_ok = True
                        # simple heuristic: try left first
                        overtake_state["active"] = True
                        overtake_state["start_time"] = time.time()
                        overtake_state["direction"] = 1  # +1 left, -1 right
                        print("Attempting gentle overtake maneuver (heuristic).")

            # If overtaking, apply a lateral steer offset for a short duration
            if not applied and overtake_state["active"]:
                elapsed = time.time() - overtake_state["start_time"]
                dir_sign = overtake_state["direction"]
                if elapsed < OVERTAKE_DURATION:
                    yaw_offset = math.radians(dir_sign * OVERTAKE_YAW_OFFSET)
                    # produce a steering offset while letting BasicAgent steering guide direction
                    steer = basic_ctrl.steer + math.tanh(yaw_offset) * 0.6
                    steer = max(-1.0, min(1.0, steer))
                    ego.apply_control(carla.VehicleControl(throttle=0.0 if basic_ctrl.throttle < 0.05 else basic_ctrl.throttle,
                                                           steer=steer, brake=basic_ctrl.brake))
                    applied = True
                else:
                    overtake_state["active"] = False

            # Default: no blocking obstacle found -> apply BasicAgent control
            if not applied:
                ego.apply_control(basic_ctrl)

            # ---------- render observer window ----------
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
            if collision_sensor is not None:
                collision_sensor.stop(); collision_sensor.destroy()
        except:
            pass
        try:
            if ego is not None:
                ego.destroy()
        except:
            pass
        cv2.destroyAllWindows()
        print("Done. Exiting.")

if __name__ == "__main__":
    main()
