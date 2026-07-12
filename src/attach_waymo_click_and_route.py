# attach_waymo_click_and_route.py (UPDATED — with help-print)
import sys
import os
import math
import threading
import time

# === change this to your CARLA PythonAPI root if different ===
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
MAX_DEBUG_DIST = 80.0        # draw boxes only within this range (m)
DEBUG_EVERY = 4              # draw debug every N ticks
RENDER_EVERY = 2             # show windows every N ticks
LANE_POINTS_AHEAD = 60       # how many waypoints ahead to draw
SENSOR_TICK = 0.1            # camera sensor tick (seconds) -> ~10 FPS
ROUTE_LIFETIME = 60.0        # green route life time (seconds)
GROUND_Z = 0.0               # ground z-plane for pixel->world intersection
STATIC_TOP_Z = 120.0         # high static top-down altitude for full-map clicks (unused now)
STATIC_TOP_RES = 800         # top-down image size (square) - reduced for perf
AGENT_TARGET_SPEED = 12      # km/h (lower = smoother)
# ----------------------------------------

# mouse / pick globals
_pick_lock = threading.Lock()
_start_world = None
_end_world = None
_picked_points_px = []

# viewer control flags
_top_attached_to_ego = False   # toggled by pressing 'f' (follow ego)
_top_cam_actor = None          # handle to top camera actor
_third_cam_actor = None        # handle to third-person actor
_current_ego = None
_current_route = None

# utility: convert a top-down camera pixel to a world point on z=GROUND_Z
def pixel_to_world(cam_tf: carla.Transform, image_w, image_h, fov, px, py):
    # focal length
    f = image_w / (2.0 * math.tan(math.radians(fov) / 2.0))
    x_cam = (px - image_w/2.0) / f
    y_cam = (py - image_h/2.0) / f
    z_cam = 1.0

    # local coords: tune sign so carla axes map correctly for top-down camera
    local_point = carla.Location(x_cam, -y_cam, -z_cam)
    world_point_on_plane = cam_tf.transform(local_point)
    cam_world_loc = cam_tf.location
    dir_vec = world_point_on_plane - cam_world_loc

    if abs(dir_vec.z) < 1e-6:
        return None
    t = (GROUND_Z - cam_world_loc.z) / dir_vec.z
    if t <= 0:
        return None
    intersection = cam_world_loc + dir_vec * t
    return intersection

def draw_route(world, route):
    dbg = world.debug
    last = None
    for wp, _ in route:
        loc = wp.transform.location
        dbg.draw_point(loc, size=0.12, color=carla.Color(0,255,0), life_time=ROUTE_LIFETIME)
        if last is not None:
            dbg.draw_line(last, loc, thickness=0.12, color=carla.Color(0,255,0), life_time=ROUTE_LIFETIME)
        last = loc

def draw_waymo_debug(world, ego):
    try:
        dbg = world.debug
        ego_loc = ego.get_location()

        # lane corridor
        try:
            mp = world.get_map()
            wp = mp.get_waypoint(ego_loc, project_to_road=True)
            path = []
            for _ in range(LANE_POINTS_AHEAD):
                path.append(wp.transform.location)
                nxt = wp.next(2.0)
                if not nxt:
                    break
                wp = nxt[0]
            for a,b in zip(path[:-1], path[1:]):
                dbg.draw_line(a, b, thickness=0.12, color=carla.Color(0,255,0), life_time=0.5)
        except Exception:
            pass

        actors = world.get_actors()
        vehicles = actors.filter("vehicle.*")
        walkers = actors.filter("walker.pedestrian.*")

        for v in vehicles:
            loc = v.get_location()
            if loc.distance(ego_loc) > MAX_DEBUG_DIST:
                continue
            bb = v.bounding_box
            tf = v.get_transform()
            bb_world = carla.BoundingBox(tf.transform(bb.location), bb.extent)
            color = carla.Color(255,255,255) if v.id == ego.id else carla.Color(255,0,255)
            dbg.draw_box(bb_world, tf.rotation, thickness=0.16, color=color, life_time=0.5)

        for p in walkers:
            loc = p.get_location()
            if loc.distance(ego_loc) > MAX_DEBUG_DIST:
                continue
            bb = p.bounding_box
            tf = p.get_transform()
            bb_world = carla.BoundingBox(tf.transform(bb.location), bb.extent)
            dbg.draw_box(bb_world, tf.rotation, thickness=0.14, color=carla.Color(255,255,0), life_time=0.5)

    except Exception as e:
        print("[Waymo] debug draw error:", e)

# OpenCV mouse callback receives a parameter tuple (cam_tf, w, h, fov)
def mouse_callback(event, x, y, flags, param):
    global _start_world, _end_world, _picked_points_px
    if event == cv2.EVENT_LBUTTONDOWN:
        cam_tf, image_w, image_h, fov = param
        world_pt = pixel_to_world(cam_tf, image_w, image_h, fov, x, y)
        if world_pt is None:
            print("Click could not be mapped to ground.")
            return
        with _pick_lock:
            _picked_points_px.append((x,y))
            if _start_world is None:
                _start_world = world_pt
                print(f"[pick] START at {world_pt.x:.2f}, {world_pt.y:.2f}")
            elif _end_world is None:
                _end_world = world_pt
                print(f"[pick] END at {world_pt.x:.2f}, {world_pt.y:.2f}")
            else:
                # reset
                _start_world = world_pt
                _end_world = None
                _picked_points_px = [(x,y)]
                print("Reset: new START picked")

def find_spawn_transform_near(world_map, location):
    spawn_points = world_map.get_spawn_points()
    if not spawn_points:
        return None
    best = min(spawn_points, key=lambda s: s.location.distance(location))
    return best

def choose_existing_ego(world):
    vehicles = world.get_actors().filter("vehicle.*")
    if not vehicles:
        return None
    ego_candidates = [v for v in vehicles if ("role_name" in v.attributes and v.attributes["role_name"] == "ego")]
    if ego_candidates:
        return ego_candidates[0]
    return vehicles[0]

def safe_destroy_actor(actor):
    try:
        if actor is not None:
            actor.stop()
            actor.destroy()
    except:
        pass

def main():
    global _start_world, _end_world, _picked_points_px
    global _top_attached_to_ego, _top_cam_actor, _third_cam_actor, _current_ego, _current_route

    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    bp_lib = world.get_blueprint_library()

    # Print help at start
    help_text = """
Waymo Viewer Controls (console):
  - Left-click top-down: pick START then END (use 'r' to refresh view before clicking)
  - r : Refresh top-down to current spectator view (press after free-roaming UE)
  - f : Attach top-down to the ego (follow the vehicle)
  - c : Clear debug overlays and reset picks
  - q : Quit viewer
Notes:
  * Free-roam the main CARLA UE4 window, then press 'r' in the top-down viewer to capture that view before clicking.
  * After picking START & END, an ego vehicle will spawn and the route will be drawn and executed.
"""
    print(help_text)

    print("Connected to CARLA. Main UE window left free. Top-down + 3rd-person viewer opens separately.")

    # prefer any existing ego that has role_name='ego' (from route script)
    _current_ego = choose_existing_ego(world)
    if _current_ego is not None:
        print(f"Found existing vehicle id={_current_ego.id} (viewer can follow it).")

    # create camera blueprints with sensor_tick
    third_bp = bp_lib.find("sensor.camera.rgb")
    third_bp.set_attribute("image_size_x", "480")
    third_bp.set_attribute("image_size_y", "270")
    third_bp.set_attribute("fov", "90")
    third_bp.set_attribute("sensor_tick", str(SENSOR_TICK))

    top_bp = bp_lib.find("sensor.camera.rgb")
    top_bp.set_attribute("image_size_x", str(STATIC_TOP_RES))
    top_bp.set_attribute("image_size_y", str(STATIC_TOP_RES))
    top_bp.set_attribute("fov", "90")
    top_bp.set_attribute("sensor_tick", str(SENSOR_TICK))

    # --- start top_cam at current spectator transform (so user can roam UE and then 'r' to refresh) ---
    spectator = world.get_spectator()
    try:
        spectator_tf = spectator.get_transform()
    except:
        # fallback to simple high-up transform if spectator query fails
        spawn_points = world.get_map().get_spawn_points()
        if spawn_points:
            avg_x = sum([s.location.x for s in spawn_points]) / len(spawn_points)
            avg_y = sum([s.location.y for s in spawn_points]) / len(spawn_points)
            spectator_tf = carla.Transform(carla.Location(x=avg_x, y=avg_y, z=STATIC_TOP_Z), carla.Rotation(pitch=-90))
        else:
            spectator_tf = carla.Transform(carla.Location(x=0, y=0, z=STATIC_TOP_Z), carla.Rotation(pitch=-90))

    top_cam = world.spawn_actor(top_bp, spectator_tf, attach_to=None)
    third_cam = None
    if _current_ego is not None:
        # spawn the third cam attached to ego initially
        third_tf = carla.Transform(carla.Location(x=-6.0, z=2.8), carla.Rotation(pitch=-10))
        third_cam = world.spawn_actor(third_bp, third_tf, attach_to=_current_ego)

    top_img = None
    third_img = None
    top_lock = threading.Lock()
    third_lock = threading.Lock()

    def on_top(image):
        nonlocal top_img
        arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
        with top_lock:
            top_img = arr[:, :, :3].copy()

    def on_third(image):
        nonlocal third_img
        arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
        with third_lock:
            third_img = arr[:, :, :3].copy()

    top_cam.listen(on_top)
    if third_cam is not None:
        third_cam.listen(on_third)

    # prepare windows and mouse callback (pass current top_cam transform dynamically)
    win_top = "Waymo Top-Down - press r to refresh spectator, left-click START then END"
    win_third = "Waymo 3rd Person (preview)"
    cv2.namedWindow(win_top)
    cv2.namedWindow(win_third)

    image_w = int(top_bp.get_attribute("image_size_x").as_int())
    image_h = int(top_bp.get_attribute("image_size_y").as_int())
    fov = float(top_bp.get_attribute("fov").as_float())

    # mouse callback uses the current top_cam transform. When we reattach to ego, top_cam may change.
    def mouse_cb(event, x, y, flags, param):
        try:
            cam_tf = top_cam.get_transform()
        except:
            cam_tf = spectator_tf
        mouse_callback(event, x, y, flags, (cam_tf, image_w, image_h, fov))

    cv2.setMouseCallback(win_top, mouse_cb)

    # route planner setup
    dao = GlobalRoutePlannerDAO(world.get_map(), sampling_resolution=2.0)
    grp = GlobalRoutePlanner(dao)
    grp.setup()

    tick = 0
    agent = None

    try:
        while True:
            world.wait_for_tick()
            tick += 1

            # render cv windows
            if tick % RENDER_EVERY == 0:
                with third_lock:
                    if third_img is not None:
                        cv2.imshow(win_third, third_img)
                with top_lock:
                    if top_img is not None:
                        disp = top_img.copy()
                        # draw picks
                        with _pick_lock:
                            for (px,py) in list(_picked_points_px):
                                cv2.circle(disp, (px,py), 6, (0,0,255), -1)
                        cv2.imshow(win_top, disp)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    # refresh top_cam to spectator view (useful after roaming in UE)
                    try:
                        # stop & destroy old top_cam, then respawn at spectator transform
                        try:
                            top_cam.stop(); top_cam.destroy()
                        except:
                            pass
                        spectator_tf = spectator.get_transform()
                        top_cam = world.spawn_actor(top_bp, spectator_tf, attach_to=None)
                        top_cam.listen(on_top)
                        _top_attached_to_ego = False
                        print("[viewer] top-down refreshed to spectator view (ready to click).")
                    except Exception as e:
                        print("[viewer] failed to refresh top camera:", e)
                elif key == ord('f'):
                    # attach top to ego if ego exists
                    if _current_ego is not None:
                        try:
                            try:
                                top_cam.stop(); top_cam.destroy()
                            except:
                                pass
                            attached_top_tf = carla.Transform(carla.Location(x=0, y=0, z=40), carla.Rotation(pitch=-90))
                            top_cam = world.spawn_actor(top_bp, attached_top_tf, attach_to=_current_ego)
                            top_cam.listen(on_top)
                            _top_attached_to_ego = True
                            print("[viewer] top-down attached to ego.")
                        except Exception as e:
                            print("[viewer] failed to attach top to ego:", e)
                    else:
                        print("[viewer] no ego to attach to.")
                elif key == ord('c'):
                    try:
                        world.debug.clear()
                        print("[viewer] cleared debug overlays.")
                        with _pick_lock:
                            _start_world = None; _end_world = None; _picked_points_px = []
                    except Exception as e:
                        print("[viewer] clear debug failed:", e)

            # debug draws
            if tick % DEBUG_EVERY == 0:
                if _current_ego is not None:
                    draw_waymo_debug(world, _current_ego)
                if _current_route is not None:
                    draw_route(world, _current_route)

            # spawn & plan when picks ready
            with _pick_lock:
                s = _start_world
                e = _end_world

            if s is not None and e is not None and agent is None:
                print("Start & End picked -> attempting spawn & plan...")
                spawn_tf = find_spawn_transform_near(world.get_map(), s)
                if spawn_tf is None:
                    print("No spawn points available.")
                    with _pick_lock:
                        _start_world = None; _end_world = None; _picked_points_px = []
                    continue

                # spawn ego (try a few times with small offset if occupied)
                bp = bp_lib.filter("vehicle.tesla.*")[0]
                bp.set_attribute("role_name", "ego")

                ego_actor = None
                for attempt in range(3):
                    ego_actor = world.try_spawn_actor(bp, spawn_tf)
                    if ego_actor is not None:
                        break
                    spawn_tf.location.x += 1.5
                if ego_actor is None:
                    print("Spawn failed (occupied). Try clicking a nearby free spawn.")
                    with _pick_lock:
                        _start_world = None; _end_world = None; _picked_points_px = []
                    continue

                _current_ego = ego_actor

                # spawn third-person attached to ego (keep top as spectator by default)
                try:
                    # destroy previous third cam if present
                    safe_destroy_actor(_third_cam_actor)
                except:
                    pass
                try:
                    attached_third_tf = carla.Transform(carla.Location(x=-6.0, z=2.8), carla.Rotation(pitch=-10))
                    _third_cam_actor = world.spawn_actor(third_bp, attached_third_tf, attach_to=_current_ego)
                    _third_cam_actor.listen(on_third)
                except Exception as e:
                    print("[viewer] failed to spawn attached third cam:", e)

                # compute route (trace_route accepts locations)
                _current_route = grp.trace_route(s, e)
                draw_route(world, _current_route)
                print("Route computed and drawn (green).")

                # create BasicAgent with smoother speed
                agent = BasicAgent(_current_ego, target_speed=AGENT_TARGET_SPEED)
                agent.set_destination((e.x, e.y, e.z))
                print("Agent started. Vehicle driving to clicked END.")

            # step agent if active
            if agent is not None and _current_ego is not None:
                try:
                    control = agent.run_step()
                    _current_ego.apply_control(control)
                    ego_loc = _current_ego.get_location()
                    with _pick_lock:
                        final_t = _end_world
                    if final_t is not None and ego_loc.distance(final_t) < 3.0:
                        print("Reached clicked target. Clearing picks and debug.")
                        agent = None
                        _current_route = None
                        try:
                            world.debug.clear()
                        except:
                            pass
                        with _pick_lock:
                            _start_world = None; _end_world = None; _picked_points_px = []
                except Exception as ex:
                    print("Agent exception:", ex)
                    agent = None

    except KeyboardInterrupt:
        pass

    finally:
        # cleanup
        safe_destroy_actor(top_cam)
        safe_destroy_actor(_third_cam_actor)
        cv2.destroyAllWindows()
        try:
            world.debug.clear()
        except:
            pass
        print("Viewer stopped.")

if __name__ == "__main__":
    main()
