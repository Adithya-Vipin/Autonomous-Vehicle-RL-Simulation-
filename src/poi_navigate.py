"""
poi_navigate.py - Navigator for saved POIs in data/pois.json.

Behaviour:
 - Spawns ego near chosen start POI
 - Draws route (green points) while driving (life_time = 60 seconds)
 - Uses BasicAgent
 - When close to destination: performs a pull-over maneuver
 - Writes navigation status to data/nav_status.txt
 - Clears all debug drawings on shutdown
"""

import sys, os, json, argparse, threading, time, math
CARLA_PYTHONAPI_ROOT = r"C:\CARLA_0.9.9\WindowsNoEditor\PythonAPI"
sys.path.append(os.path.join(CARLA_PYTHONAPI_ROOT, "carla"))
sys.path.append(os.path.join(CARLA_PYTHONAPI_ROOT, "carla", "agents"))

import carla, numpy as np, cv2
from agents.navigation.basic_agent import BasicAgent
from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.navigation.global_route_planner_dao import GlobalRoutePlannerDAO


POI_FILE = os.path.join("data", "pois.json")
STATUS_FILE = os.path.join("data", "nav_status.txt")


# ---------------------------------------------------------
# STATUS WRITER
# ---------------------------------------------------------
def write_status(msg):
    try:
        with open(STATUS_FILE, "w") as f:
            f.write(msg)
    except:
        pass


# ---------------------------------------------------------
# POI HELPERS
# ---------------------------------------------------------
def load_pois():
    if not os.path.exists(POI_FILE):
        write_status("Error: No POIs found")
        print("POI file missing. Run capture_poi.py first.")
        return {}
    with open(POI_FILE, "r") as f:
        return json.load(f)


def tf_from_dict(d):
    loc = carla.Location(d["location"]["x"], d["location"]["y"], d["location"]["z"])
    rot = carla.Rotation(d["rotation"]["pitch"], d["rotation"]["yaw"], d["rotation"]["roll"])
    return carla.Transform(loc, rot)


def nearest_spawn_to(map_obj, location):
    spawns = map_obj.get_spawn_points()
    if not spawns:
        return carla.Transform(location, carla.Rotation())
    return min(spawns, key=lambda s: (s.location.x-location.x)**2 + (s.location.y-location.y)**2)


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start")
    parser.add_argument("--dest")
    args = parser.parse_args()

    pois = load_pois()
    if not pois:
        return

    # Validate
    if args.start and args.start not in pois:
        write_status("Error: invalid start POI")
        print("Start POI not found.")
        return

    if args.dest and args.dest not in pois:
        write_status("Error: invalid destination POI")
        print("Destination POI not found.")
        return

    # Interactive fallback
    if not args.start:
        print("POIs:")
        keys = list(pois.keys())
        for i, k in enumerate(keys):
            print(f"[{i}] {k}")
        s = input("Start index or label: ").strip()
        start_label = keys[int(s)] if s.isdigit() else s
    else:
        start_label = args.start

    if not args.dest:
        print("POIs:")
        keys = list(pois.keys())
        for i, k in enumerate(keys):
            print(f"[{i}] {k}")
        s = input("Dest index or label: ").strip()
        dest_label = keys[int(s)] if s.isdigit() else s
    else:
        dest_label = args.dest

    if start_label not in pois or dest_label not in pois:
        write_status("Error: invalid POI labels")
        print("Invalid labels.")
        return

    start_tf = tf_from_dict(pois[start_label]["transform"])
    dest_tf = tf_from_dict(pois[dest_label]["transform"])

    # ---------------------------------------------------------
    # CARLA INIT
    # ---------------------------------------------------------
    write_status(f"Spawning near {start_label}...")

    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    bp_lib = world.get_blueprint_library()
    map_obj = world.get_map()

    # Spawn ego
    spawn = nearest_spawn_to(map_obj, start_tf.location)
    spawn.location.z += 0.2

    ego_bp = bp_lib.filter("vehicle.tesla.*")[0]
    ego_bp.set_attribute("role_name", "ego")

    ego = world.try_spawn_actor(ego_bp, spawn)
    if ego is None:
        write_status("Error: ego spawn failed")
        print("Failed to spawn ego.")
        return

    # Set NPC autopilot
    try:
        for v in world.get_actors().filter("vehicle.*"):
            if v.id != ego.id:
                v.set_autopilot(True)
    except:
        pass

    # ---------------------------------------------------------
    # ROUTE PLANNING + GREEN LINE (life_time = 60 seconds)
    # ---------------------------------------------------------
    dao = GlobalRoutePlannerDAO(map_obj, sampling_resolution=2.0)
    grp = GlobalRoutePlanner(dao)
    grp.setup()

    route = grp.trace_route(spawn.location, dest_tf.location)

    for wp, _ in route:
        world.debug.draw_point(
            wp.transform.location,
            size=0.12,
            color=carla.Color(0, 255, 0),
            life_time=60.0            # <<< 60 seconds lifetime
        )

    # Basic agent
    agent = BasicAgent(ego, target_speed=20)
    try:
        agent.set_destination((dest_tf.location.x, dest_tf.location.y, dest_tf.location.z))
    except:
        agent.set_destination(dest_tf.location)

    # ---------------------------------------------------------
    # OBSERVER CAMERA WINDOW
    # ---------------------------------------------------------
    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", "800")
    cam_bp.set_attribute("image_size_y", "450")
    cam_bp.set_attribute("fov", "90")
    cam_bp.set_attribute("sensor_tick", "0.08")

    obs_tf = carla.Transform(carla.Location(x=-8, z=3), carla.Rotation(pitch=-10))

    obs_img = None
    obs_lock = threading.Lock()

    def on_img(image):
        nonlocal obs_img
        arr = np.frombuffer(image.raw_data, np.uint8).reshape((image.height, image.width, 4))
        with obs_lock:
            obs_img = arr[:, :, :3].copy()

    try:
        obs_cam = world.spawn_actor(cam_bp, obs_tf, attach_to=ego)
        obs_cam.listen(on_img)
    except Exception:
        obs_cam = None

    cv2.namedWindow("POI Navigator (q)", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("POI Navigator (q)", 800, 450)

    write_status(f"Navigating: {start_label} → {dest_label}")

    # ---------------------------------------------------------
    # MAIN LOOP
    # ---------------------------------------------------------
    try:
        reached = False
        while True:
            world.tick()

            # Run agent
            try:
                ctrl = agent.run_step()
                ego.apply_control(ctrl)
            except:
                ego.apply_control(carla.VehicleControl(brake=1.0))

            # Check arrival
            dist = ego.get_location().distance(dest_tf.location)
            if dist < 3.0:
                write_status("Destination reached!")
                print("Reached destination — pulling over...")
                reached = True
                break

            # Display camera
            if obs_cam:
                with obs_lock:
                    frame = None if obs_img is None else obs_img.copy()
                if frame is not None:
                    cv2.imshow("POI Navigator (q)", frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    write_status("User cancelled")
                    break

        # ---------------------------------------------------------
        # PULL OVER MANEUVER
        # ---------------------------------------------------------
        if reached:
            try:
                ego_tf = ego.get_transform()
                right = ego_tf.get_right_vector()

                pull_loc = ego_tf.location + carla.Location(
                    x=right.x * 3.0, y=right.y * 3.0
                )

                agent.set_destination((pull_loc.x, pull_loc.y, pull_loc.z))

                start = time.time()
                while time.time() - start < 10:
                    world.tick()
                    try:
                        c = agent.run_step()
                        ego.apply_control(c)
                    except:
                        break
                    if ego.get_location().distance(pull_loc) < 1.5:
                        break

                ego.apply_control(carla.VehicleControl(throttle=0, steer=0, brake=1))
                time.sleep(0.4)
            except:
                pass

        # CLEAN DEBUG DRAWINGS
        try:
            world.debug.clear()
        except:
            pass

        write_status("Done.")
        time.sleep(0.2)

    except KeyboardInterrupt:
        write_status("Interrupted")

    finally:
        # Cleanup
        try:
            if obs_cam:
                obs_cam.stop(); obs_cam.destroy()
        except:
            pass

        try:
            ego.destroy()
        except:
            pass

        try:
            cv2.destroyAllWindows()
        except:
            pass

        try:
            world.debug.clear()
        except:
            pass

        print("Navigation complete.")


if __name__ == "__main__":
    main()
