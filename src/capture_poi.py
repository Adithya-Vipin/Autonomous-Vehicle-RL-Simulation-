"""
capture_poi.py
Usage (example):
    python src/capture_poi.py --label "Hospital_1" --type hospital
This script will read the current spectator transform (or an ego if you pass --use-ego),
find the nearest map waypoint, and save the transform + metadata to a JSON file:
    data/pois.json
"""

import sys, os, json, argparse
CARLA_PYTHONAPI_ROOT = r"C:\CARLA_0.9.9\WindowsNoEditor\PythonAPI"
sys.path.append(os.path.join(CARLA_PYTHONAPI_ROOT, "carla"))
sys.path.append(os.path.join(CARLA_PYTHONAPI_ROOT, "carla", "agents"))

import carla, time

POI_FILE = os.path.join("data", "pois.json")
os.makedirs("data", exist_ok=True)

def load_pois():
    if os.path.exists(POI_FILE):
        with open(POI_FILE, "r") as f:
            return json.load(f)
    return {}

def save_pois(d):
    with open(POI_FILE, "w") as f:
        json.dump(d, f, indent=2)

def tf_to_dict(tf):
    return {
        "location": {"x": tf.location.x, "y": tf.location.y, "z": tf.location.z},
        "rotation": {"pitch": tf.rotation.pitch, "yaw": tf.rotation.yaw, "roll": tf.rotation.roll}
    }

def dict_to_tf(d):
    loc = carla.Location(d["location"]["x"], d["location"]["y"], d["location"]["z"])
    rot = carla.Rotation(d["rotation"]["pitch"], d["rotation"]["yaw"], d["rotation"]["roll"])
    return carla.Transform(loc, rot)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="Label/name for POI (e.g. Hospital_1)")
    parser.add_argument("--type", default="generic", help="POI type (hospital, school, police, etc.)")
    parser.add_argument("--use-ego", action="store_true", help="Use an existing ego vehicle location instead of spectator")
    parser.add_argument("--nearest-wp", action="store_true", help="Snap POI to nearest waypoint on road (default off)")
    args = parser.parse_args()

    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(10.0)
    world = client.get_world()

    # prefer ego if requested and present
    tf = None
    if args.use_ego:
        vehicles = world.get_actors().filter("vehicle.*")
        if vehicles:
            ego = vehicles[0]
            tf = ego.get_transform()
            print("Using ego transform (vehicle id={}): {}".format(ego.id, tf.location))
        else:
            print("No vehicle found, falling back to spectator location.")
    if tf is None:
        # spectator transform
        spec = world.get_spectator()
        tf = spec.get_transform()
        print("Using spectator transform:", tf.location)

    if args.nearest_wp:
        mp = world.get_map()
        wp = mp.get_waypoint(tf.location, project_to_road=True)
        if wp is not None:
            tf = wp.transform
            print("Snapped to waypoint at", tf.location)

    pois = load_pois()
    label = args.label
    if label in pois:
        print(f"Warning: label {label} already exists and will be overwritten.")

    pois[label] = {
        "type": args.type,
        "transform": tf_to_dict(tf),
        "created": time.time()
    }

    save_pois(pois)
    print(f"Saved POI '{label}' of type '{args.type}' to {POI_FILE}")

if __name__ == "__main__":
    main()
