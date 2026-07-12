# teleport_spectator_to_any_sidewalk.py (updated, tolerant)
# Tries several ways to find sidewalk waypoints and teleports the spectator above one.
# Save as src/teleport_spectator_to_any_sidewalk.py

import carla, math, sys, time, random

client = carla.Client('localhost', 2000)
client.set_timeout(5.0)
world = client.get_world()
amap = world.get_map()

def is_sidewalk_waypoint(wp):
    # tolerant checks for different CARLA versions
    try:
        lt = wp.lane_type
        # Some bindings show an Enum object; convert to string safely
        s = str(lt).lower()
        if 'sidewalk' in s:
            return True
    except Exception:
        pass
    # fallback: check lane_type name attribute if present
    try:
        if hasattr(wp, 'lane_type') and hasattr(wp.lane_type, 'name'):
            if 'sidewalk' in wp.lane_type.name.lower():
                return True
    except Exception:
        pass
    # Last resort: heuristics — many sidewalk waypoints have lane_type value > 100 or
    # specific numeric codes depending on CARLA version. We'll also test textual repr.
    try:
        if 'Sidewalk' in repr(wp.lane_type) or 'sidewalk' in repr(wp.lane_type).lower():
            return True
    except Exception:
        pass

    return False

def find_sidewalk_waypoint():
    # Primary: iterate generate_waypoints (coarse step) and test with is_sidewalk_waypoint
    for step in (1.0, 2.0, 5.0):
        try:
            wps = amap.generate_waypoints(step)
        except Exception:
            wps = []
        random.shuffle(wps)
        for wp in wps:
            try:
                if is_sidewalk_waypoint(wp):
                    return wp
            except Exception:
                continue
    # Secondary: sample spawn points, look near them
    try:
        sps = amap.get_spawn_points()
        for sp in sps:
            # get waypoint at spawn point location and test neighbors
            try:
                wp = amap.get_waypoint(sp.location, project_to_road=False)
            except Exception:
                wp = None
            if wp:
                # check nearby offsets
                for dx in (-5,0,5):
                    for dy in (-5,0,5):
                        try:
                            p = carla.Location(x=sp.location.x+dx, y=sp.location.y+dy, z=sp.location.z)
                            wp2 = amap.get_waypoint(p, project_to_road=False)
                            if wp2 and is_sidewalk_waypoint(wp2):
                                return wp2
                        except Exception:
                            pass
    except Exception:
        pass
    return None

def teleport_spectator_above(wp):
    loc = wp.transform.location
    yaw = wp.transform.rotation.yaw if hasattr(wp.transform, 'rotation') else 0.0
    # Slight offset back so spectator doesn't clip into geometry
    spec = carla.Transform(
        carla.Location(x=loc.x-2.0, y=loc.y-2.0, z=6.0),
        carla.Rotation(pitch=-60.0, yaw=yaw, roll=0.0)
    )
    sp = world.get_spectator()
    sp.set_transform(spec)
    print(f"✅ Spectator teleported to approx sidewalk location ({loc.x:.2f}, {loc.y:.2f}, {loc.z:.2f})")

def main():
    print("Map:", amap.name)
    print("Searching sidewalk waypoint (tolerant)... this may take a few seconds.")
    wp = find_sidewalk_waypoint()
    if not wp:
        print("❌ Could not find any sidewalk waypoint using tolerant search.")
        print("Run diagnose_navmesh.py to get details or try moving spectator manually.")
        return
    teleport_spectator_above(wp)
    print("Now run: python src/diagnose_navmesh.py  and then python src/spawn_sidewalk_near_spectator.py")

if __name__ == "__main__":
    main()
