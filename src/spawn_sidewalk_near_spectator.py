# spawn_sidewalk_near_spectator.py
# Save to: src/spawn_sidewalk_near_spectator.py

import carla, random, time, sys, math
from pathlib import Path

NUM_PEDS = 30
SEARCH_RADIUS = 60.0   # meters around spectator to look for sidewalks
WALK_SPEED = 1.4

def dist(a,b):
    return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)

def main():
    client = carla.Client('localhost', 2000)
    client.set_timeout(5.0)
    world = client.get_world()

    spec = world.get_spectator()
    spec_loc = spec.get_transform().location
    print("Spectator loc:", spec_loc)

    amap = world.get_map()
    all_wps = amap.generate_waypoints(1.0)
    sidewalk_wps = [wp for wp in all_wps if wp.lane_type == carla.LaneType.Sidewalk]

    # filter to only those near spectator
    near_sidewalks = [wp for wp in sidewalk_wps if dist(wp.transform.location, spec_loc) <= SEARCH_RADIUS]

    print(f"All sidewalk waypoints found: {len(sidewalk_wps)}")
    print(f"Sidewalk waypoints within {SEARCH_RADIUS} m of spectator: {len(near_sidewalks)}")

    if len(near_sidewalks) == 0:
        print("\n❌ No nearby sidewalk waypoints found!")
        print(" - Move the spectator in the CARLA window to a place with sidewalks and re-run this script.")
        print(" - Try a larger SEARCH_RADIUS or run diagnose_navmesh.py to inspect navmesh.")
        return

    bp_lib = world.get_blueprint_library()
    walker_bps = bp_lib.filter("walker.pedestrian.*")
    if len(walker_bps) == 0:
        print("❌ No walker blueprints found in the blueprint library.")
        return

    spawned = []
    for i in range(NUM_PEDS):
        wp = random.choice(near_sidewalks)
        loc = wp.transform.location
        # raise a bit to avoid spawn collisions
        loc.z += 0.3
        transform = carla.Transform(loc, wp.transform.rotation)
        bp = random.choice(walker_bps)
        try:
            actor = world.try_spawn_actor(bp, transform)
            if actor:
                actor.set_simulate_physics(False)  # walker actors often should not have physics enabled
                # store a custom attribute for speed (scripted brain will use it)
                try:
                    actor.set_max_speed(WALK_SPEED)
                except Exception:
                    pass
                spawned.append(actor)
                print(f"Spawned walker id={actor.id} at {loc}")
            else:
                # try again with slight offset
                loc.x += (random.random()-0.5)*1.5
                loc.y += (random.random()-0.5)*1.5
                transform = carla.Transform(loc, wp.transform.rotation)
                actor = world.try_spawn_actor(bp, transform)
                if actor:
                    spawned.append(actor)
                    print(f"Spawned walker id={actor.id} (2nd attempt) at {loc}")
        except Exception as e:
            print("spawn error:", e)

    print(f"\nSpawned walkers: {len(spawned)} (requested {NUM_PEDS})")
    print("✅ Done. Next run your pedestrian controller brain to make them walk:")
    print("  python src/custom_pedestrian_brain.py")
    print("Note: If many spawned walkers are missing or stuck, move spectator closer to sidewalks and try again.")

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print("ERROR:", e)
        raise
