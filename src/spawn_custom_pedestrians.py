import carla
import random
import time

NUM_PEDS = 30
WALK_SPEED = 1.5   # m/s

def get_sidewalk_waypoints(world):
    amap = world.get_map()
    all_wps = amap.generate_waypoints(1.0)
    return [wp for wp in all_wps if wp.lane_type == carla.LaneType.Sidewalk]

def main():
    client = carla.Client("localhost", 2000)
    client.set_timeout(5.0)
    world = client.get_world()

    sidewalk_wps = get_sidewalk_waypoints(world)
    if len(sidewalk_wps) == 0:
        print("❌ ERROR: No sidewalk waypoints found!")
        return

    walker_bp = random.choice(
        world.get_blueprint_library().filter("walker.*")
    )

    spawned_ids = []

    for _ in range(NUM_PEDS):
        wp = random.choice(sidewalk_wps)
        loc = wp.transform.location
        loc.z = 1.0

        walker = world.spawn_actor(walker_bp, carla.Transform(loc))
        walker.set_max_speed(WALK_SPEED)
        spawned_ids.append(walker.id)

        print("Spawned pedestrian:", walker.id)

    print("✅ Finished spawning pedestrians")
    print("Next: Run custom_pedestrian_brain.py to make them move.")

if __name__ == "__main__":
    main()
