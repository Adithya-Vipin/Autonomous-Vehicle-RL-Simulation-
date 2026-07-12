import carla
import time
import random
import math

WALK_SPEED = 1.5
CROSS_SPEED = 2.0

def dist(a, b):
    return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)

def get_sidewalk_waypoints(world):
    amap = world.get_map()
    all_wps = amap.generate_waypoints(1.0)
    return [wp for wp in all_wps if wp.lane_type == carla.LaneType.Sidewalk]

def get_crosswalks(world):
    amap = world.get_map()
    all_wps = amap.generate_waypoints(1.0)
    return [wp for wp in all_wps if wp.lane_type == carla.LaneType.Crosswalk]

def get_traffic_light_for_location(world, location):
    actors = world.get_actors().filter("traffic.traffic_light")
    for tl in actors:
        if dist(tl.get_transform().location, location) < 25:
            return tl
    return None

def main():
    client = carla.Client("localhost", 2000)
    client.set_timeout(5.0)
    world = client.get_world()

    sidewalk_wps = get_sidewalk_waypoints(world)
    crosswalk_wps = get_crosswalks(world)

    walkers = [actor for actor in world.get_actors() if "walker" in actor.type_id]

    print("Controlling walkers:", len(walkers))

    walker_targets = {}

    while True:
        for w in walkers:
            loc = w.get_location()

            if w.id not in walker_targets:
                walker_targets[w.id] = random.choice(sidewalk_wps).transform.location

            target = walker_targets[w.id]

            # If reached target -> assign a new one
            if dist(loc, target) < 1.5:
                walker_targets[w.id] = random.choice(sidewalk_wps).transform.location
                continue

            # Check if walker is near a crosswalk
            nearest_cross = min(crosswalk_wps, key=lambda wp: dist(loc, wp.transform.location))
            near_cross = dist(loc, nearest_cross.transform.location) < 3.5

            if near_cross:
                tl = get_traffic_light_for_location(world, nearest_cross.transform.location)
                if tl is not None:
                    state = tl.state
                    # RED → safe to cross
                    if state == carla.TrafficLightState.Red:
                        w.set_max_speed(CROSS_SPEED)
                    else:
                        # Wait
                        w.set_max_speed(0.0)
                        continue

            # Move toward target
            direction = target - loc
            direction.z = 0
            direction = direction.make_unit_vector()

            new_loc = carla.Location(
                loc.x + direction.x * 0.1,
                loc.y + direction.y * 0.1,
                loc.z
            )

            w.set_location(new_loc)

        world.tick()
        time.sleep(0.05)

if __name__ == "__main__":
    main()
