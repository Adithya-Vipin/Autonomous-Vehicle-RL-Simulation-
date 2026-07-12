import carla
import math

def dist(a, b):
    return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)

client = carla.Client("localhost", 2000)
client.set_timeout(5.0)

world = client.get_world()
m = world.get_map()

walkers = list(world.get_actors().filter("walker.pedestrian*"))
print("Found walkers:", len(walkers))

if not walkers:
    print("No walkers found.")
    exit()

# Acceptable pedestrian lanes in CARLA 0.9.9
PED_LANES = {
    carla.LaneType.Sidewalk,
    carla.LaneType.Shoulder,
    carla.LaneType.Parking,
}

print("Generating waypoints...")
wps = m.generate_waypoints(1.0)

print("Filtering pedestrian lane types...")
sidewalk_wps = [wp for wp in wps if wp.lane_type in PED_LANES]

print("Sidewalk waypoints found:", len(sidewalk_wps))

if len(sidewalk_wps) == 0:
    print("No pedestrian-lane waypoints found! Move spectator closer to sidewalks!")
    exit()

for walker in walkers:
    loc = walker.get_location()

    nearest = min(sidewalk_wps, key=lambda wp: dist(loc, wp.transform.location))
    newloc = nearest.transform.location
    newloc.z += 0.3

    walker.set_location(newloc)
    print(f"Walker {walker.id} teleported → {newloc}")

print("DONE.")
