"""
ped_crossing_controller_robust.py

Heuristic pedestrian crossing controller:
 - Walkers walk on sidewalks (assumes controllers attached & walkers spawned)
 - When a walker is near a curb/crosswalk and the nearby traffic light is GREEN/YELLOW
   for vehicles, the walker is commanded to stop at the curb.
 - When the traffic light is RED (vehicles stopped) the walker is allowed to cross
   (a short go_to_location on the opposite sidewalk side is issued).

Notes:
 - Tweak NEAR_CURB_DIST and CROSS_TARGET_OFFSET to fit your map.
 - This uses vehicle traffic-light state as a proxy for pedestrian signal.
 - Requires walkers + controller.ai.walker present.
"""

import carla
import time
import math
import collections
import random

# Parameters — tune these for your map
NEAR_CURB_DIST = 6.0        # how close to a curb counts as "waiting to cross"
SCAN_RADIUS = 20.0          # radius to search for sidewalk waypoints around traffic light
CROSS_TARGET_OFFSET = 3.0   # how far across the road to place the crossing target
RECHECK_SECONDS = 1.0       # main loop sleep
WALK_SPEED = 1.2            # pedestrian walking speed (m/s)
WAIT_SPEED = 0.0            # speed while waiting

def distance(a, b):
    return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)

def vec2(a):
    return (a.x, a.y)

def dot2(a, b):
    return a[0]*b[0] + a[1]*b[1]

def sub2(a, b):
    return (a[0]-b[0], a[1]-b[1])

def length2(a):
    return math.sqrt(a[0]*a[0] + a[1]*a[1])

def normalize2(a):
    L = length2(a)
    if L == 0:
        return (0.0, 0.0)
    return (a[0]/L, a[1]/L)

def add2(a, b):
    return (a[0]+b[0], a[1]+b[1])

def scale2(a, s):
    return (a[0]*s, a[1]*s)

def to_loc2d(loc):
    return (loc.x, loc.y)

# Main
client = carla.Client('localhost', 2000)
client.set_timeout(5.0)
world = client.get_world()
_map = world.get_map()

print("Loading traffic lights...")
traffic_lights = list(world.get_actors().filter('traffic.traffic_light*'))
print(f"Found {len(traffic_lights)} traffic lights")

# Build sidewalk waypoint cache once (resolution 1.0)
print("Generating waypoints (this may take a second)...")
all_wps = _map.generate_waypoints(1.0)
sidewalk_wps = [wp for wp in all_wps if wp.lane_type == carla.LaneType.Sidewalk]
print("Sidewalk waypoints:", len(sidewalk_wps))

# Build a mapping: traffic_light -> (list of nearby sidewalk waypoint locations)
tl_sidewalks = {}
for tl in traffic_lights:
    tl_loc = tl.get_transform().location
    nearby = [wp for wp in sidewalk_wps if distance(wp.transform.location, tl_loc) <= SCAN_RADIUS]
    # reduce to locations (Vector3)
    nearby_locs = [wp.transform.location for wp in nearby]
    tl_sidewalks[tl.id] = nearby_locs
    print(f"TL id={tl.id} @ {tl_loc} -> {len(nearby_locs)} sidewalk candidates")

# Utility: find nearest sidewalk "curb" location for a walker near a particular traffic light
def find_closest_curb_for_walker(w_loc, tl_locs):
    if not tl_locs:
        return None
    nearest = min(tl_locs, key=lambda L: distance(L, w_loc))
    return nearest

# Utility: find approximate opposite curb target (project across the traffic light)
def compute_opposite_target(tl_loc, curb_loc, offset=CROSS_TARGET_OFFSET):
    # direction from TL center to curb, then flip and move across by offset
    dx = curb_loc.x - tl_loc.x
    dy = curb_loc.y - tl_loc.y
    # normalize and flip
    L = math.hypot(dx, dy)
    if L == 0:
        # fallback: random small displacement
        return carla.Location(x=curb_loc.x + offset, y=curb_loc.y, z=curb_loc.z)
    nx = -(dx / L)
    ny = -(dy / L)
    # target
    tx = curb_loc.x + nx * offset
    ty = curb_loc.y + ny * offset
    tz = curb_loc.z
    return carla.Location(x=tx, y=ty, z=tz)

# Build controller map (walker id -> controller)
def build_controller_map():
    controllers = list(world.get_actors().filter("controller.ai.walker"))
    ctrl_map = {}
    for c in controllers:
        parent = c.get_parent()
        if parent:
            ctrl_map[parent.id] = c
    return ctrl_map

print("Ready. Starting main loop. (Ctrl-C to stop)")

try:
    while True:
        walkers = list(world.get_actors().filter("walker.pedestrian.*"))
        if not walkers:
            print("No walkers found. Spawn walkers first.")
            time.sleep(RECHECK_SECONDS)
            continue

        ctrl_map = build_controller_map()
        # for each walker, find nearest traffic light within SCAN_RADIUS and act
        for walker in walkers:
            try:
                wloc = walker.get_location()
            except Exception:
                continue

            # find nearest traffic light by distance
            nearest_tl = None
            nearest_d = float('inf')
            for tl in traffic_lights:
                tl_loc = tl.get_transform().location
                d = distance(wloc, tl_loc)
                if d < nearest_d:
                    nearest_d = d
                    nearest_tl = tl

            # if no tl or tl far away skip
            if nearest_tl is None or nearest_d > SCAN_RADIUS:
                # walker not near an intersection / traffic light -- let it behave normally
                continue

            tl = nearest_tl
            tl_state = tl.get_state()
            # states: carla.TrafficLightState.Red / Green / Yellow / Unknown
            # We'll allow crossing when tl_state == Red (vehicles stopped)
            # If Green or Yellow -> walkers wait

            # find curb (closest sidewalk point to walker among tl_sidewalks)
            tl_locs = tl_sidewalks.get(tl.id, [])
            if not tl_locs:
                # no cached sidewalks for this TL
                continue

            curb = find_closest_curb_for_walker(wloc, tl_locs)
            if curb is None:
                continue

            # distance to curb
            d_to_curb = distance(wloc, curb)

            # is walker near curb? only then handle crossing logic
            if d_to_curb <= NEAR_CURB_DIST:
                # get controller attached to this walker
                ctrl = ctrl_map.get(walker.id, None)
                if ctrl is None:
                    # no controller - skip
                    continue

                # If vehicles GREEN or YELLOW → walker must stop at curb
                if tl_state in (carla.TrafficLightState.Green, carla.TrafficLightState.Yellow):
                    # stop (use go_to_location to current curb and set speed 0)
                    try:
                        ctrl.set_max_speed(WAIT_SPEED)
                        # command it to stay at curb (small offset safety)
                        curb_loc = carla.Location(x=curb.x, y=curb.y, z=curb.z + 0.1)
                        ctrl.go_to_location(curb_loc)
                    except Exception:
                        pass
                else:
                    # tl_state == Red OR unknown -> allow crossing
                    # compute target across road
                    try:
                        tl_loc = tl.get_transform().location
                        target = compute_opposite_target(tl_loc, curb, offset=CROSS_TARGET_OFFSET)
                        ctrl.set_max_speed(WALK_SPEED)
                        ctrl.go_to_location(target)
                    except Exception:
                        pass

            # else walker not close enough to curb — skip
        # loop wait
        time.sleep(RECHECK_SECONDS)

except KeyboardInterrupt:
    print("Interrupted by user — exiting.")
except Exception as e:
    print("Error in main loop:", e)

print("Exiting ped_crossing_controller_robust.py")
