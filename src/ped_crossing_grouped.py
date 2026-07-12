"""
ped_crossing_grouped.py

Grouped pedestrian crossing controller:
 - Walkers move on sidewalks (requires controllers attached)
 - When near curb, walkers queue into a group for that traffic light
 - When TL becomes RED (vehicles stopped) OR queue reaches GROUP_SIZE,
   all queued walkers are commanded to cross together (group go_to)
 - After crossing they resume normal sidewalk navigation (the walker navigator can take over)
"""

import carla, time, math, random, collections
from collections import defaultdict

# Parameters
NEAR_CURB_DIST = 6.0
SCAN_RADIUS = 20.0
CROSS_TARGET_OFFSET = 3.5
RECHECK_SECONDS = 0.8
WALK_SPEED = 1.2
WAIT_SPEED = 0.0
GROUP_SIZE = 4           # group size threshold to trigger crossing early
MAX_WAIT_BEFORE_FORCE = 10.0  # seconds - force cross if waiting too long (optional)

# helpers
def dist(a,b):
    return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)

def compute_opposite_target(tl_loc, curb_loc, offset=CROSS_TARGET_OFFSET):
    dx = curb_loc.x - tl_loc.x
    dy = curb_loc.y - tl_loc.y
    L = math.hypot(dx, dy)
    if L == 0: return carla.Location(x=curb_loc.x + offset, y=curb_loc.y, z=curb_loc.z)
    nx, ny = -(dx/L), -(dy/L)
    return carla.Location(x=curb_loc.x + nx*offset, y=curb_loc.y + ny*offset, z=curb_loc.z)

# connect
client = carla.Client('localhost',2000); client.set_timeout(5.0)
world = client.get_world(); _map = world.get_map()
traffic_lights = list(world.get_actors().filter('traffic.traffic_light*'))

print("Found TLs:", len(traffic_lights))
waypoints = _map.generate_waypoints(1.0)
sidewalk_wps = [wp for wp in waypoints if wp.lane_type == carla.LaneType.Sidewalk]
tl_sidewalks = {}
for tl in traffic_lights:
    tl_loc = tl.get_transform().location
    candidates = [wp.transform.location for wp in sidewalk_wps if dist(wp.transform.location, tl_loc) <= SCAN_RADIUS]
    tl_sidewalks[tl.id] = candidates
    # print("TL",tl.id,"cands",len(candidates))

# queue struct: tl_id -> list of (walker, time_joined)
queues = defaultdict(list)
last_cross_time = defaultdict(lambda: 0.0)

def build_ctrl_map():
    ctrl_map={}
    for c in world.get_actors().filter("controller.ai.walker"):
        p=c.get_parent()
        if p: ctrl_map[p.id]=c
    return ctrl_map

print("Starting grouped crossing loop (Ctrl-C to stop)")
try:
    while True:
        walkers = list(world.get_actors().filter('walker.pedestrian.*'))
        ctrl_map = build_ctrl_map()
        now = time.time()

        # gather queue candidates
        for w in walkers:
            wloc = w.get_location()
            # nearest TL
            nearest_tl=None; nd=float('inf')
            for tl in traffic_lights:
                d=dist(wloc, tl.get_transform().location)
                if d<nd:
                    nd=d; nearest_tl=tl
            if nearest_tl is None or nd>SCAN_RADIUS: 
                continue
            tl_id = nearest_tl.id
            curb_locs = tl_sidewalks.get(tl_id,[])
            if not curb_locs: continue
            # nearest curb
            nearest_curb = min(curb_locs, key=lambda L: dist(L, wloc))
            if dist(wloc, nearest_curb) <= NEAR_CURB_DIST:
                # walker near curb -> join queue if not already in it
                in_queue = any(w.id==entry[0].id for entry in queues[tl_id])
                if not in_queue:
                    queues[tl_id].append((w, now))
                    print(f"Walker {w.id} queued at TL {tl_id} (queue now {len(queues[tl_id])})")
                # ensure walker waits at curb
                ctrl = ctrl_map.get(w.id)
                if ctrl:
                    try:
                        ctrl.set_max_speed(WAIT_SPEED)
                        ctrl.go_to_location(carla.Location(x=nearest_curb.x, y=nearest_curb.y, z=nearest_curb.z+0.1))
                    except:
                        pass

        # check each TL queue for crossing condition
        to_clear = []
        for tl in traffic_lights:
            q = queues.get(tl.id, [])
            if not q: continue
            tl_state = tl.get_state()
            # force cross if red OR queue large OR waited too long
            queue_size = len(q)
            waited_long = any((now - entry[1]) >= MAX_WAIT_BEFORE_FORCE for entry in q)
            should_cross = (tl_state == carla.TrafficLightState.Red) or (queue_size >= GROUP_SIZE) or waited_long
            if should_cross and (now - last_cross_time[tl.id] > 1.0):
                # compute target from curb of first in queue
                first_walker = q[0][0]
                wloc = first_walker.get_location()
                curb_loc = min(tl_sidewalks.get(tl.id,[]), key=lambda L: dist(L,wloc)) if tl_sidewalks.get(tl.id) else wloc
                target = compute_opposite_target(tl.get_transform().location, curb_loc, offset=CROSS_TARGET_OFFSET)
                # instruct all queued walkers to go_to target with WALK_SPEED
                ctrl_map = build_ctrl_map()
                print(f"TL {tl.id} crossing group of {len(q)} walkers -> target {target}")
                for (walker, t0) in q:
                    ctrl = ctrl_map.get(walker.id)
                    if ctrl:
                        try:
                            ctrl.set_max_speed(WALK_SPEED)
                            ctrl.go_to_location(target)
                        except:
                            pass
                last_cross_time[tl.id] = now
                # mark to clear this queue after short delay
                to_clear.append((tl.id, now))

        # remove queues that were triggered a bit earlier (allow walkers to leave)
        for (tlid, t0) in to_clear:
            # clear queue after 4 sec (adjustable)
            if time.time() - t0 > 4.0:
                queues.pop(tlid, None)

        time.sleep(RECHECK_SECONDS)

except KeyboardInterrupt:
    print("Interrupted, exiting grouped controller.")
except Exception as e:
    print("Error:", e)
