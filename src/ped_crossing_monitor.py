"""
ped_crossing_monitor.py
Simple monitor that logs pedestrian queue/crossing events to CSV for your demo metrics.
Writes to: runs/ped_crossing_log.csv (appends)
"""

import carla, time, math, csv, os
from collections import defaultdict

OUT_DIR = "runs"
OUT_FILE = os.path.join(OUT_DIR, "ped_crossing_log.csv")
if not os.path.exists(OUT_DIR): os.makedirs(OUT_DIR)

client = carla.Client('localhost',2000); client.set_timeout(5.0)
world = client.get_world()
_map = world.get_map()
tl_list = list(world.get_actors().filter('traffic.traffic_light*'))
waypoints = _map.generate_waypoints(1.0)
sidewalk_wps = [wp for wp in waypoints if wp.lane_type == carla.LaneType.Sidewalk]

def dist(a,b):
    return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)

def nearest_tl_to_location(loc):
    best=None; bd=1e9
    for tl in tl_list:
        d = dist(loc, tl.get_transform().location)
        if d < bd:
            bd = d; best = tl
    return best, bd

# open csv and write header if needed
need_header = not os.path.exists(OUT_FILE)
f = open(OUT_FILE, "a", newline="")
writer = csv.writer(f)
if need_header:
    writer.writerow(["timestamp","walker_id","tl_id","event","x","y","z"])

print("Monitor started, logging to", OUT_FILE)
seen_states = {}  # (walker_id, tl_id) -> last_event

try:
    while True:
        walkers = list(world.get_actors().filter('walker.pedestrian.*'))
        for w in walkers:
            try:
                loc = w.get_location()
            except:
                continue
            tl, d = nearest_tl_to_location(loc)
            if tl is None: continue
            if d > 25.0: continue
            # event heuristics:
            # if walker near curb (<6m) -> 'queued'
            # if walker moved across (distance to TL side changed sign) -> 'crossed'
            event = None
            if d <= 6.0:
                event = "queued"
            else:
                # if previously queued then now farther away -> crossed/left
                prev = seen_states.get((w.id, tl.id))
                if prev == "queued" and d > 7.5:
                    event = "crossed"
            if event:
                seen_states[(w.id, tl.id)] = event
                ts = time.time()
                writer.writerow([ts, w.id, tl.id, event, loc.x, loc.y, loc.z])
                f.flush()
                print(f"{time.strftime('%H:%M:%S')} walker {w.id} TL {tl.id} -> {event}")
        time.sleep(0.8)
except KeyboardInterrupt:
    print("Monitor stopped by user.")
finally:
    f.close()
