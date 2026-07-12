# diagnose_navmesh.py
import carla, math, sys
c = carla.Client('localhost',2000); c.set_timeout(5.0)
w = c.get_world()
m = w.get_map()
spec = w.get_spectator().get_transform()
loc = spec.location
print("Map:", m.name)
print("Spectator loc: x={:.3f} y={:.3f} z={:.3f}".format(loc.x,loc.y,loc.z))
# try sidewalk and driving waypoints at spectator and offsets
def try_wp(location, lane_type):
    try:
        wp = m.get_waypoint(location, project_to_road=True, lane_type=lane_type)
        return wp
    except Exception:
        return None

print("\nChecking waypoint types at spectator:")
wp_side = try_wp(loc, carla.LaneType.Sidewalk)
wp_drive = try_wp(loc, carla.LaneType.Driving)
print("  Sidewalk waypoint:", "FOUND" if wp_side else "NONE")
print("  Driving waypoint :", "FOUND" if wp_drive else "NONE")

print("\nChecking offsets (5m,10m,20m) around spectator for sidewalks (x/y circle):")
import random
found_any = False
for r in (5,10,20):
    for i in range(8):
        ang = i*(2*math.pi/8)
        cand = carla.Location(loc.x + math.cos(ang)*r, loc.y + math.sin(ang)*r, loc.z+0.5)
        wp = try_wp(cand, carla.LaneType.Sidewalk)
        if wp:
            print(f"  Sidewalk FOUND at offset r={r:.1f} ang={ang:.2f} -> loc=({cand.x:.1f},{cand.y:.1f})")
            found_any = True
            break
    if found_any:
        break
if not found_any:
    print("  No sidewalk waypoints found near spectator in those radii.")
print("\nDone.")
