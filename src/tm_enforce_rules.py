# tm_enforce_rules.py
# Bind all vehicles to Traffic Manager properly and enforce safe behaviour:
# - bind to TM port
# - obey traffic lights
# - disable aggressive lane-hopping
# - set conservative speed differences
# - teleport badly stuck vehicles to nearest waypoint (optional)

import carla, time, random, math

TM_PORT = 8000
MAX_TELEPORT_DISTANCE = 5.0   # meters: if vehicle appears off-road / stuck, teleport to nearest waypoint
SPEED_DIFF_MIN = -10          # percentage (-10 => up to 10% faster than limit)
SPEED_DIFF_MAX = 5            # percentage

client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
world = client.get_world()
tm = client.get_trafficmanager(TM_PORT)

# Global TM settings
try:
    tm.set_global_distance_to_leading_vehicle(2.0)
except Exception:
    pass

actors = list(world.get_actors().filter('vehicle.*'))
print("Found vehicles:", len(actors))

# helper: teleport actor to nearest drivable waypoint if far from road
def teleport_to_waypoint_if_stuck(actor):
    loc = actor.get_location()
    map = world.get_map()
    wp = map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
    if wp is None:
        return False
    dist = math.hypot(loc.x - wp.transform.location.x, loc.y - wp.transform.location.y)
    if dist > MAX_TELEPORT_DISTANCE:
        # move slightly forward on waypoint to avoid collisions
        target = carla.Transform(wp.transform.location + wp.transform.get_forward_vector()*1.0, wp.transform.rotation)
        try:
            actor.set_transform(target)
            print(f"Teleported actor {actor.id} to waypoint (dist {dist:.1f})")
            return True
        except Exception as e:
            print("Teleport error for", actor.id, e)
            return False
    return False

# Bind each vehicle to Traffic Manager and set conservative behavior
for v in actors:
    try:
        # teleport if stuck (optional)
        teleported = teleport_to_waypoint_if_stuck(v)

        # make sure autopilot is set to use TM port (CARLA 0.9.9 compatible)
        # use the 2-arg set_autopilot if available, otherwise fallback to single arg
        try:
            v.set_autopilot(True, TM_PORT)
        except TypeError:
            v.set_autopilot(True)

        # enforce obeying lights
        try:
            tm.ignore_lights_percentage(v, 0)   # 0% ignore => obey lights
        except Exception:
            # some TM versions may not have ignore_lights_percentage; ignore if missing
            pass

        # discourage risky lane changes
        try:
            tm.force_lane_change(v, False)
        except Exception:
            pass

        # give small speed variance (not huge)
        try:
            tm.vehicle_percentage_speed_difference(v, random.randint(SPEED_DIFF_MIN, SPEED_DIFF_MAX))
        except Exception:
            pass

        # (optional) set a low car-following distance for denser traffic
        try:
            tm.distance_to_leading_vehicle(v, 2.0)
        except Exception:
            pass

    except Exception as e:
        print("Error configuring vehicle", v.id, e)

print("TM enforcement complete. Waiting 3 seconds for vehicles to react...")
time.sleep(3)

# print brief speed snapshot
import math
vehicles = list(world.get_actors().filter('vehicle.*'))
for v in vehicles[:20]:
    vel = v.get_velocity()
    speed = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
    loc = v.get_location()
    print(f"id={v.id} | {v.type_id} | speed={speed:.2f} m/s | loc=({loc.x:.1f},{loc.y:.1f},{loc.z:.1f})")

print("Done. If some vehicles are still odd, run this script again or restart spawning (stuck vehicles may need teleport/respawn).")
