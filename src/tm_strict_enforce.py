# tm_strict_enforce.py
# Makes TM take control of all vehicles and enforces strict rules:
# - bind vehicles to TM port
# - obey traffic lights (ignore_lights_percentage = 0)
# - prevent forced lane changes
# - assign small speed variance (not random crazy values)
# - teleport badly stuck vehicles to nearest driving waypoint
# - prints a short verification summary

import carla, time, random, math, sys
TM_PORT = 8000
MAX_TELEPORT_DISTANCE = 6.0    # meters: teleport actor if more than this from nearest road waypoint
SPEED_DIFF_MIN = -10           # allow up to 10% slower than speed limit
SPEED_DIFF_MAX = 5             # up to 5% faster

def teleport_to_waypoint_if_stuck(world, actor):
    loc = actor.get_location()
    wp = world.get_map().get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
    if wp is None:
        return False
    dist = math.hypot(loc.x - wp.transform.location.x, loc.y - wp.transform.location.y)
    if dist > MAX_TELEPORT_DISTANCE:
        target = carla.Transform(wp.transform.location + wp.transform.get_forward_vector()*1.0, wp.transform.rotation)
        try:
            actor.set_transform(target)
            return True
        except Exception as e:
            print("Teleport failed for", actor.id, e)
            return False
    return False

def main():
    try:
        client = carla.Client('localhost', 2000)
        client.set_timeout(10.0)
        world = client.get_world()
    except Exception as e:
        print("Connect error:", e); sys.exit(1)

    tm = client.get_trafficmanager(TM_PORT)
    try:
        tm.set_global_distance_to_leading_vehicle(2.0)
    except Exception:
        pass

    vehicles = list(world.get_actors().filter('vehicle.*'))
    print("Found vehicles:", len(vehicles))

    teleported_count = 0
    configured = 0
    for v in vehicles:
        try:
            # teleport stuck ones first
            if teleport_to_waypoint_if_stuck(world, v):
                teleported_count += 1

            # bind to TM and enable TM autopilot if possible
            try:
                v.set_autopilot(True, TM_PORT)
            except TypeError:
                v.set_autopilot(True)

            # enforce obey lights (0% ignore)
            try:
                tm.ignore_lights_percentage(v, 0)
            except Exception:
                # older TM versions may use different names; ignore if missing
                pass

            # prevent forced lane changes by TM
            try:
                tm.force_lane_change(v, False)
            except Exception:
                pass

            # small speed variance
            try:
                tm.vehicle_percentage_speed_difference(v, random.randint(SPEED_DIFF_MIN, SPEED_DIFF_MAX))
            except Exception:
                pass

            configured += 1
        except Exception as e:
            print("Error configuring vehicle", v.id, e)

    print(f"Teleported {teleported_count} vehicles. Configured {configured} vehicles to TM.")
    print("Waiting 3 seconds for TM to take effect...")
    time.sleep(3)

    # optional: print states of first 30 vehicles
    print("\n--- Verification snapshot (first 30 vehicles) ---")
    for v in vehicles[:30]:
        vel = v.get_velocity()
        speed = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
        loc = v.get_location()
        print(f"id={v.id} | {v.type_id} | speed={speed:.2f} m/s | loc=({loc.x:.1f},{loc.y:.1f},{loc.z:.1f})")
    print("--- done ---")

    # Print traffic light count and sample states
    tls = list(world.get_actors().filter('traffic.traffic_light*'))
    print(f"\nTraffic lights found: {len(tls)} (showing up to 10 states)")
    for tl in tls[:10]:
        try:
            st = tl.get_state()
            print(f"tl id={tl.id} | state={st} | location=({tl.get_transform().location.x:.1f},{tl.get_transform().location.y:.1f})")
        except Exception:
            pass

if __name__ == '__main__':
    main()
