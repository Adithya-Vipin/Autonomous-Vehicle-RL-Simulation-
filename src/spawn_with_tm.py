# spawn_with_tm.py
# Robust spawner that immediately binds each vehicle to Traffic Manager (TM) and enforces rules.
# Usage: python src/spawn_with_tm.py
import carla, random, time, sys, math

NUM_VEHICLES = 70   # tweak up/down
TM_PORT = 8000
MAX_ATTEMPTS = 8

def is_four_wheeler(bp):
    if bp.has_attribute('number_of_wheels'):
        try:
            return int(bp.get_attribute('number_of_wheels')) >= 4
        except:
            return True
    return True

def main():
    client = carla.Client('localhost', 2000)
    client.set_timeout(20.0)
    world = client.get_world()
    mapname = world.get_map().name
    print("Map:", mapname)

    bp_lib = world.get_blueprint_library()
    veh_bps = [b for b in bp_lib.filter('vehicle.*') if is_four_wheeler(b)]
    if not veh_bps:
        print("No vehicle blueprints found!"); return

    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        print("No spawn points found!"); return

    tm = client.get_trafficmanager(TM_PORT)
    try:
        tm.set_global_distance_to_leading_vehicle(2.0)
    except Exception:
        pass

    random.shuffle(spawn_points)
    spawned = []
    attempts = 0
    idx = 0

    while len(spawned) < NUM_VEHICLES and attempts < len(spawn_points)*MAX_ATTEMPTS:
        sp = spawn_points[idx % len(spawn_points)]
        idx += 1
        attempts += 1
        yaw = sp.rotation.yaw + random.uniform(-20, 20)
        spawn = carla.Transform(sp.location, carla.Rotation(pitch=sp.rotation.pitch, yaw=yaw, roll=sp.rotation.roll))
        bp = random.choice(veh_bps)
        try:
            actor = world.try_spawn_actor(bp, spawn)
            if actor is None:
                continue
            # attach to TM and enforce rules
            try:
                actor.set_autopilot(True, TM_PORT)
            except TypeError:
                actor.set_autopilot(True)
            try:
                tm.ignore_lights_percentage(actor, 0)
            except Exception:
                pass
            try:
                tm.force_lane_change(actor, False)
            except Exception:
                pass
            try:
                tm.vehicle_percentage_speed_difference(actor, random.randint(-8,4))
            except Exception:
                pass

            spawned.append(actor)
            print("Spawned", actor.type_id, "id=", actor.id)
        except Exception as e:
            # ignore spawn errors (collisions)
            # print("spawn error:", e)
            continue

    print(f"Requested {NUM_VEHICLES}, successfully spawned {len(spawned)} after {attempts} attempts.")
    print("Keeping spawner running to keep actors alive. Ctrl+C to stop (actors remain).")
    try:
        while True:
            time.sleep(3)
    except KeyboardInterrupt:
        print("Spawner interrupted. Exiting (actors remain).")

if __name__ == '__main__':
    main()
