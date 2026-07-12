# spawn_traffic_persistent.py
# Robust spawner: avoids 2-wheelers, uses Traffic Manager on port 8000,
# sets autopilot and varied speed, and DOES NOT destroy vehicles (persistent).
import carla, random, time

NUM_VEHICLES = 40
TM_PORT = 8000

def is_four_wheeler(bp):
    if bp.has_attribute('number_of_wheels'):
        try:
            return int(bp.get_attribute('number_of_wheels')) >= 4
        except:
            return True
    return True

def main():
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    bp_lib = world.get_blueprint_library()
    vehicle_bps = [b for b in bp_lib.filter('vehicle.*') if is_four_wheeler(b)]

    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        print("No spawn points available.")
        return

    random.shuffle(spawn_points)
    tm = client.get_trafficmanager(TM_PORT)
    tm.set_global_distance_to_leading_vehicle(2.0)

    spawned = []
    for i, sp in enumerate(spawn_points):
        if len(spawned) >= NUM_VEHICLES:
            break
        bp = random.choice(vehicle_bps)
        vehicle = world.try_spawn_actor(bp, sp)
        if vehicle is None:
            continue
        # vary speed and behavior
        tm.vehicle_percentage_speed_difference(vehicle, random.randint(-20, 20))
        tm.force_lane_change(vehicle, True)
        vehicle.set_autopilot(True, TM_PORT)
        spawned.append(vehicle)
        print(f"Spawned {vehicle.type_id} id={vehicle.id}")

    print(f"Spawned {len(spawned)} vehicles. They should drive now.")
    print("Spawner will keep running to preserve vehicles (Ctrl+C to stop).")
    try:
        while True:
            time.sleep(10)
    except KeyboardInterrupt:
        print("Spawner interrupted. Exiting but leaving vehicles alive in world.")

if __name__ == '__main__':
    main()
