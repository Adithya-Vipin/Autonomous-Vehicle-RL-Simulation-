# spawn_traffic.py
# Spawns N vehicles into the CARLA world and enables autopilot via Traffic Manager.
# Usage: conda activate carla37
#        python src/spawn_traffic.py
import carla, random, time

NUM_VEHICLES = 30        # change this to the number of vehicles you want
SAFE_VEHICLES = 100      # max available blueprints; we'll clamp to available spawn points
TM_PORT = 8000           # traffic manager port (default)

def main():
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)

    # Optionally load a map with traffic lights if you want (Town03 has lights)
    # world = client.load_world('Town03')
    world = client.get_world()

    blueprint_library = world.get_blueprint_library()
    vehicle_blueprints = blueprint_library.filter('vehicle.*')

    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        print("No spawn points available in this map.")
        return

    num_to_spawn = min(NUM_VEHICLES, len(spawn_points))
    print(f"Spawning {num_to_spawn} vehicles...")

    # get Traffic Manager
    tm = client.get_trafficmanager(TM_PORT)
    tm.set_global_distance_to_leading_vehicle(2.5)

    spawned_vehicles = []
    random.shuffle(spawn_points)

    try:
        for i in range(num_to_spawn):
            bp = random.choice(vehicle_blueprints)
            # avoid weird blueprints
            if bp.has_attribute('number_of_wheels') and int(bp.get_attribute('number_of_wheels')) == 2:
                # skip motorcycles sometimes if you want only cars; optional
                pass
            transform = spawn_points[i]
            vehicle = world.try_spawn_actor(bp, transform)
            if vehicle is None:
                continue
            # enable autopilot via traffic manager
            vehicle.set_autopilot(True, TM_PORT)
            spawned_vehicles.append(vehicle)
            print(f"Spawned {vehicle.type_id} id={vehicle.id}")

        print(f"Spawned {len(spawned_vehicles)} vehicles. Letting them drive for 60s...")
        # let them move for a while so traffic spreads
        time.sleep(60)

    finally:
        print("Cleaning up spawned vehicles...")
        for v in spawned_vehicles:
            try:
                v.destroy()
            except:
                pass
        print("Done.")

if __name__ == '__main__':
    main()
