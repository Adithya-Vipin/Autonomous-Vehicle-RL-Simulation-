# despawn_all_vehicles.py
# Usage: python src/despawn_all_vehicles.py
import carla, time, sys
try:
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    vehicles = world.get_actors().filter('vehicle.*')
    print("Found vehicles:", len(vehicles))
    for v in list(vehicles):
        try:
            v.destroy()
        except Exception as e:
            print("Failed to destroy", v.id, e)
    time.sleep(0.5)
    print("Done. Vehicles should be removed.")
except Exception as e:
    print("ERROR:", e)
    sys.exit(1)
