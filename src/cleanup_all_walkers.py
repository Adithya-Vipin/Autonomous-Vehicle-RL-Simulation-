# cleanup_all_walkers.py
# Destroys all walker.pedestrian.* actors and controller.ai.walker actors.
import carla, time

c = carla.Client('localhost', 2000)
c.set_timeout(10.0)
w = c.get_world()

print("Gathering walkers and walker controllers...")
walkers = list(w.get_actors().filter('walker.pedestrian.*'))
controllers = list(w.get_actors().filter('controller.ai.walker'))

print(f"Found walkers: {len(walkers)}, controllers: {len(controllers)}")
# First stop controllers if possible
for ctrl in controllers:
    try:
        ctrl.stop()
    except Exception:
        pass

time.sleep(0.5)

# Destroy controllers first
destroyed_ctrl = 0
for ctrl in controllers:
    try:
        ctrl.destroy()
        destroyed_ctrl += 1
    except Exception as e:
        print("Failed to destroy controller", ctrl.id, e)
print("Destroyed controllers:", destroyed_ctrl)

time.sleep(0.5)

# Destroy walkers
destroyed_walkers = 0
for wlk in walkers:
    try:
        wlk.destroy()
        destroyed_walkers += 1
    except Exception as e:
        print("Failed to destroy walker", wlk.id, e)
print("Destroyed walkers:", destroyed_walkers)

# Sanity: re-list
time.sleep(0.5)
print("Remaining walkers:", len(list(w.get_actors().filter('walker.pedestrian.*'))))
print("Remaining controllers:", len(list(w.get_actors().filter('controller.ai.walker'))))
print("Cleanup complete.")
