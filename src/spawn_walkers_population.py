# spawn_walkers_population.py
# Spawns a persistent population of walkers and controllers.
# Usage: python src/spawn_walkers_population.py <num_walkers>
# Default num_walkers = 20

import carla, random, time, sys

NUM = int(sys.argv[1]) if len(sys.argv) > 1 else 20
C = carla.Client('localhost', 2000); C.set_timeout(10.0)
W = C.get_world()
BP = W.get_blueprint_library()

walker_bps = BP.filter('walker.pedestrian.*')
controller_bp = BP.find('controller.ai.walker')

spawned_walkers = []
spawned_controllers = []

print("Spawning up to", NUM, "walkers (may be fewer if spawn fails).")

for i in range(NUM):
    loc = W.get_random_location_from_navigation()
    if loc is None:
        continue
    t = carla.Transform(loc)
    bp = random.choice(walker_bps)
    try:
        walker = W.try_spawn_actor(bp, t)
        if walker:
            spawned_walkers.append(walker)
            ctrl = W.try_spawn_actor(controller_bp, carla.Transform())
            if ctrl:
                spawned_controllers.append(ctrl)
                ctrl.start()
                # set random destination and speed
                dest = W.get_random_location_from_navigation()
                if dest:
                    ctrl.go_to_location(dest)
                ctrl.set_max_speed(1.0 + random.random()*1.0)
    except Exception as e:
        print("spawn error", e)

print("Spawned walkers:", len(spawned_walkers), "controllers:", len(spawned_controllers))
print("Leaving walkers alive. Press Ctrl+C to exit (walkers stay in world until destroyed).")

try:
    while True:
        time.sleep(2.0)
except KeyboardInterrupt:
    print("Stopping controllers and destroying actors...")
    for ctrl in spawned_controllers:
        try: ctrl.stop(); ctrl.destroy()
        except: pass
    for w in spawned_walkers:
        try: w.destroy()
        except: pass
    print("Done.")
