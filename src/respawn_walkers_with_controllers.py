# respawn_walkers_with_controllers.py
# Spawns N walkers; for each walker immediately spawns a controller, starts it and issues go_to_location.
# Usage: python src/respawn_walkers_with_controllers.py 25
import carla, random, time, sys

NUM = int(sys.argv[1]) if len(sys.argv) > 1 else 20
MAX_ATTEMPTS = 300
client = carla.Client('localhost', 2000); client.set_timeout(20.0)
world = client.get_world()
bp = world.get_blueprint_library()
walker_bps = bp.filter('walker.pedestrian.*')
ctrl_bp = bp.find('controller.ai.walker')

spawned = []
attempt = 0
print("Respawning", NUM, "walkers (walker+controller pairs).")

while len(spawned) < NUM and attempt < MAX_ATTEMPTS:
    attempt += 1
    # pick candidate spawn loc: prefer navmesh near spectator
    loc = world.get_random_location_from_navigation()
    if loc is None:
        # fallback near spectator
        spec = world.get_spectator().get_transform().location
        loc = carla.Location(spec.x + random.uniform(-6,6), spec.y + random.uniform(-6,6), spec.z + 0.5)
    try:
        walker = world.try_spawn_actor(random.choice(walker_bps), carla.Transform(loc))
        if walker is None:
            time.sleep(0.06)
            continue

        # tiny pause to let CARLA register walker
        time.sleep(0.06)

        # spawn controller and attach (retry a couple times)
        controller = None
        for _ in range(4):
            controller = world.try_spawn_actor(ctrl_bp, carla.Transform())
            if controller is None:
                time.sleep(0.05)
                continue
            try:
                controller.start()
                dest = world.get_random_location_from_navigation()
                if dest is None:
                    # fallback destination near walker
                    wl = walker.get_location()
                    dest = carla.Location(wl.x + random.uniform(-12,12), wl.y + random.uniform(-12,12), wl.z + 0.5)
                controller.go_to_location(dest)
                controller.set_max_speed(1.0 + random.random()*0.8)
                # small wait then consider attached
                time.sleep(0.06)
                break
            except Exception:
                try:
                    controller.destroy()
                except:
                    pass
                controller = None
                time.sleep(0.05)

        if controller is None:
            # failed to create controller -> cleanup walker and continue
            try: walker.destroy()
            except: pass
            continue

        spawned.append((walker, controller))
        print(f"Spawned pair #{len(spawned)} walker_id={walker.id} ctrl_id={controller.id}")
        time.sleep(0.06)

    except Exception as e:
        # cleanup if either exists
        try:
            walker.destroy()
        except:
            pass
        time.sleep(0.05)

print("Finished. Spawned pairs:", len(spawned), "attempts:", attempt)
print("Keep this terminal open to keep walkers alive. Ctrl+C to stop and cleanup.")

try:
    while True:
        time.sleep(2.0)
except KeyboardInterrupt:
    print("Cleaning up spawned walkers/controllers...")
    for w,c in spawned:
        try: c.stop(); c.destroy()
        except: pass
        try: w.destroy()
        except: pass
    print("Done.")
