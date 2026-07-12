# spawn_one_walker_attached.py
# Spawn one walker and spawn its controller attached to the walker (correct attach method).
import carla, time, random

c = carla.Client('localhost', 2000); c.set_timeout(10.0)
w = c.get_world()
spec = w.get_spectator().get_transform()
base = spec.location
spawn_loc = carla.Location(base.x + 3.0, base.y, base.z + 0.5)
print("Trying spawn at:", spawn_loc)

walker_bp = random.choice(w.get_blueprint_library().filter('walker.pedestrian.*'))
walker = w.try_spawn_actor(walker_bp, carla.Transform(spawn_loc))
if walker is None:
    print("Walker spawn FAILED at explicit loc. Move spectator near curb and retry.")
    raise SystemExit(1)
print("Walker spawned id=", walker.id)

ctrl_bp = w.get_blueprint_library().find('controller.ai.walker')
# Spawn controller attached to the walker by setting the walker as parent in spawn_actor
# try_spawn_actor also supports the 'attach_to' parent argument
controller = w.try_spawn_actor(ctrl_bp, carla.Transform(), walker)
if controller is None:
    print("Controller spawn FAILED (attach). Cleaning up walker.")
    try: walker.destroy()
    except: pass
    raise SystemExit(1)

print("Controller spawned attached id=", controller.id)

# initialize controller
try:
    controller.start()
    dest = w.get_random_location_from_navigation()
    if dest is None:
        dest = carla.Location(spawn_loc.x + 8.0, spawn_loc.y + 3.0, spawn_loc.z)
    controller.go_to_location(dest)
    controller.set_max_speed(1.0 + random.random()*0.8)
    print("Controller started -> walker should move. Waiting 6s...")
    time.sleep(6.0)
except Exception as e:
    print("Controller runtime error:", e)

# cleanup
try:
    controller.stop(); controller.destroy()
except:
    pass
try:
    walker.destroy()
except:
    pass
print("Done.")
