# spawn_one_walker_at_spectator.py
import carla, time, random, sys
c=carla.Client('localhost',2000); c.set_timeout(10.0)
w=c.get_world()
spec = w.get_spectator().get_transform()
base = spec.location
# spawn a little ahead of spectator
spawn_loc = carla.Location(base.x + 3.0, base.y, base.z + 0.5)
print("Trying spawn at:", spawn_loc)
bp = random.choice(w.get_blueprint_library().filter('walker.pedestrian.*'))
walker = w.try_spawn_actor(bp, carla.Transform(spawn_loc))
if walker is None:
    print("Walker spawn FAILED at explicit loc. Try moving spectator near curb and retry.")
    raise SystemExit(1)
print("Walker spawned id=", walker.id)
ctrl_bp = w.get_blueprint_library().find('controller.ai.walker')
ctrl = w.try_spawn_actor(ctrl_bp, carla.Transform())
if ctrl is None:
    print("Controller spawn FAILED.")
    try: walker.destroy()
    except: pass
    raise SystemExit(1)
print("Controller spawned id=", ctrl.id, "starting and issuing dest")
ctrl.start()
dest = w.get_random_location_from_navigation()
if dest is None:
    dest = carla.Location(spawn_loc.x+10, spawn_loc.y+3, spawn_loc.z)
ctrl.go_to_location(dest)
ctrl.set_max_speed(1.2)
print("Controller started. Walker should move. Waiting 6s...")
time.sleep(6.0)
print("Check in CARLA if walker moved. Now cleaning up.")
try:
    ctrl.stop(); ctrl.destroy()
except: pass
try:
    walker.destroy()
except: pass
print("Done.")
