# attach_controllers_properly.py
# For each walker that lacks a controller, spawn controller attached to that walker.
import carla, time, random

client = carla.Client('localhost',2000); client.set_timeout(10.0)
world = client.get_world()
walker_bps = world.get_blueprint_library().filter('walker.pedestrian.*')
ctrl_bp = world.get_blueprint_library().find('controller.ai.walker')

walkers = list(world.get_actors().filter('walker.pedestrian.*'))
controllers = list(world.get_actors().filter('controller.ai.walker'))

print("Found walkers:", len(walkers), "controllers:", len(controllers))

# Build set of controller parent IDs (controllers that already have a parent/walker)
attached_parents = set()
for ctrl in controllers:
    try:
        parent = ctrl.parent
        if parent is not None:
            attached_parents.add(parent.id)
    except Exception:
        pass

created = 0
failed = 0
for wlk in walkers:
    if wlk.id in attached_parents:
        continue
    try:
        # spawn controller attached to walker (third arg sets parent)
        ctrl = world.try_spawn_actor(ctrl_bp, carla.Transform(), wlk)
        if ctrl is None:
            failed += 1
            continue
        # init & command
        ctrl.start()
        dest = world.get_random_location_from_navigation()
        if dest is None:
            loc = wlk.get_location()
            dest = carla.Location(loc.x + random.uniform(-8,8), loc.y + random.uniform(-8,8), loc.z)
        ctrl.go_to_location(dest)
        ctrl.set_max_speed(1.0 + random.random()*0.9)
        created += 1
        time.sleep(0.04)
    except Exception as e:
        failed += 1

print("Done. Created controllers:", created, "Failed:", failed)
print("If created>0, walkers should start moving shortly.")
