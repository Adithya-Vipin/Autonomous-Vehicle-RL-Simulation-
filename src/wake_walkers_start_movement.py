# wake_walkers_start_movement.py
# Start all walker controllers and give them random walk destinations.
import carla, random, time

client = carla.Client('localhost',2000)
client.set_timeout(10.0)
world = client.get_world()

controllers = list(world.get_actors().filter('controller.ai.walker'))
walkers = list(world.get_actors().filter('walker.pedestrian.*'))

print("Found controllers:", len(controllers), "walkers:", len(walkers))

if len(controllers) == 0:
    print("No controllers found. Run attach_controllers_properly.py first.")
    raise SystemExit(0)

for ctrl in controllers:
    try:
        # ensure controller has a parent walker
        parent = None
        try:
            parent = ctrl.parent
        except Exception:
            parent = None

        if parent is None:
            # try to find a walker near controller and attach (best-effort)
            wlocs = [(w, w.get_location()) for w in walkers]
            if len(wlocs)>0:
                # pick nearest walker
                ctrl_loc = None
                try:
                    ctrl_loc = ctrl.get_location()
                except Exception:
                    ctrl_loc = None
                if ctrl_loc is None:
                    w = random.choice(walkers)
                else:
                    w = min(walkers, key=lambda x: x.get_location().distance(ctrl_loc))
                try:
                    bp = world.get_blueprint_library().find('controller.ai.walker')
                    newc = world.try_spawn_actor(bp, carla.Transform(), w)
                    if newc:
                        print("Spawned fallback controller", newc.id, "attached to walker", w.id)
                        newc.start()
                        dest = world.get_random_location_from_navigation()
                        if dest:
                            newc.go_to_location(dest)
                            newc.set_max_speed(1.0 + random.random())
                        continue
                except Exception:
                    pass

        # start controller if not already
        try:
            ctrl.start()
        except Exception:
            pass

        # give it a new random navigation destination
        dest = world.get_random_location_from_navigation()
        if dest is None:
            pl = None
            try:
                pl = ctrl.parent.get_location() if ctrl.parent else None
            except Exception:
                pl = None
            if pl:
                dest = carla.Location(pl.x + random.uniform(-8,8), pl.y + random.uniform(-8,8), pl.z)
        if dest:
            try:
                ctrl.go_to_location(dest)
                ctrl.set_max_speed(0.8 + random.random()*1.2)
            except Exception:
                pass
        time.sleep(0.02)
    except Exception:
        pass

print("Issued movement commands. Wait 3-5s and check CARLA window.")
