# attach_start_controllers.py
# For each walker that appears to lack a controller, spawn a controller,
# start it and give a random destination so the walker moves.
import carla, time, random, sys, math

client = carla.Client('localhost', 2000); client.set_timeout(10.0)
world = client.get_world()
bp = world.get_blueprint_library()
ctrl_bp = bp.find('controller.ai.walker')

walkers = list(world.get_actors().filter('walker.pedestrian.*'))
controllers = list(world.get_actors().filter('controller.ai.walker'))

# naive association: find controllers that are 'close' to a walker -> assume attached
def has_nearby_controller(walker, controllers, radius=1.2):
    wl = walker.get_location()
    for c in controllers:
        try:
            cl = c.get_location()
            if cl.distance(wl) <= radius:
                return True
        except:
            pass
    return False

created = 0
skipped = 0
failed = 0

print("Walkers found:", len(walkers), "Controllers found:", len(controllers))

for wlk in walkers:
    try:
        if has_nearby_controller(wlk, controllers):
            skipped += 1
            continue

        # spawn controller actor
        ctrl = world.try_spawn_actor(ctrl_bp, carla.Transform())
        if ctrl is None:
            failed += 1
            time.sleep(0.05)
            continue

        # start and command controller
        ctrl.start()
        # choose destination: try navmesh, else random offset near walker
        dest = world.get_random_location_from_navigation()
        if dest is None:
            loc = wlk.get_location()
            dest = carla.Location(loc.x + random.uniform(-12,12), loc.y + random.uniform(-12,12), loc.z + 0.5)
        try:
            ctrl.go_to_location(dest)
        except Exception:
            pass
        try:
            ctrl.set_max_speed(1.0 + random.random()*0.9)
        except Exception:
            pass

        created += 1
        # small sleep so CARLA registers the attachment
        time.sleep(0.06)
    except Exception as e:
        print("Error on walker", getattr(wlk,'id',None), e)
        failed += 1

print("Done. created:", created, "skipped(existing):", skipped, "failed:", failed)
print("If many failed, try spawning fewer walkers or move spectator closer to sidewalk and re-run this script.")
