# spawn_and_start_walkers_clean.py
# Spawns N walkers near spectator (prefer sidewalks), creates one controller per walker,
# starts controllers and assigns navigation destinations. Uses try_spawn_actor and checks attachments.
import carla, random, time, sys

NUM_WALKERS = 20         # change this number as needed
SPAWN_RADIUS = 6.0       # how far from spectator to attempt spawn
NAV_RETRIES = 6

def nearest_sidewalk_transform(world, origin_loc, radius=6.0):
    # try to find a navigation point on sidewalk/nearby using waypoints search
    map_ = world.get_map()
    # sample random offsets and try to find a sidewalk waypoint
    for _ in range(30):
        dx = random.uniform(-radius, radius)
        dy = random.uniform(-radius, radius)
        sample = carla.Location(origin_loc.x + dx, origin_loc.y + dy, origin_loc.z + 1.0)
        wp = map_.get_waypoint(sample, project_to_road=True, lane_type=carla.LaneType.Sidewalk)
        if wp is not None:
            # put walker slightly above ground
            return carla.Transform(wp.transform.location + carla.Location(z=0.3), wp.transform.rotation)
    # fallback: a road waypoint (still better than mid-air)
    for _ in range(30):
        dx = random.uniform(-radius, radius)
        dy = random.uniform(-radius, radius)
        sample = carla.Location(origin_loc.x + dx, origin_loc.y + dy, origin_loc.z + 1.0)
        wp = map_.get_waypoint(sample, project_to_road=True)
        if wp is not None:
            return carla.Transform(wp.transform.location + carla.Location(z=0.3), wp.transform.rotation)
    return None

def main():
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    blueprint_lib = world.get_blueprint_library()
    walker_bps = blueprint_lib.filter("walker.pedestrian.*")
    controller_bp = blueprint_lib.find("controller.ai.walker")

    spectator = world.get_spectator()
    spec_loc = spectator.get_transform().location
    print("Spectator location:", spec_loc)

    spawned_walkers = []
    spawned_controllers = []

    print("Spawning up to", NUM_WALKERS, "walkers (attempting sidewalks first)...")
    attempts = 0
    while len(spawned_walkers) < NUM_WALKERS and attempts < NUM_WALKERS * 6:
        attempts += 1
        tr = nearest_sidewalk_transform(world, spec_loc, radius=SPAWN_RADIUS)
        if tr is None:
            print("Could not find good spawn transform, expanding radius.")
            SPAWN_RADIUS_LOCAL = SPAWN_RADIUS + 4.0
            tr = carla.Transform(carla.Location(spec_loc.x + random.uniform(-SPAWN_RADIUS_LOCAL, SPAWN_RADIUS_LOCAL),
                                                spec_loc.y + random.uniform(-SPAWN_RADIUS_LOCAL, SPAWN_RADIUS_LOCAL),
                                                spec_loc.z + 1.0),
                                 carla.Rotation())
        bp = random.choice(walker_bps)
        w = world.try_spawn_actor(bp, tr)
        if w:
            spawned_walkers.append(w)
            print("Spawned walker", w.id, "at", tr.location)
        else:
            # small pause to avoid hammering
            time.sleep(0.05)

    print("Spawned walkers:", len(spawned_walkers))

    # create exactly one controller per walker (attach correctly)
    for w in spawned_walkers:
        try:
            ctrl = world.try_spawn_actor(controller_bp, carla.Transform(), w)
            if ctrl is None:
                print("Failed to spawn controller for walker", w.id)
                continue
            spawned_controllers.append(ctrl)
            print("Spawned controller", ctrl.id, "attached to walker", w.id)
        except Exception as e:
            print("Exception spawn controller for", w.id, e)

    print("Controllers spawned:", len(spawned_controllers))

    # start controllers and give nav destinations
    for ctrl in spawned_controllers:
        try:
            ctrl.start()
        except Exception:
            pass
        # pick a destination from navigation; if none found, try multiple times
        dest = None
        for _ in range(NAV_RETRIES):
            dest = world.get_random_location_from_navigation()
            if dest:
                break
            time.sleep(0.05)
        if dest is None:
            # fallback: small random point near parent walker
            parent = ctrl.parent
            if parent:
                pl = parent.get_location()
                dest = carla.Location(pl.x + random.uniform(-10, 10), pl.y + random.uniform(-10, 10), pl.z)
        try:
            if dest:
                ctrl.go_to_location(dest)
                ctrl.set_max_speed(0.8 + random.random()*1.4)  # 0.8 - 2.2 m/s
                print("Controller", ctrl.id, "go_to", dest)
        except Exception as e:
            print("Failed to give dest to controller", ctrl.id, e)
        time.sleep(0.02)

    print("Spawn and start complete. Walkers should move. Spawned:", len(spawned_walkers))
    print("Leave this terminal open if you want to keep walkers alive. Ctrl+C will stop them in place but actors remain unless you run cleanup_all_walkers.py")

if __name__ == '__main__':
    main()

