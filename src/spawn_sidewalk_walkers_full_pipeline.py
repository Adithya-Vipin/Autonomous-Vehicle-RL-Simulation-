"""
spawn_sidewalk_walkers_full_pipeline.py (updated for faster/robust crossings + stuck detection)

See earlier instructions for usage.
"""

import carla, random, time, math, sys, traceback

# ---------- CONFIG ----------
NUM_WALKERS = 40
SPAWN_ATTEMPTS_PER_WALKER = 30
SPAWN_SEARCH_RADIUS = 12.0    # meters from spectator to try sampling sidewalks
SIDEWALK_STEP = 4.5          # meters per sidewalk step when planning (longer step -> fewer replans)
PATH_LEN = 18                # number of sidewalk waypoints in each planned path (longer path -> less replanning)
WALK_SPEED_MIN = 0.8
WALK_SPEED_MAX = 1.4
CROSSING_SPEED = 2.2         # when crossing, run slightly faster (still pedestrian-ish)
NEAR_CURB_DIST = 4.0         # when walker within this of curb -> consider crossing
CHECK_INTERVAL = 0.25
WAIT_BEFORE_FORCE = 6.0      # seconds a walker can wait at curb before we optionally force TL red (set 0 to disable)
RED_FORCE_DURATION = 3.0     # seconds we hold TL RED if forcing
TRAFFIC_MANAGER_PORT = 8000

# Stuck detection nudges
STUCK_TIMEOUT = 3.0          # seconds of near-zero movement to consider stuck
STUCK_MOVE_THRESHOLD = 0.15  # meters threshold to count as movement
NUDGE_DISTANCE = 0.25        # small teleport forward if stuck and reissuing doesn't help
# ----------------------------

def distance(a,b):
    return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)

# build PED_LANES robustly (different CARLA builds expose slightly different names)
def build_ped_lanes():
    candidates = ['Sidewalk','Shoulder','Parking','Biking','BikeLane','Pedestrian']
    ped = set()
    for name in candidates:
        if hasattr(carla.LaneType, name):
            ped.add(getattr(carla.LaneType, name))
    if not ped and hasattr(carla.LaneType, 'Sidewalk'):
        ped.add(getattr(carla.LaneType, 'Sidewalk'))
    return ped

PED_LANES = build_ped_lanes()
print("Pedestrian lane types detected:", PED_LANES)

# helper to safely get controller's parent walker actor (works across CARLA versions)
def controller_parent(controller):
    try:
        return controller.get_parent()
    except Exception:
        return getattr(controller, "parent", None)

def nearest_sidewalk_waypoint(world_map, loc, radius):
    try:
        if hasattr(carla.LaneType, 'Sidewalk'):
            wp = world_map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Sidewalk)
            if wp:
                return wp
    except Exception:
        pass
    for r in [0.0, 3.0, 6.0, radius]:
        for _ in range(40):
            dx = random.uniform(-r, r)
            dy = random.uniform(-r, r)
            sample = carla.Location(loc.x + dx, loc.y + dy, loc.z + 1.0)
            try:
                wp_any = world_map.get_waypoint(sample, project_to_road=True)
                if wp_any and wp_any.lane_type in PED_LANES:
                    return wp_any
            except Exception:
                pass
    return None

def find_sidewalk_path(world_map, start_loc, step=SIDEWALK_STEP, length=PATH_LEN):
    path = []
    wp = None
    try:
        if hasattr(carla.LaneType, 'Sidewalk'):
            wp = world_map.get_waypoint(start_loc, project_to_road=True, lane_type=carla.LaneType.Sidewalk)
    except Exception:
        wp = None
    if wp is None:
        try:
            wp = world_map.get_waypoint(start_loc, project_to_road=True)
            if wp is None or wp.lane_type not in PED_LANES:
                return path
        except Exception:
            return path
    path.append(wp.transform.location)
    current = wp
    for _ in range(length-1):
        try:
            nxts = current.next(step)
        except Exception:
            break
        if not nxts:
            break
        nxt_sw = [n for n in nxts if n.lane_type in PED_LANES]
        current = nxt_sw[0] if nxt_sw else nxts[0]
        path.append(current.transform.location)
    return path

def main():
    print("Connecting to CARLA...")
    client = carla.Client("localhost", 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    world_map = world.get_map()
    blueprint_lib = world.get_blueprint_library()

    print("Configuring Traffic Manager (port {})...".format(TRAFFIC_MANAGER_PORT))
    try:
        tm = client.get_trafficmanager(TRAFFIC_MANAGER_PORT)
        try: tm.ignore_lights_percentage(0)
        except: pass
        try: tm.ignore_walkers_percentage(0)
        except: pass
        try: tm.set_global_distance_to_leading_vehicle(2.0)
        except: pass
    except Exception:
        tm = None

    # 1) cleanup existing walkers/controllers for fresh start
    print("Cleaning existing walkers/controllers...")
    actors = world.get_actors()
    walkers = actors.filter('walker.pedestrian.*')
    ctrls = actors.filter('controller.ai.walker')
    print("Found walkers:", len(walkers), "controllers:", len(ctrls))
    for c in ctrls:
        try:
            c.stop()
        except:
            pass
        try:
            c.destroy()
        except:
            pass
    for w in walkers:
        try:
            w.destroy()
        except:
            pass
    time.sleep(0.5)

    # 2) spawn N walkers on sidewalks
    spectator = world.get_spectator()
    spec_loc = spectator.get_transform().location
    print("Spectator location:", spec_loc)
    walker_bp_candidates = blueprint_lib.filter('walker.pedestrian.*')
    controller_bp = None
    for bp in blueprint_lib:
        if 'controller' in bp.id and 'walker' in bp.id:
            controller_bp = bp
            break
    if controller_bp is None:
        print("ERROR: no controller.ai.walker blueprint found.")
        return

    spawned_walkers = []
    attempts = 0
    print("Spawning up to {} walkers on sidewalks...".format(NUM_WALKERS))
    while len(spawned_walkers) < NUM_WALKERS and attempts < NUM_WALKERS * SPAWN_ATTEMPTS_PER_WALKER:
        attempts += 1
        sample_center = carla.Location(
            spec_loc.x + random.uniform(-SPAWN_SEARCH_RADIUS, SPAWN_SEARCH_RADIUS),
            spec_loc.y + random.uniform(-SPAWN_SEARCH_RADIUS, SPAWN_SEARCH_RADIUS),
            spec_loc.z + 1.0
        )
        wp = nearest_sidewalk_waypoint(world_map, sample_center, SPAWN_SEARCH_RADIUS)
        if wp is None:
            time.sleep(0.02)
            continue

        bp = random.choice(walker_bp_candidates)
        spawn_transform = carla.Transform(wp.transform.location + carla.Location(z=0.3), wp.transform.rotation)
        w = world.try_spawn_actor(bp, spawn_transform)
        if w:
            spawned_walkers.append(w)
            print("Spawned walker", w.id, "at", spawn_transform.location)
        else:
            jitter = carla.Transform(wp.transform.location + carla.Location(x=random.uniform(-0.8,0.8), y=random.uniform(-0.8,0.8), z=0.3))
            w2 = world.try_spawn_actor(bp, jitter)
            if w2:
                spawned_walkers.append(w2)
                print("Spawned walker (jitter)", w2.id)
            else:
                time.sleep(0.01)

    print("Spawned walkers:", len(spawned_walkers))
    if len(spawned_walkers) == 0:
        print("No walkers spawned — aborting.")
        return

    # 3) attach controllers
    spawned_controllers = []
    for w in spawned_walkers:
        try:
            ctrl = world.try_spawn_actor(controller_bp, carla.Transform(), w)
            if ctrl:
                spawned_controllers.append(ctrl)
                print("Spawned controller", getattr(ctrl, 'id', '<no-id>'), "attached to walker", w.id)
            else:
                print("Failed to spawn controller for walker", w.id)
        except Exception as e:
            print("Exception spawning controller for", w.id, e)

    print("Controllers spawned:", len(spawned_controllers))
    if len(spawned_controllers) == 0:
        print("No controllers created — aborting.")
        return

    # Build ctrl_map robustly
    ctrl_map = {}
    for c in spawned_controllers:
        parent = controller_parent(c)
        if parent is not None:
            try:
                ctrl_map[parent.id] = c
            except Exception:
                pass

    # 4) start controllers and assign initial sidewalk paths
    paths = {}                 # ctrl.id -> list[Location]
    last_curb_time = {}        # walker_id -> timestamp when started waiting
    last_positions = {}        # walker_id -> (Location, timestamp) for stuck detection
    for wid, ctrl in list(ctrl_map.items()):
        try:
            ctrl.start()
            ctrl.set_max_speed(random.uniform(WALK_SPEED_MIN, WALK_SPEED_MAX))
            paths[ctrl.id] = []
            # record initial position
            actor = world.get_actor(wid)
            if actor:
                last_positions[wid] = (actor.get_location(), time.time())
        except Exception:
            pass

    print("Initial controller start done. Entering main navigation loop... (Ctrl+C to stop)")

    traffic_lights = list(world.get_actors().filter('traffic.traffic_light*'))
    tl_locations = {tl.id: tl.get_transform().location for tl in traffic_lights}
    print("Traffic lights found:", len(traffic_lights))

    def nearest_tl_to_loc(loc):
        best=None; bd=1e9
        for tl in traffic_lights:
            d = distance(loc, tl_locations[tl.id])
            if d < bd:
                bd = d; best = tl
        return best, bd

    try:
        while True:
            actors = world.get_actors()
            controllers_now = list(actors.filter('controller.ai.walker'))
            ctrl_map = {}
            for c in controllers_now:
                parent = controller_parent(c)
                if parent is not None:
                    try:
                        ctrl_map[parent.id] = c
                    except:
                        pass

            for walker_id, ctrl in list(ctrl_map.items()):
                try:
                    walker = world.get_actor(walker_id)
                    if walker is None:
                        continue
                    wloc = walker.get_location()
                except Exception:
                    continue

                # update stuck detection
                prev = last_positions.get(walker_id)
                if prev:
                    prev_loc, prev_t = prev
                    moved = distance(prev_loc, wloc)
                    if moved >= STUCK_MOVE_THRESHOLD:
                        last_positions[walker_id] = (wloc, time.time())
                    else:
                        # not moved much -> keep timestamp
                        last_positions[walker_id] = (prev_loc, prev_t)
                else:
                    last_positions[walker_id] = (wloc, time.time())

                cid = ctrl.id
                current_path = paths.get(cid, [])
                # plan path if empty
                if not current_path:
                    pth = find_sidewalk_path(world_map, wloc, step=SIDEWALK_STEP, length=PATH_LEN)
                    if pth:
                        paths[cid] = pth
                        try:
                            ctrl.set_max_speed(random.uniform(WALK_SPEED_MIN, WALK_SPEED_MAX))
                            ctrl.go_to_location(pth[0])
                        except:
                            pass
                    else:
                        try:
                            rnd = world.get_random_location_from_navigation()
                            if rnd:
                                paths[cid] = [rnd]
                                ctrl.go_to_location(rnd)
                        except:
                            pass
                    continue

                # advance along path if near target
                target = paths[cid][0]
                d = distance(wloc, target)
                if d < 1.0:
                    paths[cid].pop(0)
                    if paths[cid]:
                        try:
                            ctrl.go_to_location(paths[cid][0])
                        except:
                            pass

                # crossing / curb logic
                tl, tl_d = nearest_tl_to_loc(wloc)
                if tl is not None and tl_d <= 30.0:
                    curb_wp = nearest_sidewalk_waypoint(world_map, wloc, 6.0)
                    if curb_wp:
                        curb_loc = curb_wp.transform.location
                        d_to_curb = distance(wloc, curb_loc)
                        if d_to_curb <= NEAR_CURB_DIST:
                            try:
                                state = tl.get_state()
                            except:
                                state = None

                            if state in (carla.TrafficLightState.Green, carla.TrafficLightState.Yellow):
                                # WAIT at curb but don't repeatedly replan: just set speed 0 and go_to curb
                                try:
                                    ctrl.set_max_speed(0.0)
                                    ctrl.go_to_location(carla.Location(x=curb_loc.x, y=curb_loc.y, z=curb_loc.z + 0.1))
                                except:
                                    pass
                                if walker_id not in last_curb_time:
                                    last_curb_time[walker_id] = time.time()
                                else:
                                    waited = time.time() - last_curb_time[walker_id]
                                    # if waited too long, optionally force TL red for a brief duration
                                    if WAIT_BEFORE_FORCE > 0 and waited >= WAIT_BEFORE_FORCE:
                                        try:
                                            print("Forcing TL red for walker", walker_id, "tl", tl.id)
                                            tl.set_state(carla.TrafficLightState.Red)
                                            tl.freeze(True)
                                            time.sleep(RED_FORCE_DURATION)
                                            tl.freeze(False)
                                            last_curb_time.pop(walker_id, None)
                                        except:
                                            pass
                            else:
                                # TL is red -> cross quickly
                                try:
                                    # compute target across the road a bit further to ensure safe clearing
                                    tl_loc = tl.get_transform().location
                                    dx = curb_loc.x - tl_loc.x
                                    dy = curb_loc.y - tl_loc.y
                                    L = math.hypot(dx, dy)
                                    if L == 0:
                                        cross_target = carla.Location(x=curb_loc.x + 6.0, y=curb_loc.y, z=curb_loc.z)
                                    else:
                                        nx = -(dx / L); ny = -(dy / L)
                                        cross_target = carla.Location(x=curb_loc.x + nx * 6.0, y=curb_loc.y + ny * 6.0, z=curb_loc.z)
                                    # set faster crossing speed & command
                                    try:
                                        ctrl.set_max_speed(CROSSING_SPEED)
                                    except:
                                        pass
                                    ctrl.go_to_location(cross_target)
                                    # clear waiting timestamp
                                    last_curb_time.pop(walker_id, None)
                                except Exception:
                                    pass

                # STUCK detection: if walker hasn't moved for STUCK_TIMEOUT, reissue or nudge
                prev_loc, prev_t = last_positions.get(walker_id, (wloc, time.time()))
                time_still = time.time() - prev_t
                if time_still >= STUCK_TIMEOUT:
                    # if still has path, reissue next target; else replan
                    try:
                        if paths.get(cid):
                            # reissue go_to to current target
                            try:
                                ctrl.go_to_location(paths[cid][0])
                            except:
                                pass
                        else:
                            # replan a short path
                            newpth = find_sidewalk_path(world_map, wloc, step=SIDEWALK_STEP, length=6)
                            if newpth:
                                paths[cid] = newpth
                                try:
                                    ctrl.go_to_location(newpth[0])
                                except:
                                    pass
                            else:
                                # final fallback: small nudge/teleport forward along facing direction
                                try:
                                    rot = walker.get_transform().rotation
                                    yaw_rad = math.radians(rot.yaw)
                                    nx = math.cos(yaw_rad) * NUDGE_DISTANCE
                                    ny = math.sin(yaw_rad) * NUDGE_DISTANCE
                                    safe_loc = carla.Location(x=wloc.x + nx, y=wloc.y + ny, z=wloc.z)
                                    walker.set_location(safe_loc)
                                    # update position tracker
                                    last_positions[walker_id] = (safe_loc, time.time())
                                except Exception:
                                    pass
                    except Exception:
                        pass

            time.sleep(CHECK_INTERVAL)

    except KeyboardInterrupt:
        print("Interrupted by user. Exiting.")
    except Exception as e:
        print("Exception in main loop:", e)
        traceback.print_exc()

    print("Script finished.")

if __name__ == "__main__":
    main()
