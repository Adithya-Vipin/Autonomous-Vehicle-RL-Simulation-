# src/spawn_traffic_robust_with_minimap.py
"""
Spawns traffic (robust) and opens a demo viewer window which shows:
 - third-person chase camera (main window)
 - moving circular minimap overlay (top-left) using a top-down camera attached above demo vehicle

This version overlays the minimap using a mask so there is NO black rectangle
around the circular minimap. It is robust: if the attached top camera fails
it spawns a world camera and updates its transform each tick so the minimap
still follows the demo vehicle.
"""
import carla, random, time, sys, threading
import numpy as np
import cv2

# CONFIG
NUM_VEHICLES = 100
TM_PORT = 8000
MAX_ATTEMPTS = 6

# Camera settings
CHASE_W = 1000
CHASE_H = 600
CHASE_FOV = 90
CHASE_TICK = 0.04   # ~25 FPS (server sensor tick)

MINIMAP_SIZE = 260   # square before mask -> final circle diameter
MINIMAP_ALT = 60.0   # height of top-down camera above vehicle
MINIMAP_FOV = 90
MINIMAP_TICK = 0.06  # fallback value if needed

MINIMAP_MARGIN = 12  # px from top-left of chase frame
MINIMAP_BORDER = 4   # px border thickness

# helper: check 4-wheeler
def is_four_wheeler(bp):
    if bp.has_attribute('number_of_wheels'):
        try:
            return int(bp.get_attribute('number_of_wheels')) >= 4
        except:
            return True
    return True

# helper: create circular minimap and mask
def circular_minimap(img, diameter):
    """
    img: RGB square image (diameter x diameter)
    returns (mini_rgb, mask) where:
      - mini_rgb: RGB image same size, background outside circle is arbitrary (we won't use it)
      - mask: uint8 single-channel mask (0 or 255) with circle filled (used to overlay)
    """
    h, w = img.shape[:2]
    center = (w//2, h//2)
    radius = min(w,h)//2

    # create mask (255 inside circle, 0 outside)
    mask = np.zeros((h,w), dtype=np.uint8)
    cv2.circle(mask, center, radius, 255, -1)

    # prepare minimap image (we'll keep RGB pixels inside circle)
    mini = img.copy()

    # add subtle circular border (draw on mini so border pixels belong to mask)
    cv2.circle(mini, center, radius, (200,200,200), MINIMAP_BORDER)

    return mini, mask

def main():
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    print("Connecting to CARLA...")
    try:
        world = client.get_world()
    except Exception as e:
        print("Failed to connect to CARLA server:", e)
        return
    print("Connected. Map:", world.get_map().name)

    bp_lib = world.get_blueprint_library()
    vehicle_bps = [b for b in bp_lib.filter('vehicle.*') if is_four_wheeler(b)]
    spawn_points = world.get_map().get_spawn_points()
    if not vehicle_bps or not spawn_points:
        print("Missing vehicle BPs or spawn points; aborting.")
        return

    random.shuffle(spawn_points)

    # Traffic Manager (best-effort)
    try:
        tm = client.get_trafficmanager(TM_PORT)
        tm.set_global_distance_to_leading_vehicle(2.0)
    except Exception:
        tm = None

    print("\nSpawning vehicles (this may take a few seconds)...")
    spawned = []
    attempts = 0
    sp_index = 0
    while len(spawned) < NUM_VEHICLES and attempts < (len(spawn_points) * MAX_ATTEMPTS):
        sp = spawn_points[sp_index % len(spawn_points)]
        sp_index += 1
        attempts += 1
        yaw = sp.rotation.yaw + random.uniform(-12, 12)
        spawn_tf = carla.Transform(sp.location, carla.Rotation(pitch=sp.rotation.pitch, yaw=yaw, roll=sp.rotation.roll))
        bp = random.choice(vehicle_bps)
        try:
            v = world.try_spawn_actor(bp, spawn_tf)
            if v is None:
                continue
            # TM tuning & autopilot
            try:
                if tm is not None:
                    try:
                        tm.vehicle_percentage_speed_difference(v, random.randint(-20, 8))
                    except:
                        pass
                    try:
                        tm.force_lane_change(v, True)
                    except:
                        pass
                v.set_autopilot(True)
            except:
                try:
                    v.set_autopilot(True)
                except:
                    pass
            spawned.append(v)
            print("Spawned:", v.type_id, "id=", v.id)
        except Exception:
            continue

    print(f"\nRequested {NUM_VEHICLES}, spawned {len(spawned)} vehicles after {attempts} attempts.")
    if len(spawned) == 0:
        print("No vehicles spawned. Exiting.")
        return

    # pick demo vehicle (choose one near center-ish: first spawned)
    demo_vehicle = spawned[0]
    print("\nDemo vehicle selected:", demo_vehicle.type_id, "id=", demo_vehicle.id)

    # try to set a visible color if possible (best-effort)
    try:
        if 'color' in demo_vehicle.attributes:
            demo_vehicle.set_attribute('color', '255,0,0')
    except Exception:
        pass

    # create cameras (chase + top-down) attached to demo vehicle
    chase_bp = bp_lib.find('sensor.camera.rgb')
    chase_bp.set_attribute('image_size_x', str(CHASE_W))
    chase_bp.set_attribute('image_size_y', str(CHASE_H))
    chase_bp.set_attribute('fov', str(CHASE_FOV))
    chase_bp.set_attribute('sensor_tick', str(CHASE_TICK))

    top_bp = bp_lib.find('sensor.camera.rgb')
    top_bp.set_attribute('image_size_x', str(MINIMAP_SIZE))
    top_bp.set_attribute('image_size_y', str(MINIMAP_SIZE))
    top_bp.set_attribute('fov', str(MINIMAP_FOV))
    # prefer every-server-tick updates (more robust). fall back to MINIMAP_TICK if attr not accepted.
    try:
        top_bp.set_attribute('sensor_tick', "0")
    except Exception:
        top_bp.set_attribute('sensor_tick', str(MINIMAP_TICK))

    # chase camera: behind & slightly above
    chase_tf = carla.Transform(carla.Location(x=-8.0, z=3.2), carla.Rotation(pitch=-6.0))
    # top-down camera: attached directly above vehicle (preferred)
    top_tf_attached = carla.Transform(carla.Location(x=0.0, z=MINIMAP_ALT), carla.Rotation(pitch=-90.0))

    print("Spawning demo cameras...")
    chase_cam = None
    top_cam = None
    fallback_top_cam = None

    try:
        chase_cam = world.spawn_actor(chase_bp, chase_tf, attach_to=demo_vehicle)
        print("Chase camera spawned and attached.")
    except Exception as e:
        print("Failed to spawn chase camera:", e)
        chase_cam = None

    # Try attach top_cam to demo_vehicle first (preferred)
    try:
        top_cam = world.spawn_actor(top_bp, top_tf_attached, attach_to=demo_vehicle)
        print("Top-down camera spawned and attached to demo vehicle.")
    except Exception as e:
        print("Top-down attach failed (will use follow-mode):", e)
        top_cam = None

    # frame buffers + locks
    chase_frame = None
    top_frame = None
    chase_lock = threading.Lock()
    top_lock = threading.Lock()

    def on_chase(image):
        nonlocal chase_frame
        try:
            arr = np.frombuffer(image.raw_data, dtype=np.uint8)
            arr = arr.reshape((image.height, image.width, 4))[:, :, :3]
            with chase_lock:
                chase_frame = arr.copy()
        except Exception:
            pass

    def on_top(image):
        nonlocal top_frame
        try:
            arr = np.frombuffer(image.raw_data, dtype=np.uint8)
            arr = arr.reshape((image.height, image.width, 4))[:, :, :3]
            with top_lock:
                top_frame = arr.copy()
        except Exception:
            pass

    if chase_cam:
        try:
            chase_cam.listen(on_chase)
        except Exception as e:
            print("chase_cam.listen failed:", e)

    if top_cam:
        try:
            top_cam.listen(on_top)
        except Exception as e:
            print("top_cam.listen failed:", e)

    # If top_cam attach failed, spawn a follower (non-attached) top camera as fallback.
    # We'll update its transform each tick to remain above demo vehicle.
    if top_cam is None:
        try:
            initial_world_tf = carla.Transform(demo_vehicle.get_transform().location + carla.Location(z=MINIMAP_ALT),
                                              carla.Rotation(pitch=-90.0))
            fallback_top_cam = world.spawn_actor(top_bp, initial_world_tf, attach_to=None)
            try:
                fallback_top_cam.listen(on_top)
            except Exception:
                pass
            print("Fallback top-down camera spawned (world). Will follow demo vehicle each tick.")
        except Exception as e:
            fallback_top_cam = None
            print("Failed to spawn fallback top-down camera:", e)

    # effective top cam variable
    effective_top_cam = top_cam if top_cam is not None else fallback_top_cam

    # Window
    WIN = "Demo Vehicle Viewer (press Q to quit)"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, CHASE_W, CHASE_H)

    print("\nViewer running. Press 'q' in the window to quit.")
    try:
        while True:
            # advance world (works both sync and async)
            world.tick()

            # if demo vehicle died, stop the viewer (avoid infinite silent failure)
            try:
                if demo_vehicle is None or demo_vehicle.is_alive is False:
                    print("Demo vehicle no longer exists. Exiting viewer.")
                    break
            except Exception:
                # best-effort check
                pass

            # If we have fallback top camera, keep it above the demo vehicle each tick
            if fallback_top_cam is not None:
                try:
                    dv_tf = demo_vehicle.get_transform()
                    new_tf = carla.Transform(dv_tf.location + carla.Location(z=MINIMAP_ALT),
                                             carla.Rotation(pitch=-90.0))
                    try:
                        fallback_top_cam.set_transform(new_tf)
                    except Exception:
                        # older CARLA versions may not provide set_transform on sensors; ignore then
                        pass
                except Exception:
                    pass

            # get latest chase frame
            with chase_lock:
                frame = None if chase_frame is None else chase_frame.copy()
            if frame is None:
                # no chase frame yet — still allow quit key to be recognized
                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    break
                time.sleep(0.01)
                continue

            # prepare minimap overlay if available
            with top_lock:
                top = None if top_frame is None else top_frame.copy()

            if top is not None:
                try:
                    mini_rgb, mask = circular_minimap(cv2.resize(top, (MINIMAP_SIZE, MINIMAP_SIZE)), MINIMAP_SIZE)
                    x0 = MINIMAP_MARGIN
                    y0 = MINIMAP_MARGIN
                    h, w = mini_rgb.shape[:2]
                    if y0 + h <= frame.shape[0] and x0 + w <= frame.shape[1]:
                        region = frame[y0:y0+h, x0:x0+w].copy()
                        overlay = region.copy()
                        try:
                            cv2.copyTo(mini_rgb, mask, overlay)
                            frame[y0:y0+h, x0:x0+w] = overlay
                        except Exception:
                            frame[y0:y0+h, x0:x0+w] = mini_rgb
                except Exception as e:
                    # fallback: ignore minimap rendering errors
                    pass

            # show combined frame
            cv2.imshow(WIN, frame)

            # quit key
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                print("Closing viewer by user request...")
                break

    except KeyboardInterrupt:
        print("Interrupted by user (Ctrl+C).")

    finally:
        print("Cleaning up: destroying cameras and exiting...")
        # stop & destroy chase cam
        try:
            if chase_cam is not None:
                chase_cam.stop(); chase_cam.destroy()
        except:
            pass
        # stop & destroy attached top cam
        try:
            if top_cam is not None:
                top_cam.stop(); top_cam.destroy()
        except:
            pass
        # stop & destroy fallback top cam
        try:
            if fallback_top_cam is not None:
                fallback_top_cam.stop(); fallback_top_cam.destroy()
        except:
            pass

        cv2.destroyAllWindows()
        print("Done. Exiting.")

if __name__ == '__main__':
    main()
