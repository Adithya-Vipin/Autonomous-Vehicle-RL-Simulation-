# src/manual_drive_wasd.py
"""
Manual WASD driving for CARLA (third-person chase camera).

Controls:
  W       : accelerate (hold)
  S       : brake
  A / D   : steer left / right (hold)
  R       : toggle reverse mode
  Space   : handbrake
  Q or ESC: quit
"""
import os, sys, time, math, threading

# === Edit this path if your CARLA PythonAPI is elsewhere ===
CARLA_PYTHONAPI_ROOT = r"C:\CARLA_0.9.9\WindowsNoEditor\PythonAPI"
sys.path.append(os.path.join(CARLA_PYTHONAPI_ROOT, "carla"))
sys.path.append(os.path.join(CARLA_PYTHONAPI_ROOT, "carla", "agents"))

try:
    import carla
except Exception as e:
    print("Failed to import carla. Make sure CARLA_PYTHONAPI_ROOT is correct.")
    raise

import numpy as np
import cv2

try:
    import pygame
    from pygame.locals import K_w, K_s, K_a, K_d, K_r, K_SPACE, K_q, K_ESCAPE
except Exception:
    print("pygame is required (pip install pygame).")
    raise

# ---------- CONFIG ----------
CAM_W = 960
CAM_H = 540
CAM_FOV = 90
CAM_TICK = 0.03

SMOOTHING = 0.12
MAX_THROTTLE = 0.8
MAX_BRAKE = 1.0
MAX_STEER = 1.0

CARLA_HOST = "127.0.0.1"
CARLA_PORT = 2000
TIMEOUT = 10.0

WINDOW_TITLE = "Manual Drive (WASD) - 3rd person chase (Q/ESC to quit)"

# ---------- helpers ----------
def find_or_spawn_ego(world, bp_lib):
    # try to reuse actor with role_name 'ego'
    try:
        for v in world.get_actors().filter("vehicle.*"):
            try:
                if 'role_name' in v.attributes and v.attributes['role_name'] == 'ego':
                    print("Reusing existing ego actor id=", v.id)
                    # ensure autopilot off
                    try:
                        v.set_autopilot(False)
                    except:
                        pass
                    return v
            except:
                continue
    except Exception:
        pass
    # spawn at a spawn point
    spawns = world.get_map().get_spawn_points()
    if not spawns:
        print("No spawn points found.")
        return None
    spawn = spawns[0]
    try:
        candidates = bp_lib.filter("vehicle.tesla.*")
        bp = candidates[0] if candidates else bp_lib.filter("vehicle.*")[0]
    except Exception:
        bp = bp_lib.filter("vehicle.*")[0]
    try:
        bp.set_attribute("role_name", "ego")
    except Exception:
        pass
    ego = world.try_spawn_actor(bp, spawn)
    if ego is None:
        # try some more spawn points
        for s in spawns[:8]:
            ego = world.try_spawn_actor(bp, s)
            if ego:
                break
    if ego:
        print("Spawned ego id=", ego.id)
        # ensure autopilot is off for manual control
        try:
            ego.set_autopilot(False)
        except Exception:
            pass
    else:
        print("Failed to spawn ego.")
    return ego

# ---------- main ----------
def main():
    client = carla.Client(CARLA_HOST, CARLA_PORT)
    client.set_timeout(TIMEOUT)
    try:
        world = client.get_world()
    except Exception as e:
        print("Could not connect to CARLA server:", e)
        return

    bp_lib = world.get_blueprint_library()

    ego = find_or_spawn_ego(world, bp_lib)
    if ego is None:
        return

    # chase camera blueprint (third-person chase view attached to ego)
    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", str(CAM_W))
    cam_bp.set_attribute("image_size_y", str(CAM_H))
    cam_bp.set_attribute("fov", str(CAM_FOV))
    cam_bp.set_attribute("sensor_tick", str(CAM_TICK))

    chase_transform = carla.Transform(carla.Location(x=-8.0, z=3.2), carla.Rotation(pitch=-6.0))

    camera = None
    frame_lock = threading.Lock()
    latest_frame = None

    def _on_cam(image):
        nonlocal latest_frame
        try:
            arr = np.frombuffer(image.raw_data, dtype=np.uint8)
            arr = arr.reshape((image.height, image.width, 4))
            bgr = arr[:, :, :3].copy()
            with frame_lock:
                latest_frame = bgr
        except Exception:
            pass

    try:
        camera = world.spawn_actor(cam_bp, chase_transform, attach_to=ego)
        camera.listen(_on_cam)
        print("Chase camera spawned and attached (3rd person).")
    except Exception as e:
        print("Failed to spawn/attach chase camera:", e)
        camera = None

    # pygame setup
    pygame.init()
    screen = pygame.display.set_mode((CAM_W, CAM_H))
    pygame.display.set_caption(WINDOW_TITLE)
    clock = pygame.time.Clock()

    pygame.event.set_allowed(None)
    pygame.event.set_allowed([pygame.QUIT, pygame.KEYDOWN, pygame.KEYUP])
    pygame.key.set_repeat(50, 50)
    pygame.event.set_grab(True)
    pygame.mouse.set_visible(True)

    # control state
    target_throttle = 0.0
    target_brake = 0.0
    target_steer = 0.0
    handbrake = False
    reverse_mode = False

    smooth_throttle = 0.0
    smooth_brake = 0.0
    smooth_steer = 0.0

    last_applied = None

    # quick debug print of ego id + autopilot state
    try:
        print(f"DEBUG: Ego id={ego.id} alive={world.get_actor(ego.id) is not None}")
        try:
            # try to force autopilot off as extra safety
            ego.set_autopilot(False)
            print("DEBUG: Called ego.set_autopilot(False)")
        except Exception:
            pass
    except Exception:
        pass

    print("Manual drive (3rd person) started. Controls: W/A/S/D, R toggle reverse, Space handbrake, Q/ESC quit.")

    running = True
    try:
        while running:
            # advance world
            world.tick()

            # events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == K_q or event.key == K_ESCAPE:
                        running = False
                    elif event.key == K_r:
                        reverse_mode = not reverse_mode
                        print("Reverse mode:", reverse_mode)
                    elif event.key == K_SPACE:
                        handbrake = True
                elif event.type == pygame.KEYUP:
                    if event.key == K_SPACE:
                        handbrake = False

            # continuous key state
            keys = pygame.key.get_pressed()
            if keys[K_w]:
                target_throttle = MAX_THROTTLE
                target_brake = 0.0
            elif keys[K_s]:
                # brake
                target_throttle = 0.0
                target_brake = MAX_BRAKE
            else:
                target_throttle = 0.0
                target_brake = 0.05

            if keys[K_a] and not keys[K_d]:
                target_steer = -MAX_STEER * 0.7
            elif keys[K_d] and not keys[K_a]:
                target_steer = MAX_STEER * 0.7
            else:
                target_steer = 0.0

            # smoothing
            smooth_throttle += (target_throttle - smooth_throttle) * SMOOTHING
            smooth_brake += (target_brake - smooth_brake) * SMOOTHING
            smooth_steer += (target_steer - smooth_steer) * (SMOOTHING * 1.2)

            # build control
            control = carla.VehicleControl()
            control.hand_brake = bool(handbrake)
            control.throttle = float(max(0.0, min(1.0, smooth_throttle)))
            control.brake = float(max(0.0, min(1.0, smooth_brake)))
            control.steer = float(max(-1.0, min(1.0, smooth_steer)))
            # apply reverse flag if present
            if hasattr(control, "reverse"):
                try:
                    control.reverse = bool(reverse_mode)
                except Exception:
                    pass

            # ensure ego autopilot OFF right before applying control (extra safety)
            try:
                ego.set_autopilot(False)
            except Exception:
                pass

            # apply control (guarded)
            try:
                ego.apply_control(control)
                last_applied = control
            except Exception as e:
                print("Failed to apply control (actor may be destroyed):", e)
                running = False
                break

            # debug print occasionally so you can see commands being applied
            if int(time.time() * 2) % 5 == 0:  # ~ twice a second
                try:
                    vel = ego.get_velocity()
                    speed = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2) * 3.6
                except Exception:
                    speed = 0.0
                print(f"DEBUG: speed={speed:.1f} km/h  throttle={control.throttle:.2f} brake={control.brake:.2f} steer={control.steer:.2f} reverse={getattr(control,'reverse',False)}")

            # render camera frame
            with frame_lock:
                frame = None if latest_frame is None else latest_frame.copy()
            if frame is not None:
                try:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    surf = pygame.surfarray.make_surface(np.transpose(frame_rgb, (1, 0, 2)))
                    screen.blit(surf, (0, 0))
                except Exception:
                    cv2.imshow(WINDOW_TITLE, frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        running = False
            else:
                screen.fill((10, 10, 10))

            # overlay HUD
            try:
                vel = ego.get_velocity()
                speed = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2) * 3.6
            except Exception:
                speed = 0.0
            font = pygame.font.SysFont("Arial", 20)
            txt = f"Speed: {speed:5.1f} km/h   Reverse: {'ON' if reverse_mode else 'OFF'}   Handbrake: {'ON' if handbrake else 'OFF'}"
            surf_text = font.render(txt, True, (255,255,255))
            screen.blit(surf_text, (8, 8))

            pygame.display.flip()
            clock.tick(30)

    except KeyboardInterrupt:
        pass

    finally:
        print("Cleaning up sensors and exiting...")
        try:
            if camera is not None:
                camera.stop(); camera.destroy()
        except Exception:
            pass
        pygame.quit()
        try:
            cv2.destroyAllWindows()
        except:
            pass
        print("Exited.")

if __name__ == "__main__":
    main()
