# src/training_demo_shaky.py
"""
RL Training Visualization Demo (Stable Camera + Episode Reset)

- Shows unstable exploratory driving
- Fixed chase camera (NO shaking)
- Auto-reset after crash or stuck
"""

import carla
import random
import time
import numpy as np
import cv2

HOST = "127.0.0.1"
PORT = 2000
FPS = 20
WINDOW = "TRAINING_VIEW"


def spawn_vehicle(world, blueprint_library):
    bp = blueprint_library.filter("vehicle.tesla.model3")[0]
    spawn = random.choice(world.get_map().get_spawn_points())
    return world.spawn_actor(bp, spawn)


def main():
    client = carla.Client(HOST, PORT)
    client.set_timeout(10.0)
    world = client.get_world()
    bp_lib = world.get_blueprint_library()

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

    episode = 0

    while True:
        episode += 1
        print(f"\n=== EPISODE {episode} ===")

        vehicle = spawn_vehicle(world, bp_lib)

        # Camera
        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", "960")
        cam_bp.set_attribute("image_size_y", "540")
        cam_bp.set_attribute("fov", "100")

        cam_tf = carla.Transform(
            carla.Location(x=-6.0, z=2.6),
            carla.Rotation(pitch=-15)
        )

        camera = world.spawn_actor(cam_bp, cam_tf, attach_to=vehicle)

        img_buf = {"img": None}

        def cam_cb(image):
            arr = np.frombuffer(image.raw_data, dtype=np.uint8)
            arr = arr.reshape((image.height, image.width, 4))
            img_buf["img"] = arr[:, :, :3]

        camera.listen(cam_cb)

        # Collision sensor
        col_bp = bp_lib.find("sensor.other.collision")
        collision = {"hit": False}

        def col_cb(event):
            collision["hit"] = True

        col_sensor = world.spawn_actor(col_bp, carla.Transform(), attach_to=vehicle)
        col_sensor.listen(col_cb)

        step = 0
        stuck_counter = 0

        try:
            while True:
                step += 1

                # --- RL-style noisy action ---
                steer = np.clip(np.random.normal(0, 0.6), -1.0, 1.0)
                throttle = np.clip(0.4 + np.random.normal(0, 0.15), 0.2, 0.7)

                control = carla.VehicleControl(
                    throttle=throttle,
                    steer=steer
                )

                vehicle.apply_control(control)

                # Speed check
                vel = vehicle.get_velocity()
                speed = np.sqrt(vel.x**2 + vel.y**2 + vel.z**2)

                if speed < 0.3:
                    stuck_counter += 1
                else:
                    stuck_counter = 0

                # --- Render ---
                if img_buf["img"] is not None:
                    frame = img_buf["img"].copy()

                    cv2.putText(frame, "TRAINING MODE (EXPLORATION)",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0, 255, 255), 2)

                    cv2.putText(frame, f"Episode: {episode}",
                                (20, 80), cv2.FONT_HERSHEY_SIMPLEX,
                                0.9, (255, 255, 255), 2)

                    cv2.putText(frame, f"Step: {step}",
                                (20, 115), cv2.FONT_HERSHEY_SIMPLEX,
                                0.9, (255, 255, 255), 2)

                    cv2.putText(frame, f"Steer: {steer:.2f}  Throttle: {throttle:.2f}",
                                (20, 150), cv2.FONT_HERSHEY_SIMPLEX,
                                0.8, (255, 255, 255), 2)

                    cv2.putText(frame, f"Speed: {speed:.2f} m/s",
                                (20, 185), cv2.FONT_HERSHEY_SIMPLEX,
                                0.8, (0, 255, 0), 2)

                    cv2.imshow(WINDOW, frame)

                    if cv2.waitKey(1) & 0xFF == 27:
                        raise KeyboardInterrupt

                # --- Termination conditions ---
                if collision["hit"]:
                    print("Collision detected → reset")
                    break

                if stuck_counter > FPS * 3:
                    print("Vehicle stuck → reset")
                    break

                time.sleep(1.0 / FPS)

        except KeyboardInterrupt:
            print("Stopping demo.")
            camera.stop()
            col_sensor.stop()
            vehicle.destroy()
            camera.destroy()
            col_sensor.destroy()
            cv2.destroyAllWindows()
            return

        # Cleanup episode
        camera.stop()
        col_sensor.stop()
        vehicle.destroy()
        camera.destroy()
        col_sensor.destroy()

        time.sleep(1.0)


if __name__ == "__main__":
    main()
