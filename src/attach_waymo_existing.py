import carla
import numpy as np
import cv2
import threading

# ------------------- Performance Tweaks -------------------
MAX_DEBUG_DIST = 80.0      # Only draw actors within 80m
DEBUG_EVERY = 4            # Draw lane + boxes every N ticks
RENDER_EVERY = 2           # Render camera frames every N ticks
LANE_POINTS_AHEAD = 25     # How far ahead to draw green lane corridor
SENSOR_FPS = 0.1           # 0.1 sec tick = ~10 FPS for both cameras
# -----------------------------------------------------------


def draw_waymo_debug(world, ego_vehicle):
    """Draw Waymo-style lane corridor + bounding boxes for nearby actors."""
    debug = world.debug
    ego_loc = ego_vehicle.get_location()

    # ---------------- Lane Corridor (Green) ----------------
    try:
        car_map = world.get_map()
        wp = car_map.get_waypoint(ego_loc, project_to_road=True)

        path = []
        for _ in range(LANE_POINTS_AHEAD):
            path.append(wp.transform.location)
            nxt = wp.next(2.0)
            if not nxt:
                break
            wp = nxt[0]

        # Draw green dots and lines
        for p in path:
            debug.draw_point(
                p, size=0.15,
                color=carla.Color(0, 255, 0),
                life_time=0.3
            )

        for a, b in zip(path[:-1], path[1:]):
            debug.draw_line(
                a, b,
                thickness=0.12,
                color=carla.Color(0, 255, 0),
                life_time=0.3
            )
    except Exception as e:
        print("[Waymo] Lane draw error:", e)

    # ------------------ Bounding Boxes ---------------------
    try:
        actors = world.get_actors()
        vehicles = actors.filter("vehicle.*")
        walkers = actors.filter("walker.pedestrian.*")

        # Vehicles
        for veh in vehicles:
            loc = veh.get_location()
            if loc.distance(ego_loc) > MAX_DEBUG_DIST:
                continue

            bb = veh.bounding_box
            tf = veh.get_transform()

            bb_world = carla.BoundingBox(
                tf.transform(bb.location), bb.extent
            )

            if veh.id == ego_vehicle.id:
                color = carla.Color(255, 255, 255)   # ego = white
            else:
                color = carla.Color(255, 0, 255)     # others = purple

            debug.draw_box(
                bb_world,
                tf.rotation,
                thickness=0.16,
                color=color,
                life_time=0.3
            )

        # Pedestrians
        for ped in walkers:
            loc = ped.get_location()
            if loc.distance(ego_loc) > MAX_DEBUG_DIST:
                continue

            bb = ped.bounding_box
            tf = ped.get_transform()

            bb_world = carla.BoundingBox(
                tf.transform(bb.location), bb.extent
            )

            debug.draw_box(
                bb_world,
                tf.rotation,
                thickness=0.16,
                color=carla.Color(255, 255, 0),   # pedestrians = yellow
                life_time=0.3
            )
    except Exception as e:
        print("[Waymo] Bounding box draw error:", e)


def choose_ego_vehicle(world):
    """Pick the correct ego vehicle (role_name='ego') if available."""
    actors = world.get_actors().filter("vehicle.*")

    # Prefer the ego from your routing script
    ego_list = [
        v for v in actors
        if "role_name" in v.attributes and v.attributes["role_name"] == "ego"
    ]

    if ego_list:
        ego = ego_list[0]
        print(f"Using ego vehicle (role_name='ego'), id={ego.id}")
        return ego

    # fallback: pick first vehicle
    ego = actors[0]
    print(f"No role_name='ego' found, using vehicle id={ego.id}")
    return ego


def main():
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(5.0)
    world = client.get_world()
    bp_lib = world.get_blueprint_library()

    # -----------------------------------------------------
    #  Select the EGO vehicle (works with your routing code)
    # -----------------------------------------------------
    ego = choose_ego_vehicle(world)

    # Shared buffers
    third_img = None
    topdown_img = None
    third_lock = threading.Lock()
    topdown_lock = threading.Lock()

    # ---------------- Third-Person Camera -----------------
    third_bp = bp_lib.find("sensor.camera.rgb")
    third_bp.set_attribute("image_size_x", "480")
    third_bp.set_attribute("image_size_y", "270")
    third_bp.set_attribute("fov", "90")
    third_bp.set_attribute("sensor_tick", str(SENSOR_FPS))

    third_transform = carla.Transform(
        carla.Location(x=-6, z=2.8),
        carla.Rotation(pitch=-10)
    )

    third_cam = world.spawn_actor(third_bp, third_transform, attach_to=ego)

    def _on_third(image):
        nonlocal third_img
        arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(
            (image.height, image.width, 4)
        )
        with third_lock:
            third_img = arr[:, :, :3].copy()

    third_cam.listen(_on_third)

    # ---------------- Top-Down Camera ---------------------
    top_bp = bp_lib.find("sensor.camera.rgb")
    top_bp.set_attribute("image_size_x", "600")
    top_bp.set_attribute("image_size_y", "600")
    top_bp.set_attribute("fov", "90")
    top_bp.set_attribute("sensor_tick", str(SENSOR_FPS))

    top_transform = carla.Transform(
        carla.Location(x=0, y=0, z=40),
        carla.Rotation(pitch=-90)
    )

    top_cam = world.spawn_actor(top_bp, top_transform, attach_to=ego)

    def _on_top(image):
        nonlocal topdown_img
        arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(
            (image.height, image.width, 4)
        )
        with topdown_lock:
            topdown_img = arr[:, :, :3].copy()

    top_cam.listen(_on_top)

    print("\nWaymo-style viewer active.")
    print("Press 'q' to quit.\n")

    tick = 0

    try:
        while True:
            world.wait_for_tick()
            tick += 1

            # Draw debug overlays
            if tick % DEBUG_EVERY == 0:
                draw_waymo_debug(world, ego)

            # Display windows
            if tick % RENDER_EVERY == 0:

                # 3rd person
                with third_lock:
                    img3 = None if third_img is None else third_img.copy()
                if img3 is not None:
                    cv2.imshow("3rd Person (Ego)", img3)

                # Top-down
                with topdown_lock:
                    timg = None if topdown_img is None else topdown_img.copy()
                if timg is not None:
                    cv2.imshow("Waymo-Style Top-Down (Ego)", timg)

                # Quit
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        pass

    finally:
        print("Stopping viewer...")
        third_cam.stop()
        top_cam.stop()
        third_cam.destroy()
        top_cam.destroy()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
