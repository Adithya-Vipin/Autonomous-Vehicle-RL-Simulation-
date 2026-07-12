import carla, cv2, numpy as np, time, os

os.makedirs("runs/frame", exist_ok=True)

client = carla.Client("localhost", 2000)
client.set_timeout(10.0)
world = client.get_world()

bp = world.get_blueprint_library().find("sensor.camera.rgb")
bp.set_attribute("image_size_x", "1280")
bp.set_attribute("image_size_y", "720")
bp.set_attribute("fov", "90")

# Adjust camera location to fit your intersection view
transform = carla.Transform(carla.Location(x=19.676, y=-132.130, z=55.329), carla.Rotation(pitch=-72.848, yaw=-178.339, roll=0.001))

camera = world.spawn_actor(bp, transform)

frame_path = {"path": None}

def save_image(image):
    arr = np.frombuffer(image.raw_data, dtype=np.uint8)
    arr = arr.reshape((image.height, image.width, 4))
    rgb = arr[:, :, :3][:, :, ::-1]

    path = "runs/frame/frame_000001.png"
    cv2.imwrite(path, rgb)
    print("Saved:", path)

    frame_path["path"] = path
    camera.stop()
    camera.destroy()

camera.listen(lambda img: save_image(img))

print("Capturing a frame... (wait 3 seconds)")
time.sleep(3)

if frame_path["path"] is None:
    print("No frame saved. Try adjusting camera position.")
