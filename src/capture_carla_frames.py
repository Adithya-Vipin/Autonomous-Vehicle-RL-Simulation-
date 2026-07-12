# capture_carla_frames.py
# Captures N frames from the CARLA camera and writes images
# Usage: python src/capture_carla_frames.py 50
import carla, sys, time, os
from PIL import Image
import numpy as np

SAVE_DIR = os.path.join(os.getcwd(), "demo_train", "images")
os.makedirs(SAVE_DIR, exist_ok=True)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
client = carla.Client("localhost", 2000)
client.set_timeout(5.0)
world = client.get_world()

# Spawn temporary camera sensor attached to spectator (safe)
spectator = world.get_spectator()
spec_tf = spectator.get_transform()
cam_bp = world.get_blueprint_library().find("sensor.camera.rgb")
cam_bp.set_attribute("image_size_x","640")
cam_bp.set_attribute("image_size_y","384")
cam_bp.set_attribute("fov","90")

cam_tf = carla.Transform(carla.Location(x=0.0, z=2.5), carla.Rotation(pitch=-60))
# attach to spectator: spawn at spectator's location so view matches what you see
cam_transform = carla.Transform(spec_tf.location + carla.Location(z=2.5), spec_tf.rotation)

camera = world.spawn_actor(cam_bp, cam_transform)
print("Camera spawned. Capturing frames...")

frame_idx = 0
def save_image(data):
    global frame_idx
    array = np.frombuffer(data.raw_data, dtype=np.uint8)
    array = array.reshape((data.height, data.width, 4))[:, :, :3][:, :, ::-1]
    img = Image.fromarray(array)
    fname = f"frame_{frame_idx:04d}.jpg"
    img.save(os.path.join(SAVE_DIR, fname))
    frame_idx += 1
    print(f"Saved {fname}")
    if frame_idx >= N:
        # stop listening and destroy sensor
        camera.stop()
        camera.destroy()
        print("Done capturing.")
        # give a pause to ensure file writes complete
        time.sleep(0.5)

camera.listen(save_image)

# Wait until frames captured (camera listener will destroy itself)
try:
    while frame_idx < N:
        time.sleep(0.2)
except KeyboardInterrupt:
    try:
        camera.stop()
        camera.destroy()
    except Exception:
        pass
    print("Interrupted; cleaned up.")
