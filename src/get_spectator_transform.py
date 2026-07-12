# get_spectator_transform.py
# Usage: conda activate carla37
#        python src/get_spectator_transform.py
import carla
c = carla.Client('localhost', 2000)
c.set_timeout(5.0)
sp = c.get_world().get_spectator()
t = sp.get_transform()
loc = t.location; rot = t.rotation
print(f"carla.Transform(carla.Location(x={loc.x:.3f}, y={loc.y:.3f}, z={loc.z:.3f}), carla.Rotation(pitch={rot.pitch:.3f}, yaw={rot.yaw:.3f}, roll={rot.roll:.3f}))")
