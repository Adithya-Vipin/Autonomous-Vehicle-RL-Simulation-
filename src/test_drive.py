# test_drive.py
# Applies throttle to the first N vehicles to check if they can move (physics test).
import carla, time, math

c = carla.Client('localhost', 2000)
c.set_timeout(10.0)
w = c.get_world()

vehicles = list(w.get_actors().filter('vehicle.*'))
print("Found vehicles:", len(vehicles))

N = min(10, len(vehicles))
for v in vehicles[:N]:
    loc = v.get_location()
    vel = v.get_velocity()
    sp = (vel.x**2 + vel.y**2 + vel.z**2)**0.5
    print(f"BEFORE id={v.id} type={v.type_id} speed={sp:.3f} m/s loc=({loc.x:.1f},{loc.y:.1f},{loc.z:.1f})")

print("Applying throttle 0.6 for 3 seconds to first vehicles...")
for v in vehicles[:N]:
    try:
        v.apply_control(carla.VehicleControl(throttle=0.6, steer=0.0))
    except Exception as e:
        print("apply_control failed for", v.id, e)

time.sleep(3.0)

for v in vehicles[:N]:
    vel = v.get_velocity()
    sp = (vel.x**2 + vel.y**2 + vel.z**2)**0.5
    loc = v.get_location()
    print(f"AFTER  id={v.id} type={v.type_id} speed={sp:.3f} m/s loc=({loc.x:.1f},{loc.y:.1f},{loc.z:.1f})")

print("Done. If AFTER speeds > 0 then vehicle physics are fine.")
