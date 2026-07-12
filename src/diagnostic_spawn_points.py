# diagnostic_spawn_points.py
# Run this with: conda activate carla37
#                python src/diagnostic_spawn_points.py

import carla, sys
try:
    c = carla.Client('localhost', 2000)
    c.set_timeout(5.0)
    world = c.get_world()
    m = world.get_map()
    print("Map name:", m.name)
    sps = m.get_spawn_points()
    print("Spawn points available:", len(sps))
    if len(sps) > 0:
        sp0 = sps[0]
        print("Example spawn point 0 location:", sp0.location)
        print("Example spawn point 0 rotation:", sp0.rotation)
except Exception as e:
    print("ERROR connecting to CARLA or retrieving map/spawn points:", repr(e))
    sys.exit(1)
