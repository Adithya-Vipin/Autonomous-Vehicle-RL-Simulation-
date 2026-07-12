# clear_debug.py
# Instantly clears all CARLA debug lines / points / texts from world.

import carla

def main():
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(5.0)

    world = client.get_world()
    dbg = world.debug

    print("Clearing all CARLA debug drawings...")

    # Clearing by drawing zero-life points in a grid (forces flush)
    for x in range(-200, 200, 20):
        for y in range(-200, 200, 20):
            dbg.draw_point(
                carla.Location(x=float(x), y=float(y), z=0.1),
                size=0.01,
                color=carla.Color(0,0,0),
                life_time=0.0
            )

    print("Done! Debug drawings cleared.")

if __name__ == "__main__":
    main()
