import carla, time

client = carla.Client("127.0.0.1", 2000)
client.set_timeout(10.0)

world = client.get_world()
print("Clearing CARLA debug drawings...")

for i in range(12):
    try:
        world.debug.clear()
        print(f"Clear attempt {i+1}/12 OK")
    except Exception as e:
        print(f"Clear error: {e}")
    time.sleep(0.1)

print("Done.")
