import carla

client = carla.Client("localhost", 2000)
client.set_timeout(10.0)

# Load Town05
client.load_world("Town05")

print("Town05 successfully loaded!")
