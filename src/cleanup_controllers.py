# cleanup_controllers.py
# Removes all controller.ai.walker actors (leaves walker.pedestrian actors alone).
import carla, time
c = carla.Client('localhost', 2000); c.set_timeout(10.0)
w = c.get_world()
ctrls = w.get_actors().filter('controller.ai.walker')
print("Found controllers:", len(ctrls))
for cact in ctrls:
    try:
        cact.stop()
    except:
        pass
    try:
        cact.destroy()
    except Exception as e:
        print("Failed destroy ctrl", getattr(cact,'id',None), e)
time.sleep(0.5)
print("Controllers cleaned up.")
