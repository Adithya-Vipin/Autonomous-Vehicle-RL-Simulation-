# list_walkers_controllers.py
import carla, math
c = carla.Client('localhost',2000); c.set_timeout(5.0)
w = c.get_world()
walkers = list(w.get_actors().filter('walker.pedestrian.*'))
controllers = list(w.get_actors().filter('controller.ai.walker'))
print("Walkers:", len(walkers), "Controllers:", len(controllers))
print("\nFirst 30 walkers (id, bp, alive):")
for a in walkers[:30]:
    try:
        print("id=", a.id, "bp=", a.type_id, "alive=", getattr(a, "is_alive", "n/a"), "loc=({:.1f},{:.1f},{:.1f})".format(a.get_location().x, a.get_location().y, a.get_location().z))
    except Exception as e:
        print("id=", getattr(a,'id','?'), "error:", e)
print("\nFirst 30 controllers (id, bp):")
for cact in controllers[:30]:
    try:
        print("id=", cact.id, "bp=", cact.type_id)
    except Exception as e:
        print("ctrl error", e)
