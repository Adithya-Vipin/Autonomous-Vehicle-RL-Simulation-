# src/clear_debug_force.py
# Force-clear CARLA debug drawings reliably.
import time, sys, os
CARLA_PYTHONAPI_ROOT = r"C:\CARLA_0.9.9\WindowsNoEditor\PythonAPI"
sys.path.append(os.path.join(CARLA_PYTHONAPI_ROOT, "carla"))
import carla

def safe_client():
    c = carla.Client("127.0.0.1", 2000)
    c.set_timeout(5.0)
    return c

def try_clear():
    c = safe_client()
    world = c.get_world()
    print("Connected to CARLA world:", getattr(world.get_map(), "name", "<unknown>"))

    # Try to temporarily enable synchronous mode so the clear definitely ticks through
    try:
        settings = world.get_settings()
        was_sync = settings.synchronous_mode
    except Exception:
        settings = None
        was_sync = False

    # Try to set synchronous (best-effort). If it fails, continue anyway.
    try:
        if settings is not None and not was_sync:
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = 0.05
            world.apply_settings(settings)
            print("Temporarily enabled synchronous mode for reliable clearing.")
    except Exception as e:
        print("Could not change synchronous mode (continuing):", e)

    # Clear several times and tick the world so server updates the view
    try:
        for i in range(8):
            world.debug.clear()
            # tick (works in sync and async; in sync it will advance server)
            try:
                world.tick()
            except Exception:
                # fallback: small sleep and continue
                time.sleep(0.06)
            print(f"clear() call #{i+1} sent")
            time.sleep(0.04)
    except Exception as e:
        print("Error during clear/tick loop:", e)

    # restore settings if changed
    try:
        if settings is not None and not was_sync:
            settings.synchronous_mode = was_sync
            # if fixed_delta_seconds was changed leave it alone; restore only sync flag
            world.apply_settings(settings)
            print("Restored synchronous mode to previous value.")
    except Exception:
        pass

    print("Done clearing attempts. If green points remain, see troubleshooting steps below.")

if __name__ == "__main__":
    try:
        try_clear()
    except Exception as e:
        print("Failed to connect/clear:", e)
