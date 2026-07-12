# src/clear_debug_force2.py
import time
import sys
import os

CARLA_PYTHONAPI_ROOT = r"C:\CARLA_0.9.9\WindowsNoEditor\PythonAPI"
sys.path.append(os.path.join(CARLA_PYTHONAPI_ROOT, "carla"))

import carla

def main():
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(10.0)
    print("Connected to CARLA server, attempting to clear debug drawings...")

    # try several times (clears + ticks) to make sure server removes persistent shapes
    for i in range(12):
        try:
            world = client.get_world()
            try:
                world.debug.clear()
                print(f"[{i+1}/12] Called world.debug.clear()")
            except Exception as e:
                print(f"[{i+1}/12] world.debug.clear() failed: {e}")

            # tick the world (if server is synchronous this ensures a tick occurs)
            try:
                # best-effort: call a tick to push the clear through
                world.tick()
                print(f"[{i+1}/12] world.tick() ok")
            except Exception:
                # fallback: small pause to let async server refresh
                time.sleep(0.25)
                print(f"[{i+1}/12] waited 0.25s (async server)")
        except Exception as e:
            print("Error getting world:", e)
            time.sleep(0.5)
    print("Done. If green traces are still visible you must restart the CARLA server (Unreal/CARLA window).")
    print("Tip: close the CARLAUE4/CARLA server window, then re-run it to clear everything.")

if __name__ == "__main__":
    main()
