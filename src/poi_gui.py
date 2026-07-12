"""
poi_gui.py - lightweight Tkinter GUI to pick start/dest POIs and launch navigator.

Features:
 - Comboboxes for start/dest
 - Live status label (reads data/nav_status.txt every 400ms)
 - Launch navigator in background (subprocess) and keep GUI responsive
 - Clear debug button available after finish
"""

import tkinter as tk
from tkinter import ttk, messagebox
import json, subprocess, os, sys, time

POI_FILE = os.path.join("data", "pois.json")
NAV_SCRIPT = os.path.join("src", "poi_navigate.py")
STATUS_FILE = os.path.join("data", "nav_status.txt")
CLEAR_SCRIPT = os.path.join("src", "clear_debug_force.py")  # optional helper you have

def load_pois():
    if not os.path.exists(POI_FILE):
        return {}
    with open(POI_FILE, "r") as f:
        return json.load(f)

def read_status():
    if not os.path.exists(STATUS_FILE):
        return "Idle"
    try:
        with open(STATUS_FILE, "r") as f:
            return f.read().strip()
    except:
        return "Idle"

def launch(start, dest):
    if not start or not dest:
        messagebox.showerror("Error", "Please choose start and destination")
        return None
    cmd = [sys.executable, NAV_SCRIPT, "--start", start, "--dest", dest]
    try:
        proc = subprocess.Popen(cmd)
        return proc
    except Exception as e:
        messagebox.showerror("Launch failed", str(e))
        return None

def clear_debug():
    # run the clear debug helper if available; else run a tiny Python one-liner via subprocess that connects to CARLA and clears debug
    if os.path.exists(CLEAR_SCRIPT):
        try:
            subprocess.Popen([sys.executable, CLEAR_SCRIPT])
            messagebox.showinfo("Clear", "clear_debug_force.py launched (should remove debug drawings).")
            return
        except:
            pass
    # fallback: small ad-hoc clear script
    script = (
        "import carla,sys\n"
        "c=carla.Client('127.0.0.1',2000);c.set_timeout(2.0)\n"
        "w=c.get_world();w.debug.clear();print('cleared')\n"
    )
    try:
        subprocess.Popen([sys.executable, "-c", script])
        messagebox.showinfo("Clear", "Sent debug-clear command to CARLA.")
    except Exception as e:
        messagebox.showerror("Clear failed", str(e))

def main():
    pois = load_pois()
    if not pois:
        messagebox.showerror("POIs missing", "No POIs found. Run capture_poi.py first.")
        return

    labels = sorted(pois.keys())

    root = tk.Tk()
    root.title("CARLA POI Navigation")

    frm = ttk.Frame(root, padding=12)
    frm.grid()

    ttk.Label(frm, text="Start Location:").grid(column=0, row=0, sticky="w", padx=(0,6))
    start_cb = ttk.Combobox(frm, values=labels, state="readonly", width=24)
    start_cb.grid(column=1, row=0)
    start_cb.current(0)

    ttk.Label(frm, text="Destination:").grid(column=0, row=1, sticky="w", padx=(0,6), pady=(6,0))
    dest_cb = ttk.Combobox(frm, values=labels, state="readonly", width=24)
    dest_cb.grid(column=1, row=1)
    dest_cb.current(0)

    ttk.Label(frm, text="End action:").grid(column=0, row=2, sticky="w", padx=(0,6), pady=(6,0))
    end_action = ttk.Combobox(frm, values=["pull_over", "stop_inplace"], state="readonly", width=24)
    end_action.grid(column=1, row=2)
    end_action.current(0)

    status_var = tk.StringVar(value="Status: Idle")
    status_label = ttk.Label(frm, textvariable=status_var, foreground="white", background="#333", anchor="center", width=40)
    status_label.grid(column=0, row=3, columnspan=2, pady=(10,8))

    btn_go = ttk.Button(frm, text="Start Navigation")
    btn_go.grid(column=0, row=4, columnspan=2, pady=(6,0))

    btn_clear = ttk.Button(frm, text="Clear debug", command=clear_debug, state="normal")
    btn_clear.grid(column=0, row=5, columnspan=2, pady=(8,0))

    proc_holder = {"proc": None}

    def periodic_update():
        s = read_status()
        status_var.set("Status: " + s)
        # if finished show popup once
        if s.lower().startswith("destination reached") or s.lower().startswith("done"):
            # enable clear button and show messagebox if process has ended
            if proc_holder["proc"] is not None:
                # check if process ended
                if proc_holder["proc"].poll() is not None:
                    messagebox.showinfo("Navigation finished", f"Navigation finished: {s}")
                    proc_holder["proc"] = None
            else:
                # no process but status indicates done -> show notification once
                pass
        root.after(400, periodic_update)

    def on_go():
        start = start_cb.get(); dest = dest_cb.get()
        if start == dest:
            if not messagebox.askyesno("Same POI", "Start and destination are equal. Continue?"):
                return
        # write initial status
        try:
            with open(STATUS_FILE, "w") as f:
                f.write("Launching navigator...")
        except:
            pass
        proc = launch(start, dest)
        if proc:
            proc_holder["proc"] = proc
            messagebox.showinfo("Launched", f"Navigator launched in background.\nStart: {start}\nDest: {dest}")

    btn_go.config(command=on_go)

    # initial call
    root.after(200, periodic_update)
    root.geometry("420x210")
    root.mainloop()

if __name__ == "__main__":
    main()
