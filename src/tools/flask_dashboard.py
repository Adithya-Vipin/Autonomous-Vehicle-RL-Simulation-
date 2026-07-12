# src/tools/flask_dashboard_pretty.py
"""
Pretty Flask dashboard for starting/stopping CARLA helper scripts.
Includes RL Training Demo visualization.
"""

import os, subprocess, threading, json
from queue import Queue, Empty
from flask import Flask, render_template_string, jsonify, request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# ================= SCRIPTS =================

SCRIPTS = {
    "spawn_minimap":     os.path.join(ROOT, "src", "spawn_traffic_robust_with_minimap.py"),
    "despawn":           os.path.join(ROOT, "src", "despawn_all_vehicles.py"),
    "tm_strict_enforce": os.path.join(ROOT, "src", "tm_strict_enforce.py"),
    "attach_existing":   os.path.join(ROOT, "src", "attach_waymo_existing.py"),
    "training_demo":     os.path.join(ROOT, "src", "training_demo.py"),
    "clear_debug":       os.path.join(ROOT, "src", "clear_debug_force.py"),
    "poi_navigate":      os.path.join(ROOT, "src", "poi_navigate.py"),
}

# ================= APP =================

app = Flask(__name__)
processes = {}  # name -> {"proc": Popen, "queue": Queue}

# ================= PROCESS HELPERS =================

def _enqueue_output(pipe, q):
    try:
        for b in iter(pipe.readline, b''):
            if not b:
                break
            q.put(b.decode(errors="ignore"))
    except Exception:
        pass

def start_process(name, args, cwd=ROOT):
    ent = processes.get(name)
    if ent and ent.get("proc") and ent["proc"].poll() is None:
        return False, "already running"
    try:
        proc = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=cwd
        )
    except Exception as e:
        return False, str(e)

    q = Queue()
    threading.Thread(
        target=_enqueue_output,
        args=(proc.stdout, q),
        daemon=True
    ).start()

    processes[name] = {"proc": proc, "queue": q}
    return True, "started"

def stop_process(name):
    ent = processes.get(name)
    if not ent or not ent.get("proc"):
        return False, "not running"
    try:
        ent["proc"].terminate()
    except:
        pass
    processes[name] = {"proc": None, "queue": Queue()}
    return True, "stopped"

def kill_all():
    for ent in processes.values():
        try:
            if ent.get("proc"):
                ent["proc"].kill()
        except:
            pass
    processes.clear()

def read_log(name, max_lines=400):
    ent = processes.get(name)
    if not ent:
        return ""
    q = ent.get("queue")
    lines = []
    try:
        while True:
            lines.append(q.get_nowait())
    except Empty:
        pass
    return "\n".join(lines[-max_lines:])

# ================= UI =================

@app.route("/")
def index():
    template = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>CARLA Demo Dashboard</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
<style>
body { background:#0f0f10; color:#fff; }
.container { max-width:1200px; }
.card { background:#141416; border:1px solid #222; }
.card-title { color:#38bdf8; font-weight:600; }
.logbox { background:#0b0b0b; color:#cfe; font-family: monospace; padding:10px; height:170px; overflow:auto; border-radius:6px;}
.small-muted { font-size:0.85rem; color:#9aa; }
.badge-running { background:#198754; padding:6px 8px; border-radius:8px; }
.badge-stopped { background:#6c757d; padding:6px 8px; border-radius:8px; }
.poi-list { max-height:300px; overflow:auto; background:#09090a; padding:8px; border-radius:6px; }
.poi-item { display:flex; justify-content:space-between; align-items:center; padding:8px; border-bottom:1px solid #1b1b1b; }
.poi-item:last-child { border-bottom:none; }
.poi-name { color:#e5e7eb; font-weight:500; }
</style>
</head>

<body class="p-3">
<div class="container">

<div class="d-flex mb-3">
  <h3 class="me-auto">CARLA Demo Dashboard</h3>
  <div class="small-muted">ROOT: {{root}}</div>
</div>

<div class="row g-3">
<div class="col-lg-7">

{% for key, title, desc in [
("spawn_minimap","Spawn Traffic (with minimap)","Spawns background traffic and enables minimap visualization."),
("despawn","Despawn / Remove All Vehicles","Removes all non-essential vehicles from the simulation."),
("tm_strict_enforce","Traffic Manager: Strict Enforce","Enforces lane discipline, traffic lights, and speed limits."),
("attach_existing","Attach Waymo (existing)","Attaches autonomous logic to an already spawned vehicle."),
("training_demo","RL Training Demo (Exploration Phase)","Visualizes the reinforcement learning training phase with unstable exploratory driving, episode resets after collisions, and learning-by-trial-and-error behavior.")
] %}
<div class="card mb-3">
  <div class="card-body">
    <div class="d-flex">
      <div>
        <h5 class="card-title">{{title}}</h5>
        <div class="small-muted mb-1">{{desc}}</div>
        <div class="small-muted">script: <code>{{paths[key]}}</code></div>
      </div>
      <div class="ms-auto text-end">
        <div id="{{key}}_status_badge" class="badge badge-stopped">stopped</div>
        <div class="mt-2">
          <button class="btn btn-sm btn-primary" onclick="startService('{{key}}')">Start</button>
          <button class="btn btn-sm btn-danger" onclick="stopService('{{key}}')">Stop</button>
        </div>
      </div>
    </div>
    <hr>
    <div id="{{key}}_log" class="logbox">-- logs --</div>
  </div>
</div>
{% endfor %}

</div>

<div class="col-lg-5">
<div class="card">
  <div class="card-body">
    <h5 class="card-title">POIs (click Start to navigate)</h5>
    <div class="small-muted mb-2">
      Click Start next to a POI to launch autonomous navigation directly.
    </div>
    <div id="poi_list" class="poi-list">Loading POIs...</div>
  </div>
</div>
</div>
</div>

<div class="mt-3 d-flex gap-2">
  <button class="btn btn-outline-danger" onclick="stopAll()">Stop ALL</button>
  <button class="btn btn-outline-secondary" onclick="clearDebug()">Clear debug drawings</button>
</div>

</div>

<script>
function post(url,data,cb){
 fetch(url,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(data||{})})
 .then(r=>r.json()).then(cb);
}
function startService(n){ post('/start',{name:n},()=>setTimeout(refresh,500)); }
function stopService(n){ post('/stop',{name:n},()=>setTimeout(refresh,500)); }
function stopAll(){ if(confirm('Stop all services?')) post('/stop_all',{},()=>refresh()); }
function clearDebug(){ post('/clear_debug',{},r=>alert(r.msg)); }

function startPoi(label){
 if(confirm('Start POI navigation to '+label+'?'))
   post('/start_poi',{label:label},r=>alert(r.msg));
}

function refresh(){
 fetch('/status').then(r=>r.json()).then(d=>{
   for(const k in d.services){
     const b=document.getElementById(k+'_status_badge');
     const l=document.getElementById(k+'_log');
     if(b){
       b.innerText=d.services[k].running?'running':'stopped';
       b.className='badge '+(d.services[k].running?'badge-running':'badge-stopped');
     }
     if(l) l.innerText=d.services[k].log||'';
   }
   const div=document.getElementById('poi_list');
   div.innerHTML='';
   const pois=d.pois||{};
   if(Object.keys(pois).length===0){
     div.innerHTML='<div class="small-muted">No POIs found</div>';
     return;
   }
   Object.keys(pois).forEach(p=>{
     div.innerHTML+=`<div class="poi-item">
       <div class="poi-name">${p}</div>
       <button class="btn btn-sm btn-primary" onclick="startPoi('${p}')">Start</button>
     </div>`;
   });
 });
}
setInterval(refresh,1200);
refresh();
</script>

</body>
</html>
"""
    return render_template_string(template, root=ROOT, paths=SCRIPTS)

# ================= API =================

@app.route("/start", methods=["POST"])
def start():
    name = request.json.get("name")
    ok, msg = start_process(name, ["python", SCRIPTS[name]])
    return jsonify(ok=ok, msg=msg)

@app.route("/stop", methods=["POST"])
def stop():
    name = request.json.get("name")
    ok, msg = stop_process(name)
    return jsonify(ok=ok, msg=msg)

@app.route("/stop_all", methods=["POST"])
def stop_all():
    kill_all()
    return jsonify(ok=True)

@app.route("/clear_debug", methods=["POST"])
def clear_debug():
    subprocess.run(["python", SCRIPTS["clear_debug"]], cwd=ROOT)
    return jsonify(ok=True, msg="clear_debug executed")

@app.route("/start_poi", methods=["POST"])
def start_poi():
    label = request.json.get("label")
    cmd = ["python", SCRIPTS["poi_navigate"], "--start", label, "--dest", label]
    ok, msg = start_process(f"poi_{label}", cmd)
    return jsonify(ok=ok, msg=msg)

@app.route("/status")
def status():
    services = {}
    for k in SCRIPTS:
        ent = processes.get(k)
        services[k] = {
            "running": ent and ent.get("proc") and ent["proc"].poll() is None,
            "log": read_log(k)
        }
    pois = {}
    pf = os.path.join(ROOT, "data", "pois.json")
    if os.path.exists(pf):
        with open(pf) as f:
            pois = json.load(f)
    return jsonify(services=services, pois=pois)

if __name__ == "__main__":
    print("Dashboard running at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, threaded=True)
