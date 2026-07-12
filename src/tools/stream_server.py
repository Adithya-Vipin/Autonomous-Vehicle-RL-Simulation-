# src/tools/stream_server.py
"""
Simple stream server for demo: serves MJPEG endpoints by repeatedly streaming the latest JPEG files.
Expects:
  data/streams/stream_chase.jpg
  data/streams/stream_minimap.jpg
To run:
  python src/tools/stream_server.py
Runs on http://127.0.0.1:9000
"""
import time, os
from flask import Flask, Response, send_file

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STREAM_DIR = os.path.join(ROOT, "data", "streams")
os.makedirs(STREAM_DIR, exist_ok=True)

app = Flask(__name__)

def mjpeg_from_file_loop(filepath, delay=0.1):
    """
    generator that yields multipart MJPEG frames by reading a jpeg file repeatedly.
    """
    while True:
        if os.path.exists(filepath):
            try:
                with open(filepath, "rb") as f:
                    img = f.read()
                yield (b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(img)).encode() + b'\r\n\r\n' + img + b'\r\n')
            except Exception:
                # on read error return an empty small jpeg or pause
                time.sleep(delay)
                continue
        else:
            # file missing: sleep until created
            time.sleep(delay)
            continue
        time.sleep(delay)

@app.route("/stream/<which>")
def stream(which):
    if which not in ("chase","minimap"):
        return "Bad", 404
    filename = "stream_chase.jpg" if which == "chase" else "stream_minimap.jpg"
    path = os.path.join(STREAM_DIR, filename)
    return Response(mjpeg_from_file_loop(path), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/latest/<which>")
def latest(which):
    if which not in ("chase","minimap"):
        return "Bad", 404
    filename = "stream_chase.jpg" if which == "chase" else "stream_minimap.jpg"
    path = os.path.join(STREAM_DIR, filename)
    if os.path.exists(path):
        return send_file(path, mimetype="image/jpeg")
    return "No image", 404

if __name__ == "__main__":
    print("Starting stream server on http://127.0.0.1:9000")
    app.run(host="127.0.0.1", port=9000, threaded=True)
