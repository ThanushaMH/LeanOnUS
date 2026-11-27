"""End-to-end test of ui/server.py with SIMULATED faces (no face models needed):
upload -> run (background) -> poll -> result -> Range request -> traversal guard."""
import json, sys, threading, time, urllib.request
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ui")); sys.path.insert(0, str(ROOT / "src"))
import server
from wreid.evidence import FaceSample, normalize

class Oracle:                                  # synthetic faces keyed to the known timeline of the test video
    def __init__(s): r = np.random.default_rng(0); s.b = normalize(r.standard_normal(128)); s.r = r
    def extract(s, frame, box, i):
        if not (1 <= i <= 109 or 179 <= i <= 240): return None
        n = normalize(s.r.standard_normal(128)); n = normalize(n - (n @ s.b) * s.b)
        return FaceSample(normalize(0.8 * s.b + 0.6 * n), 0.7 * float(s.r.uniform(.3, 1)), "three_quarter", i)

server.face_stage_factory = Oracle
srv = server.make_server(8765); threading.Thread(target=srv.serve_forever, daemon=True).start()
B = "http://127.0.0.1:8765"
def get(p, h=None): return urllib.request.urlopen(urllib.request.Request(B + p, headers=h or {}))
def post(p, data, h=None):
    return urllib.request.urlopen(urllib.request.Request(B + p, data=data, headers=h or {}, method="POST"))

video = Path(sys.argv[1]); 
for p in ("/", "/style.css", "/app.js"): assert get(p).status == 200, p
print("static files: OK")
up = json.load(post("/api/upload", video.read_bytes(), {"X-Filename": video.name})); print("upload:", Path(up["path"]).name)
assert json.load(post("/api/run", json.dumps({"video": up["path"]}).encode(), {"Content-Type": "application/json"}))["started"]
try:
    post("/api/run", json.dumps({"video": up["path"]}).encode()); print("second run accepted?!")
except urllib.error.HTTPError as e: print("second concurrent run rejected:", e.code)
seen = []
while True:
    s = json.load(get("/api/status")); seen.append(round(s["progress"], 2))
    if s["state"] in ("done", "error"): break
    time.sleep(0.5)
print("final state:", s["state"], s["error"], "| progress samples:", seen[:3], "...", seen[-2:])
r = json.load(get("/api/result")); S = r["summary"]
print("result:", S["distinct_workers"], "worker(s);", [e["event"] for e in r["events"]])
rg = get("/outputs/annotated.mp4", {"Range": "bytes=0-99"})
print("range request:", rg.status, rg.headers["Content-Range"], len(rg.read()), "bytes")
for bad in ("/outputs/../README.md", "/outputs/%2e%2e/README.md"):
    try: get(bad); print("TRAVERSAL NOT BLOCKED", bad)
    except urllib.error.HTTPError as e: print("traversal blocked:", e.code)
try: post("/api/run", json.dumps({"video": "nope.mp4"}).encode(), {"Content-Type": "application/json"})
except urllib.error.HTTPError as e: print("bad path rejected:", e.code, json.loads(e.read())["error"])
