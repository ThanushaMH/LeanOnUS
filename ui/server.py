"""Local web UI server (Python standard library only; no FastAPI/Flask).

  python ui/server.py            -> http://127.0.0.1:8000

The pipeline runs in a background thread; the page polls /api/status, so the server never blocks.
Videos are served with HTTP Range support (needed for seeking in the browser).
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)  # config paths (models/...) are relative to the project root

from wreid.pipeline import load_config, run_pipeline  # noqa: E402

UI_DIR, OUT_DIR, UP_DIR = ROOT / "ui", ROOT / "outputs", ROOT / "uploads"
STATIC = {
    "/": "index.html",
    "/index.html": "index.html",
    "/style.css": "style.css",
    "/app.js": "app.js",
}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MAX_UPLOAD = 2 * 1024**3

face_stage_factory = None  # test hook only; None = real YuNet + SFace/ArcFace
STATE = {"state": "idle", "stage": "", "progress": 0.0, "error": None, "video": None}
LOCK = threading.Lock()


def _set(**kw):
    with LOCK:
        STATE.update(kw)


def _job(video: str) -> None:
    try:
        cfg = load_config(ROOT / "configs" / "default.yaml")
        stage = face_stage_factory() if face_stage_factory else None
        run_pipeline(
            video,
            str(OUT_DIR),
            cfg,
            face_stage=stage,
            progress=lambda s, f: _set(stage=s, progress=round(float(f), 3)),
        )
        _set(state="done", stage="Done", progress=1.0)
    except Exception as e:  # shown in the UI; full traceback in the console
        traceback.print_exc()
        _set(state="error", error=f"{type(e).__name__}: {e}")


def read_result() -> dict:
    sj = OUT_DIR / "summary.json"
    if not sj.is_file():
        return {"available": False}
    summary = json.loads(sj.read_text(encoding="utf-8"))
    events = []
    ev = OUT_DIR / "events.jsonl"
    if ev.is_file():
        events = [
            json.loads(l)
            for l in ev.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
    return {
        "available": True,
        "summary": summary,
        "events": events,
        "version": int(sj.stat().st_mtime),
        "video": "/outputs/annotated.mp4",
        "report": "/outputs/report.html",
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "WreidUI/1.0"

    def log_message(self, fmt, *args):  # keep the console quiet except for errors
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)

    # ---- helpers
    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path, cache: bool = False) -> None:
        if not path.is_file():
            self.send_error(404, "Not found")
            return
        size = path.stat().st_size
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        start, end, code = 0, size - 1, 200
        m = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range", "").strip())
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:  # suffix range: last N bytes
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.end_headers()
        try:
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 16, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # browser closed the stream while seeking

    # ---- routes
    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path in STATIC:
            return self._file(UI_DIR / STATIC[path])
        if path == "/api/status":
            with LOCK:
                return self._json(200, dict(STATE))
        if path == "/api/result":
            return self._json(200, read_result())
        if path.startswith("/outputs/"):
            target = (OUT_DIR / path[len("/outputs/") :]).resolve()
            if OUT_DIR.resolve() not in target.parents:  # block path traversal
                return self.send_error(403, "Forbidden")
            return self._file(target)
        self.send_error(404, "Not found")

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/upload":
            return self._upload()
        if path == "/api/run":
            return self._run()
        self.send_error(404, "Not found")

    def _upload(self):
        name = re.sub(
            r"[^A-Za-z0-9._-]",
            "_",
            Path(unquote(self.headers.get("X-Filename", "video.mp4"))).name,
        )
        if Path(name).suffix.lower() not in VIDEO_EXT:
            return self._json(
                400, {"error": f"Unsupported file type. Allowed: {sorted(VIDEO_EXT)}"}
            )
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= MAX_UPLOAD:
            return self._json(400, {"error": "Empty or too large upload (max 2 GB)"})
        UP_DIR.mkdir(exist_ok=True)
        dest = UP_DIR / name
        left = length
        with open(dest, "wb") as f:
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        if left:
            dest.unlink(missing_ok=True)
            return self._json(400, {"error": "Upload was interrupted"})
        self._json(200, {"path": str(dest)})

    def _run(self):
        try:
            body = json.loads(
                self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}"
            )
        except json.JSONDecodeError:
            return self._json(400, {"error": "Invalid JSON"})
        video = Path(str(body.get("video", "")).strip().strip('"'))
        if not video.is_file():
            return self._json(400, {"error": f"Video not found: {video}"})
        with LOCK:
            if STATE["state"] == "running":
                return self._json(409, {"error": "A job is already running"})
            STATE.update(
                state="running",
                stage="Starting",
                progress=0.0,
                error=None,
                video=str(video),
            )
        threading.Thread(target=_job, args=(str(video),), daemon=True).start()
        self._json(200, {"started": True})


class _Server(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows, True lets a 2nd server silently share the port with an old one


def make_server(port: int = 8000) -> ThreadingHTTPServer:
    srv = _Server(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    return srv


def main(port: int = 8000) -> None:
    try:
        srv = make_server(port)
    except OSError:
        sys.exit(
            f"Port {port} is already in use (an old server is probably still running).\n"
            f"Close the other terminal, or run:  python ui\\server.py {port + 1}"
        )
    url = f"http://127.0.0.1:{port}"
    print(f"Worker Re-ID UI running at {url}   (Ctrl+C to stop)")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
        srv.server_close()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
