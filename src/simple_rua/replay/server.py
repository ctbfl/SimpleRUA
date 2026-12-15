"""Local read-only viewer."""
import json
import re
from pathlib import Path


def serve(port, library):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import unquote, urlsplit

    library = library.resolve()

    def albums():
        return sorted((p for p in library.iterdir() if re.fullmatch(r"[\w-]+", p.name)
                       and not p.is_symlink() and (p / "video/replay/index.json").is_file()),
                      reverse=True)

    class Player(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.do_GET(head=True)

        def do_GET(self, head=False):
            path = urlsplit(self.path).path
            if self.headers.get("Host", "").split(":")[0] not in {"localhost", "127.0.0.1"}:
                return self.send_error(403)
            if path == "/runs":
                data = json.dumps([p.name for p in albums()]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if not head:
                    self.wfile.write(data)
                return
            if path == "/":
                file = Path(__file__).with_name("index.html")
            else:
                run, _, name = path[1:].partition("/")
                run = unquote(run)
                if not re.fullmatch(r"[\w-]+", run):
                    return self.send_error(404)
                base = library / run
                if base not in albums():
                    return self.send_error(404)
                if name == "scene.mp4":
                    file = base / "video" / name
                elif re.fullmatch(r"(start|goal|step-\d+|look-\d+)\.png", name):
                    file = base / "obs" / name
                elif re.fullmatch(r"index\.json|2x\.mp4|view-\d+\.png", name):
                    file = base / "video/replay" / name
                else:
                    return self.send_error(404)
                if file.resolve() != file or not file.is_file():
                    return self.send_error(404)

            mime = {".html": "text/html; charset=utf-8", ".json": "application/json",
                    ".png": "image/png", ".mp4": "video/mp4"}
            with file.open("rb") as f:
                size = f.seek(0, 2)
                lo, hi = 0, size-1
                partial = self.headers.get("Range")
                if partial:
                    m = re.fullmatch(r"bytes=(\d*)-(\d*)", partial)
                    if not m or not any(m.groups()):
                        return self.send_error(416)
                    a, b = m.groups()
                    lo = int(a) if a else max(0, size-int(b))
                    hi = min(int(b), hi) if a and b else hi
                    if lo > hi:
                        return self.send_error(416)
                self.send_response(206 if partial else 200)
                if partial:
                    self.send_header("Content-Range", f"bytes {lo}-{hi}/{size}")
                self.send_header("Content-Type", mime[file.suffix])
                self.send_header("Content-Length", str(hi-lo+1))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                self.end_headers()
                if not head:
                    f.seek(lo)
                    try:
                        while f.tell() <= hi:
                            self.wfile.write(f.read(min(hi+1-f.tell(), 256*1024)))
                    except (BrokenPipeError, ConnectionResetError):
                        return  # The browser cancelled this range during a seek.

    with ThreadingHTTPServer(("127.0.0.1", port), Player) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
