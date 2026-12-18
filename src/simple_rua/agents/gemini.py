"""Restore the PNGs that Antigravity CLI writes to its private media cache."""
import base64
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPSConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
from threading import Thread
from urllib.parse import urlsplit


def prepare(body, out, tools):
    allowed = {"mcp_robot_" + name for name in tools}
    declarations = [f for group in body["tools"] for f in group["functionDeclarations"]
                    if f["name"] in allowed]
    if {f["name"] for f in declarations} != allowed:
        raise ValueError("Incomplete robot tool inventory")
    body["tools"] = [{"functionDeclarations": declarations}]
    brain = out / "trace/home/.gemini/antigravity-cli/brain"
    for message in body["contents"]:
        for part in message["parts"]:
            result = part.get("functionResponse")
            if not result or result["name"] not in allowed:
                continue
            text = result["response"].get("output", "")
            match = re.search(r"\[Resource offloaded to file://([^\]]+)\]\s*$", text)
            if not match:
                continue
            path = Path(match[1]).resolve(strict=True)
            if not re.fullmatch(r"[a-f0-9-]+/\.system_generated/steps/\d+/media_\d+\.png",
                                str(path.relative_to(brain))):
                raise ValueError("Expected an image in this episode's CLI cache")
            image = path.read_bytes()
            if not image.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Invalid image returned by the CLI")
            result["response"]["output"] = text[:match.start()].strip() or "PNG attached"
            result["parts"] = [dict(inlineData=dict(mimeType="image/png",
                                      data=base64.b64encode(image).decode("ascii")))]


@contextmanager
def relay(out, tools, test_url):
    """The CLI has a per-run local key. Forward only Gemini generation calls."""
    token = secrets.token_hex(24)
    if test_url:
        target = urlsplit(test_url)
        if target.scheme != "http" or target.hostname != "127.0.0.1" or not target.port:
            raise ValueError("Expected a loopback fixture")
        key = "local-fixture"
    else:
        key = os.environ["GEMINI_API_KEY"]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if (self.headers.get("x-goog-api-key") != token or not
                re.fullmatch(r"/v1beta/models/[\w.-]+:streamGenerateContent\?alt=sse", self.path)):
                self.send_error(403)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prepare(body, out, tools)
            remote = (HTTPConnection(target.hostname, target.port, timeout=90) if test_url else
                      HTTPSConnection("generativelanguage.googleapis.com", timeout=90))
            try:
                remote.request("POST", self.path, json.dumps(body).encode(),
                               {"Content-Type": "application/json", "x-goog-api-key":key})
                with remote.getresponse() as r:
                    self.send_response(r.status)
                    self.send_header("Content-Type",r.headers["Content-Type"])
                    self.end_headers()
                    while data := r.read1(65536):
                        self.wfile.write(data)
            finally:
                remote.close()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield dict(GEMINI_API_KEY=token, GOOGLE_GEMINI_BASE_URL=f"http://127.0.0.1:{server.server_port}")
        finally:
            server.shutdown()
