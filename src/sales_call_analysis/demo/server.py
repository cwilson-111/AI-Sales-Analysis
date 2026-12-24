"""The demo's web server: this PC only, standard library only.

It takes recordings of real phone calls, so other websites open in the same
browser must not reach it: requests must be addressed to localhost (stops DNS
rebinding), and an upload needs a header that a page from another origin can't
send without permission this server never gives.
"""

from __future__ import annotations

import json
import logging
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from .jobs import BusyError, CallQueue, load_samples

log = logging.getLogger(__name__)

PAGE_DIR = Path(__file__).parent / "page"
# The only files served; a request path is never turned into a file path.
PAGES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
UPLOAD_HEADER = "X-SCA-Demo"
# Of the uploads in the work folder, which the HubSpot service also uses.
_PREFIX, _SUFFIX = "demo-", ".recording"
_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "media-src blob:; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


class DemoServer(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows this would let a second server share the port.
    allow_reuse_address = False

    def __init__(self, port: int, calls: CallQueue, work_dir: Path, max_bytes: int) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.calls = calls
        self.work_dir = work_dir
        self.max_bytes = max_bytes
        self.samples = load_samples()
        self.delete_recordings()  # left by a demo that was killed mid-call

    def server_close(self) -> None:
        super().server_close()
        self.delete_recordings()

    def delete_recordings(self) -> None:
        for path in self.work_dir.glob(f"{_PREFIX}*{_SUFFIX}"):
            try:
                path.unlink(missing_ok=True)
            except OSError:  # still open; the next start deletes it
                log.warning("%s couldn't be deleted yet", path)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/"


class Handler(BaseHTTPRequestHandler):
    server: DemoServer
    server_version = "sca-demo"
    sys_version = ""
    timeout = 60  # a stalled connection is dropped

    def do_GET(self) -> None:
        if not self._is_local():
            return
        path = self.path.split("?", 1)[0]
        if path in PAGES:
            name, kind = PAGES[path]
            self._send(HTTPStatus.OK, (PAGE_DIR / name).read_bytes(), kind)
        elif path == "/api/samples":
            self._json(HTTPStatus.OK, self.server.samples)
        elif path.startswith("/api/calls/"):
            call = self.server.calls.get(path.removeprefix("/api/calls/"))
            if call is None:
                self._error(HTTPStatus.NOT_FOUND, "This call is no longer in memory.")
            else:
                self._json(HTTPStatus.OK, call)
        else:
            self._error(HTTPStatus.NOT_FOUND, "Not found.")

    def do_POST(self) -> None:
        # The body isn't always read, so the connection can't be reused.
        self.close_connection = True
        if not self._is_local():
            return
        if self.path != "/api/calls":
            return self._error(HTTPStatus.NOT_FOUND, "Not found.")
        if self.headers.get(UPLOAD_HEADER) != "1":
            return self._error(HTTPStatus.FORBIDDEN, "Uploads only work from the demo page.")
        length = self.headers.get("Content-Length", "")
        if not (length.isascii() and length.isdigit()) or int(length) == 0:
            return self._error(HTTPStatus.BAD_REQUEST, "The file is empty.")
        if int(length) > self.server.max_bytes:
            limit = self.server.max_bytes >> 20
            return self._error(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"The file is over the {limit} MB limit."
            )
        title = unquote(self.headers.get("X-File-Name", ""))[:120].strip() or "Recording"
        audio = self._save(int(length))
        if audio is None:
            return self._error(HTTPStatus.BAD_REQUEST, "The upload was cut off. Try again.")
        try:
            call_id = self.server.calls.add(title, audio)
        except BusyError as exc:
            audio.unlink(missing_ok=True)
            return self._error(HTTPStatus.SERVICE_UNAVAILABLE, str(exc))
        self._json(HTTPStatus.ACCEPTED, {"id": call_id})

    def _save(self, length: int) -> Path | None:
        """Write the body to a temporary file; None if it ends early."""
        self.server.work_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=self.server.work_dir, prefix=_PREFIX, suffix=_SUFFIX, delete=False
        ) as out:
            path = Path(out.name)
            try:
                while length > 0:
                    chunk = self.rfile.read(min(length, 1 << 20))
                    if not chunk:
                        break
                    out.write(chunk)
                    length -= len(chunk)
            except OSError:
                log.warning("an upload was interrupted")
        if length > 0:
            path.unlink(missing_ok=True)
            return None
        return path

    def _is_local(self) -> bool:
        port = self.server.server_port
        if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return True
        self._error(HTTPStatus.FORBIDDEN, "The demo only answers on this PC.")
        return False

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json(status, {"error": message})

    def _json(self, status: HTTPStatus, body: Any) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self._send(status, data, "application/json; charset=utf-8")

    def _send(self, status: HTTPStatus, data: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", _CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        log.debug(format, *args)
