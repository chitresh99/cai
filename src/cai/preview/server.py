"""The preview window: a page on this computer only, and the small server behind it."""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from cai.errors import CaiError
from cai.preview import live

ALONE = 300  # seconds without a page before the server ends itself
_BROWSERS = ("google-chrome", "chromium", "chromium-browser", "brave-browser", "microsoft-edge")


def open_window() -> str:
    """Open the preview, starting its server if there is none. Returns the address."""
    found = live.window()
    if found is None:
        log = live.root() / "server.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        (live.root() / "window.json").unlink(missing_ok=True)
        with log.open("w") as out:
            subprocess.Popen(
                [sys.executable, "-m", "cai.preview.server"],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=out,
                start_new_session=True,
            )
        until = time.monotonic() + 10
        while found is None and time.monotonic() < until:
            time.sleep(0.05)
            found = live.window()
        if found is None:
            raise CaiError("E015", "The preview did not start.", fix=f"read {log}")
    address = str(found["address"])
    if not os.environ.get("CAI_NO_BROWSER"):
        _show(address)
    return address


def _show(address: str) -> None:
    """A window of its own where the browser can make one, or else a tab."""
    for name in _BROWSERS:
        path = shutil.which(name)
        if path:
            quiet = subprocess.DEVNULL
            command = [path, f"--app={address}", "--window-size=1280,860"]
            subprocess.Popen(command, stdout=quiet, stderr=quiet, start_new_session=True)
            return
    webbrowser.open(address)


def state() -> dict[str, Any]:
    """All that the page shows. The newest job is first."""
    folder = live.root() / "jobs"
    jobs = []
    for path in sorted(folder.iterdir(), reverse=True) if folder.is_dir() else []:
        job = live.read(path / "job.json")
        if job is None:
            continue
        frames = [(int(one.stem), one.stat().st_mtime) for one in _frames(path)]
        output = job.get("output")
        # A later render to the same name takes the place of this one's video.
        film = Path(output or "-")
        same = film.is_file() and film.stat().st_mtime_ns == job.get("written")
        jobs.append(
            {
                **job,
                "id": path.name,
                "name": Path(job["file"]).name,
                "folder": Path(job["file"]).parent.name,
                "frames": sorted(index for index, _ in frames),
                "newest": max(frames, key=lambda one: one[1])[0] if frames else None,
                "video": same,
            }
        )
    return {"now": time.time(), "stop": live.stopped(), "jobs": jobs}


def _frames(path: Path) -> list[Path]:
    return [one for one in (path / "frames").glob("*.jpg") if one.stem.isdigit()]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen = 0.0  # when a page last asked for something

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _allowed(self) -> bool:
        """Other websites must not read the preview, so only its own address will do."""
        port = self.connection.getsockname()[1]
        if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return True
        self._send(403, b"")
        return False

    def do_GET(self) -> None:
        if not self._allowed():
            return
        Handler.seen = time.monotonic()
        parts = self.path.split("?")[0].strip("/").split("/")
        if parts == [""]:
            page = Path(__file__).with_name("page.html").read_bytes()
            self._send(200, page, "text/html; charset=utf-8")
        elif parts == ["state"]:
            self._send(200, json.dumps(state()).encode(), "application/json")
        elif len(parts) == 3 and parts[0] == "frame" and parts[1].isdigit() and parts[2].isdigit():
            path = live.root() / "jobs" / parts[1] / "frames" / f"{parts[2]}.jpg"
            if path.is_file():
                self._send(200, path.read_bytes(), "image/jpeg")
            else:
                self._send(404, b"")
        elif len(parts) == 2 and parts[0] == "video" and parts[1].isdigit():
            job = live.read(live.root() / "jobs" / parts[1] / "job.json") or {}
            output = Path(job.get("output") or "-")
            if output.suffix == ".mp4" and output.is_file():
                self._film(output)
            else:
                self._send(404, b"")
        else:
            self._send(404, b"")

    def do_POST(self) -> None:
        # A page from elsewhere cannot send this header without being refused first.
        if not self._allowed():
            return
        size = int(self.headers.get("Content-Length") or 0)
        if self.headers.get("X-Cai") != "preview" or size > 10_000:
            self.close_connection = True
            self._send(403, b"")
            return
        body = self.rfile.read(size).decode("utf-8", "replace")
        if self.path == "/stop":
            live.stop(body)
        elif self.path == "/resume":
            live.resume()
        else:
            self._send(404, b"")
            return
        self._send(200, b"{}", "application/json")

    def _send(self, code: int, body: bytes, kind: str = "text/plain") -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _film(self, path: Path) -> None:
        """A video, or the part of it that the browser asks for, which it needs to seek."""
        size = path.stat().st_size
        first, last, code = 0, size - 1, 200
        asked = (self.headers.get("Range") or "").removeprefix("bytes=").split("-")
        if len(asked) == 2 and asked[0].isdigit():
            first, code = int(asked[0]), 206
            if asked[1].isdigit():
                last = min(last, int(asked[1]))
        if first > last:
            self._send(416, b"")
            return
        self.send_response(code)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(last - first + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.end_headers()
        left = last - first + 1
        with path.open("rb") as file:
            file.seek(first)
            while left:
                part = file.read(min(left, 1 << 18))
                if not part:
                    return
                try:
                    self.wfile.write(part)
                except (BrokenPipeError, ConnectionResetError):  # the browser has enough
                    self.close_connection = True
                    return
                left -= len(part)


def start() -> ThreadingHTTPServer:
    """A server that listens to this computer only, on any free port."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    address = f"http://127.0.0.1:{server.server_address[1]}/"
    live.write(live.root() / "window.json", {"address": address, "pid": os.getpid()})
    Handler.seen = time.monotonic()
    return server


def main() -> None:
    server = start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    sign = live.root() / "window.json"
    mine = live.read(sign)
    while time.monotonic() - Handler.seen < ALONE and live.read(sign) == mine:
        os.utime(sign)
        time.sleep(live.BEAT)
    if live.read(sign) == mine:
        sign.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
