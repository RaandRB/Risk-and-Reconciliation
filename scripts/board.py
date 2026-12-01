"""The local dashboard: serve reports/ and the repo's documents to a browser next to the terminal.

    uv run python scripts/board.py            # http://localhost:8765/

/                 the dashboard (scripts/dashboard.py): Overview (what waits on you, buttons that open a Claude session in a
                  Windows Terminal tab, progress), Decisions (the board, from docs/decisions.yaml; Send -> data/_board/inbox.md),
                  Card ids. /decisions.html, the old separate board, redirects to /#decisions.
/doc/<path.md>    any markdown document in the repo, rendered as a page
/<page>.html      the report pages
Pages reload themselves when what they show changes. Listens on 127.0.0.1 only and refuses requests from other sites.
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard as dash  # noqa: E402
import importlib  # noqa: E402

_DASH_MTIME = Path(dash.__file__).stat().st_mtime


def fresh_dash():
    """Reload scripts/dashboard.py when it changed, so dashboard edits show without restarting the server."""
    global dash, _DASH_MTIME
    m = Path(dash.__file__).stat().st_mtime
    if m != _DASH_MTIME:
        try:
            dash = importlib.reload(dash)
            _DASH_MTIME = m
            print(f"[{now()}] dashboard code reloaded", flush=True)
        except Exception as ex:  # a half-saved file: keep serving the old code
            print(f"[{now()}] dashboard reload failed: {ex}", flush=True)
    return dash

ROOT = dash.ROOT
REPORTS = ROOT / "reports"
BOARD = dash.BOARD
RELOAD = (b'<script>(()=>{let t;setInterval(async()=>{try{const r=await fetch(location.pathname,{method:"HEAD",cache:"no-store"});'
          b'const m=r.headers.get("Last-Modified");if(t&&m&&m!==t)location.reload();t=m}catch(e){}},1500)})()</script>')
SAFE_ARG = re.compile(r"[\w .,:/'?()+=-]{0,400}")
PROMPTS = {
    "scope": lambda a: f"/scope {a}",
    "research": lambda a: f"/research {a}",
    "record": lambda a: "/record",
    "design": lambda a: f"/design {a}".strip(),
    "brief": lambda a: f"/brief {a}".strip(),
    "build": lambda a: f"/build {a}",
    "audit": lambda a: f"/audit {a}",
    "spec": lambda a: f"/spec {a}",
    "free": lambda a: a,
}
PORT = 8765


def now():
    return f"{datetime.now():%H:%M:%S}"


def launch(action: str, arg: str) -> str:
    """Open a Windows Terminal tab running claude in the repo with the prompt for this action."""
    if action not in PROMPTS or not SAFE_ARG.fullmatch(arg):
        raise ValueError("unknown action, or characters not allowed in the text")
    if action in ("build", "audit", "spec"):
        p = (ROOT / arg).resolve()
        if not (p.parent == dash.BRIEFS.resolve() and p.suffix == ".md" and p.exists()):
            raise ValueError("not a brief in docs/briefs")
    if action in ("scope", "research") and not arg:
        raise ValueError("needs an area or card ids")
    wt = shutil.which("wt.exe")
    if not wt:
        raise RuntimeError("wt.exe (Windows Terminal) not found on PATH")
    prompt = PROMPTS[action](arg)
    d = BOARD / "launch"
    d.mkdir(parents=True, exist_ok=True)
    script = d / f"{datetime.now():%Y%m%d-%H%M%S}-{action}.sh"
    script.write_text("#!/bin/bash\n"
                      f"cd {shlex.quote(str(ROOT))}\n"
                      'export PATH="$HOME/.local/bin:$PATH"\n'
                      "export CLAUDE_CODE_EXPERIMENTAL_CODE_MODE=1\n"
                      f"claude {shlex.quote(prompt) if prompt else ''}\n"
                      "exec bash -l\n", encoding="utf-8")
    title = f"RandR {action}"
    subprocess.Popen([wt, "-w", "0", "nt", "--title", title, "wsl.exe", "-d", os.environ.get("WSL_DISTRO_NAME", "Debian"),
                      "--", "bash", "-l", str(script)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"[{now()}] opened a terminal: {prompt[:100] or 'claude'}", flush=True)
    return prompt[:120] or "claude"


def approve(path: str) -> None:
    p = (ROOT / path).resolve()
    if not (p.parent == dash.BRIEFS.resolve() and p.suffix == ".md" and p.exists()):
        raise ValueError("not a brief in docs/briefs")
    txt = p.read_text(encoding="utf-8")
    if re.search(r"^Approved(?: by you)?:", txt, re.M):
        return
    lines = txt.splitlines(keepends=True)
    i = next((k + 1 for k, ln in enumerate(lines) if ln.startswith("# ")), 0)
    lines.insert(i, f"\nApproved: {datetime.now():%Y-%m-%d}\n")
    p.write_text("".join(lines), encoding="utf-8")
    print(f"[{now()}] approved {path}", flush=True)


def run_tests():
    flag = BOARD / "tests.running"
    if flag.exists():
        raise RuntimeError("tests are already running")
    BOARD.mkdir(parents=True, exist_ok=True)
    flag.touch()

    def go():
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT, capture_output=True, text=True)
            lines = (r.stdout + r.stderr).strip().splitlines()
            summary = lines[-1].strip("= ") if lines else "no output"
            branch = subprocess.run(["git", "branch", "--show-current"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
            (BOARD / "tests.json").write_text(json.dumps(dict(time=time.time(), code=r.returncode, summary=summary,
                                                              tail="\n".join(lines[-60:]), branch=branch)))
            print(f"[{now()}] tests: {summary}", flush=True)
        finally:
            flag.unlink(missing_ok=True)
    threading.Thread(target=go, daemon=True).start()


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(REPORTS), **k)

    def log_message(self, format, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def allowed(self) -> bool:
        ok = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") not in ok or (origin is not None and origin.split("//")[-1] not in ok):
            self.send_error(403, "only from this machine's dashboard")
            return False
        return True

    def reply(self, body: bytes, ctype="text/html; charset=utf-8", mtime: float | None = None, head=False):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if mtime:
            self.send_header("Last-Modified", self.date_time_string(int(mtime)))
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def route(self, head=False):
        if not self.allowed():
            return
        path = self.path.split("?")[0].split("#")[0]
        fresh_dash()
        if path == "/decisions.html":                 # the board used to be its own page
            self.send_response(302)
            self.send_header("Location", "/#decisions")
            return self.end_headers()
        if path in ("/", "/index.html"):
            return self.reply(dash.dashboard().encode(), head=head)
        if path == "/state":
            return self.reply(dash.state_key().encode(), "text/plain", head=head)
        if path.startswith("/doc/"):
            p = (ROOT / path[5:]).resolve()
            bad = not p.is_relative_to(ROOT) or p.suffix != ".md" or not p.is_file() or {".git", ".venv"} & set(p.relative_to(ROOT).parts)
            if bad:
                return self.send_error(404)
            return self.reply(dash.doc_page(p).encode(), mtime=p.stat().st_mtime, head=head)
        p = (REPORTS / path.lstrip("/")).resolve()
        if p.suffix == ".html" and p.is_file() and p.is_relative_to(REPORTS.resolve()):
            return self.reply(p.read_bytes().replace(b"</body>", RELOAD + b"</body>", 1), mtime=p.stat().st_mtime, head=head)
        return super().do_HEAD() if head else super().do_GET()

    def do_GET(self):
        self.route()

    def do_HEAD(self):
        self.route(head=True)

    def do_POST(self):
        if not self.allowed():
            return
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8")
        try:
            if self.path == "/inbox":
                BOARD.mkdir(parents=True, exist_ok=True)
                stamp = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
                (BOARD / "inbox.md").write_text(f"Sent from the board {stamp}\n\n{raw}\n", encoding="utf-8")
                with open(BOARD / "history.md", "a", encoding="utf-8") as f:
                    f.write(f"\n## {stamp}\n\n{raw}\n")
                print(f"[{now()}] received your marks -> data/_board/inbox.md", flush=True)
                msg = "saved"
            elif self.path == "/launch":
                b = json.loads(raw)
                msg = launch(str(b.get("action", "")), str(b.get("arg", "")).strip())
            elif self.path == "/approve":
                approve(str(json.loads(raw).get("path", "")))
                msg = "approved"
            elif self.path == "/run-tests":
                run_tests()
                msg = "started"
            else:
                return self.send_error(404)
        except (ValueError, RuntimeError, json.JSONDecodeError) as ex:
            body = str(ex).encode()
            self.send_response(400)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.reply(msg.encode(), "text/plain; charset=utf-8")


def port_in_use() -> bool:
    """True when something accepts connections on PORT. With a timeout: on some WSL network setups a connect to a free
    port gets no refusal and would otherwise hang for minutes."""
    import socket
    with socket.socket() as s:
        s.settimeout(0.5)
        try:
            return s.connect_ex(("127.0.0.1", PORT)) == 0
        except OSError:
            return False


def stop_old_board() -> None:
    """Stop a board.py from this repo that is already serving, so a fresh start replaces it instead of failing."""
    import signal
    if not port_in_use():
        return                                     # port free: leave boards on other ports alone
    me, pids = {os.getpid()}, []
    p = os.getppid()
    while p > 1:                                   # never this process or what launched it (uv run, a shell)
        me.add(p)
        try:
            p = int((Path("/proc") / str(p) / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            break
    for d in Path("/proc").glob("[0-9]*"):
        try:
            args = (d / "cmdline").read_bytes().split(b"\0")
            port = int(args[args.index(b"--port") + 1]) if b"--port" in args else 8765
            if int(d.name) not in me and any(a.endswith(b"board.py") for a in args) and Path(os.readlink(d / "cwd")) == ROOT and port == PORT:
                pids.append(int(d.name))
        except (OSError, ValueError):
            continue
    for pid in pids:
        print(f"stopping the board already running (pid {pid})", flush=True)
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for _ in range(50):                            # wait up to 5 s for the port to free up
        if not port_in_use():
            return
        time.sleep(0.1)
    raise SystemExit(f"port {PORT} is still in use by something that is not this repo's board.py; try --port")


def main():
    global PORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    PORT = ap.parse_args().port
    stop_old_board()
    (BOARD / "tests.running").unlink(missing_ok=True)
    print(f"dashboard at http://localhost:{PORT}/   (Ctrl-C to stop)", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
