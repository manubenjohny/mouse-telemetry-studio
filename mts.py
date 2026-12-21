"""Mouse Telemetry Studio: start the program and open it in the browser.

This is what the packaged app runs (and `python mts.py` does the same from source). It starts the
local server, opens the default browser on it, and shows a small window with "Open" and "Quit".
If the program is already running, it only opens the browser.

    --port N       use another port (default 8321)
    --headless     no window and no browser (for servers and automatic tests)
"""
from __future__ import annotations

import argparse
import multiprocessing
import sys
import threading
import urllib.request
import webbrowser

import os

for _n in ("stdout", "stderr"):                       # the packaged app has no console: give messages somewhere to go
    if getattr(sys, _n) is None:
        setattr(sys, _n, open(os.devnull, "w"))


def _running(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/api/version", timeout=1.5) as r:
            return b"Mouse Telemetry Studio" in r.read()
    except Exception:  # noqa: BLE001
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8321)
    ap.add_argument("--headless", action="store_true")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}"
    if _running(url):                                  # second start: just show it
        if not a.headless:
            webbrowser.open(url)
        return 0
    from server import app, config, store
    VERSION = config.VERSION
    try:
        srv = app.make_server(a.port)
    except OSError as e:
        _fail(f"Could not start on port {a.port}: another program is using it.\n\n{e}", a.headless)
        return 1
    threading.Thread(target=srv.serve_forever, daemon=True, name="server").start()
    print(f"Mouse Telemetry Studio {VERSION} running at {url}\nData folder: {store.DATA_DIR}", flush=True)
    if a.headless:
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        return 0
    webbrowser.open(url)
    try:
        _window(url, str(store.DATA_DIR))
    except Exception:  # noqa: BLE001  (no display: keep running in the terminal)
        try:
            input("Press Enter to stop the program.\n")
        except (EOFError, KeyboardInterrupt):
            pass
    return 0


def _window(url: str, data: str) -> None:
    import tkinter as tk
    root = tk.Tk()
    root.title("Mouse Telemetry Studio")
    root.resizable(False, False)
    f = tk.Frame(root, padx=22, pady=16)
    f.pack()
    tk.Label(f, text="Mouse Telemetry Studio is running", font=("Segoe UI", 13, "bold")).pack(anchor="w")
    tk.Label(f, text=f"It opens in your web browser at {url}\nKeep this window open while you work. Your marks are saved as you go.",
             justify="left").pack(anchor="w", pady=(6, 2))
    tk.Label(f, text=f"Data folder: {data}", justify="left", fg="#555", wraplength=460).pack(anchor="w", pady=(0, 12))
    b = tk.Frame(f)
    b.pack(anchor="e")
    tk.Button(b, text="Open in browser", width=16, command=lambda: webbrowser.open(url)).pack(side="left", padx=(0, 8))

    def quit_():
        from server import jobs
        busy = any(j.get("state") in ("queued", "running") for j in jobs.status().values())
        from tkinter import messagebox
        if busy and not messagebox.askyesno("Mouse Telemetry Studio", "An analysis is still running and will be stopped.\n\nQuit anyway?"):
            return
        root.destroy()
    tk.Button(b, text="Quit", width=10, command=quit_).pack(side="left")
    root.protocol("WM_DELETE_WINDOW", quit_)
    root.mainloop()


def _fail(msg: str, headless: bool) -> None:
    print(msg, file=sys.stderr)
    if not headless:
        try:
            import tkinter as tk
            from tkinter import messagebox
            tk.Tk().withdraw()
            messagebox.showerror("Mouse Telemetry Studio", msg)
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
