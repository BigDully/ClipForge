"""ClipForge desktop launcher - built into ClipForge.exe with PyInstaller.

Sits next to the bundled ``python\\``, ``app\\`` and ``ffmpeg\\`` folders, starts the
local server without a console window, opens the app in the browser once it
answers, and shows a small window with "Open" and "Quit". Closing the window (or
killing the launcher) stops the server and any ffmpeg it started.
"""

from __future__ import annotations

import ctypes
import json
import os
import socket
import subprocess
import sys
import tkinter as tk
import urllib.request
import webbrowser
from pathlib import Path
from tkinter import messagebox

HOST, PORT = "127.0.0.1", 8000
URL = f"http://{HOST}:{PORT}"
CREATE_NO_WINDOW = 0x08000000


def base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def health() -> dict | None:
    """ClipForge's /health payload, or None if nothing (or something else) answers."""
    try:
        with urllib.request.urlopen(f"{URL}/health", timeout=1.0) as resp:
            data = json.load(resp)
        return data if data.get("status") == "ok" and "ffmpeg" in data else None
    except Exception:  # noqa: BLE001 - any failure means "not up"
        return None


def port_in_use() -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((HOST, PORT)) == 0


def kill_on_close_job():
    """Windows job object: children die with the launcher, even if it is force-closed."""
    try:
        from ctypes import wintypes  # noqa: F401 - ensures a Windows-only import

        k32 = ctypes.windll.kernel32
        k32.CreateJobObjectW.restype = ctypes.c_void_p
        k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

        class Basic(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class IoCounters(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class Extended(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", Basic), ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        job = k32.CreateJobObjectW(None, None)
        info = Extended()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        k32.SetInformationJobObject(ctypes.c_void_p(job), 9, ctypes.byref(info), ctypes.sizeof(info))
        return job
    except Exception:  # noqa: BLE001 - best effort; Quit still stops the server
        return None


def start_server(root: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([str(root / "ffmpeg"), str(root / "python"), env.get("PATH", "")])
    env["HF_HOME"] = str(root / "models")
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    log = open(root / "clipforge.log", "ab")
    return subprocess.Popen(
        [str(root / "python" / "python.exe"), "-m", "uvicorn", "app.main:app",
         "--host", HOST, "--port", str(PORT)],
        cwd=str(root), env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
        creationflags=CREATE_NO_WINDOW,
    )


class LauncherWindow(tk.Tk):
    def __init__(self, proc: subprocess.Popen) -> None:
        super().__init__()
        self.proc = proc
        self.opened = False
        self.title("ClipForge")
        self.geometry("360x160")
        self.resizable(False, False)
        icon = Path(getattr(sys, "_MEIPASS", base_dir())) / "ClipForge.ico"
        try:
            self.iconbitmap(str(icon))
        except Exception:  # noqa: BLE001 - cosmetic only
            pass

        self.status = tk.StringVar(value="Starting ClipForge...")
        tk.Label(self, textvariable=self.status, font=("Segoe UI", 11, "bold")).pack(pady=(20, 4))
        tk.Label(self, text=URL, fg="#555").pack()
        row = tk.Frame(self)
        row.pack(pady=18)
        self.open_btn = tk.Button(row, text="Open ClipForge", width=16, state="disabled",
                                  command=lambda: webbrowser.open(URL))
        self.open_btn.pack(side="left", padx=6)
        tk.Button(row, text="Quit", width=10, command=self.quit_app).pack(side="left", padx=6)

        self.protocol("WM_DELETE_WINDOW", self.quit_app)
        self.after(400, self.poll)

    def poll(self) -> None:
        if self.proc.poll() is not None:
            self.status.set("ClipForge stopped - see clipforge.log")
            self.open_btn.configure(state="disabled")
            return
        if not self.opened and health():
            self.opened = True
            self.status.set("ClipForge is running")
            self.open_btn.configure(state="normal")
            webbrowser.open(URL)
        self.after(700, self.poll)

    def quit_app(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.destroy()


def main() -> int:
    root = base_dir()
    python = root / "python" / "python.exe"
    if not python.is_file() or not (root / "app" / "main.py").is_file():
        messagebox.showerror(
            "ClipForge",
            "The ClipForge runtime was not found next to ClipForge.exe "
            "(python\\ and app\\ folders).\n\nKeep ClipForge.exe inside its folder.",
        )
        return 1

    if health():  # already running: just open it
        webbrowser.open(URL)
        return 0
    if port_in_use():
        messagebox.showerror(
            "ClipForge", f"Port {PORT} is used by another program. Close it and try again."
        )
        return 1

    job = kill_on_close_job()
    proc = start_server(root)
    if job:
        try:
            ctypes.windll.kernel32.AssignProcessToJobObject(ctypes.c_void_p(job), ctypes.c_void_p(int(proc._handle)))
        except Exception:  # noqa: BLE001
            pass
    LauncherWindow(proc).mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
