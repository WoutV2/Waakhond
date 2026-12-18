"""Start and stop watchdog_app.py from the dashboard."""
from __future__ import annotations

import subprocess
import sys
import time
import psutil
from src.config import WAAKHOND_DIR, WatchdogConfig

# What the dashboard shows -> flags for watchdog_app.py
PATROL_FLAGS: dict[str, list[str]] = {
    "straight": ["--patrol", "straight"],
    "stationary": ["--stationary-only"],
    "circle": ["--patrol", "circle"],
}


def running_pid(config: WatchdogConfig) -> int | None:
    """Return the pid of the running watchdog_app.py, or None if it is not running."""
    if not config.pid_file.exists():
        return None
    try:
        pid = int(config.pid_file.read_text(encoding="utf-8").strip())
        is_ours = any("watchdog_app" in part for part in psutil.Process(pid).cmdline())
    except (ValueError, OSError, psutil.Error):
        is_ours = False
    if not is_ours:
        config.pid_file.unlink(missing_ok=True)  # stale file from a crash
        return None
    return pid


def start_watchdog(config: WatchdogConfig, patrol: str, preview: bool, backend: str) -> bool:
    """Start watchdog_app.py in the background. Returns True once it has registered itself."""
    if running_pid(config) is not None:
        return True
    args = [sys.executable, "-u", "watchdog_app.py", "--backend", backend] + PATROL_FLAGS[patrol]
    if preview:
        args.append("--preview")
    config.data_dir.mkdir(parents=True, exist_ok=True)
    config.stop_file.unlink(missing_ok=True)
    log = open(config.log_file, "w", encoding="utf-8")
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    process = subprocess.Popen(args, cwd=WAAKHOND_DIR, stdout=log, stderr=subprocess.STDOUT,
                               creationflags=flags)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if running_pid(config) is not None:
            return True
        if process.poll() is not None:  # crashed while starting, see the log file
            return False
        time.sleep(0.3)
    return False


def stop_watchdog(config: WatchdogConfig, timeout: float = 10.0) -> bool:
    """Ask the app to shut down (stops the dog), and kill it only if it does not react."""
    pid = running_pid(config)
    if pid is None:
        return True
    config.stop_file.touch()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if running_pid(config) is None:
            return True
        time.sleep(0.3)
    try:
        psutil.Process(pid).kill()
    except psutil.Error:
        pass
    config.pid_file.unlink(missing_ok=True)
    return False


def read_log_tail(config: WatchdogConfig, lines: int = 15) -> str:
    """Last lines of the console output of the background app."""
    if not config.log_file.exists():
        return ""
    text = config.log_file.read_text(encoding="utf-8", errors="replace")
    return "\n".join(text.splitlines()[-lines:])
