"""Launch the desktop interface with persistent logs and a single-instance lock."""
from datetime import datetime, timezone
from pathlib import Path
import sys
import traceback

from filelock import FileLock, Timeout


def main():
    root = Path(__file__).resolve().parents[1]
    log_dir = root / "logs"
    log_dir.mkdir(exist_ok=True)
    with (log_dir / "pusht.log").open("a", encoding="utf-8", buffering=1) as log:
        sys.stdout = sys.stderr = log
        # pythonw has no console streams. Imported training utilities reference
        # __stdout__ directly even though no training or logging session is run.
        sys.__stdout__ = sys.__stderr__ = log
        print("\nSTART", datetime.now(timezone.utc).isoformat(), flush=True)
        try:
            with FileLock(str(root / ".pusht.lock"), timeout=0):
                from .play import main as play
                return play()
        except Timeout:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, "PushT is already open. Switch to the CV Course Project window.", "CV Course Project", 0x40)
            return 0
        except Exception:
            traceback.print_exc()
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, "PushT could not start. Details are saved in logs\\pusht.log.", "CV Course Project", 0x10)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
