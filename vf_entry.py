"""
VisionForge — frozen-app entry point.

One executable, two modes:
  * default            → start the FastAPI/uvicorn server and open the browser.
  * `--vf-labelme ...`  → run the embedded LabelMe annotation GUI (re-exec target
                          used by backend/api/annotations.py when frozen).

Run from source:  python vf_entry.py
Frozen:           VisionForge.exe   /   VisionForge.exe --vf-labelme <args>
"""
import os
import sys
import multiprocessing

# Never let Ultralytics shell out to pip at runtime (no pip in the frozen app).
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "true")


def _bundle_base() -> str:
    """Directory that holds bundled data (frontend/, backend/ sources)."""
    if getattr(sys, "frozen", False):
        return sys._MEIPASS  # type: ignore[attr-defined]
    return os.path.dirname(os.path.abspath(__file__))


def _setup_path() -> None:
    """Make backend/ importable as top-level packages (core, api, services, main)."""
    backend = os.path.join(_bundle_base(), "backend")
    if backend not in sys.path:
        sys.path.insert(0, backend)


def run_labelme() -> None:
    """Strip the dispatch marker and hand argv to the LabelMe launcher."""
    _setup_path()
    # sys.argv == [exe, "--vf-labelme", img_dir, "--output", ann_dir, ...]
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    from services.labelme_launcher import main as labelme_main
    labelme_main()


def run_server() -> None:
    _setup_path()
    import time
    import threading
    import webbrowser

    import uvicorn
    from core.config import settings
    import main as app_module  # backend/main.py — imported so PyInstaller bundles it

    browse_host = "127.0.0.1" if settings.host in ("0.0.0.0", "") else settings.host
    url = f"http://{browse_host}:{settings.port}"

    def _open_browser() -> None:
        time.sleep(2.0)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_open_browser, daemon=True).start()

    uvicorn.run(
        app_module.app,
        host=settings.host,
        port=settings.port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()  # required: torch dataloader workers re-exec the exe
    if len(sys.argv) > 1 and sys.argv[1] == "--vf-labelme":
        run_labelme()
    else:
        run_server()
