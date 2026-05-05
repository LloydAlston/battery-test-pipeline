"""
watcher.py
----------
File-system watcher that monitors a folder for new test files
and automatically triggers the full pipeline on each new file.

Usage
-----
    python -m src.watcher            # watches data/raw by default
    python -m src.watcher --watch /path/to/folder
"""

import argparse
import logging
import time
from pathlib import Path

from watchdog.events import FileSystemEventHandler, FileCreatedEvent
from watchdog.observers import Observer

from src import pipeline   # noqa: import at runtime to avoid circular

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".csv", ".txt", ".mpt", ".hdf5", ".h5", ".xlsx", ".xls"}


class _TestFileHandler(FileSystemEventHandler):
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._processing: set[str] = set()

    def on_created(self, event: FileCreatedEvent):
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return
        if str(path) in self._processing:
            return

        logger.info("New file detected: %s", path.name)
        self._processing.add(str(path))
        try:
            # Small delay to ensure file write is complete
            time.sleep(2)
            pipeline.run_file(path, self.cfg)
        except Exception as e:
            logger.error("Pipeline failed for %s: %s", path.name, e)
        finally:
            self._processing.discard(str(path))


def start(cfg: dict):
    """Start the folder watcher (blocking)."""
    watch_dir = Path(cfg.get("pipeline", {}).get("watch_folder", "data/raw"))
    watch_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Watching folder: %s", watch_dir.resolve())
    logger.info("Supported formats: %s", ", ".join(SUPPORTED_EXTENSIONS))

    handler  = _TestFileHandler(cfg)
    observer = Observer()
    observer.schedule(handler, str(watch_dir), recursive=False)
    observer.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Watcher stopped.")
        observer.stop()
    observer.join()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    import yaml
    parser = argparse.ArgumentParser(description="Battery test file watcher")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    start(cfg)
