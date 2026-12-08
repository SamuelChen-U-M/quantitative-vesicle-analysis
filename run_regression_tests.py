"""Run the desktop suite with one Qt application whose widgets are torn down first."""
import gc
import os
from pathlib import Path
import unittest


def main():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtCore import QCoreApplication, QEvent, QThreadPool
    from PyQt6.QtWidgets import QApplication
    app = QApplication([])
    root = Path(__file__).resolve().parent
    suite = unittest.defaultTestLoader.discover(str(root / "tests"))
    try:
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    finally:
        # Test classes retain app references and several build whole windows.
        # Release them while Qt and Python callbacks are still alive, not in
        # arbitrary interpreter-finalization order.
        QThreadPool.globalInstance().waitForDone()
        for widget in app.topLevelWidgets():
            widget.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        gc.collect()
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
