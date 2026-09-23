"""Tests for the two LabelMe launcher bug fixes.

1. Image count in the title bar was misleading when the class filter hides
   rows (base labelme used file_list.count(), which includes hidden items).
2. Ctrl+C on image A → Ctrl+V on image B pasted the SAME Shape instances that
   live in self._copied_shapes. After pasting once, those instances are now
   part of the target canvas; moving them on B mutated _copied_shapes, so a
   subsequent paste on image C appeared at the wrong position (or aliased the
   same object across canvases).

These tests exercise the two override methods in isolation using a fake
MainWindow that supplies just the collaborators the methods touch — no Qt
event loop, no labelme MainWindow construction required.
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest.mock import MagicMock

# ── Qt / labelme import shim ─────────────────────────────────────────────────
# The real labelme_launcher module imports PyQt5 and labelme at import time.
# We stub enough of those modules here so we can import the launcher and call
# its methods without a display or the full labelme app.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ROOT, "backend"))


def _install_qt_stubs() -> None:
    try:
        import PyQt5  # noqa: F401
        return  # real PyQt5 is available — no need to stub
    except Exception:
        pass

    qtcore = types.ModuleType("PyQt5.QtCore")

    class _QTimer:
        @staticmethod
        def singleShot(_ms, _fn):
            return None

    qtcore.QTimer = _QTimer

    qtwidgets = types.ModuleType("PyQt5.QtWidgets")
    for name in ("QComboBox", "QHBoxLayout", "QPushButton", "QWidget"):
        setattr(qtwidgets, name, type(name, (), {}))

    pyqt5 = types.ModuleType("PyQt5")
    pyqt5.QtCore = qtcore
    pyqt5.QtWidgets = qtwidgets
    sys.modules["PyQt5"] = pyqt5
    sys.modules["PyQt5.QtCore"] = qtcore
    sys.modules["PyQt5.QtWidgets"] = qtwidgets


def _install_labelme_stubs() -> None:
    try:
        import labelme  # noqa: F401
        return
    except Exception:
        pass

    labelme_mod = types.ModuleType("labelme")
    labelme_app = types.ModuleType("labelme.app")
    labelme_app.__appname__ = "labelme"

    class _Base:
        def __init__(self, *_a, **_kw):
            pass

    labelme_app.MainWindow = _Base
    labelme_main = types.ModuleType("labelme.__main__")
    labelme_main.MainWindow = _Base
    labelme_main.main = lambda: None

    sys.modules["labelme"] = labelme_mod
    sys.modules["labelme.app"] = labelme_app
    sys.modules["labelme.__main__"] = labelme_main


_install_qt_stubs()
_install_labelme_stubs()

# Importing the launcher requires the stubs to already be in place.
from services import labelme_launcher  # noqa: E402


# ── Fake file_list / docks ───────────────────────────────────────────────────

class _FakeItem:
    def __init__(self, text: str, hidden: bool = False):
        self._text = text
        self._hidden = hidden

    def text(self) -> str:
        return self._text

    def isHidden(self) -> bool:
        return self._hidden

    def setHidden(self, v: bool) -> None:
        self._hidden = v


class _FakeFileList:
    def __init__(self, items, current_row: int = 0):
        self._items = items
        self._current = current_row

    def count(self) -> int:
        return len(self._items)

    def item(self, i: int) -> _FakeItem:
        return self._items[i]

    def currentRow(self) -> int:
        return self._current

    def setCurrentRow(self, row: int) -> None:
        self._current = row

    def currentItem(self):
        if 0 <= self._current < len(self._items):
            return self._items[self._current]
        return None


class _FakeDocks:
    def __init__(self, file_list):
        self.file_list = file_list


class _FakeShape:
    """Minimal Shape-like object: .copy() returns a distinct instance."""

    def __init__(self, label: str, x: float = 0.0):
        self.label = label
        self.x = x

    def copy(self) -> "_FakeShape":
        return _FakeShape(self.label, self.x)


class _FakeCanvas:
    def __init__(self):
        self.selectShapes_called_with = None

    def selectShapes(self, shapes):
        self.selectShapes_called_with = shapes


class _FakeCanvasWidgets:
    def __init__(self):
        self.canvas = _FakeCanvas()


def _make_mw(items, current_row: int = 0, image_path: str = "img.jpg"):
    """Build an object that *quacks* like FilteredMainWindow for the methods
    under test, bypassing the real __init__ (which needs Qt/labelme state)."""
    mw = labelme_launcher.FilteredMainWindow.__new__(labelme_launcher.FilteredMainWindow)
    mw._docks = _FakeDocks(_FakeFileList(items, current_row=current_row))
    mw._image_path = image_path
    mw._is_changed = False
    mw._copied_shapes = []
    mw._canvas_widgets = _FakeCanvasWidgets()
    mw._load_shapes = MagicMock()
    mw.setDirty = MagicMock()
    return mw


# ── Tests ────────────────────────────────────────────────────────────────────

class VisibleCountTests(unittest.TestCase):
    def test_no_filter_all_visible(self):
        items = [_FakeItem(f"a{i}.jpg") for i in range(5)]
        mw = _make_mw(items, current_row=2)
        pos, total = mw._visible_file_counts()
        self.assertEqual((pos, total), (3, 5))

    def test_filter_hides_some_before_current(self):
        # 5 items; rows 0 and 2 hidden; current row = 3 (visible)
        # Visible rows in order: [1, 3, 4] → current is 2nd visible of 3
        items = [_FakeItem(f"a{i}.jpg", hidden=(i in (0, 2))) for i in range(5)]
        mw = _make_mw(items, current_row=3)
        pos, total = mw._visible_file_counts()
        self.assertEqual((pos, total), (2, 3))

    def test_title_reports_visible_not_total(self):
        # 10 items, 7 hidden; title should not say /10
        items = [_FakeItem(f"a{i}.jpg", hidden=(i > 2)) for i in range(10)]
        mw = _make_mw(items, current_row=1)
        title = mw._get_window_title(dirty=False)
        self.assertIn("[2/3]", title)
        self.assertNotIn("/10", title)

    def test_title_marks_dirty(self):
        items = [_FakeItem("x.jpg")]
        mw = _make_mw(items, current_row=0)
        dirty_title = mw._get_window_title(dirty=True)
        clean_title = mw._get_window_title(dirty=False)
        self.assertTrue(dirty_title.endswith("*"))
        self.assertFalse(clean_title.endswith("*"))

    def test_title_without_image_path(self):
        mw = _make_mw([_FakeItem("x.jpg")], current_row=0, image_path="")
        # No count brackets when no image is loaded
        self.assertNotIn("[", mw._get_window_title(dirty=False))


class PasteShapeTests(unittest.TestCase):
    def test_paste_creates_fresh_shape_instances(self):
        mw = _make_mw([_FakeItem("x.jpg")], current_row=0)
        s1, s2 = _FakeShape("cat", 10), _FakeShape("dog", 20)
        mw._copied_shapes = [s1, s2]

        mw.pasteSelectedShape()

        # _load_shapes is called with shapes that are NOT the originals
        passed = mw._load_shapes.call_args.kwargs["shapes"]
        self.assertEqual(len(passed), 2)
        self.assertIsNot(passed[0], s1)
        self.assertIsNot(passed[1], s2)
        # same labels survived the copy
        self.assertEqual([p.label for p in passed], ["cat", "dog"])
        mw.setDirty.assert_called_once()

    def test_paste_again_does_not_reuse_first_paste_instances(self):
        """Paste-A then paste-B should not share Shape objects — otherwise
        editing the first paste would bleed into the second."""
        mw = _make_mw([_FakeItem("x.jpg")], current_row=0)
        mw._copied_shapes = [_FakeShape("cat")]

        mw.pasteSelectedShape()
        first = mw._load_shapes.call_args.kwargs["shapes"][0]

        mw.pasteSelectedShape()
        second = mw._load_shapes.call_args.kwargs["shapes"][0]

        self.assertIsNot(first, second)

    def test_paste_with_empty_clipboard_is_noop(self):
        mw = _make_mw([_FakeItem("x.jpg")], current_row=0)
        mw._copied_shapes = []
        mw.pasteSelectedShape()
        mw._load_shapes.assert_not_called()
        mw.setDirty.assert_not_called()


if __name__ == "__main__":
    unittest.main()
