"""
Custom LabelMe launcher that injects a Class Filter combobox into the File List dock.

Usage: identical to `python -m labelme` — this script forwards argv to labelme's
       normal main() after monkey-patching MainWindow.
"""
import json
import os
import sys
import types


# ── onnxruntime safety shim ──────────────────────────────────────────────────
# labelme's __init__.py does `import onnxruntime` unconditionally. On Windows
# installs where the onnxruntime DLL fails to load (missing VC++ redist, CPU
# feature mismatch, corrupted install), we inject a permissive stub so the
# annotation UI still launches. AI-assist features (SAM, etc.) won't work
# until the real onnxruntime is repaired (`pip install --force-reinstall
# onnxruntime` or install the VS C++ runtime).
try:
    import onnxruntime  # noqa: F401
except Exception as _ort_err:  # ImportError or DLL load OSError
    print(
        f"[labelme_launcher] onnxruntime unavailable ({_ort_err!r}); "
        "installing stub — AI-assist features disabled.",
        file=sys.stderr,
    )

    class _Stub:
        def __getattr__(self, _name):
            return _Stub()

        def __call__(self, *_a, **_k):
            return _Stub()

    _stub_mod = types.ModuleType("onnxruntime")
    _stub_mod.__version__ = "0.0.0-stub"
    _stub_mod.__path__ = []  # mark as a package so submodule imports don't explode
    _stub_mod.__getattr__ = lambda _name: _Stub()
    sys.modules["onnxruntime"] = _stub_mod
    sys.modules["onnxruntime.capi"] = types.ModuleType("onnxruntime.capi")

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (QAction, QDoubleSpinBox, QLabel, QToolBar,
                              QMessageBox, QProgressBar, QCheckBox,
                              QRubberBand, QStyledItemDelegate)


# ── File-list delegate: shows ✓/· prefix without touching item.text() ─────────

class _AnnotatedDelegate(QStyledItemDelegate):
    """Displays basename with ✓ prefix for annotated images.
    item.text() is untouched so LabelMe path lookups still work."""

    ANNOTATED_ROLE = Qt.UserRole + 100

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        full_path  = index.data(Qt.DisplayRole) or ""
        basename   = os.path.basename(full_path) or full_path
        annotated  = bool(index.data(self.ANNOTATED_ROLE))
        prefix     = "✓ " if annotated else "   "
        option.text = prefix + basename
        if annotated:
            option.palette.setColor(option.palette.Text, QColor("#4ade80"))

import labelme.__main__ as _labelme_main_mod
import labelme.app as _labelme_app_mod
from labelme.app import MainWindow as _BaseMainWindow
from labelme.widgets.canvas import Canvas as _BaseCanvas

# Claude dock — make sure backend/ is on sys.path before importing.
_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)
try:
    from services.claude_dock import ClaudeDock as _ClaudeDock
except Exception as _cd_err:  # missing anthropic, etc — dock disabled but launcher still works
    print(f"[labelme_launcher] ClaudeDock import failed ({_cd_err!r}); chat disabled.",
          file=sys.stderr)
    _ClaudeDock = None


# ── Canvas with rubber-band box-select in edit mode ──────────────────────────
# Stock labelme selects one shape at a time in EDIT mode (click a shape). This
# subclass adds drag-a-box selection: in EDIT mode, hold left-click on an empty
# canvas area and drag — every annotation whose bounding box intersects the box
# gets selected. Hold Ctrl while dragging to add to the current selection.

class BoxSelectCanvas(_BaseCanvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._box_active = False
        self._box_start = None   # QPointF, image coords
        self._box_end   = None   # QPointF, image coords

    def _box_rect(self) -> QtCore.QRectF:
        return QtCore.QRectF(self._box_start, self._box_end).normalized()

    def mousePressEvent(self, a0: QtGui.QMouseEvent) -> None:
        # Begin a box only in EDIT mode, on empty area (nothing highlighted
        # under the cursor), with the left button. Otherwise fall through to
        # labelme's normal click-to-select / move behaviour.
        if (a0.button() == Qt.LeftButton and self.editing()
                and self.hShape is None and self.hVertex is None
                and self.hEdge is None):
            pos = self.transformPos(a0.localPos())
            if not self.outOfPixmap(pos):
                self._box_active = True
                self._box_start = pos
                self._box_end   = pos
                if not (int(a0.modifiers()) & Qt.ControlModifier):
                    if self.deSelectShape():
                        self.update()
                return
        super().mousePressEvent(a0)

    def mouseMoveEvent(self, a0: QtGui.QMouseEvent) -> None:
        if self._box_active:
            self._box_end = self.transformPos(a0.localPos())
            self.repaint()
            return
        super().mouseMoveEvent(a0)

    def mouseReleaseEvent(self, a0: QtGui.QMouseEvent) -> None:
        if self._box_active and a0.button() == Qt.LeftButton:
            self._box_active = False
            rect = self._box_rect()
            self._box_start = self._box_end = None
            hits = [s for s in self.shapes
                    if self.isVisible(s) and rect.intersects(s.boundingRect())]
            if int(a0.modifiers()) & Qt.ControlModifier:
                hits = self.selectedShapes + [
                    s for s in hits if s not in self.selectedShapes
                ]
            self.selectionChanged.emit(hits)
            self.update()
            return
        super().mouseReleaseEvent(a0)

    def paintEvent(self, a0: QtGui.QPaintEvent) -> None:
        super().paintEvent(a0)
        if not (self._box_active and self._box_start and self._box_end):
            return
        p = QtGui.QPainter(self)
        p.scale(self.scale, self.scale)
        p.translate(self.offsetToCenter())
        p.setPen(QtGui.QPen(QtGui.QColor("#d97706"),
                            1.0 / max(self.scale, 1e-6), Qt.DashLine))
        p.setBrush(QtGui.QColor(217, 119, 6, 40))
        p.drawRect(self._box_rect())
        p.end()


# ── Background YOLO workers ──────────────────────────────────────────────────

class _YoloBatchWorker(QThread):
    progress = pyqtSignal(int, int, str)   # done, total, current filename
    finished = pyqtSignal(int, int)        # processed, skipped
    error    = pyqtSignal(str)

    def __init__(self, model_path: str, image_paths: list, output_dir: str,
                 conf: float, overwrite: bool):
        super().__init__()
        self._model_path  = model_path
        self._image_paths = image_paths
        self._output_dir  = output_dir
        self._conf        = conf
        self._overwrite   = overwrite
        self._stop        = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            import json as _json
            import cv2
            from ultralytics import YOLO

            model       = YOLO(self._model_path)
            # ONNX/TFLite GPU EP often unavailable → run those on CPU.
            _dev        = "cpu" if os.path.splitext(self._model_path)[1].lower() != ".pt" else None
            total       = len(self._image_paths)
            processed   = skipped = 0

            for idx, img_path in enumerate(self._image_paths):
                if self._stop:
                    break

                fname = os.path.basename(img_path)
                self.progress.emit(idx, total, fname)

                stem     = os.path.splitext(fname)[0]
                ann_path = os.path.join(self._output_dir, f"{stem}.json")

                if not self._overwrite and os.path.exists(ann_path):
                    skipped += 1
                    continue

                img = cv2.imread(img_path)
                if img is None:
                    skipped += 1
                    continue

                result = model.predict(img, conf=self._conf, verbose=False, device=_dev)[0]
                shapes = []
                has_masks = result.masks is not None and len(result.masks) > 0
                boxes_iter = result.boxes if result.boxes is not None else []
                masks_iter = result.masks if has_masks else [None] * len(list(boxes_iter))
                for box, mask in zip(result.boxes or [], masks_iter):
                    cls_id = int(box.cls[0])
                    label  = model.names.get(cls_id, str(cls_id))
                    if mask is not None:
                        pts        = mask.xy[0].tolist()
                        shape_type = "polygon"
                    else:
                        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                        pts        = [[x1, y1], [x2, y2]]
                        shape_type = "rectangle"
                    shapes.append({
                        "label":      label,
                        "points":     pts,
                        "group_id":   None,
                        "shape_type": shape_type,
                        "flags":      {},
                    })

                img_abs = os.path.abspath(img_path)
                ann_abs = os.path.abspath(ann_path)
                rel     = os.path.relpath(img_abs, os.path.dirname(ann_abs)).replace("\\", "/")
                h, w    = img.shape[:2]

                payload = {
                    "version":     "5.0.0",
                    "flags":       {},
                    "shapes":      shapes,
                    "imagePath":   rel,
                    "imageData":   None,
                    "imageHeight": h,
                    "imageWidth":  w,
                }
                os.makedirs(self._output_dir, exist_ok=True)
                with open(ann_path, "w") as f:
                    _json.dump(payload, f, indent=2)
                processed += 1

            self.progress.emit(total, total, "")
            self.finished.emit(processed, skipped)
        except Exception as exc:
            self.error.emit(str(exc))


class _YoloWorker(QThread):
    finished = pyqtSignal(list)   # list of shape dicts
    error    = pyqtSignal(str)

    def __init__(self, model_path: str, img_path: str, conf: float):
        super().__init__()
        self._model_path = model_path
        self._img_path   = img_path
        self._conf       = conf

    def run(self):
        try:
            from ultralytics import YOLO
            import cv2
            model  = YOLO(self._model_path)
            _dev   = "cpu" if os.path.splitext(self._model_path)[1].lower() != ".pt" else None
            img    = cv2.imread(self._img_path)
            result = model.predict(img, conf=self._conf, verbose=False, device=_dev)[0]
            shapes = []
            has_masks = result.masks is not None and len(result.masks) > 0
            masks_iter = result.masks if has_masks else [None] * len(result.boxes or [])
            for box, mask in zip(result.boxes or [], masks_iter):
                cls_id = int(box.cls[0])
                label  = model.names.get(cls_id, str(cls_id))
                if mask is not None:
                    pts        = mask.xy[0].tolist()
                    shape_type = "polygon"
                else:
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                    pts        = [[x1, y1], [x2, y2]]
                    shape_type = "rectangle"
                shapes.append({"label": label, "points": pts, "shape_type": shape_type})
            self.finished.emit(shapes)
        except Exception as exc:
            self.error.emit(str(exc))


class FilteredMainWindow(_BaseMainWindow):
    """Adds a class-filter QComboBox above the File List."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._class_filter_combo: QtWidgets.QComboBox | None = None
        self._yolo_worker: _YoloWorker | None = None
        self._batch_worker: _YoloBatchWorker | None = None
        self._add_class_filter_widget()
        self._add_yolo_toolbar()
        self._add_claude_dock()
        # Install delegate on file list
        fl = getattr(self._docks, "file_list", None)
        if fl is not None:
            fl.setItemDelegate(_AnnotatedDelegate(fl))
        # Debounce timer: the class-filter + annotation-marker refreshes scan
        # every JSON in the folder. With --autosave on, a refresh per save
        # makes each delete/edit re-parse the whole folder on the UI thread.
        # Coalesce: run the scans once, 1.2 s after the last save.
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(1200)
        self._refresh_timer.timeout.connect(self._run_deferred_refresh)
        QtCore.QTimer.singleShot(600, self._refresh_class_filter_options)
        QtCore.QTimer.singleShot(800, self._refresh_annotation_markers)

    # ── Toolbar state persistence ────────────────────────────────────────────
    _STATE_FILE = os.path.join(os.path.expanduser("~"), ".visionforge_labelme_state.json")

    def _load_toolbar_state(self) -> dict:
        try:
            import json as _j
            with open(self._STATE_FILE, encoding="utf-8") as f:
                return _j.load(f)
        except Exception:
            return {}

    def _save_toolbar_state(self, **kwargs):
        import json as _j
        state = self._load_toolbar_state()
        state.update(kwargs)
        try:
            with open(self._STATE_FILE, "w", encoding="utf-8") as f:
                _j.dump(state, f)
        except Exception:
            pass

    # ── VisionForge YOLO toolbar ─────────────────────────────────────────────
    def _add_yolo_toolbar(self):
        model_path = os.environ.get("VISIONFORGE_MODEL_PATH", "")

        bar = QToolBar("VisionForge AI")
        bar.setMovable(False)

        lbl = QLabel(" 🤖 VisionForge: ")
        lbl.setStyleSheet("color:#86efac;font-weight:600;font-size:12px;padding:0 4px")
        bar.addWidget(lbl)

        state = self._load_toolbar_state()

        self._ai_conf = QDoubleSpinBox()
        self._ai_conf.setRange(0.05, 0.95)
        self._ai_conf.setSingleStep(0.05)
        self._ai_conf.setValue(float(state.get("conf", 0.5)))
        self._ai_conf.setPrefix("conf: ")
        self._ai_conf.setFixedWidth(88)
        self._ai_conf.setToolTip("Detection confidence threshold")
        self._ai_conf.valueChanged.connect(lambda v: self._save_toolbar_state(conf=v))
        bar.addWidget(self._ai_conf)

        model_ok = bool(model_path and os.path.isfile(model_path))

        self._ai_action = QAction("Single label", self)
        self._ai_action.setToolTip(
            f"Run custom YOLO model on current image\nModel: {model_path or '(not set)'}"
        )
        self._ai_action.setEnabled(model_ok)
        self._ai_action.triggered.connect(self._run_yolo_label)
        bar.addAction(self._ai_action)

        bar.addSeparator()

        self._batch_action = QAction("All label", self)
        self._batch_action.setToolTip("Run YOLO on every image in the current folder")
        self._batch_action.setEnabled(model_ok)
        self._batch_action.triggered.connect(self._run_yolo_batch)
        bar.addAction(self._batch_action)

        self._new_only_action = QAction("New only", self)
        self._new_only_action.setToolTip("Run YOLO only on images with no existing annotation")
        self._new_only_action.setEnabled(model_ok)
        self._new_only_action.triggered.connect(lambda: self._run_yolo_batch(new_only=True))
        bar.addAction(self._new_only_action)

        self._stop_action = QAction("■ Stop", self)
        self._stop_action.setToolTip("Cancel batch labeling")
        self._stop_action.setEnabled(False)
        self._stop_action.triggered.connect(self._stop_yolo_batch)
        bar.addAction(self._stop_action)

        self._overwrite_chk = QCheckBox("overwrite")
        self._overwrite_chk.setToolTip("Overwrite existing annotation files")
        self._overwrite_chk.setChecked(bool(state.get("overwrite", False)))
        self._overwrite_chk.setStyleSheet("color:#94a3b8;font-size:11px;padding:0 4px")
        self._overwrite_chk.stateChanged.connect(
            lambda v: self._save_toolbar_state(overwrite=bool(v))
        )
        bar.addWidget(self._overwrite_chk)

        bar.addSeparator()

        self._ai_progress = QProgressBar()
        self._ai_progress.setRange(0, 100)
        self._ai_progress.setValue(0)
        self._ai_progress.setFixedWidth(160)
        self._ai_progress.setFixedHeight(16)
        self._ai_progress.setTextVisible(True)
        self._ai_progress.setFormat("%v / %m")
        self._ai_progress.setVisible(False)
        self._ai_progress.setStyleSheet(
            "QProgressBar{border:1px solid #334155;border-radius:3px;background:#1e293b;color:#94a3b8;font-size:10px}"
            "QProgressBar::chunk{background:#7c3aed;border-radius:2px}"
        )
        bar.addWidget(self._ai_progress)

        self._ai_status = QLabel("")
        self._ai_status.setStyleSheet("color:#94a3b8;font-size:11px;padding:0 6px")
        bar.addWidget(self._ai_status)

        if not model_path:
            self._ai_status.setText("⚠ No model — set in VisionForge ⚙ Settings")
            self._ai_status.setStyleSheet("color:#f59e0b;font-size:11px;padding:0 6px")

        self.addToolBar(Qt.TopToolBarArea, bar)

    # ── Claude agentic dock ──────────────────────────────────────────────────
    def _add_claude_dock(self):
        if _ClaudeDock is None:
            return
        self._claude_dock = _ClaudeDock(self, current_image_getter=self._claude_current_image)
        self.addDockWidget(Qt.RightDockWidgetArea, self._claude_dock)
        self._claude_dock.tools_changed_annotations.connect(self._on_claude_changed_annotations)

    def _claude_current_image(self) -> str:
        return (getattr(self, "_image_path", None)
                or getattr(self, "_filename", None) or "")

    def _on_claude_changed_annotations(self, touched_current: bool):
        # Re-scan disk so the file-list ticks, class-filter combo and label
        # config catch up with whatever Claude just wrote / deleted.
        try:
            self._refresh_class_filter_options()
        except Exception:
            pass
        try:
            self._refresh_annotation_markers()
        except Exception:
            pass
        # If the currently open image was modified, reload it from disk.
        if touched_current:
            img = self._claude_current_image()
            if img:
                try:
                    self.loadFile(img)
                except Exception:
                    pass

    def _run_yolo_batch(self, new_only: bool = False):
        model_path = os.environ.get("VISIONFORGE_MODEL_PATH", "")
        if not model_path or not os.path.isfile(model_path):
            QMessageBox.warning(self, "No Model",
                "No custom YOLO model configured.\n\n"
                "In VisionForge: Projects → ⚙ Settings → set model path → Save.\n"
                "Then re-launch LabelMe from VisionForge.")
            return

        # Collect image paths from file list
        fl = self._docks.file_list
        image_paths = [fl.item(i).text() for i in range(fl.count())
                       if not fl.item(i).isHidden() and os.path.isfile(fl.item(i).text())]
        if not image_paths:
            QMessageBox.information(self, "No Images", "No images in current file list.")
            return

        # Output directory
        output_dir = (getattr(self, "_output_dir", None) or
                      getattr(self, "output_dir", None) or
                      os.path.dirname(image_paths[0]))
        if not output_dir:
            output_dir = os.path.dirname(image_paths[0])
        os.makedirs(output_dir, exist_ok=True)

        # New only: keep images with no existing annotation JSON
        if new_only:
            image_paths = [
                p for p in image_paths
                if not os.path.exists(
                    os.path.join(output_dir, os.path.splitext(os.path.basename(p))[0] + ".json")
                )
            ]
            if not image_paths:
                QMessageBox.information(self, "New only", "All images already have annotations.")
                return

        conf      = self._ai_conf.value()
        overwrite = False if new_only else self._overwrite_chk.isChecked()

        self._ai_progress.setRange(0, len(image_paths))
        self._ai_progress.setValue(0)
        self._ai_progress.setFormat(f"%v / {len(image_paths)}")
        self._ai_progress.setVisible(True)
        self._ai_action.setEnabled(False)
        self._batch_action.setEnabled(False)
        self._new_only_action.setEnabled(False)
        self._stop_action.setEnabled(True)
        self._ai_status.setText("⏳ Labeling…")
        self._ai_status.setStyleSheet("color:#f59e0b;font-size:11px;padding:0 6px")

        self._batch_worker = _YoloBatchWorker(model_path, image_paths, output_dir, conf, overwrite)
        self._batch_worker.progress.connect(self._on_batch_progress)
        self._batch_worker.finished.connect(self._on_batch_finished)
        self._batch_worker.error.connect(self._on_yolo_batch_error)
        self._batch_worker.start()

    def _stop_yolo_batch(self):
        if hasattr(self, "_batch_worker") and self._batch_worker.isRunning():
            self._batch_worker.stop()
            self._stop_action.setEnabled(False)
            self._ai_status.setText("⏹ Stopping…")

    def _on_batch_progress(self, done: int, total: int, fname: str):
        self._ai_progress.setValue(done)
        if fname:
            self._ai_status.setText(f"[{done}/{total}] {fname}")

    def _on_batch_finished(self, processed: int, skipped: int):
        self._ai_progress.setValue(self._ai_progress.maximum())
        self._ai_action.setEnabled(True)
        self._batch_action.setEnabled(True)
        self._new_only_action.setEnabled(True)
        self._stop_action.setEnabled(False)
        self._ai_status.setText(f"✓ {processed} labeled, {skipped} skipped")
        self._ai_status.setStyleSheet("color:#86efac;font-size:11px;padding:0 6px")
        QtCore.QTimer.singleShot(4000, lambda: (
            self._ai_status.setText(""),
            self._ai_progress.setVisible(False),
        ))
        # Refresh class filter so new labels appear
        QtCore.QTimer.singleShot(500, self._refresh_class_filter_options)
        QtCore.QTimer.singleShot(600, self._refresh_annotation_markers)
        # Collect all labels written by batch and update project config
        output_dir = (getattr(self, "_output_dir", None) or
                      getattr(self, "output_dir", None) or "")
        batch_labels: set[str] = set()
        if output_dir and os.path.isdir(output_dir):
            import json as _jb
            for fname in os.listdir(output_dir):
                if not fname.endswith(".json") or fname.startswith("_"):
                    continue
                try:
                    with open(os.path.join(output_dir, fname), encoding="utf-8") as f:
                        data = _jb.load(f)
                    for s in data.get("shapes", []):
                        lbl = s.get("label", "").strip()
                        if lbl and lbl != "__ignore__":
                            batch_labels.add(lbl)
                except Exception:
                    pass
        self._update_project_labels(sorted(batch_labels))

    def _on_yolo_batch_error(self, msg: str):
        self._ai_action.setEnabled(True)
        self._batch_action.setEnabled(True)
        self._new_only_action.setEnabled(True)
        self._stop_action.setEnabled(False)
        self._ai_progress.setVisible(False)
        self._ai_status.setText("✗ Error")
        self._ai_status.setStyleSheet("color:#ef4444;font-size:11px;padding:0 6px")
        QMessageBox.critical(self, "Batch YOLO Error", msg)

    def _run_yolo_label(self):
        model_path = os.environ.get("VISIONFORGE_MODEL_PATH", "")
        if not model_path or not os.path.isfile(model_path):
            QMessageBox.warning(self, "No Model",
                "No custom YOLO model configured.\n\n"
                "In VisionForge: Projects → ⚙ Settings → set model path → Save.\n"
                "Then re-launch LabelMe from VisionForge.")
            return

        img_path = getattr(self, "_image_path", None) or getattr(self, "_filename", None)
        if not img_path or not os.path.isfile(img_path):
            QMessageBox.warning(self, "No Image", "Open an image first.")
            return

        if self._yolo_worker and self._yolo_worker.isRunning():
            return  # already running

        conf = self._ai_conf.value()
        self._ai_action.setEnabled(False)
        self._ai_status.setText("⏳ Running…")
        self._ai_status.setStyleSheet("color:#f59e0b;font-size:11px;padding:0 6px")

        self._yolo_worker = _YoloWorker(model_path, img_path, conf)
        self._yolo_worker.finished.connect(self._apply_yolo_shapes)
        self._yolo_worker.error.connect(self._on_yolo_error)
        self._yolo_worker.start()

    def _apply_yolo_shapes(self, shape_dicts: list):
        from labelme.shape import Shape
        shapes = []
        for d in shape_dicts:
            s = Shape(label=d["label"], shape_type=d.get("shape_type", "rectangle"))
            for pt in d["points"]:
                s.addPoint(QtCore.QPointF(pt[0], pt[1]))
            shapes.append(s)

        if shapes:
            self._load_shapes(shapes=shapes, replace=False)
            self.setDirty()
            self._ai_status.setText(f"✓ {len(shapes)} added")
            self._ai_status.setStyleSheet("color:#86efac;font-size:11px;padding:0 6px")
            # Update label config with newly detected classes
            detected_labels = list({d["label"] for d in shape_dicts})
            QtCore.QTimer.singleShot(1200, lambda: self._update_project_labels(detected_labels))
        else:
            self._ai_status.setText("— no detections")
            self._ai_status.setStyleSheet("color:#94a3b8;font-size:11px;padding:0 6px")

        self._ai_action.setEnabled(True)
        QtCore.QTimer.singleShot(3000, lambda: self._ai_status.setText(""))

    def _on_yolo_error(self, msg: str):
        self._ai_action.setEnabled(True)
        self._ai_status.setText("✗ Error")
        self._ai_status.setStyleSheet("color:#ef4444;font-size:11px;padding:0 6px")
        QMessageBox.critical(self, "YOLO Error", msg)

    # ── UI injection ─────────────────────────────────────────────────────────
    def _add_class_filter_widget(self):
        file_search = self._docks.file_search
        parent = file_search.parentWidget()
        layout = parent.layout()
        if layout is None:
            return

        # Container row: [ combo ] [ ↻ refresh ]
        row = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(4)

        combo = QtWidgets.QComboBox()
        combo.addItem("— All classes —", "")
        combo.setToolTip("Show only images containing the selected annotation class")
        combo.currentIndexChanged.connect(self._on_class_filter_changed)
        combo.setStyleSheet(
            "QComboBox { border:1px solid #d97706; color:#b45309; padding:2px 6px; }"
        )

        refresh_btn = QtWidgets.QPushButton("↻")
        refresh_btn.setFixedWidth(28)
        refresh_btn.setToolTip("Rescan annotations for class list")
        refresh_btn.clicked.connect(self._refresh_class_filter_options)

        h.addWidget(combo, 1)
        h.addWidget(refresh_btn, 0)

        # Insert below the Search Filename field (index 1 of file_list_layout)
        layout.insertWidget(1, row)
        self._class_filter_combo = combo

    # ── Helpers ──────────────────────────────────────────────────────────────
    def _annotation_dirs(self) -> list[str]:
        """All plausible directories that may contain LabelMe JSON files."""
        dirs: list[str] = []

        # Explicit --output dir (most common)
        for attr in ("_output_dir", "output_dir"):
            d = getattr(self, attr, None)
            if d and os.path.isdir(d):
                dirs.append(os.path.abspath(d))

        # Last opened directory (labelme's default save-alongside-image location)
        for attr in ("_last_open_dir", "lastOpenDir", "_prev_opened_dir"):
            d = getattr(self, attr, None)
            if d and os.path.isdir(d):
                dirs.append(os.path.abspath(d))

        # Dedupe preserving order
        seen: set[str] = set()
        out: list[str] = []
        for d in dirs:
            key = os.path.normcase(d)
            if key not in seen:
                seen.add(key)
                out.append(d)
        return out

    def _classes_in_file(self, json_path: str) -> set[str]:
        if not os.path.exists(json_path):
            return set()
        try:
            with open(json_path, encoding="utf-8") as f:
                data = json.load(f)
            return {s.get("label", "") for s in data.get("shapes", [])}
        except Exception:
            return set()

    def _classes_for_image(self, img_path: str, ann_dirs: list[str]) -> set[str]:
        """Find the JSON for an image and return its label set.

        Searches every candidate annotation dir *and* the image's own directory
        (labelme auto-saves next to the image when --output is unset)."""
        stem = os.path.splitext(os.path.basename(img_path))[0]
        candidates: list[str] = [os.path.join(d, f"{stem}.json") for d in ann_dirs]
        img_dir = os.path.dirname(img_path)
        if img_dir and os.path.isdir(img_dir):
            candidates.append(os.path.join(img_dir, f"{stem}.json"))
        classes: set[str] = set()
        for p in candidates:
            classes |= self._classes_in_file(p)
        return classes

    def _refresh_class_filter_options(self):
        combo = self._class_filter_combo
        if combo is None:
            return

        ann_dirs = self._annotation_dirs()
        classes: set[str] = set()
        for d in ann_dirs:
            try:
                for f in os.listdir(d):
                    if f.endswith(".json") and not f.startswith("_"):
                        classes |= self._classes_in_file(os.path.join(d, f))
            except OSError:
                continue
        # Also pick up classes from JSONs that sit next to image files
        file_list = getattr(self._docks, "file_list", None)
        if file_list is not None:
            for i in range(file_list.count()):
                img_path = file_list.item(i).text()
                classes |= self._classes_for_image(img_path, ann_dirs)
        classes.discard("")
        classes.discard("__ignore__")

        prev = combo.currentData() if combo.count() else ""
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("— All classes —", "")
        combo.addItem("🆕 Latest import batch", "__latest_batch__")
        for c in sorted(classes):
            combo.addItem(c, c)
        idx = combo.findData(prev) if prev else 0
        combo.setCurrentIndex(max(idx, 0))
        combo.blockSignals(False)

        print(
            f"[class-filter] refresh: ann_dirs={ann_dirs} classes={sorted(classes)}",
            file=sys.stderr,
        )

        # Re-apply filter in case directory/annotations changed
        self._apply_class_filter()

    def _on_class_filter_changed(self, _index: int):
        self._apply_class_filter()

    def _apply_class_filter(self):
        combo = self._class_filter_combo
        if combo is None:
            return
        target = combo.currentData() or ""
        file_list = self._docks.file_list
        total = file_list.count()

        if not target:
            for i in range(total):
                file_list.item(i).setHidden(False)
            print(f"[class-filter] cleared — {total} items visible", file=sys.stderr)
            return

        # ── Latest import batch: show only files from the most recent upload ──
        # Group files by creation time; the newest cluster (separated from older
        # files by a > GAP gap) is the latest import. Annotation status ignored,
        # so background/negative images in that batch still show.
        if target == "__latest_batch__":
            batch = self._latest_batch_paths(
                [file_list.item(i).text() for i in range(total)]
            )
            visible = 0
            for i in range(total):
                item = file_list.item(i)
                match = item.text() in batch
                item.setHidden(not match)
                if match:
                    visible += 1
            print(f"[class-filter] latest-batch: {visible}/{total} visible",
                  file=sys.stderr)
            try:
                self.setWindowTitle(
                    self._get_window_title(dirty=getattr(self, "_is_changed", False))
                )
            except Exception:
                pass
            return

        ann_dirs = self._annotation_dirs()
        visible = 0
        for i in range(total):
            item = file_list.item(i)
            classes = self._classes_for_image(item.text(), ann_dirs)
            match = target in classes
            item.setHidden(not match)
            if match:
                visible += 1

        print(
            f"[class-filter] {target!r}: {visible}/{total} visible "
            f"(ann_dirs={ann_dirs})",
            file=sys.stderr,
        )
        # Refresh the title so [current/total] reflects the new visible count
        try:
            self.setWindowTitle(
                self._get_window_title(dirty=getattr(self, "_is_changed", False))
            )
        except Exception:
            pass

    # ── Latest import batch detection ────────────────────────────────────────
    _BATCH_GAP_SECONDS = 1800  # files >30 min apart count as separate imports

    def _latest_batch_paths(self, paths: list[str]) -> set[str]:
        """Return the set of paths belonging to the most recently imported batch.

        Uses each file's creation time (when it landed in the project dir).
        Sorts newest-first and keeps taking files until two consecutive
        timestamps differ by more than _BATCH_GAP_SECONDS — that gap marks the
        boundary between the latest import and older ones."""
        timed: list[tuple[float, str]] = []
        for p in paths:
            try:
                # On Windows getctime = file creation time (when copied in).
                t = os.path.getctime(p)
            except OSError:
                continue
            timed.append((t, p))
        if not timed:
            return set()

        timed.sort(reverse=True)  # newest first
        batch: set[str] = {timed[0][1]}
        prev_t = timed[0][0]
        for t, p in timed[1:]:
            if prev_t - t > self._BATCH_GAP_SECONDS:
                break
            batch.add(p)
            prev_t = t
        return batch

    # ── Navigation: skip items hidden by the class filter ────────────────────
    def _open_prev_image(self, _value=False) -> None:
        fl = self._docks.file_list
        row = fl.currentRow() - 1
        while row >= 0:
            if not fl.item(row).isHidden():
                fl.setCurrentRow(row)
                fl.repaint()
                return
            row -= 1

    def _open_next_image(self, _value=False) -> None:
        fl = self._docks.file_list
        total = fl.count()
        row = fl.currentRow() + 1
        while row < total:
            if not fl.item(row).isHidden():
                fl.setCurrentRow(row)
                fl.repaint()
                return
            row += 1

    # ── Title bar: show visible/visible_total, not hidden-inclusive count ────
    def _visible_file_counts(self) -> tuple[int, int]:
        """Return (position_among_visible, total_visible) for the file list.
        The base class uses file_list.count() which includes items hidden by
        the class filter, so users see e.g. [3/100] when only 10 are visible."""
        fl = self._docks.file_list
        current_row = fl.currentRow()
        visible_total = 0
        visible_pos = 0
        for i in range(fl.count()):
            if not fl.item(i).isHidden():
                visible_total += 1
                if i <= current_row:
                    visible_pos = visible_total
        return visible_pos, visible_total

    def _get_window_title(self, dirty: bool) -> str:  # noqa: N802 — matches base
        from labelme.app import __appname__ as _app
        window_title = _app
        if self._image_path:
            window_title = f"{window_title} - {self._image_path}"
            fl = self._docks.file_list
            if fl.count() and fl.currentItem():
                pos, total = self._visible_file_counts()
                window_title = f"{window_title} [{pos}/{total}]"
        if dirty:
            window_title = f"{window_title}*"
        return window_title

    # ── Paste: deep-copy on paste to avoid cross-image shape aliasing ────────
    # labelme's original pastes the SAME Shape objects that live in
    # self._copied_shapes. After pasting on image B and then moving/editing
    # the pasted shapes, _copied_shapes now points at the moved positions, so
    # the next paste (on image C, or a second paste on B) lands at the wrong
    # place or duplicates references that alias across canvases. Copy per paste.
    def pasteSelectedShape(self) -> None:  # noqa: N802 — matches base
        shapes = [s.copy() for s in self._copied_shapes]
        if not shapes:
            return
        self._load_shapes(shapes=shapes, replace=False)
        self._canvas_widgets.canvas.selectShapes(shapes)
        self.setDirty()

    # ── Fast multi-delete ────────────────────────────────────────────────────
    # Stock labelme's remLabels removes label-list rows one by one with the
    # itemSelectionChanged signal still live. Removing a *selected* row fires
    # _label_selection_changed → canvas.selectShapes → shapeSelectionChanged —
    # an O(n) cascade plus a repaint, once per deleted shape. Deleting 10+
    # shapes (easy now with box-select) becomes O(n^2) with N repaints and
    # visibly lags. Mute the signal around the loop, as labelme already does
    # in _load_shapes and shapeSelectionChanged.
    def remLabels(self, shapes):  # noqa: N802 — matches base
        ll = self._docks.label_list
        try:
            ll.itemSelectionChanged.disconnect(self._label_selection_changed)
            reconnect = True
        except TypeError:
            reconnect = False  # was not connected
        try:
            super().remLabels(shapes)
        finally:
            if reconnect:
                ll.itemSelectionChanged.connect(self._label_selection_changed)

    # ── Live label config update ─────────────────────────────────────────────
    def _update_project_labels(self, new_labels: list[str]):
        """Merge new_labels into LabelMe's live config + _labels.txt + VisionForge DB."""
        if not new_labels:
            return

        # 1. Merge into LabelMe's in-memory label list (used by label dialog)
        existing = list(self._config.get("labels") or [])
        added = [l for l in new_labels if l and l not in existing and l != "__ignore__"]
        if added:
            self._config["labels"] = existing + added

        # 2. Persist to _labels.txt so next launch picks them up
        output_dir = (getattr(self, "_output_dir", None) or
                      getattr(self, "output_dir", None) or "")
        if output_dir and os.path.isdir(output_dir):
            labels_file = os.path.join(output_dir, "_labels.txt")
            all_labels: list[str] = []
            if os.path.exists(labels_file):
                with open(labels_file, encoding="utf-8") as f:
                    all_labels = [l.strip() for l in f if l.strip()]
            for lbl in new_labels:
                if lbl and lbl not in all_labels:
                    all_labels.append(lbl)
            if "__ignore__" not in all_labels:
                all_labels.append("__ignore__")
            with open(labels_file, "w", encoding="utf-8") as f:
                f.write("\n".join(all_labels))

        # 3. Push to VisionForge DB
        self._sync_to_visionforge()

    # ── Annotation markers ───────────────────────────────────────────────────
    def _refresh_annotation_markers(self):
        """Set ANNOTATED_ROLE on every file-list item based on JSON existence."""
        fl = getattr(self._docks, "file_list", None)
        if fl is None:
            return
        ann_dirs = self._annotation_dirs()
        role = _AnnotatedDelegate.ANNOTATED_ROLE
        for i in range(fl.count()):
            item     = fl.item(i)
            img_path = item.text()
            stem     = os.path.splitext(os.path.basename(img_path))[0]
            annotated = False
            for d in ann_dirs:
                json_path = os.path.join(d, f"{stem}.json")
                if os.path.exists(json_path):
                    try:
                        import json as _j
                        with open(json_path) as f:
                            data = _j.load(f)
                        annotated = bool(data.get("shapes"))
                    except Exception:
                        annotated = True
                    break
            item.setData(role, annotated)
        fl.update()

    # ── VisionForge sync ─────────────────────────────────────────────────────
    def _sync_to_visionforge(self):
        """POST to the two sync endpoints so the DB reflects the saved annotations."""
        project_id = os.environ.get("VISIONFORGE_PROJECT_ID", "")
        port       = os.environ.get("VISIONFORGE_PORT", "8842")
        if not project_id:
            return
        import threading, urllib.request, urllib.error
        def _call():
            base = f"http://127.0.0.1:{port}/api/annotations"
            for path in (f"/sync/{project_id}", f"/sync-labels/{project_id}"):
                try:
                    req = urllib.request.Request(
                        f"{base}{path}", data=b"", method="POST",
                        headers={"Content-Type": "application/json"},
                    )
                    urllib.request.urlopen(req, timeout=10)
                except urllib.error.URLError as exc:
                    print(f"[visionforge-sync] {path} failed: {exc}", file=sys.stderr)
        threading.Thread(target=_call, daemon=True).start()

    # ── Auto-refresh hooks ───────────────────────────────────────────────────
    # When a file is saved, rescan its classes so the filter stays current.
    def _run_deferred_refresh(self):
        """Run the disk-scanning refreshes (debounced via _refresh_timer)."""
        try:
            self._refresh_class_filter_options()
        except Exception:
            pass
        self._refresh_annotation_markers()

    def saveLabels(self, *args, **kwargs):  # noqa: N802 — matches base class
        result = super().saveLabels(*args, **kwargs)
        # Defer the folder-wide rescans so rapid saves coalesce into one.
        self._refresh_timer.start()
        self._sync_to_visionforge()
        return result


def main():
    # Patch both module-level references so labelme.__main__ picks up our subclass
    _labelme_app_mod.MainWindow = FilteredMainWindow
    _labelme_main_mod.MainWindow = FilteredMainWindow
    # Swap Canvas so MainWindow._setup_canvas builds our box-select variant
    _labelme_app_mod.Canvas = BoxSelectCanvas
    _labelme_main_mod.main()


if __name__ == "__main__":
    main()
