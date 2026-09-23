# VisionForge Desktop — Architecture (PyQt5)

เอกสารออกแบบสำหรับการ port VisionForge จาก web app (FastAPI + browser)
ไปเป็น **Windows desktop application** แบบ native ใช้ **PyQt5** เพื่อให้
ใช้ Qt set เดียวกันกับ **LabelMe** (ฝัง widget ของ LabelMe ใน app ได้ตรงๆ)

---

## 1. แนวทาง

**Stack:** PyQt5 + PyInstaller + Inno Setup

| ส่วน | เทคโนโลยี | เหตุผล |
|---|---|---|
| UI framework | **PyQt5 (Qt 5.15)** | Qt set เดียวกับ LabelMe — embed canvas ได้ตรง |
| UI authoring | Qt Designer (.ui) + Python widgets | mix ตาม use case |
| Styling | QSS (Qt Stylesheet) | theming light/dark |
| Concurrency | QThread + QObject workers | integrate Qt event loop |
| Database | SQLite (sqlite3 built-in) | sync, ไม่ต้อง async |
| ORM | SQLModel | คงไว้จากเดิม |
| Heavy work | `multiprocessing.Process` | training (เลี่ยง GIL + crash isolation) |
| Annotation | **LabelMe widgets ฝังตรง** | ไม่ต้อง launch process แยก |
| Packaging | PyInstaller `--onedir` | start เร็วกว่า `--onefile` |
| Installer | Inno Setup | สร้าง `.exe` installer มาตรฐาน Windows |

### ทำไมเปลี่ยนจาก PySide6 → PyQt5
- **LabelMe ใช้ PyQt5** — bundle 2 Qt sets ในไฟล์เดียวกันมักจะชน
- **Embed LabelMe canvas ได้ตรง** — `from labelme.widgets import Canvas` แล้วฝังใน QMainWindow
- **ไม่ต้อง subprocess** — annotation เป็น tab/view ในโปรแกรมเดียวกัน
- **Bundle เล็กลง** — มี Qt set ชุดเดียว
- LabelMe internals (shapes, labelfile, utils) reuse ได้ทั้งหมด

### ⚠️ ข้อแลกเปลี่ยน: License
- **PyQt5 = GPL v3** (หรือซื้อ commercial license จาก Riverbank)
- ถ้าแจกจ่าย binary → source code ต้องเป็น GPL ตาม
- **PySide6 = LGPL** (ใช้ใน commercial closed-source ได้)
- VisionForge เป็นโปรเจคใช้ภายใน/open source → **PyQt5 ใช้ได้ไม่มีปัญหา**
- หากจะขาย commercial closed-source ในอนาคต → ต้องซื้อ Riverbank license หรือกลับไป PySide6

### ทำไมไม่เลือก PyWebView/Electron
- ต้องเขียน UI 2 เลเยอร์ (Python + JS)
- WebView gap ทำให้ stream training progress, drag-drop, native dialog ติดขัด
- Annotation canvas ทำใน QGraphicsView ดีกว่า HTML5 canvas เยอะ — และ LabelMe มีให้แล้ว

---

## 2. โครงสร้างไดเรกทอรี

```
VisionForge/
│
├── app.py                          # Entry: QApplication + MainWindow
├── pyproject.toml
├── README.md
├── DESKTOP_ARCHITECTURE.md         # ← ไฟล์นี้
│
├── ui/                             # Qt UI layer
│   ├── __init__.py
│   ├── main_window.py              # QMainWindow (toolbar, sidebar, stack)
│   │
│   ├── views/                      # หน้าหลักแต่ละ tab/page
│   │   ├── __init__.py
│   │   ├── projects_view.py        # รายการโปรเจค + new/delete
│   │   ├── images_view.py          # grid รูปภาพ + import
│   │   ├── annotations_view.py     # ★ ฝัง LabelMe Canvas ตรงนี้
│   │   ├── training_view.py        # config + run + log + chart
│   │   ├── inference_view.py       # predict ทีละรูป / batch
│   │   └── export_view.py          # ONNX / TFLite / TensorRT
│   │
│   ├── widgets/                    # custom widgets (reusable)
│   │   ├── __init__.py
│   │   ├── image_grid.py           # QListView + thumbnails
│   │   ├── thumbnail_card.py
│   │   ├── progress_chart.py       # QChart: loss/mAP curve
│   │   ├── log_console.py          # QPlainTextEdit + ANSI parser
│   │   ├── label_panel.py          # ★ wrap LabelMe LabelDialog/LabelList
│   │   └── status_pill.py          # badge: running / done / failed
│   │
│   ├── dialogs/                    # modal dialogs
│   │   ├── __init__.py
│   │   ├── new_project_dialog.py
│   │   ├── training_config_dialog.py
│   │   ├── export_dialog.py
│   │   ├── preferences_dialog.py
│   │   └── about_dialog.py
│   │
│   ├── designer/                   # ไฟล์จาก Qt Designer (XML)
│   │   ├── main_window.ui
│   │   ├── new_project.ui
│   │   ├── training_config.ui
│   │   └── preferences.ui
│   │
│   ├── models/                     # Qt item models (MVC)
│   │   ├── __init__.py
│   │   ├── project_list_model.py   # QAbstractListModel
│   │   ├── image_grid_model.py
│   │   ├── runs_table_model.py     # QAbstractTableModel
│   │   └── delegates.py            # QStyledItemDelegate
│   │
│   └── resources/
│       ├── icons/
│       │   ├── app.ico
│       │   ├── play.svg
│       │   └── ...
│       ├── styles/
│       │   ├── light.qss
│       │   └── dark.qss
│       └── resources.qrc           # Qt Resource System
│
├── core/                           # Infrastructure (Qt-agnostic)
│   ├── __init__.py
│   ├── paths.py                    # %APPDATA%\VisionForge\...
│   ├── config.py                   # app config (yaml)
│   ├── settings.py                 # QSettings wrapper (window geometry)
│   ├── database.py                 # SQLite (sync)
│   ├── models.py                   # SQLModel: Project, Image, Run, ...
│   └── logger.py                   # loguru → file + LogConsole signal
│
├── domain/                         # Business logic (Qt-agnostic)
│   ├── __init__.py
│   ├── projects/
│   │   ├── repository.py
│   │   └── service.py
│   ├── images/
│   │   ├── repository.py
│   │   ├── importer.py             # copy + thumbnail
│   │   └── tiler.py
│   ├── annotations/
│   │   ├── repository.py
│   │   ├── labelfile.py            # ★ wrap labelme.LabelFile (load/save .json)
│   │   └── converter.py            # LabelMe JSON → YOLO
│   ├── training/
│   │   ├── trainer.py
│   │   ├── runner.py               # multiprocessing.Process target
│   │   └── monitor.py              # parse log lines
│   ├── inference/
│   │   └── predictor.py
│   └── export/
│       └── exporter.py
│
├── workers/                        # QThread workers (UI ↔ domain bridge)
│   ├── __init__.py
│   ├── base.py                     # BaseWorker (cancel, error signal)
│   ├── import_worker.py            # bulk copy + thumbnail
│   ├── training_worker.py          # spawn Process + relay signals
│   ├── inference_worker.py
│   └── export_worker.py
│
├── installer/
│   ├── visionforge.spec            # PyInstaller (PyQt5 + LabelMe hooks)
│   ├── installer.iss               # Inno Setup
│   ├── build.ps1                   # PyInstaller → Inno → setup.exe
│   └── assets/
│       ├── icon.ico
│       ├── splash.png
│       └── license.rtf
│
├── config/
│   └── default_config.yaml
│
└── tests/
    ├── unit/
    │   ├── test_converter.py
    │   ├── test_trainer.py
    │   └── test_paths.py
    └── ui/                         # pytest-qt
        ├── test_main_window.py
        └── test_training_view.py
```

---

## 3. สถาปัตยกรรมเลเยอร์

```
┌────────────────────────────────────────────────┐
│  ui/                                           │
│  ├── main_window.py                            │
│  ├── views/    (pages)  ← annotations_view ฝัง │
│  │                        labelme.widgets.Canvas│
│  ├── widgets/  (reusable components)           │
│  ├── dialogs/  (modals)                        │
│  └── models/   (Qt item models)                │
└──────────────────┬─────────────────────────────┘
                   │ QThread / signals & slots
┌──────────────────▼─────────────────────────────┐
│  workers/                                      │
│  ├── training_worker.py                        │
│  ├── import_worker.py                          │
│  └── ...                                       │
└──────────────────┬─────────────────────────────┘
                   │ plain Python calls
┌──────────────────▼─────────────────────────────┐
│  domain/   (Qt-agnostic — testable แยก)        │
│  ├── projects/  ├── training/                  │
│  ├── images/    ├── inference/                 │
│  └── annotations/└── export/                   │
│      └── labelfile.py ← wrap labelme.LabelFile │
└──────────────────┬─────────────────────────────┘
                   │
┌──────────────────▼─────────────────────────────┐
│  core/                                         │
│  ├── database.py  (SQLite)                     │
│  ├── paths.py     (%APPDATA%\VisionForge)      │
│  └── config.py                                 │
└────────────────────────────────────────────────┘
```

**กฎสำคัญ:**
- `domain/` และ `core/` **ห้าม import PyQt5** → unit test ได้โดยไม่ต้องสร้าง QApplication
- ยกเว้น `domain/annotations/labelfile.py` ที่ wrap `labelme.LabelFile` (ไม่ต้อง Qt event loop ก็ใช้ได้)
- `workers/` เป็น adapter — ใช้ Qt signals แต่เรียก domain ตรงๆ
- `ui/` เรียก worker ผ่าน signal/slot เท่านั้น ไม่เรียก domain ตรง

---

## 4. การฝัง LabelMe เข้าใน app

### ไอเดียหลัก
LabelMe เปิด source — สามารถ import widget ของมันมาใช้ได้ตรง:

```python
# ui/views/annotations_view.py
from labelme.widgets import Canvas, LabelDialog, LabelListWidget
from labelme.shape import Shape
from labelme.label_file import LabelFile

class AnnotationsView(QWidget):
    def __init__(self, project_id: int):
        super().__init__()
        self.project_id = project_id

        # Layout: image list (left) | canvas (center) | label panel (right)
        layout = QHBoxLayout(self)

        self.image_list = ImageListWidget(project_id)
        self.canvas = Canvas(             # ← LabelMe's canvas widget
            epsilon=10.0,
            double_click="close",
            num_backups=10,
        )
        self.label_panel = LabelListWidget()

        layout.addWidget(self.image_list, stretch=1)
        layout.addWidget(self.canvas, stretch=4)
        layout.addWidget(self.label_panel, stretch=1)

        # signals
        self.image_list.imageSelected.connect(self._load_image)
        self.canvas.newShape.connect(self._on_new_shape)
        self.canvas.shapeMoved.connect(self._mark_dirty)

    def _load_image(self, image_path: str):
        # โหลดรูป + json (ถ้ามี) ผ่าน labelme.LabelFile
        json_path = self._json_path_for(image_path)
        if Path(json_path).exists():
            lf = LabelFile(json_path)
            shapes = [Shape.from_dict(s) for s in lf.shapes]
            self.canvas.loadShapes(shapes)
        self.canvas.loadPixmap(QPixmap(image_path))
```

### ประโยชน์
- ✅ ใช้ engine annotation ของ LabelMe เต็มรูปแบบ (polygon, rectangle, circle, AI-assisted)
- ✅ ไฟล์ `.json` ที่ save ออกมา compatible กับ LabelMe เดิม 100%
- ✅ ไม่ต้อง launch subprocess → state synchronized ตลอด
- ✅ User experience รวมเป็นแอปเดียว

### สิ่งที่ต้องระวัง
- LabelMe ใช้ menu/toolbar ของตัวเอง → ต้องเอาออกหรือ override
- LabelMe มี `Application` class ของตัวเอง → ใช้แค่ widgets อย่าใช้ App
- API ของ LabelMe ไม่มี documentation ทางการ → อ่าน source ของมันเลย
- Pin version ใน `pyproject.toml` (`labelme==5.5.0` เป็นต้น) — กันการ break

---

## 5. การสื่อสาร — Signals & Slots

### Worker pattern
```python
# workers/training_worker.py
from PyQt5.QtCore import QObject, pyqtSignal, pyqtSlot

class TrainingWorker(QObject):
    progress  = pyqtSignal(dict)           # {epoch, loss, mAP, ...}
    log_line  = pyqtSignal(str)
    finished  = pyqtSignal(dict)           # final metrics + model path
    error     = pyqtSignal(str)

    def __init__(self, config):
        super().__init__()
        self.config = config

    @pyqtSlot()
    def run(self):
        try:
            for event in domain.training.runner.run(self.config):
                if event.type == "progress":
                    self.progress.emit(event.data)
                elif event.type == "log":
                    self.log_line.emit(event.text)
            self.finished.emit(event.summary)
        except Exception as e:
            self.error.emit(str(e))
```

### View กับ Worker
```python
# ui/views/training_view.py
from PyQt5.QtCore import QThread

def _start_training(self):
    self.worker = TrainingWorker(self.config)
    self.thread = QThread()
    self.worker.moveToThread(self.thread)

    self.worker.progress.connect(self.chart.add_point)
    self.worker.log_line.connect(self.console.append_line)
    self.worker.finished.connect(self._on_training_done)
    self.worker.error.connect(self._on_training_error)

    self.thread.started.connect(self.worker.run)
    self.thread.start()
```

### Heavy work → multiprocessing
- Training รันใน `multiprocessing.Process` (เลี่ยง GIL + crash isolation)
- Worker QThread อ่านจาก `multiprocessing.Queue` แล้ว `emit()` กลับ UI
- ปิดหน้าต่าง → `process.terminate()` + cleanup

---

## 6. ตำแหน่งเก็บข้อมูล

### โปรแกรม (read-only หลังติดตั้ง)
```
C:\Program Files\VisionForge\
├── VisionForge.exe
├── _internal\                      # PyInstaller bundle
│   ├── PyQt5\
│   ├── labelme\
│   ├── torch\
│   ├── ultralytics\
│   └── ...
└── unins000.exe                    # uninstaller
```

### ข้อมูลผู้ใช้ (read/write)
```
C:\Users\<user>\AppData\Roaming\VisionForge\
├── visionforge.db                  # SQLite database
├── config.yaml                     # user-edited
├── data\
│   ├── images\<project>\
│   ├── annotations\<project>\     # ← LabelMe-compatible JSON
│   ├── datasets\<project>\
│   └── models\<project>\
├── logs\
│   ├── app.log
│   └── training\<run-id>.log
└── cache\
    └── thumbnails\
```

### QSettings (window state)
```
HKEY_CURRENT_USER\Software\VisionForge\VisionForge
├── geometry        (binary — window size/pos)
├── windowState
├── theme           ("light" / "dark")
└── recentProjects  (list)
```

---

## 7. การเปลี่ยนแปลงจากเวอร์ชันเดิม

| เดิม (Web) | ใหม่ (PyQt5 Desktop) |
|---|---|
| `backend/main.py` (FastAPI) | `app.py` (QApplication) |
| `backend/api/*.py` (routes) | `ui/views/*.py` + `workers/*.py` |
| `backend/services/*.py` | `domain/<feature>/service.py` |
| `backend/services/labelme_launcher.py` | ❌ ตัดทิ้ง — ฝัง widget แทน |
| `backend/core/database.py` (async) | `core/database.py` (sync) |
| WebSocket `/ws/training/{id}` | `pyqtSignal(dict) progress` |
| `aiosqlite` | `sqlite3` (built-in) |
| `aiofiles`, `python-multipart` | ไม่ต้อง |
| `uvicorn`, `fastapi`, `jinja2` | ไม่ต้อง |
| `frontend/templates/index.html` | `ui/designer/main_window.ui` |
| `frontend/static/css/style.css` | `ui/resources/styles/*.qss` |
| `frontend/static/js/*.js` | `ui/views/*.py` |
| `fetch('/api/...')` | `worker.signal.connect(slot)` |
| HTML5 `<canvas>` annotation | **`labelme.widgets.Canvas`** |
| `<input type="file">` | `QFileDialog.getOpenFileNames()` |
| รัน `python main.py` + browser | ดับเบิลคลิก `VisionForge.exe` |

---

## 8. Build & Distribution

### Workflow
```
installer/build.ps1
   1. pyrcc5 ui/resources/resources.qrc -o ui/resources_rc.py
   2. pyuic5 ui/designer/*.ui -o ui/designer/<n>_ui.py    (optional pre-compile)
   3. pyinstaller installer/visionforge.spec
        → dist/VisionForge/VisionForge.exe + _internal/
   4. iscc installer/installer.iss
        → dist/VisionForge-Setup-1.0.0.exe
   5. signtool sign /a ...                    # optional code signing
```

### PyInstaller — สิ่งที่ต้องระวัง
- `--windowed` (ไม่เปิด console)
- `--collect-all PyQt5`
- `--collect-all labelme` (รวม shipping data ของ labelme เช่น icons, translations)
- `--collect-all torch` `--collect-all ultralytics`
- `--collect-data labelme` (สำคัญ — labelme มี config + icons เป็นไฟล์)
- exclude: `tkinter`, `matplotlib.tests`, `PyQt5.QtWebEngine*` (ไม่ใช้)
- icon: `--icon installer/assets/icon.ico`

### ขนาดที่คาดหวัง
| ส่วน | ขนาด |
|---|---|
| PyQt5 (Qt libs) | ~120 MB |
| LabelMe + deps | ~30 MB (ใช้ Qt set ร่วมกัน) |
| PyTorch CPU | ~800 MB |
| PyTorch CUDA | ~2.5 GB |
| Ultralytics + deps | ~200 MB |
| App code + resources | ~10 MB |
| **Installer (compressed)** | **~1–2.5 GB** |

> เทียบกับ PySide6: เล็กกว่า ~150 MB เพราะไม่ต้อง bundle Qt 2 set

---

## 9. จุดที่ต้องระวัง

1. **PyQt5 license = GPL v3** — ถ้าจะ commercial closed-source ต้องซื้อ Riverbank license หรือใช้ PySide6
2. **LabelMe API ไม่ stable** — pin version ใน `pyproject.toml`, อ่าน source ตอน upgrade
3. **PyTorch + PyInstaller** → ใช้ `--onedir` (ไม่ใช่ `--onefile`)
4. **CUDA DLLs** → bundle หรือให้ user install CUDA Toolkit แยก
5. **Antivirus false positive** → ควร code sign installer
6. **`Program Files` permission** → ต้องเขียน data ที่ `%APPDATA%` เท่านั้น
7. **Training process** → kill ตอนปิดหน้าต่าง (`closeEvent` → `process.terminate()`)
8. **Single instance** → Win32 mutex หรือ `QSharedMemory`
9. **HiDPI** → enable `Qt.AA_EnableHighDpiScaling` ตั้งแต่ก่อน QApplication
10. **Qt Designer .ui** → load ด้วย `uic.loadUi()` (runtime) หรือ pre-compile ด้วย `pyuic5`
11. **QSS theming** → test ทั้ง light/dark, ใช้ Qt's `qApp.setStyle("Fusion")` เป็นฐาน
12. **Threading** → ห้ามแตะ widget จาก non-GUI thread → ผ่าน signal/slot เท่านั้น
13. **LabelMe Canvas signals** → ชื่ออาจเปลี่ยนระหว่าง version → wrap ด้วย adapter

---

## 10. Roadmap

### Phase 1 — Foundation (Qt-agnostic)
- [ ] `core/paths.py` — platform-aware paths
- [ ] `core/config.py` — yaml config + first-run copy
- [ ] `core/database.py` — sync SQLite
- [ ] `core/models.py` — SQLModel schemas
- [ ] `domain/*` — port services เดิมมา (ไม่แตะ Qt)
- [ ] `domain/annotations/labelfile.py` — wrap `labelme.LabelFile`
- [ ] Unit tests ผ่านโดยไม่ต้อง QApplication

### Phase 2 — Qt Shell
- [ ] `app.py` — QApplication + main window stub
- [ ] `ui/main_window.py` — toolbar + sidebar + QStackedWidget
- [ ] `ui/resources/resources.qrc` — icons + qss
- [ ] `ui/resources/styles/light.qss` — base theme
- [ ] launch ได้, สลับ view ได้

### Phase 3 — Views
- [ ] `ui/views/projects_view.py` + `ProjectListModel`
- [ ] `ui/views/images_view.py` + `ImageGridModel` + `ThumbnailCard`
- [ ] `ui/views/annotations_view.py` ★ ฝัง `labelme.widgets.Canvas`
- [ ] `ui/widgets/label_panel.py` — wrap LabelMe label list/dialog
- [ ] `ui/views/training_view.py` + `ProgressChart` + `LogConsole`
- [ ] `ui/views/inference_view.py`
- [ ] `ui/views/export_view.py`

### Phase 4 — Workers
- [ ] `workers/base.py` — BaseWorker (cancel + error signal)
- [ ] `workers/import_worker.py` — bulk copy + thumbnail
- [ ] `workers/training_worker.py` — `multiprocessing.Process` + Queue → signals
- [ ] `workers/inference_worker.py`
- [ ] `workers/export_worker.py`

### Phase 5 — UX polish
- [ ] Dark theme QSS
- [ ] HiDPI test
- [ ] Drag & drop รูปลง images view
- [ ] Toast notifications (QSystemTrayIcon บน train เสร็จ)
- [ ] System tray + minimize-to-tray
- [ ] Keyboard shortcuts (QAction.setShortcut)
- [ ] Preferences dialog (QSettings)
- [ ] About dialog

### Phase 6 — Packaging
- [ ] `installer/visionforge.spec` — PyInstaller config (`--collect-all labelme`)
- [ ] `installer/installer.iss` — Inno Setup
- [ ] `installer/build.ps1`
- [ ] First-run wizard (GPU detection, license accept)
- [ ] Test install/uninstall บน Windows 10 + 11 สะอาด

### Phase 7 — Distribution
- [ ] Auto-update (QNetworkAccessManager → GitHub releases)
- [ ] Code signing certificate
- [ ] Crash reporter (sys.excepthook → log + dialog)
- [ ] User documentation
