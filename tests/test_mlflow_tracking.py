"""MLflow tracking for YOLO training — off by default, never the reason a run fails.

Unit tests need nothing but the client package. The end-to-end test trains a real
two-epoch model against a real MLflow server and is skipped unless one is given:

    VF_MLFLOW_TEST_URI=http://127.0.0.1:5055  python -m unittest tests.test_mlflow_tracking

Run from the repo root with the project venv.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from services import mlflow_tracking as mt          # noqa: E402


def _fn(module: str):
    """A callback that claims to live in `module`, as Ultralytics' do."""
    def cb(trainer):
        pass
    cb.__module__ = module
    return cb


class _Trainer:
    def __init__(self, callbacks):
        self.callbacks = callbacks


# ───────────────────────────── the built-in logger ────────────────────────────

class StripBuiltinTest(unittest.TestCase):
    def test_removes_ultralytics_mlflow_callbacks_and_keeps_the_rest(self):
        ours = _fn("services.trainer")
        stock = _fn("ultralytics.utils.callbacks.mlflow")
        other = _fn("ultralytics.utils.callbacks.tensorboard")
        t = _Trainer({
            "on_pretrain_routine_end": [stock, other],
            "on_fit_epoch_end": [ours, stock],
            "on_train_end": [stock],
        })
        mt.strip_builtin(t)
        self.assertEqual(t.callbacks["on_pretrain_routine_end"], [other])
        self.assertEqual(t.callbacks["on_fit_epoch_end"], [ours])
        self.assertEqual(t.callbacks["on_train_end"], [])

    def test_trainer_registers_it_on_every_run(self):
        """Ultralytics' logger is ON by default and only dormant while mlflow is not
        importable, so it must come off whether VisionForge tracking is on or not."""
        src = (BACKEND / "services" / "trainer.py").read_text(encoding="utf-8")
        i = src.index("model = YOLO(model_name)")
        self.assertIn('model.add_callback("on_pretrain_routine_start", strip_builtin)',
                      src[i:i + 600])

    def test_the_remote_gpu_worker_strips_it_too(self):
        """It trains through its own model.train(), not _train_blocking. With the
        client in requirements.txt, missing it here fails every remote run."""
        src = (BACKEND / "services" / "gpu_worker.py").read_text(encoding="utf-8")
        i = src.index("def _run_yolo_training")
        body = src[i:src.index("model.train(", i)]
        self.assertIn('model.add_callback("on_pretrain_routine_start", strip_builtin)', body)


# ───────────────────────────── off / unreachable ──────────────────────────────

class StartTest(unittest.TestCase):
    def setUp(self):
        self.lines = []

    def test_no_uri_means_no_tracking_and_no_log_line(self):
        t = mt.TrainingTracker("", self.lines.append)
        self.assertFalse(t.start("exp", "run", {}, {}))
        self.assertFalse(t.on)
        self.assertEqual(self.lines, [])

    def test_unreachable_server_costs_seconds_not_minutes(self):
        """The MLflow client retries with backoff; the probe is what keeps that off
        the start of a training run."""
        t = mt.TrainingTracker("http://127.0.0.1:9", self.lines.append)
        t0 = time.time()
        self.assertFalse(t.start("exp", "run", {"epochs": 1}, {}))
        self.assertLess(time.time() - t0, 5.0)
        self.assertFalse(t.on)
        self.assertEqual(len(self.lines), 1, self.lines)
        self.assertIn("not reachable", self.lines[0])
        self.assertIn("training without tracking", self.lines[0])


# ───────────────────────────── the guard ──────────────────────────────────────

class _Boom:
    """An MLflow client whose server has just gone away."""
    calls = 0

    def log_batch(self, *a, **k):
        _Boom.calls += 1
        raise ConnectionError("server went away")

    def log_artifacts(self, *a, **k):
        _Boom.calls += 1
        raise ConnectionError("server went away")

    log_artifact = log_artifacts
    set_tag = log_artifacts
    set_terminated = log_artifacts


class GuardTest(unittest.TestCase):
    def _live_tracker(self, lines):
        from mlflow import entities
        t = mt.TrainingTracker("http://example", lines.append)
        t.on, t.run_id, t._client, t._entities = True, "r1", _Boom(), entities
        return t

    def test_first_failure_turns_tracking_off_and_never_raises(self):
        lines = []
        _Boom.calls = 0
        t = self._live_tracker(lines)
        t.log_metrics({"metrics/mAP50(B)": 0.5}, step=0)    # fails → off
        t.log_metrics({"metrics/mAP50(B)": 0.6}, step=1)    # no-op
        t.log_artifacts(tempfile.gettempdir())               # no-op
        t.end("done")                                        # no-op
        self.assertFalse(t.on)
        self.assertEqual(_Boom.calls, 1, "kept calling a dead server")
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("training continues", lines[0])


class KeysTest(unittest.TestCase):
    def test_metric_keys_lose_brackets_and_nans_are_dropped(self):
        from mlflow import entities
        sent = {}

        class _Rec:
            def log_batch(self, run_id, metrics=(), params=()):
                for m in metrics:
                    sent[m.key] = m.value

        t = mt.TrainingTracker("http://example", lambda m: None)
        t.on, t.run_id, t._client, t._entities = True, "r1", _Rec(), entities
        t.log_metrics({"metrics/mAP50(B)": 0.5, "train/box_loss": 1.25,
                       "bad": float("nan"), "text": "x"}, step=3)
        self.assertEqual(sent, {"metrics/mAP50B": 0.5, "train/box_loss": 1.25})


# ───────────────────────────── dataset fingerprint ────────────────────────────

class FingerprintTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        (self.root / "images" / "train").mkdir(parents=True)
        (self.root / "labels" / "train").mkdir(parents=True)
        (self.root / "dataset.yaml").write_text("path: .\ntrain: images/train\n", encoding="utf-8")
        (self.root / "images" / "train" / "a.jpg").write_bytes(b"\xff" * 100)
        (self.root / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        self.yaml = str(self.root / "dataset.yaml")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def _sha(self):
        return mt.dataset_fingerprint(self.yaml)["dataset.sha256"]

    def test_counts_and_stable(self):
        fp = mt.dataset_fingerprint(self.yaml)
        self.assertEqual((fp["dataset.labels"], fp["dataset.images"]), ("1", "1"))
        self.assertEqual(self._sha(), self._sha())

    def test_names_the_dataset_its_splits_and_classes(self):
        (self.root / "dataset.yaml").write_text(
            "path: .\ntrain: images/train\nnames: [Capacitor, Resistor]\n", encoding="utf-8")
        (self.root / "images" / "val").mkdir()
        (self.root / "images" / "val" / "v.jpg").write_bytes(b"\xff" * 10)
        fp = mt.dataset_fingerprint(self.yaml)
        self.assertEqual(fp["dataset.name"], self.root.name)
        self.assertEqual((fp["dataset.images.train"], fp["dataset.images.val"]), ("1", "1"))
        self.assertEqual(fp["dataset.classes"], "Capacitor, Resistor")

    def test_it_fills_the_datasets_used_panel(self):
        from mlflow import entities
        sent = []

        class _Rec:
            def log_inputs(self, run_id, datasets=None, models=None):
                sent.extend(datasets)

        t = mt.TrainingTracker("http://example", lambda m: None)
        t.on, t.run_id, t._client, t._entities = True, "r1", _Rec(), entities
        t.log_dataset(mt.dataset_fingerprint(self.yaml))
        (d,) = sent
        self.assertEqual(d.dataset.name, self.root.name)
        self.assertEqual(d.dataset.digest, self._sha()[:10])
        self.assertIn('"images.train": "1"', d.dataset.profile)
        self.assertEqual([(x.key, x.value) for x in d.tags], [("mlflow.data.context", "training")])

    def test_a_relabel_changes_it(self):
        before = self._sha()
        (self.root / "labels" / "train" / "a.txt").write_text("1 0.5 0.5 0.2 0.2\n")
        self.assertNotEqual(self._sha(), before)

    def test_an_added_image_changes_it(self):
        before = self._sha()
        (self.root / "images" / "train" / "b.jpg").write_bytes(b"\xff" * 50)
        self.assertNotEqual(self._sha(), before)

    def test_ultralytics_cache_files_do_not(self):
        """Rewritten by every run — counting them would make every run 'new data'."""
        before = self._sha()
        (self.root / "labels" / "train.cache").write_bytes(os.urandom(64))
        self.assertEqual(self._sha(), before)


class ExperimentNameTest(unittest.TestCase):
    def test_project_folder_name(self):
        self.assertEqual(
            mt.experiment_name("/data/models/11_THR908-206397LF/train", 11),
            "11_THR908-206397LF")

    def test_legacy_bare_id_folder(self):
        self.assertEqual(mt.experiment_name("/data/models/11/train", 11), "project_11")


# ───────────────────────────── links for the web UI ───────────────────────────

class _Settings:
    def __init__(self, uri="", ui=""):
        self.mlflow_tracking_uri, self.mlflow_ui_url = uri, ui


class _Run:
    def __init__(self, vf_id, exp_id, run_id, project="11"):
        self.data = types.SimpleNamespace(
            tags={"visionforge.run_id": vf_id, "visionforge.project_id": project})
        self.info = types.SimpleNamespace(experiment_id=exp_id, run_id=run_id)


class _FakeClient:
    """search_runs returns runs as the server would: newest first."""
    seen_filter = None

    def __init__(self, runs, tracking_uri=None, boom=False):
        self._runs, self._boom = runs, boom

    def search_experiments(self):
        return [types.SimpleNamespace(experiment_id="1"), types.SimpleNamespace(experiment_id="2")]

    def search_runs(self, exp_ids, filter_string="", max_results=0, order_by=None):
        if self._boom:
            raise ConnectionError("gone")
        _FakeClient.seen_filter = (exp_ids, filter_string, order_by)
        return self._runs


class RunLinksTest(unittest.TestCase):
    def _links(self, runs, settings, reachable=(True, ""), boom=False, project_id=11):
        import mlflow.tracking as mtrk
        real_client, real_probe = mtrk.MlflowClient, mt.server_reachable
        mtrk.MlflowClient = lambda tracking_uri=None: _FakeClient(runs, tracking_uri, boom)
        mt.server_reachable = lambda uri, timeout=3.0: reachable
        try:
            return mt.run_links(project_id, settings)
        finally:
            mtrk.MlflowClient, mt.server_reachable = real_client, real_probe

    def test_off_means_no_buttons(self):
        res = mt.run_links(11, _Settings())
        self.assertEqual(res, {"enabled": False, "reason": "MLflow tracking is off", "links": {},
                               "home_url": "", "experiment_url": ""})

    def test_a_down_server_is_a_reason_not_an_error(self):
        res = self._links([], _Settings("http://mlflow:5000"), reachable=(False, "refused"))
        self.assertTrue(res["enabled"])
        self.assertEqual(res["links"], {})
        self.assertIn("not reachable", res["reason"])
        # The browser may still reach it at its own address — give the page a link.
        self.assertEqual(res["home_url"], "http://mlflow:5000/")

    def test_a_failing_lookup_is_a_reason_not_an_error(self):
        res = self._links([], _Settings("http://mlflow:5000"), boom=True)
        self.assertEqual(res["links"], {})
        self.assertIn("lookup failed", res["reason"])

    def test_links_point_at_the_run_in_the_ui(self):
        res = self._links([_Run("241", "7", "abc123"), _Run("240", "7", "def456")],
                          _Settings("http://mlflow:5000"))
        self.assertEqual(res["links"], {
            "241": "http://mlflow:5000/#/experiments/7/runs/abc123",
            "240": "http://mlflow:5000/#/experiments/7/runs/def456",
        })
        self.assertEqual(res["experiment_url"], "http://mlflow:5000/#/experiments/7")
        self.assertEqual(res["home_url"], "http://mlflow:5000/")

    def test_the_browser_address_can_differ_from_the_trainers(self):
        """Docker: training reaches mlflow:5000, a browser needs the host's IP."""
        res = self._links([_Run("241", "7", "abc123")],
                          _Settings("http://mlflow:5000", ui="http://192.168.137.66:5000/"))
        self.assertEqual(res["links"]["241"],
                         "http://192.168.137.66:5000/#/experiments/7/runs/abc123")

    def test_one_search_by_project_tag_across_every_experiment(self):
        """By tag, not experiment name: a renamed project folder still finds its runs."""
        self._links([], _Settings("http://mlflow:5000"))
        exp_ids, flt, order = _FakeClient.seen_filter
        self.assertEqual(exp_ids, ["1", "2"])
        self.assertEqual(flt, "tags.`visionforge.project_id` = '11'")
        self.assertEqual(order, ["attributes.start_time DESC"])

    def test_a_reused_run_id_links_to_the_newest_run(self):
        """A VisionForge database rebuilt from scratch hands out the same ids again."""
        res = self._links([_Run("5", "7", "newer"), _Run("5", "3", "older")],
                          _Settings("http://mlflow:5000"))
        self.assertEqual(res["links"]["5"], "http://mlflow:5000/#/experiments/7/runs/newer")

    def test_project_id_cannot_inject_into_the_filter(self):
        """The route types it as int; this is the second line of defence."""
        _FakeClient.seen_filter = None
        res = self._links([_Run("1", "7", "x")], _Settings("http://mlflow:5000"),
                          project_id="11' OR '1'='1")
        self.assertEqual(res["links"], {})
        self.assertIsNone(_FakeClient.seen_filter, "a non-integer reached the filter")


class EndpointTest(unittest.TestCase):
    def test_the_training_router_serves_it(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api import training
        app = FastAPI()
        app.include_router(training.router, prefix="/api/training")
        from core.config import settings
        settings.mlflow_tracking_uri = ""
        r = TestClient(app).get("/api/training/mlflow-links/11")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["enabled"], False)


# ───────────────────────────── end to end ─────────────────────────────────────

def _tiny_dataset(root: Path) -> str:
    """Six 64 px images, one box each — enough for Ultralytics to train and validate."""
    import numpy as np
    import cv2
    for split, n in (("train", 4), ("val", 2)):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(n):
            img = np.full((64, 64, 3), 40, np.uint8)
            cv2.rectangle(img, (18, 18), (46, 46), (230, 230, 230), -1)
            cv2.imwrite(str(root / "images" / split / f"{i}.jpg"), img)
            (root / "labels" / split / f"{i}.txt").write_text("0 0.5 0.5 0.44 0.44\n")
    y = root / "dataset.yaml"
    y.write_text(f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\n"
                 f"names:\n  0: part\n", encoding="utf-8")
    return str(y)


@unittest.skipUnless(os.environ.get("VF_MLFLOW_TEST_URI"), "set VF_MLFLOW_TEST_URI to a live server")
class EndToEndTest(unittest.TestCase):
    """A real training, a real server, read back through the MLflow API."""

    @classmethod
    def setUpClass(cls):
        cls.uri = os.environ["VF_MLFLOW_TEST_URI"]
        cls.tmp = Path(tempfile.mkdtemp(prefix="vf_mlflow_e2e_"))
        # Offline: own config dir, the Arial font copied in, model built from yaml.
        cfg = cls.tmp / "yolo_cfg"
        cfg.mkdir()
        for src in (Path(os.environ.get("APPDATA", "")) / "Ultralytics" / "Arial.ttf",):
            if src.is_file():
                shutil.copy(src, cfg / "Arial.ttf")
        os.environ["YOLO_CONFIG_DIR"] = str(cfg)

        import ultralytics
        model_yaml = cls.tmp / "yolo11n.yaml"
        shutil.copy(Path(ultralytics.__file__).parent / "cfg" / "models" / "11" / "yolo11.yaml",
                    model_yaml)

        cls.dataset_yaml = _tiny_dataset(cls.tmp / "datasets" / "77_E2E-TEST")
        cls.output_dir = str(cls.tmp / "models" / "77_E2E-TEST" / "train")
        os.makedirs(cls.output_dir)
        cls.config = {
            "project_id": 77, "task": "detect", "custom_model_path": str(model_yaml),
            "epochs": 2, "batch_size": 2, "imgsz": 64, "device": "cpu", "workers": 0,
            "run_name": "V1", "patience": 0, "mosaic": 0.0, "augment": False,
        }

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _train(self, uri: str, run_id: int):
        from core.config import settings
        from services.trainer import TrainingManager
        import threading
        settings.mlflow_tracking_uri = uri
        tm = TrainingManager()
        tm._stop_flags[run_id] = threading.Event()
        tm._train_blocking(run_id, dict(self.config), self.dataset_yaml, self.output_dir)
        return tm

    def test_a_training_run_lands_in_mlflow(self):
        # Unique per execution: the server outlives the test, and a fixed id would
        # also match every earlier run of it.
        rid = 900000 + int(time.time()) % 100000
        t0_ms = int(time.time() * 1000) - 1000
        tm = self._train(self.uri, rid)
        self.assertEqual(tm.get_status(rid), "done", tm.get_recent_logs(rid, 40))

        from mlflow.tracking import MlflowClient
        c = MlflowClient(tracking_uri=self.uri)
        exp = c.get_experiment_by_name("77_E2E-TEST")
        self.assertIsNotNone(exp, "experiment not created")
        fresh = [r for r in c.search_runs([exp.experiment_id])
                 if r.info.start_time >= t0_ms]
        self.assertEqual(len(fresh), 1,
                         f"{len(fresh)} runs from one training — something logged twice")
        run = fresh[0]
        self.assertEqual(run.data.tags.get("visionforge.run_id"), str(rid))

        self.assertEqual(run.info.status, "FINISHED")
        self.assertEqual(run.data.tags.get("visionforge.status"), "done")
        self.assertEqual(run.data.tags.get("mlflow.runName"), "V1")
        self.assertEqual(len(run.data.tags.get("dataset.sha256", "")), 64)
        self.assertEqual(run.data.tags.get("dataset.labels"), "6")
        (ds,) = run.inputs.dataset_inputs
        self.assertEqual(ds.dataset.digest, run.data.tags["dataset.sha256"][:10])
        self.assertEqual(run.data.params.get("epochs"), "2")
        self.assertEqual(run.data.params.get("imgsz"), "64")

        hist = c.get_metric_history(run.info.run_id, "metrics/mAP50B")
        self.assertEqual(sorted(m.step for m in hist), [0, 1], "one point per epoch")
        self.assertTrue(c.get_metric_history(run.info.run_id, "train/box_loss"))
        # Ultralytics re-validates best.pt after the last epoch and fires the epoch
        # event again; that reading is its own series, not a duplicate point.
        best = c.get_metric_history(run.info.run_id, "best/metrics/mAP50B")
        self.assertEqual(len(best), 1, "the shipped weights' score was not recorded once")

        names = {a.path for a in c.list_artifacts(run.info.run_id)}
        self.assertIn("weights", names)
        self.assertIn("results.csv", names)
        weights = {a.path for a in c.list_artifacts(run.info.run_id, "weights")}
        self.assertIn("weights/best.pt", weights)

    def test_a_dead_server_does_not_cost_the_training(self):
        t0 = time.time()
        tm = self._train("http://127.0.0.1:9", 9002)
        self.assertEqual(tm.get_status(9002), "done", tm.get_recent_logs(9002, 40))
        logs = "\n".join(tm.get_recent_logs(9002, 200))
        self.assertIn("not reachable", logs)
        self.assertLess(time.time() - t0, 300)


if __name__ == "__main__":
    unittest.main(verbosity=2)
