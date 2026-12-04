"""
Optional MLflow tracking for YOLO training runs.

Off unless ``settings.mlflow_tracking_uri`` is set (env ``MLFLOW_TRACKING_URI`` or
``.env``). VisionForge's own ``trainingrun`` table stays the record of the job;
MLflow adds what it does not have: per-epoch curves that can be compared across
runs, the weights and plots as browsable artifacts, and a fingerprint of the
dataset the run was trained on.

Why not Ultralytics' built-in MLflow integration:

* it calls ``set_experiment()`` and every ``log_metrics()`` / ``log_artifact()``
  unguarded, so a tracking server that is down — or drops in the middle of a run —
  crashes or stalls a training that may have hours on the GPU;
* it is ON by default (``SETTINGS["mlflow"] is True``) and stays dormant only while
  ``mlflow`` is not importable. Installing mlflow switched it on for every run,
  logging wherever it pleased. ``strip_builtin`` takes it off each trainer, so this
  module is the only thing that talks to MLflow.

Everything here is guarded: the first failure logs one line and turns tracking off
for the rest of that run. Tracking must never be the reason a training failed.

All calls go through ``MlflowClient`` with an explicit run id rather than the fluent
``mlflow.start_run()`` API, whose "active run" is process state — the frozen .exe
trains in threads of one process, and two runs must not write into each other.
"""
from __future__ import annotations

import hashlib
import os
import re
import socket
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

_BUILTIN_MODULE = "ultralytics.utils.callbacks.mlflow"

# MLflow accepts alphanumerics, underscores, dashes, periods, spaces and slashes in
# keys. Ultralytics names its metrics "metrics/mAP50(B)" — the brackets go.
_KEY_BAD = re.compile(r"[^\w\-. /]")

_IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
_ARTIFACT_EXT = {".png", ".jpg", ".csv", ".yaml"}
_PARAM_MAX = 500          # characters kept of one param value
_BATCH_MAX = 100          # params per log_batch call (server limit)


def strip_builtin(trainer) -> None:
    """``on_pretrain_routine_start``: drop Ultralytics' own MLflow callbacks.

    Ultralytics attaches its integrations and then fires this event, before
    ``on_pretrain_routine_end`` where its MLflow logger would start. Registered on
    EVERY run, tracking on or off: merely having mlflow installed must not change
    what a training does.
    """
    for event, fns in list(trainer.callbacks.items()):
        kept = [f for f in fns if getattr(f, "__module__", "") != _BUILTIN_MODULE]
        if len(kept) != len(fns):
            trainer.callbacks[event] = kept


def server_reachable(uri: str, timeout: float = 3.0) -> tuple[bool, str]:
    """(ok, why). Only http(s) servers are probed; anything else is trusted.

    One cheap request up front, because the alternative is finding out from the
    MLflow client, which retries with backoff and can hold the run for minutes.
    """
    if not uri.lower().startswith(("http://", "https://")):
        return True, ""
    try:
        with urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=timeout) as r:
            return (r.status == 200), f"HTTP {r.status}"
    except Exception as e:                      # refused, DNS, timeout, HTTP error
        return False, f"{type(e).__name__}: {e}"


def dataset_fingerprint(dataset_yaml: str) -> dict:
    """A hash that changes when the training data changes.

    Label files are hashed by content — a relabel is the change that matters most.
    Images by relative path and byte size: reading every image would add minutes to
    the start of a run, and a replaced or re-exported image almost always changes
    size. Ultralytics' ``*.cache`` files are left out; they are rewritten by every
    run and would make the hash differ for data that did not.
    """
    yaml_path = Path(dataset_yaml)
    root = yaml_path.parent
    h = hashlib.sha256()
    n_labels = n_images = 0
    per_split: dict = {}
    try:
        h.update(yaml_path.read_bytes())
    except OSError:
        pass
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p == yaml_path:
            continue
        rel = p.relative_to(root).as_posix().encode("utf-8")
        ext = p.suffix.lower()
        try:
            if ext == ".txt" and "labels" in p.parts:
                h.update(b"L" + rel + b"\0" + p.read_bytes())
                n_labels += 1
            elif ext in _IMG_EXT:
                h.update(b"I" + rel + b"\0" + str(p.stat().st_size).encode())
                n_images += 1
                parts = p.relative_to(root).parts
                if len(parts) > 2 and parts[0] == "images":     # images/<split>/...
                    per_split[parts[1]] = per_split.get(parts[1], 0) + 1
        except OSError:
            continue
    fp = {
        "dataset.name": root.name,
        "dataset.sha256": h.hexdigest(),
        "dataset.labels": str(n_labels),
        "dataset.images": str(n_images),
        "dataset.path": str(root),
    }
    for split, n in sorted(per_split.items()):
        fp[f"dataset.images.{split}"] = str(n)
    try:
        import yaml
        names = (yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}).get("names")
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        if names:
            fp["dataset.classes"] = ", ".join(map(str, names))
    except Exception:
        pass
    return fp


class TrainingTracker:
    """One training run's MLflow logging. Inert unless ``start()`` succeeded."""

    def __init__(self, uri: str, log: Callable[[str], None]):
        self.uri = (uri or "").strip()
        self._log = log
        self.on = False
        self.run_id: Optional[str] = None
        self._client = None
        self._entities = None

    # ── the guard every call goes through ─────────────────────────────────────

    def _call(self, what: str, fn, *args, **kwargs):
        if not self.on:
            return None
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            self.on = False
            self._log(f"MLflow: {what} failed ({type(e).__name__}: {str(e)[:160]}) "
                      f"— tracking off for the rest of this run; training continues")
            return None

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def start(self, experiment: str, run_name: str, params: dict, tags: dict) -> bool:
        if not self.uri:
            return False
        ok, why = server_reachable(self.uri)
        if not ok:
            self._log(f"MLflow: {self.uri} not reachable ({why}) — training without tracking")
            return False

        # Short and few: a server that answered /health but then hangs must cost
        # seconds, not the client's default of minutes per call. setdefault, so a
        # deliberate override in the environment still wins.
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "15")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        try:
            from mlflow.tracking import MlflowClient
            from mlflow import entities
        except ImportError:
            self._log("MLflow: a tracking URI is set but mlflow is not installed "
                      "(pip install mlflow-skinny) — training without tracking")
            return False

        self._entities = entities
        self.on = True
        self._client = self._call("connect", MlflowClient, tracking_uri=self.uri)
        exp_id = self._call("experiment", self._experiment_id, experiment)
        if exp_id is None:
            return self._give_up()
        run = self._call("start run", self._client.create_run, exp_id,
                         run_name=run_name, tags={k: str(v) for k, v in tags.items()})
        if run is None:
            return self._give_up()
        self.run_id = run.info.run_id
        self.log_params(params)
        if self.on:
            self._log(f"MLflow: tracking to {self.uri} — experiment '{experiment}', "
                      f"run '{run_name}' ({self.run_id})")
        return self.on

    def _experiment_id(self, name: str) -> str:
        exp = self._client.get_experiment_by_name(name)
        if exp is not None:
            return exp.experiment_id
        try:
            return self._client.create_experiment(name)
        except Exception:
            # Two runs of the same project created it at once — use theirs.
            exp = self._client.get_experiment_by_name(name)
            if exp is None:
                raise
            return exp.experiment_id

    def _give_up(self) -> bool:
        self.on = False
        return False

    # ── what gets logged ──────────────────────────────────────────────────────

    def log_params(self, params: dict) -> None:
        Param = self._entities.Param if self._entities else None
        if not self.on or Param is None:
            return
        items = [Param(_KEY_BAD.sub("", str(k))[:250], str(v)[:_PARAM_MAX])
                 for k, v in params.items() if v is not None]
        for i in range(0, len(items), _BATCH_MAX):
            self._call("params", self._client.log_batch, self.run_id,
                       params=items[i:i + _BATCH_MAX])

    def log_metrics(self, metrics: dict, step: int) -> None:
        if not self.on:
            return
        now = int(time.time() * 1000)
        Metric = self._entities.Metric
        batch = []
        for k, v in (metrics or {}).items():
            try:
                val = float(v)
            except (TypeError, ValueError):
                continue
            if val != val:                         # NaN: MLflow rejects it
                continue
            batch.append(Metric(_KEY_BAD.sub("", str(k))[:250], val, now, int(step)))
        if batch:
            self._call("metrics", self._client.log_batch, self.run_id, metrics=batch)

    def log_dataset(self, fp: dict) -> None:
        """Fill the run's "Datasets used" panel from a dataset_fingerprint()."""
        if not self.on or not fp.get("dataset.path"):
            return
        import json
        e = self._entities
        profile = {k[len("dataset."):]: v for k, v in fp.items()
                   if k not in ("dataset.path", "dataset.sha256", "dataset.name")}
        ds = e.Dataset(name=fp.get("dataset.name") or Path(fp["dataset.path"]).name,
                       digest=fp.get("dataset.sha256", "")[:10],
                       source_type="local",
                       source=json.dumps({"uri": fp["dataset.path"]}),
                       profile=json.dumps(profile))
        self._call("dataset", self._client.log_inputs, self.run_id, datasets=[
            e.DatasetInput(ds, tags=[e.InputTag("mlflow.data.context", "training")])])

    def log_artifacts(self, save_dir) -> None:
        """weights/ (best.pt, last.pt) plus the run's plots, results.csv and args.yaml."""
        if not self.on or not save_dir:
            return
        save_dir = Path(save_dir)
        weights = save_dir / "weights"
        if weights.is_dir():
            self._call("weights upload", self._client.log_artifacts, self.run_id,
                       str(weights), "weights")
        for f in sorted(save_dir.glob("*")):
            if self.on and f.is_file() and f.suffix.lower() in _ARTIFACT_EXT:
                self._call(f"upload {f.name}", self._client.log_artifact, self.run_id, str(f))

    def end(self, status: str) -> None:
        """Close the run with the outcome VisionForge recorded for it."""
        if not self.on:
            return
        self._call("tag status", self._client.set_tag, self.run_id,
                   "visionforge.status", status)
        mlflow_status = {"done": "FINISHED", "stopped": "KILLED"}.get(status, "FAILED")
        self._call("end run", self._client.set_terminated, self.run_id, mlflow_status)
        self.on = False


def experiment_name(output_dir: str, project_id) -> str:
    """The project's folder name — ``{id}_{name}``, e.g. ``11_THR908-206397LF``.

    Already unique (the id) and readable (the name), and it matches what is on
    disk. A legacy bare-id folder falls back to ``project_<id>``.
    """
    name = Path(output_dir).parent.name
    if not name or name.isdigit():
        return f"project_{project_id if project_id is not None else name}"
    return name


def host() -> str:
    try:
        return socket.gethostname()
    except Exception:
        return ""


# ── links from the VisionForge web UI ─────────────────────────────────────────

def ui_base(settings=None) -> str:
    """The MLflow address a BROWSER uses, which is not always the one training uses.

    In Docker the trainer may reach MLflow by its service name (http://mlflow:5000)
    while a browser on the line needs the host's IP. MLFLOW_UI_URL is that address;
    unset, it is the tracking URI.
    """
    if settings is None:
        from core.config import settings
    return (settings.mlflow_ui_url or settings.mlflow_tracking_uri or "").strip().rstrip("/")


def run_url(base: str, experiment_id: str, run_id: str) -> str:
    """MLflow's UI routes on the fragment: <base>/#/experiments/<exp>/runs/<run>."""
    return f"{base}/#/experiments/{experiment_id}/runs/{run_id}"


def run_links(project_id: int, settings=None) -> dict:
    """{"enabled", "reason", "home_url", "experiment_url",
        "links": {"<trainingrun id>": "<MLflow UI url>"}}.

    home_url / experiment_url give the page something to show before any run has
    been tracked — a status with no link anywhere reads as "this feature is not here".

    One project, one search: the training page asks once for the whole table rather
    than once per row. Matched on the visionforge.project_id tag rather than the
    experiment name, so a project whose folder was renamed still finds its runs.

    Never raises and never waits long — it backs a page, and MLflow being off, down
    or slow must leave that page as it was, minus the buttons.
    """
    if settings is None:
        from core.config import settings
    uri = (settings.mlflow_tracking_uri or "").strip()
    if not uri:
        return {"enabled": False, "reason": "MLflow tracking is off", "links": {},
                "home_url": "", "experiment_url": ""}
    base = ui_base(settings)
    home = base + "/" if base else ""
    ok, why = server_reachable(uri, timeout=2.0)
    if not ok:
        # Still hand back the browser address: it can differ from the one VisionForge
        # uses (Docker), and opening it is the quickest way to see which side is wrong.
        return {"enabled": True, "reason": f"MLflow server not reachable from VisionForge ({why})",
                "links": {}, "home_url": home, "experiment_url": ""}

    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        from mlflow.tracking import MlflowClient
        client = MlflowClient(tracking_uri=uri)
        exp_ids = [e.experiment_id for e in client.search_experiments()]
        if not exp_ids:
            return {"enabled": True, "reason": "", "links": {},
                    "home_url": home, "experiment_url": ""}
        runs = client.search_runs(
            exp_ids,
            filter_string=f"tags.`visionforge.project_id` = '{int(project_id)}'",
            max_results=1000,
            # Newest first, so if two MLflow runs ever carry the same VisionForge id
            # (a database rebuilt from scratch reuses ids) the link is the recent one.
            order_by=["attributes.start_time DESC"],
        )
    except ImportError:
        return {"enabled": True, "reason": "mlflow is not installed", "links": {},
                "home_url": home, "experiment_url": ""}
    except Exception as e:
        return {"enabled": True, "reason": f"MLflow lookup failed ({type(e).__name__})",
                "links": {}, "home_url": home, "experiment_url": ""}

    links = {}
    for r in runs:
        vf_id = r.data.tags.get("visionforge.run_id")
        if vf_id and vf_id not in links:
            links[vf_id] = run_url(base, r.info.experiment_id, r.info.run_id)
    # The experiment of the newest tracked run is this project's page in MLflow.
    experiment = f"{base}/#/experiments/{runs[0].info.experiment_id}" if runs else ""
    return {"enabled": True, "reason": "", "links": links,
            "home_url": home, "experiment_url": experiment}
