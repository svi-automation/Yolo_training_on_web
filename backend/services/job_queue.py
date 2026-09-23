"""
Global training queue — one GPU job at a time, across every project and every task type.

Before this, each trainer only refused a second run *of the same project*. Two users on
two projects could start together and fight over the one GPU: out of memory, or both
crawling. Worse, YOLO/anomaly/OCR each ran their own path, so nothing could even see the
others.

Everything that touches the local GPU (YOLO train, anomaly train, OCR train, OCR export)
goes through here and runs strictly one at a time, FIFO. Remote/central-GPU dispatch does
NOT: it runs on someone else's hardware and never contends for ours.

A queued job is a real, visible thing — it has a run row with status "queued" — so a user
who presses Start gets told they are third in line instead of silently waiting.
"""
from __future__ import annotations

import asyncio
import itertools
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Awaitable, Callable, Dict, List, Optional

from loguru import logger


@dataclass
class Job:
    id: int
    kind: str                       # yolo | anomaly | ocr | ocr-export
    run_id: int
    project_id: int
    project_name: str
    user: str
    run: Callable[[], Awaitable[None]]      # the coroutine factory to execute
    on_cancel: Optional[Callable[[], Awaitable[None]]] = None
    vram_need_gb: float = 4.0               # estimated peak VRAM — gates admission
    queued_at: datetime = field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None

    def public(self, state: str, position: int = 0) -> Dict[str, Any]:
        return {
            "job_id": self.id,
            "kind": self.kind,
            "run_id": self.run_id,
            "project_id": self.project_id,
            "project_name": self.project_name,
            "user": self.user,
            "state": state,
            "position": position,
            "vram_need_gb": round(self.vram_need_gb, 1),
            "queued_at": self.queued_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
        }


class JobQueue:
    #: Fraction of total GPU memory the running jobs' estimated need may add up to. The rest is
    #: headroom for estimate error + non-training allocations.
    VRAM_SAFETY = 0.9

    def __init__(self) -> None:
        self._pending: List[Job] = []
        self._running: Dict[int, Job] = {}      # job_id → Job (as many as VRAM allows)
        self._ids = itertools.count(1)
        self._wake = asyncio.Event()
        self._worker: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()
        self._total_vram: Optional[float] = None   # GB, read once (does not change)

    def _total_vram_gb(self) -> float:
        """Total GPU memory in GB (first GPU). Read via nvidia-smi so it never inits a CUDA
        context in this process. 0 → unknown (then we run one job at a time, to be safe)."""
        if self._total_vram is not None:
            return self._total_vram
        total = 0.0
        try:
            import subprocess
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if r.returncode == 0 and r.stdout.strip():
                total = float(r.stdout.strip().splitlines()[0]) / 1024.0   # MB → GB
        except Exception as exc:
            logger.debug(f"nvidia-smi memory.total failed: {exc}")
        self._total_vram = total
        return total

    def _reserved_gb(self) -> float:
        return sum(j.vram_need_gb for j in self._running.values())

    def _free_vram_gb(self) -> float:
        """Live free VRAM in GB (first GPU) via nvidia-smi — the actually AVAILABLE memory right
        now, not the total. 0 → unknown."""
        try:
            import subprocess
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if r.returncode == 0 and r.stdout.strip():
                return float(r.stdout.strip().splitlines()[0]) / 1024.0
        except Exception as exc:
            logger.debug(f"nvidia-smi memory.free failed: {exc}")
        return 0.0

    def _can_admit(self, job: Job) -> bool:
        """Admit the job if its estimated VRAM fits. Uses BOTH the reserved budget (catches the
        ramp-up window before a just-started job's memory shows up) AND the live free VRAM (the
        actually available memory, so external usage counts). Always allow ≥1 job to run."""
        if not self._running:
            return True
        # Reserve-based: the running jobs' estimated need must leave room within 90% of total.
        budget = self._total_vram_gb() * self.VRAM_SAFETY
        if budget <= 0 or (self._reserved_gb() + job.vram_need_gb) > budget:
            return False
        # Available-based: this job's need must fit what is actually free right now.
        free = self._free_vram_gb()
        return free <= 0 or job.vram_need_gb <= free

    def _ensure_worker(self) -> None:
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._loop())

    async def submit(self, **kw) -> Dict[str, Any]:
        """Enqueue a job. Returns its public record, including its place in the queue."""
        job = Job(id=next(self._ids), **kw)
        async with self._lock:
            self._pending.append(job)
            pos = len(self._pending)
        self._ensure_worker()
        self._wake.set()
        fits_now = self._can_admit(job) and pos == 1
        logger.info(f"Job {job.id} ({job.kind}, run {job.run_id}, ~{job.vram_need_gb:.0f}GB) queued"
                    + (" — starting now" if fits_now
                       else f" — position {pos}, VRAM {self._reserved_gb():.0f}/"
                            f"{self._total_vram_gb():.0f}GB in use"))
        return job.public("queued", 0 if fits_now else pos)

    async def _loop(self) -> None:
        # Dispatcher: start pending jobs while the running set's estimated VRAM leaves room for
        # the next one; otherwise sleep until a job finishes (freeing VRAM) or a new one arrives.
        # Each job runs in its own task so the dispatcher never blocks on one.
        while True:
            async with self._lock:
                head = self._pending[0] if self._pending else None
                if head is not None and self._can_admit(head):
                    job = self._pending.pop(0)
                    job.started_at = datetime.utcnow()
                    self._running[job.id] = job
                else:
                    job = None
            if job is None:
                self._wake.clear()
                await self._wake.wait()
                continue
            logger.info(f"Job {job.id} ({job.kind}, run {job.run_id}) started — "
                        f"VRAM {self._reserved_gb():.0f}/{self._total_vram_gb():.0f}GB reserved, "
                        f"{len(self._running)} running")
            asyncio.create_task(self._run_job(job))
            # loop back immediately to admit more while VRAM allows

    async def _run_job(self, job: Job) -> None:
        try:
            await job.run()
        except Exception as exc:                           # never let one job kill the queue
            logger.exception(f"Job {job.id} ({job.kind}) crashed: {exc}")
        finally:
            self._running.pop(job.id, None)
            logger.info(f"Job {job.id} ({job.kind}, run {job.run_id}) finished")
            self._wake.set()                               # VRAM freed → re-dispatch

    async def cancel(self, job_id: int) -> bool:
        """Drop a job that has not started yet. A running job is stopped through its own
        trainer's stop endpoint, not here."""
        async with self._lock:
            for i, j in enumerate(self._pending):
                if j.id == job_id:
                    self._pending.pop(i)
                    if j.on_cancel:
                        try:
                            await j.on_cancel()
                        except Exception as exc:
                            logger.warning(f"on_cancel for job {job_id} failed: {exc}")
                    logger.info(f"Job {job_id} removed from the queue")
                    return True
        return False

    def status(self) -> Dict[str, Any]:
        running = list(self._running.values())
        return {
            "running": [j.public("running") for j in running],
            "queued": [j.public("queued", i + 1) for i, j in enumerate(self._pending)],
            "queue_length": len(self._pending),
            "running_count": len(running),
            "vram_reserved_gb": round(self._reserved_gb(), 1),
            "vram_total_gb": round(self._total_vram_gb(), 1),
            "vram_free_gb": round(self._free_vram_gb(), 1),
            "busy": len(running) > 0,
        }

    def position_of_run(self, kind: str, run_id: int) -> Optional[int]:
        for i, j in enumerate(self._pending):
            if j.kind == kind and j.run_id == run_id:
                return i + 1
        return None


job_queue = JobQueue()
