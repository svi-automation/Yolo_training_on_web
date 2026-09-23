"""
Claude agentic dock for the VisionForge LabelMe launcher.

Uses the **Claude Agent SDK** (claude-agent-sdk) rather than the raw Anthropic
API. The SDK spawns the local `claude` CLI as a subprocess and inherits its
authentication, so a Claude Pro/Max subscription is consumed instead of
pay-per-token API credit. If no Claude Code session exists, the SDK falls back
to ANTHROPIC_API_KEY from the environment.

Architecture
------------
LabelMe is PyQt5 (synchronous). claude-agent-sdk is asyncio. We bridge with a
QThread that owns its own asyncio event loop and a persistent ClaudeSDKClient.
The UI thread submits prompts via asyncio.run_coroutine_threadsafe into a queue
the loop drains. Streamed assistant text and tool events come back over Qt
signals.

Tools
-----
We expose the LabelMe MCP tools as an in-process SDK MCP server. project_id is
read from VISIONFORGE_PROJECT_ID inside each tool — it is NOT a parameter the
model can supply, so the assistant cannot reach other projects.

Destructive tools (delete_shapes_by_label, autolabel(overwrite=True)) trigger a
QMessageBox confirm via the SDK's `can_use_tool` permission callback.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import threading
import traceback
from typing import Any, Callable


def _log(msg: str) -> None:
    """Diagnostics to stderr — visible in the terminal that launched LabelMe."""
    print(f"[claude_dock] {msg}", file=sys.stderr, flush=True)

from PyQt5 import QtCore, QtWidgets
from PyQt5.QtCore import Qt, QThread, pyqtSignal

# Reuse the LabelMe MCP tool implementations directly.
from services import labelme_mcp as _lm

CLAUDE_MODEL = "claude-sonnet-4-5"
DESTRUCTIVE_TOOLS = {"delete_shapes_by_label"}


# ── In-process MCP server with the LabelMe tools ─────────────────────────────
# project_id is injected from env inside each tool — keeps the assistant scoped
# to the project the user opened LabelMe for.

def _project_id() -> int:
    raw = os.environ.get("VISIONFORGE_PROJECT_ID", "")
    if not raw.isdigit():
        raise ValueError("VISIONFORGE_PROJECT_ID env var is not set")
    return int(raw)


def _wrap(result_str: str) -> dict:
    """Convert a tool's JSON-string output into the SDK's content envelope."""
    return {"content": [{"type": "text", "text": result_str}]}


def _build_mcp_server():
    """Return an SDK MCP server (or None if the SDK isn't installed)."""
    from claude_agent_sdk import tool, create_sdk_mcp_server

    @tool(
        "list_images",
        "List images in the current project with annotation status "
        "(filename, width, height, annotated, shape_count).",
        {"only_unannotated": bool},
    )
    async def list_images_tool(args):
        return _wrap(_lm.list_images(_project_id(),
                                     bool(args.get("only_unannotated", False))))

    @tool(
        "read_annotation",
        "Return the LabelMe JSON annotation for one image.",
        {"filename": str},
    )
    async def read_annotation_tool(args):
        return _wrap(_lm.read_annotation(_project_id(), args["filename"]))

    @tool(
        "write_annotation",
        "Write LabelMe shapes for an image. shapes is a list of dicts with "
        "label (str), points ([[x,y],...] pixels), shape_type "
        "(rectangle|polygon|circle|line|linestrip|point). rectangle uses 2 "
        "points (top-left, bottom-right); polygon needs >= 3.",
        {"filename": str, "shapes": list, "replace": bool},
    )
    async def write_annotation_tool(args):
        return _wrap(_lm.write_annotation(
            _project_id(), args["filename"], args["shapes"],
            bool(args.get("replace", True)),
        ))

    @tool(
        "autolabel",
        "Auto-annotate one image with the project's YOLO model. Will not "
        "overwrite an existing annotation unless overwrite=true.",
        {"filename": str, "conf": float, "overwrite": bool},
    )
    async def autolabel_tool(args):
        return _wrap(_lm.autolabel(
            _project_id(), args["filename"],
            float(args.get("conf", 0.5)), "",
            bool(args.get("overwrite", False)),
        ))

    @tool(
        "delete_shapes_by_label",
        "Remove every shape with a given label from every annotation in the "
        "current project. dry_run=true reports counts only.",
        {"label": str, "dry_run": bool},
    )
    async def delete_shapes_tool(args):
        return _wrap(_lm.delete_shapes_by_label(
            _project_id(), args["label"], bool(args.get("dry_run", False)),
        ))

    @tool(
        "annotation_help",
        "Return the LabelMe shape schema expected by write_annotation.",
        {},
    )
    async def annotation_help_tool(_args):
        return _wrap(_lm.annotation_help())

    return create_sdk_mcp_server(
        name="labelme",
        version="1.0.0",
        tools=[
            list_images_tool,
            read_annotation_tool,
            write_annotation_tool,
            autolabel_tool,
            delete_shapes_tool,
            annotation_help_tool,
        ],
    )


# SDK MCP tools are exposed to the model as `mcp__<server>__<tool>`.
_ALL_TOOL_NAMES = [
    "mcp__labelme__list_images",
    "mcp__labelme__read_annotation",
    "mcp__labelme__write_annotation",
    "mcp__labelme__autolabel",
    "mcp__labelme__delete_shapes_by_label",
    "mcp__labelme__annotation_help",
]


# ── Worker thread: owns its own asyncio loop + persistent SDK client ─────────

_INPUT_SENTINEL = object()  # poison pill to stop the loop


class _ClaudeAgentWorker(QThread):
    text_chunk      = pyqtSignal(str)      # streamed assistant text
    tool_call       = pyqtSignal(str, dict)  # tool name, input
    tool_result     = pyqtSignal(str, str)   # tool name, short summary
    turn_finished   = pyqtSignal()
    error           = pyqtSignal(str)
    files_touched   = pyqtSignal(list)       # filenames written/deleted this turn

    def __init__(self, system_prompt: str,
                 confirm_callback: Callable[[str, dict], bool]):
        super().__init__()
        self._system_prompt = system_prompt
        self._confirm_callback = confirm_callback
        self._loop: asyncio.AbstractEventLoop | None = None
        self._input_queue: asyncio.Queue | None = None
        self._ready = threading.Event()  # set once the asyncio loop is up
        self._stop = False
        self._touched_this_turn: list[str] = []

    # ── public API (called from UI thread) ──────────────────────────────────
    def wait_ready(self, timeout: float = 5.0) -> bool:
        return self._ready.wait(timeout)

    def submit(self, prompt: str) -> bool:
        if not self._ready.wait(5.0):
            _log("submit: worker never became ready — dropping prompt")
            self.error.emit("Claude worker failed to start (timeout). Check terminal logs.")
            return False
        if self._loop is None or self._input_queue is None:
            _log("submit: loop/queue still None after ready event — bug")
            return False
        asyncio.run_coroutine_threadsafe(self._input_queue.put(prompt), self._loop)
        return True

    def shutdown(self) -> None:
        self._stop = True
        if self._loop and self._input_queue is not None:
            try:
                asyncio.run_coroutine_threadsafe(
                    self._input_queue.put(_INPUT_SENTINEL), self._loop
                )
            except Exception:
                pass

    # ── thread entry ────────────────────────────────────────────────────────
    def run(self) -> None:
        loop = None
        try:
            # On Windows, subprocess transport needs ProactorEventLoop. It's
            # the default on Python 3.8+, but force it explicitly to be safe.
            if sys.platform == "win32":
                try:
                    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
                except Exception:
                    pass
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            # Pre-create queue + signal ready BEFORE entering run_until_complete
            # so the UI thread's submit() doesn't race past us into a no-op.
            self._input_queue = asyncio.Queue()
            self._ready.set()
            _log("event loop ready — waiting for prompts")
            loop.run_until_complete(self._main())
            # Drain any pending tasks (SDK subprocess cleanup, etc.) so
            # loop.close() doesn't trip over them and crash the QThread.
            try:
                pending = asyncio.all_tasks(loop)
                for t in pending:
                    t.cancel()
                if pending:
                    loop.run_until_complete(
                        asyncio.gather(*pending, return_exceptions=True)
                    )
            except Exception as drain_exc:
                _log(f"drain pending tasks: {drain_exc}")
        except Exception as exc:
            _log(f"run() crashed: {exc}\n{traceback.format_exc()}")
            try:
                self.error.emit(f"{type(exc).__name__}: {exc}")
            except Exception:
                pass
        finally:
            try:
                if loop and not loop.is_closed():
                    loop.close()
            except Exception as close_exc:
                _log(f"loop.close: {close_exc}")
            _log("worker thread exiting")

    async def _main(self) -> None:
        try:
            from claude_agent_sdk import (
                ClaudeAgentOptions, ClaudeSDKClient,
                AssistantMessage, ResultMessage, UserMessage, SystemMessage,
                TextBlock, ToolUseBlock, ToolResultBlock,
            )
        except ImportError as exc:
            _log(f"import claude_agent_sdk failed: {exc}")
            self.error.emit(
                "claude-agent-sdk not installed. Run:  "
                ".venv\\Scripts\\pip install claude-agent-sdk"
            )
            return

        try:
            mcp_server = _build_mcp_server()
        except Exception as exc:
            _log(f"mcp server build failed: {exc}")
            self.error.emit(f"Failed to build tools: {exc}")
            return

        options = ClaudeAgentOptions(
            model=CLAUDE_MODEL,
            system_prompt=self._system_prompt,
            mcp_servers={"labelme": mcp_server},
            allowed_tools=list(_ALL_TOOL_NAMES),
            can_use_tool=self._on_can_use_tool,
            permission_mode="default",
        )

        _log(f"connecting ClaudeSDKClient (model={CLAUDE_MODEL})...")
        try:
            async with ClaudeSDKClient(options=options) as client:
                _log("ClaudeSDKClient connected; entering chat loop")
                while not self._stop:
                    prompt = await self._input_queue.get()
                    if prompt is _INPUT_SENTINEL or self._stop:
                        _log("stop signaled; exiting chat loop")
                        break
                    self._touched_this_turn = []
                    _log(f"query(): {prompt[:80]!r}")
                    try:
                        await client.query(prompt)
                        message_count = 0
                        async for msg in client.receive_response():
                            message_count += 1
                            self._handle_message(
                                msg, AssistantMessage, ResultMessage,
                                UserMessage, SystemMessage,
                                TextBlock, ToolUseBlock, ToolResultBlock,
                            )
                        _log(f"turn done; {message_count} messages")
                    except Exception as exc:
                        _log(f"turn error: {exc}\n{traceback.format_exc()}")
                        self.error.emit(f"{type(exc).__name__}: {exc}")
                    finally:
                        if self._touched_this_turn:
                            self.files_touched.emit(list(self._touched_this_turn))
                        self.turn_finished.emit()
        except Exception as exc:
            _log(f"ClaudeSDKClient crashed: {exc}\n{traceback.format_exc()}")
            self.error.emit(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")

    def _handle_message(self, msg, AssistantMessage, ResultMessage,
                        UserMessage, SystemMessage,
                        TextBlock, ToolUseBlock, ToolResultBlock) -> None:
        # Defensive: match on class name as well as isinstance, because SDK
        # versions occasionally re-export block types from a different submodule
        # which breaks isinstance even when the attributes are identical.
        msg_cls = type(msg).__name__
        _log(f"msg<{msg_cls}>")

        content = getattr(msg, "content", None)
        if msg_cls in ("AssistantMessage", "UserMessage") and content is not None:
            blocks = content if isinstance(content, list) else [content]
            for block in blocks:
                self._handle_block(block)
        elif msg_cls == "ResultMessage":
            # End-of-turn — usually has total_cost_usd / num_turns; ignore.
            pass
        elif msg_cls == "SystemMessage":
            subtype = getattr(msg, "subtype", "")
            _log(f"system subtype={subtype}")

    def _handle_block(self, block) -> None:
        # Plain string from query() echo — emit as assistant text.
        if isinstance(block, str):
            if block.strip():
                self.text_chunk.emit(block)
            return

        block_cls = type(block).__name__
        _log(f"  block<{block_cls}> attrs={list(vars(block).keys()) if hasattr(block, '__dict__') else '?'}")

        if block_cls == "TextBlock":
            text = getattr(block, "text", "") or ""
            if text:
                self.text_chunk.emit(text)
            return

        if block_cls == "ThinkingBlock":
            # Don't surface thinking content — too noisy.
            return

        if block_cls == "ToolUseBlock":
            name = getattr(block, "name", "?")
            short = name.split("__")[-1]
            args = getattr(block, "input", {}) or {}
            fn = args.get("filename")
            if fn:
                self._touched_this_turn.append(fn)
            self.tool_call.emit(short, args)
            return

        if block_cls == "ToolResultBlock":
            raw = getattr(block, "content", "") or ""
            if isinstance(raw, list):
                raw = "".join(
                    b.get("text", "") if isinstance(b, dict) else str(b)
                    for b in raw
                )
            self.tool_result.emit("", str(raw)[:240])
            return

        # Unknown block type — surface its repr so we can adapt.
        _log(f"  unhandled block: {block!r}")

    async def _on_can_use_tool(self, tool_name: str, tool_input: dict, _ctx):
        """Permission callback — gate destructive ops behind a UI confirm."""
        from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny

        short = tool_name.split("__")[-1]
        needs_confirm = (
            (short in DESTRUCTIVE_TOOLS and not tool_input.get("dry_run", False))
            or (short == "autolabel" and tool_input.get("overwrite", False))
        )
        if not needs_confirm:
            return PermissionResultAllow()

        approved = await self._confirm_async(short, tool_input)
        if approved:
            return PermissionResultAllow()
        return PermissionResultDeny(message="User denied this destructive operation.")

    async def _confirm_async(self, name: str, args: dict) -> bool:
        # Cross-thread call: hop to UI thread to show a modal, await its bool.
        future: asyncio.Future = self._loop.create_future()

        def _do_confirm():
            try:
                ok = self._confirm_callback(name, args)
            except Exception:
                ok = False
            self._loop.call_soon_threadsafe(future.set_result, bool(ok))

        QtCore.QTimer.singleShot(0, _do_confirm)
        return await future


# ── Dock widget ──────────────────────────────────────────────────────────────

class ClaudeDock(QtWidgets.QDockWidget):
    """Chat panel docked into FilteredMainWindow.

    Emits `tools_changed_annotations(touched_current: bool)` after any turn
    that wrote or deleted annotations, so the host window can refresh
    file-list markers, the class filter and the canvas."""

    tools_changed_annotations = pyqtSignal(bool)

    SYSTEM_PROMPT = (
        "You are a labeling assistant embedded in the VisionForge LabelMe GUI. "
        "You operate on a single VisionForge project — the project_id is bound "
        "from the environment and is NOT a parameter you supply. Prefer "
        "calling tools to gather facts and make changes; do not invent "
        "filenames or labels. For bulk destructive operations, run with "
        "dry_run=true first and show the user the counts before re-running "
        "without dry_run. Keep replies terse."
    )

    def __init__(self, parent: QtWidgets.QMainWindow,
                 current_image_getter: Callable[[], str]):
        super().__init__("Claude", parent)
        self.setObjectName("VisionForgeClaudeDock")
        self.setAllowedAreas(Qt.RightDockWidgetArea | Qt.LeftDockWidgetArea)

        self._current_image_getter = current_image_getter
        self._project_id_str = os.environ.get("VISIONFORGE_PROJECT_ID", "")
        self._worker: _ClaudeAgentWorker | None = None

        self._build_ui()
        self._refresh_enabled_state()

        # Ensure the worker shuts down cleanly when the host app quits — if we
        # let Python tear down while the asyncio loop + `claude` subprocess are
        # still live, PyQt5 frequently crashes on exit instead of closing.
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._shutdown_worker)

    # ── UI ───────────────────────────────────────────────────────────────────
    def _build_ui(self) -> None:
        body = QtWidgets.QWidget(self)
        v = QtWidgets.QVBoxLayout(body)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(4)

        self._status = QtWidgets.QLabel("")
        self._status.setStyleSheet("color:#94a3b8;font-size:11px")
        v.addWidget(self._status)

        self._log = QtWidgets.QTextBrowser()
        self._log.setOpenExternalLinks(True)
        self._log.setStyleSheet(
            "QTextBrowser{background:#0f172a;color:#e2e8f0;"
            "border:1px solid #334155;font-size:12px;padding:4px}"
        )
        v.addWidget(self._log, 1)

        row = QtWidgets.QHBoxLayout()
        row.setSpacing(4)
        self._input = QtWidgets.QLineEdit()
        self._input.setPlaceholderText("Ask Claude…  (e.g. autolabel new images)")
        self._input.returnPressed.connect(self._on_send)
        row.addWidget(self._input, 1)

        self._send_btn = QtWidgets.QPushButton("Send")
        self._send_btn.clicked.connect(self._on_send)
        row.addWidget(self._send_btn)

        self._stop_btn = QtWidgets.QPushButton("■")
        self._stop_btn.setToolTip("End conversation / reset")
        self._stop_btn.setFixedWidth(28)
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._on_clear)
        row.addWidget(self._stop_btn)

        v.addLayout(row)
        self.setWidget(body)

    def _refresh_enabled_state(self) -> None:
        if not self._project_id_str:
            self._set_disabled("VISIONFORGE_PROJECT_ID not set — launch LabelMe from VisionForge.")
            return
        try:
            import claude_agent_sdk  # noqa: F401
        except ImportError:
            self._set_disabled("claude-agent-sdk missing. Run:  .venv\\Scripts\\pip install claude-agent-sdk")
            return
        if not shutil.which("claude"):
            self._set_disabled(
                "Claude Code CLI not found on PATH. Install:  "
                "npm i -g @anthropic-ai/claude-code  — then re-launch LabelMe."
            )
            return
        self._status.setText(
            f"Claude ({CLAUDE_MODEL}) — project {self._project_id_str} — using Claude Code subscription"
        )
        self._status.setStyleSheet("color:#86efac;font-size:11px")
        self._input.setEnabled(True)
        self._send_btn.setEnabled(True)

    def _set_disabled(self, msg: str) -> None:
        self._status.setText("⚠ " + msg)
        self._status.setStyleSheet("color:#f59e0b;font-size:11px")
        self._input.setEnabled(False)
        self._send_btn.setEnabled(False)

    # ── Actions ──────────────────────────────────────────────────────────────
    def _ensure_worker(self) -> _ClaudeAgentWorker | None:
        if self._worker is not None and self._worker.isRunning():
            return self._worker
        worker = _ClaudeAgentWorker(
            system_prompt=self.SYSTEM_PROMPT,
            confirm_callback=self._show_confirm_dialog,
        )
        worker.text_chunk.connect(self._on_text)
        worker.tool_call.connect(self._on_tool_call)
        worker.tool_result.connect(self._on_tool_result)
        worker.turn_finished.connect(self._on_turn_finished)
        worker.files_touched.connect(self._on_files_touched)
        worker.error.connect(self._on_error)
        worker.start()
        self._worker = worker
        return worker

    def _on_send(self) -> None:
        text = self._input.text().strip()
        if not text or not self._input.isEnabled():
            return

        worker = self._ensure_worker()
        if worker is None:
            return

        self._input.clear()
        self._append("user", self._escape(text))

        current_img = self._current_image_getter() or ""
        prompt = text
        if current_img:
            prompt = (
                f"[Current image opened in LabelMe: {os.path.basename(current_img)}]\n\n"
                + text
            )

        self._send_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        # Wait briefly for the worker's asyncio loop to come up so the prompt
        # isn't dropped on the first message (worker.start() returns before
        # the loop is ready).
        if not worker.wait_ready(timeout=5.0):
            self._append("error", "Claude worker did not become ready in time.")
            self._send_btn.setEnabled(True)
            self._stop_btn.setEnabled(False)
            return
        if not worker.submit(prompt):
            self._send_btn.setEnabled(True)
        else:
            self._append("tool", "<i>thinking…</i>")

    def _on_clear(self) -> None:
        # End the SDK session (history reset) and clear log. New send spawns
        # a fresh worker on demand.
        self._shutdown_worker()
        self._log.clear()
        self._send_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._refresh_enabled_state()

    # ── Signal slots ─────────────────────────────────────────────────────────
    def _on_text(self, text: str) -> None:
        self._append("assistant", self._escape(text).replace("\n", "<br>"))

    def _on_tool_call(self, name: str, args: dict) -> None:
        args_str = json.dumps(args, indent=2, ensure_ascii=False)
        self._append(
            "tool",
            f"<b>{self._escape(name)}</b>"
            f"<pre style='margin:2px 0;color:#fde68a;font-size:11px'>"
            f"{self._escape(args_str)}</pre>",
        )

    def _on_tool_result(self, name: str, summary: str) -> None:
        prefix = f"↳ {self._escape(name)} → " if name else "↳ "
        self._append(
            "tool",
            f"{prefix}<span style='color:#bef264'>{self._escape(summary)}</span>",
        )

    def _on_turn_finished(self) -> None:
        self._send_btn.setEnabled(self._input.isEnabled())
        self._stop_btn.setEnabled(self._worker is not None)

    def _on_files_touched(self, files: list) -> None:
        current = os.path.basename(self._current_image_getter() or "")
        touched_current = bool(current) and any(
            os.path.basename(f) == current for f in files
        )
        self.tools_changed_annotations.emit(touched_current)

    def _on_error(self, msg: str) -> None:
        self._append("error", self._escape(msg).replace("\n", "<br>"))
        self._send_btn.setEnabled(self._input.isEnabled())

    # ── Confirm bridge (called from worker thread via singleShot) ────────────
    def _show_confirm_dialog(self, name: str, args: dict) -> bool:
        try:
            args_pretty = json.dumps(args, indent=2, ensure_ascii=False)
        except Exception:
            args_pretty = repr(args)
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Confirm destructive operation")
        box.setIcon(QtWidgets.QMessageBox.Warning)
        box.setText(f"Claude wants to run <b>{self._escape(name)}</b>.")
        box.setInformativeText(
            "This will modify or delete annotations.\n\nArguments:\n" + args_pretty
        )
        box.setStandardButtons(QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
        box.setDefaultButton(QtWidgets.QMessageBox.No)
        return box.exec_() == QtWidgets.QMessageBox.Yes

    # ── Helpers ──────────────────────────────────────────────────────────────
    def _append(self, role: str, html: str) -> None:
        color = {"user": "#7dd3fc", "assistant": "#e2e8f0",
                 "tool": "#fbbf24", "error": "#f87171"}.get(role, "#e2e8f0")
        prefix = {"user": "👤", "assistant": "🤖",
                  "tool": "🔧", "error": "✗"}.get(role, "•")
        self._log.append(
            f'<div style="margin:4px 0"><span style="color:{color};font-weight:600">'
            f'{prefix} {role}</span><br>{html}</div>'
        )

    @staticmethod
    def _escape(text: str) -> str:
        return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))

    def _shutdown_worker(self) -> None:
        """Quit the asyncio worker cleanly. Idempotent — safe to call twice."""
        w = self._worker
        if w is None:
            return
        self._worker = None
        try:
            w.shutdown()
        except Exception as exc:
            _log(f"shutdown_worker.shutdown: {exc}")
        try:
            # Give the SDK time to terminate the `claude` subprocess and drain
            # its pipes. If it doesn't exit, we'd rather let Qt kill it forcibly
            # than hang the whole GUI.
            if not w.wait(5000):
                _log("worker did not exit within 5s — abandoning")
        except Exception as exc:
            _log(f"shutdown_worker.wait: {exc}")

    def closeEvent(self, ev) -> None:
        self._shutdown_worker()
        super().closeEvent(ev)
