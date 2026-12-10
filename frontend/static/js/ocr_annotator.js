/**
 * VisionForge OCR Annotator — PPOCRLabel-style quad + transcription labeling.
 *
 * Deliberately separate from annotator.js rather than a mode inside it. That file
 * assumes two tools, create-or-delete-only shapes, a fixed zoom, and a shapes panel
 * of tags; OCR needs 4-point quads with draggable corners, a text input per shape,
 * and real zoom/pan. Bolting those on would have meant an `if (ocr)` in nearly every
 * function of a working file. Detection labeling is untouched by anything here.
 *
 * On disk a quad is just a 4-point LabelMe polygon carrying two extra keys:
 *
 *   {label:"text", shape_type:"polygon", points:[[x,y] x4],
 *    transcription:"SAILOR SP3520", difficult:false, description:"SAILOR SP3520"}
 *
 * The save endpoint takes `payload: Any` and json.dumps it verbatim, so no backend
 * annotation change was needed. `description` mirrors the text into a real LabelMe
 * field so desktop LabelMe can still display it.
 *
 * Points are always stored in IMAGE-pixel coordinates; canvas space exists only at
 * draw and hit-test time.
 */
const OcrAnnotator = (() => {
  let _canvas, _ctx, _img = new Image();
  let _scale = 1, _offX = 0, _offY = 0, _fitScale = 1;
  let _shapes = [];              // {label, shape_type, points[4], transcription, difficult}
  let _tool = 'quad';            // 'quad' (drag a box) | 'poly4' (click 4 corners)
  let _allImages = [], _images = [], _imgIdx = 0, _projectId = null, _dirty = false;
  let _selectedIdx = -1;
  let _selected = new Set();      // shape indices ticked for bulk delete (separate from _selectedIdx)

  // Interaction state. Exactly one of these is active at a time.
  let _mode = null;              // 'draw' | 'vertex' | 'move' | 'pan'
  let _dragStart = null, _mousePos = null;
  let _vertex = null;            // [shapeIdx, vertexIdx] while dragging a corner
  let _moveOrigin = null;        // {pts, at} while dragging a whole box
  let _moved = false;            // did a 'move' actually drag, or was it a click-to-select?
  let _panOrigin = null;
  let _pendingPts = [];          // corners collected so far in poly4 mode
  let _spaceHeld = false;
  let _saveTimer = null;
  // Clipboard survives image changes on purpose: copy on one image, paste on the next.
  let _clipboard = [];           // copied box snapshots (Ctrl+C / Ctrl+V)
  let _clipboardSrc = null;      // {imageId, w, h} the copy came from — drives paste()
  // Transcription-only clipboard: copy the TEXT of selected boxes, paste onto another
  // image's box at the SAME index (box 1 → box 1). Survives image changes.
  let _textClip = [];            // [{idx, text}]
  let _batchRunning = false, _batchCancel = false;   // batch auto-label

  const ACCENT = '#38bdf8';
  const HANDLE_HIT_PX = 8;       // corner grab radius, in canvas px (zoom-independent)

  // ── Coordinates ─────────────────────────────────────────────────────────────
  const toImg = (cx, cy) => [(cx - _offX) / _scale, (cy - _offY) / _scale];
  const toCvs = (ix, iy) => [ix * _scale + _offX, iy * _scale + _offY];
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const imgClamp = (ix, iy) => [
    clamp(ix, 0, _img.naturalWidth  || 1e6),
    clamp(iy, 0, _img.naturalHeight || 1e6),
  ];
  const evPos = (e) => {
    const r = _canvas.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };

  function _fit() {
    if (!_img.naturalWidth) return;
    const cw = _canvas.width, ch = _canvas.height;
    _scale = _fitScale = Math.min(cw / _img.naturalWidth, ch / _img.naturalHeight) * 0.97;
    _offX = (cw - _img.naturalWidth  * _scale) / 2;
    _offY = (ch - _img.naturalHeight * _scale) / 2;
    _updateZoomLabel();
  }

  function _updateZoomLabel() {
    const el = document.getElementById('ocr-zoom-label');
    if (el) el.textContent = `${Math.round((_scale / (_fitScale || 1)) * 100)}%`;
  }

  // ── Geometry ────────────────────────────────────────────────────────────────

  /** Rectangle corners in TL,TR,BR,BL order — the order PaddleOCR expects. */
  function _rectToQuad(p1, p2) {
    const x1 = Math.min(p1[0], p2[0]), x2 = Math.max(p1[0], p2[0]);
    const y1 = Math.min(p1[1], p2[1]), y2 = Math.max(p1[1], p2[1]);
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
  }

  function _pointInPoly(px, py, pts) {
    let inside = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const [xi, yi] = pts[i], [xj, yj] = pts[j];
      if (((yi > py) !== (yj > py)) &&
          (px < ((xj - xi) * (py - yi)) / ((yj - yi) || 1e-9) + xi)) inside = !inside;
    }
    return inside;
  }

  /** Nearest corner within the grab radius, searched topmost-first. */
  function _hitVertex(cx, cy) {
    for (let i = _shapes.length - 1; i >= 0; i--) {
      const pts = _shapes[i].points;
      for (let v = 0; v < pts.length; v++) {
        const [hx, hy] = toCvs(pts[v][0], pts[v][1]);
        if (Math.hypot(hx - cx, hy - cy) <= HANDLE_HIT_PX) return [i, v];
      }
    }
    return null;
  }

  function _hitShape(ix, iy) {
    for (let i = _shapes.length - 1; i >= 0; i--) {
      if (_pointInPoly(ix, iy, _shapes[i].points)) return i;
    }
    return -1;
  }

  // ── Render ──────────────────────────────────────────────────────────────────
  function _render() {
    if (!_canvas) return;
    _ctx.clearRect(0, 0, _canvas.width, _canvas.height);
    _ctx.fillStyle = '#16213e';
    _ctx.fillRect(0, 0, _canvas.width, _canvas.height);

    if (_img.naturalWidth) {
      _ctx.drawImage(_img, _offX, _offY,
                     _img.naturalWidth * _scale, _img.naturalHeight * _scale);
    }

    _shapes.forEach((s, i) => {
      const sel = i === _selectedIdx;
      // Red flags a box with no text: it will be silently dropped at convert time,
      // so it has to be visible now rather than discovered in the crop browser.
      const empty = !(s.transcription || '').trim();
      const col = s.difficult ? '#f59e0b' : (empty ? '#ef4444' : '#4ECDC4');

      _ctx.save();
      _ctx.strokeStyle = sel ? '#fff' : col;
      _ctx.lineWidth = sel ? 2.5 : 1.5;
      _ctx.fillStyle = col + '22';
      _ctx.beginPath();
      s.points.forEach(([x, y], k) => {
        const [cx, cy] = toCvs(x, y);
        k === 0 ? _ctx.moveTo(cx, cy) : _ctx.lineTo(cx, cy);
      });
      _ctx.closePath();
      _ctx.fill();
      _ctx.stroke();

      // Index badge at the first corner, so canvas boxes map to panel rows.
      const [bx, by] = toCvs(s.points[0][0], s.points[0][1]);
      _ctx.fillStyle = col;
      _ctx.fillRect(bx, by - 13, 15, 13);
      _ctx.fillStyle = '#11131a';
      _ctx.font = 'bold 10px monospace';
      _ctx.fillText(String(i + 1), bx + 3, by - 3);

      // Corner handles, on the selected shape only — 4 handles per box on a dense
      // page would otherwise bury the image.
      if (sel) {
        s.points.forEach(([x, y]) => {
          const [hx, hy] = toCvs(x, y);
          _ctx.fillStyle = '#fff';
          _ctx.strokeStyle = ACCENT;
          _ctx.lineWidth = 1.5;
          _ctx.beginPath();
          _ctx.rect(hx - 4, hy - 4, 8, 8);
          _ctx.fill();
          _ctx.stroke();
        });
      }
      _ctx.restore();
    });

    // In-progress drag rectangle
    if (_mode === 'draw' && _dragStart && _mousePos) {
      const q = _rectToQuad(_dragStart, _mousePos);
      _ctx.save();
      _ctx.strokeStyle = ACCENT;
      _ctx.lineWidth = 1.5;
      _ctx.setLineDash([5, 4]);
      _ctx.beginPath();
      q.forEach(([x, y], k) => {
        const [cx, cy] = toCvs(x, y);
        k === 0 ? _ctx.moveTo(cx, cy) : _ctx.lineTo(cx, cy);
      });
      _ctx.closePath();
      _ctx.stroke();
      _ctx.restore();
    }

    // In-progress 4-point quad
    if (_pendingPts.length) {
      _ctx.save();
      _ctx.strokeStyle = ACCENT;
      _ctx.fillStyle = ACCENT;
      _ctx.lineWidth = 1.5;
      _ctx.setLineDash([5, 4]);
      _ctx.beginPath();
      _pendingPts.forEach(([x, y], k) => {
        const [cx, cy] = toCvs(x, y);
        k === 0 ? _ctx.moveTo(cx, cy) : _ctx.lineTo(cx, cy);
      });
      if (_mousePos) {
        const [mx, my] = toCvs(_mousePos[0], _mousePos[1]);
        _ctx.lineTo(mx, my);
      }
      _ctx.stroke();
      _pendingPts.forEach(([x, y]) => {
        const [cx, cy] = toCvs(x, y);
        _ctx.beginPath();
        _ctx.arc(cx, cy, 3, 0, Math.PI * 2);
        _ctx.fill();
      });
      _ctx.restore();
    }
  }

  // ── Mouse ───────────────────────────────────────────────────────────────────
  function _onMouseDown(e) {
    const [cx, cy] = evPos(e);
    const [ix, iy] = toImg(cx, cy);

    // Pan: space-drag or middle button.
    if (_spaceHeld || e.button === 1) {
      _mode = 'pan';
      _panOrigin = { cx, cy, offX: _offX, offY: _offY };
      e.preventDefault();
      return;
    }
    if (e.button !== 0) return;

    const v = _hitVertex(cx, cy);
    if (v) {
      _mode = 'vertex';
      _vertex = v;
      _selectedIdx = v[0];
      _highlightRows();       // in place: don't destroy a transcription being typed
      _render();
      return;
    }

    const hit = _hitShape(ix, iy);
    if (hit >= 0) {
      _mode = 'move';
      _moved = false;
      _selectedIdx = hit;
      _moveOrigin = { pts: _shapes[hit].points.map(p => [...p]), at: [ix, iy] };
      _highlightRows();
      _render();
      return;
    }

    if (_tool === 'quad') {
      _mode = 'draw';
      _dragStart = imgClamp(ix, iy);
      _mousePos = _dragStart;
      _selectedIdx = -1;
    }
  }

  function _onMouseMove(e) {
    const [cx, cy] = evPos(e);
    const [ix, iy] = toImg(cx, cy);
    _mousePos = imgClamp(ix, iy);

    if (_mode === 'pan' && _panOrigin) {
      _offX = _panOrigin.offX + (cx - _panOrigin.cx);
      _offY = _panOrigin.offY + (cy - _panOrigin.cy);
      _render();
      return;
    }
    if (_mode === 'vertex' && _vertex) {
      const [si, vi] = _vertex;
      _shapes[si].points[vi] = _mousePos;
      _dirty = true;
      _render();
      return;
    }
    if (_mode === 'move' && _moveOrigin) {
      const dx = ix - _moveOrigin.at[0], dy = iy - _moveOrigin.at[1];
      if (Math.abs(dx) > 2 / _scale || Math.abs(dy) > 2 / _scale) _moved = true;
      _shapes[_selectedIdx].points =
        _moveOrigin.pts.map(([x, y]) => imgClamp(x + dx, y + dy));
      _dirty = true;
      _render();
      return;
    }
    if (_mode === 'draw' || _pendingPts.length) _render();
    else {
      // Cursor feedback: corners are grabbable, box interiors are movable.
      _canvas.style.cursor = _hitVertex(cx, cy) ? 'grab'
                           : (_hitShape(ix, iy) >= 0 ? 'move'
                           : (_tool === 'poly4' ? 'cell' : 'crosshair'));
    }
  }

  function _onMouseUp(e) {
    if (_mode === 'pan') { _mode = null; _panOrigin = null; return; }

    if (_mode === 'vertex' || _mode === 'move') {
      const wasClick = _mode === 'move' && !_moved;   // pressed a box without dragging it
      _mode = null; _vertex = null; _moveOrigin = null;
      _render();
      if (wasClick) _selectShape(_selectedIdx, true);  // → focus its transcription for editing
      else save();
      return;
    }

    if (_mode === 'draw' && _dragStart && _mousePos) {
      _mode = null;
      const [x1, y1] = _dragStart, [x2, y2] = _mousePos;
      _dragStart = null;
      // Reject accidental click-drags. Threshold is in image px, scaled by zoom so it
      // stays a constant on-screen distance.
      if (Math.abs(x2 - x1) < 4 / _scale || Math.abs(y2 - y1) < 4 / _scale) {
        _render();
        return;
      }
      _addShape(_rectToQuad([x1, y1], [x2, y2]));
    }
  }

  function _onClick(e) {
    if (_tool !== 'poly4' || _mode) return;
    const [cx, cy] = evPos(e);
    // Ignore clicks that landed on an existing shape — those select, not draw.
    if (_hitVertex(cx, cy) || _hitShape(...toImg(cx, cy)) >= 0) return;

    _pendingPts.push(imgClamp(...toImg(cx, cy)));
    if (_pendingPts.length === 4) {
      const pts = _pendingPts;
      _pendingPts = [];
      _addShape(pts);
    } else {
      _render();
    }
  }

  function _onWheel(e) {
    e.preventDefault();
    const [cx, cy] = evPos(e);
    const [ix, iy] = toImg(cx, cy);      // image point under the cursor
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    _scale = clamp(_scale * factor, _fitScale * 0.2, _fitScale * 40);
    // Keep that same image point under the cursor after the zoom.
    _offX = cx - ix * _scale;
    _offY = cy - iy * _scale;
    _updateZoomLabel();
    _render();
  }

  function _addShape(points) {
    _shapes.push({
      label: 'text',
      shape_type: 'polygon',
      points,
      transcription: '',
      difficult: false,
    });
    _selectedIdx = _shapes.length - 1;
    _dirty = true;
    _updateShapesList();
    _render();
    _focusTx(_selectedIdx);   // straight into typing — the whole point of the tool
  }

  function _focusTx(i) {
    const el = document.getElementById(`ocr-tx-${i}`);
    if (el) { el.focus(); el.select(); }
  }

  // ── Transcription panel ─────────────────────────────────────────────────────
  function _updateShapesList() {
    const el = document.getElementById('ocr-shapes-list');
    if (!el) return;
    if (!_shapes.length) {
      _selected.clear();
      el.innerHTML = `<div style="padding:14px;font-size:11px;color:rgba(255,255,255,0.3);text-align:center">
                        No boxes yet.<br>Drag around some text.
                      </div>`;
      return;
    }

    // Selection toolbar: pick many rows, delete them in one go. The per-row is for
    // selection; "difficult" moved to its own toggle so the two never get confused.
    const nSel = _selected.size;
    const allOn = nSel === _shapes.length && nSel > 0;
    const toolbar = `
      <div style="display:flex;align-items:center;flex-wrap:wrap;gap:6px;padding:4px 6px;margin-bottom:5px;
                  border-bottom:1px solid rgba(255,255,255,0.08);position:sticky;top:0;background:#11131a;z-index:2">
        <label style="display:flex;align-items:center;gap:5px;font-size:11px;cursor:pointer;color:rgba(255,255,255,0.6)">
          <input type="checkbox" ${allOn ? 'checked' : ''}
                 onchange="OcrAnnotator._toggleSelectAll(this.checked)" style="cursor:pointer">
          Select all
        </label>
        <div style="flex:1"></div>
        <button onclick="OcrAnnotator.copy()" ${_shapes.length ? '' : 'disabled'}
                title="Copy selected boxes (or all if none selected) — then move to another image and Paste"
                style="background:rgba(255,255,255,0.06);border:1px solid rgba(255,255,255,0.12);
                       color:${_shapes.length ? 'rgba(255,255,255,0.75)' : 'rgba(255,255,255,0.3)'};
                       padding:3px 8px;border-radius:4px;cursor:${_shapes.length ? 'pointer' : 'default'};font-size:11px">
          ⧉ Copy${nSel ? ` (${nSel})` : ''}
        </button>
        <button onclick="OcrAnnotator.paste()" ${_clipboard.length ? '' : 'disabled'}
                title="Paste copied boxes onto THIS image (same spot on the part, auto-scaled)"
                style="background:${_clipboard.length ? 'rgba(56,189,248,0.18)' : 'rgba(255,255,255,0.05)'};
                       border:1px solid ${_clipboard.length ? 'rgba(56,189,248,0.4)' : 'rgba(255,255,255,0.1)'};
                       color:${_clipboard.length ? '#38bdf8' : 'rgba(255,255,255,0.3)'};
                       padding:3px 8px;border-radius:4px;cursor:${_clipboard.length ? 'pointer' : 'default'};font-size:11px">
          Paste${_clipboard.length ? ` (${_clipboard.length})` : ''}
        </button>
        <button onclick="OcrAnnotator.pasteToAllRemaining()" ${_clipboard.length ? '' : 'disabled'}
                title="Apply copied boxes to EVERY still-unlabeled image at once (auto-scaled, saved)"
                style="background:${_clipboard.length ? 'rgba(56,189,248,0.12)' : 'rgba(255,255,255,0.05)'};
                       border:1px solid ${_clipboard.length ? 'rgba(56,189,248,0.35)' : 'rgba(255,255,255,0.1)'};
                       color:${_clipboard.length ? '#38bdf8' : 'rgba(255,255,255,0.3)'};
                       padding:3px 8px;border-radius:4px;cursor:${_clipboard.length ? 'pointer' : 'default'};font-size:11px">
          →All
        </button>
        <button onclick="OcrAnnotator.copyText()" ${_shapes.length ? '' : 'disabled'}
                title="Copy the TEXT of selected boxes (or all). Paste applies each to the box at the same index on another image (box 1 → box 1)."
                style="background:rgba(255,255,255,0.06);border:1px solid rgba(255,255,255,0.12);
                       color:${_shapes.length ? 'rgba(255,255,255,0.75)' : 'rgba(255,255,255,0.3)'};
                       padding:3px 8px;border-radius:4px;cursor:${_shapes.length ? 'pointer' : 'default'};font-size:11px">
          Copy Text${nSel ? ` (${nSel})` : ''}
        </button>
        <button onclick="OcrAnnotator.pasteText()" ${_textClip.length ? '' : 'disabled'}
                title="Apply copied text to THIS image's boxes by index (box 1 → box 1)"
                style="background:${_textClip.length ? 'rgba(34,197,94,0.16)' : 'rgba(255,255,255,0.05)'};
                       border:1px solid ${_textClip.length ? 'rgba(34,197,94,0.4)' : 'rgba(255,255,255,0.1)'};
                       color:${_textClip.length ? '#86efac' : 'rgba(255,255,255,0.3)'};
                       padding:3px 8px;border-radius:4px;cursor:${_textClip.length ? 'pointer' : 'default'};font-size:11px">
          Paste Text${_textClip.length ? ` (${_textClip.length})` : ''}
        </button>
        <button onclick="OcrAnnotator.pasteTextToAll()" ${_textClip.length ? '' : 'disabled'}
                title="Apply the copied text to boxes on EVERY image, matched by index (box 1 → box 1)"
                style="background:${_textClip.length ? 'rgba(34,197,94,0.12)' : 'rgba(255,255,255,0.05)'};
                       border:1px solid ${_textClip.length ? 'rgba(34,197,94,0.35)' : 'rgba(255,255,255,0.1)'};
                       color:${_textClip.length ? '#86efac' : 'rgba(255,255,255,0.3)'};
                       padding:3px 8px;border-radius:4px;cursor:${_textClip.length ? 'pointer' : 'default'};font-size:11px">
          →All
        </button>
        <button onclick="OcrAnnotator._deleteSelected()" ${nSel ? '' : 'disabled'}
                style="background:${nSel ? 'rgba(239,68,68,0.18)' : 'rgba(255,255,255,0.05)'};
                       border:1px solid ${nSel ? 'rgba(239,68,68,0.4)' : 'rgba(255,255,255,0.1)'};
                       color:${nSel ? '#f87171' : 'rgba(255,255,255,0.3)'};padding:3px 8px;border-radius:4px;
                       cursor:${nSel ? 'pointer' : 'default'};font-size:11px">
          Delete${nSel ? ` (${nSel})` : ''}
        </button>
      </div>`;

    const rows = _shapes.map((s, i) => {
      const empty = !(s.transcription || '').trim();
      const checked = _selected.has(i);
      return `
      <div class="ocr-row" id="ocr-row-${i}"
           style="display:flex;align-items:center;gap:5px;padding:5px 6px;border-radius:4px;margin-bottom:3px;
                  background:${i === _selectedIdx ? 'rgba(56,189,248,0.18)'
                              : checked ? 'rgba(239,68,68,0.10)' : 'rgba(255,255,255,0.04)'}">
        <input type="checkbox" ${checked ? 'checked' : ''}
               title="Select for deletion"
               onchange="OcrAnnotator._toggleSelect(${i}, this.checked)"
               style="cursor:pointer;flex-shrink:0">
        <div style="font-size:10px;color:rgba(255,255,255,0.4);width:14px;flex-shrink:0;text-align:right;cursor:pointer"
             title="Highlight this box on the canvas"
             onclick="OcrAnnotator._selectShape(${i}, true)">${i + 1}</div>
        <input id="ocr-tx-${i}" class="ocr-tx ${empty ? 'empty' : ''}"
               value="${_escAttr(s.transcription || '')}"
               placeholder="text…"
               oninput="OcrAnnotator._setText(${i}, this.value)"
               onfocus="OcrAnnotator._selectShape(${i})">
        <button title="Duplicate this box on THIS image (to copy onto another image, use ⧉ Copy above)"
                onclick="event.stopPropagation();OcrAnnotator._duplicateShape(${i})"
                style="background:none;border:none;cursor:pointer;font-size:12px;padding:0 2px;line-height:1;
                       flex-shrink:0;color:rgba(255,255,255,0.4)">⧉</button>
        <button title="Mark difficult / illegible (excluded from training)"
                onclick="event.stopPropagation();OcrAnnotator._setDifficult(${i}, ${!s.difficult})"
                style="background:none;border:none;cursor:pointer;font-size:12px;padding:0 2px;line-height:1;
                       flex-shrink:0;opacity:${s.difficult ? '1' : '0.3'}">D</button>
        <button onclick="event.stopPropagation();OcrAnnotator._deleteShape(${i})"
                style="background:none;border:none;color:rgba(255,255,255,0.35);cursor:pointer;
                       font-size:11px;padding:0 2px;line-height:1;flex-shrink:0">&times;</button>
      </div>`;
    }).join('');

    el.innerHTML = toolbar + rows;
  }

  const _escAttr = (s) => String(s)
    .replace(/&/g, '&amp;').replace(/"/g, '&quot;')
    .replace(/</g, '&lt;').replace(/>/g, '&gt;');

  function _setText(i, val) {
    if (!_shapes[i]) return;
    _shapes[i].transcription = val;
    _dirty = true;
    const input = document.getElementById(`ocr-tx-${i}`);
    if (input) input.classList.toggle('empty', !val.trim());
    _render();          // recolour the box as it stops being empty
    _debouncedSave();   // typing shouldn't POST on every keystroke
  }

  function _setDifficult(i, val) {
    if (!_shapes[i]) return;
    _shapes[i].difficult = val;
    _dirty = true;
    _render();
    _debouncedSave();
  }

  function _debouncedSave() {
    clearTimeout(_saveTimer);
    _saveTimer = setTimeout(() => save(), 600);
  }

  /** Re-tint the row backgrounds in place. Deliberately NOT a full innerHTML rebuild:
   *  selecting a row must not destroy the <input> you are typing in (that was the
   *  "can't edit the text" bug — clicking an input fired onfocus → rebuild → lost focus). */
  function _highlightRows() {
    _shapes.forEach((s, i) => {
      const row = document.getElementById(`ocr-row-${i}`);
      if (!row) return;
      row.style.background = i === _selectedIdx ? 'rgba(56,189,248,0.18)'
        : _selected.has(i) ? 'rgba(239,68,68,0.10)' : 'rgba(255,255,255,0.04)';
    });
  }

  function _selectShape(i, focus) {
    _selectedIdx = i;
    _highlightRows();
    _render();
    if (focus) {
      // Clicked a box on the canvas → jump to its transcription and select the text so
      // a wrong auto-label can be fixed by just typing over it.
      const input = document.getElementById(`ocr-tx-${i}`);
      if (input) { input.scrollIntoView({ block: 'nearest' }); input.focus(); input.select(); }
    }
  }

  // ── Bulk selection / delete ─────────────────────────────────────────────────
  function _toggleSelect(i, on) {
    if (on) _selected.add(i); else _selected.delete(i);
    _updateShapesList();       // toolbar count + row tint
  }

  function _toggleSelectAll(on) {
    _selected = on ? new Set(_shapes.map((_, i) => i)) : new Set();
    _updateShapesList();
  }

  function _deleteSelected() {
    if (!_selected.size) return;
    if (!confirm(`Delete ${_selected.size} box(es)?`)) return;
    // Rebuild keeping only unticked shapes — index-based splice would shift the set.
    _shapes = _shapes.filter((_, i) => !_selected.has(i));
    _selected.clear();
    _selectedIdx = -1;
    _dirty = true;
    _updateShapesList();
    _render();
    save();
  }

  function _deleteShape(i) {
    _shapes.splice(i, 1);
    _selected.clear();         // indices shift on splice — drop any pending selection
    if (_selectedIdx >= _shapes.length) _selectedIdx = _shapes.length - 1;
    _dirty = true;
    _updateShapesList();
    _render();
    save();
  }

  // ── Copy / paste ────────────────────────────────────────────────────────────
  /** Snapshot the current selection (ticked boxes, else the highlighted one) into the
   *  clipboard. Deep-copies points so a later edit of the original doesn't mutate it. */
  function copy() {
    // Ticked boxes win; else the highlighted one; else copy the whole image. The
    // last fallback matters because the common intent — "copy these boxes onto the
    // next identical part" — starts with nothing ticked, and a silent no-op there
    // is exactly what makes copy feel broken.
    const idxs = _selected.size ? [..._selected].sort((a, b) => a - b)
               : _selectedIdx >= 0 ? [_selectedIdx]
               : _shapes.map((_, i) => i);
    if (!idxs.length) { _flashSave('Nothing to copy'); return; }
    _clipboard = idxs.map(i => ({
      label: _shapes[i].label || 'text',
      transcription: _shapes[i].transcription || '',
      difficult: !!_shapes[i].difficult,
      points: _shapes[i].points.map(p => [...p]),
    }));
    // Remember WHERE it came from. Pasting onto a different image must land the boxes at
    // the same place on the part (same jig, same framing), not nudged off to one side —
    // so the source image and its size decide how paste() transforms the points.
    const rec = _images[_imgIdx];
    _clipboardSrc = rec ? {
      imageId: rec.id,
      w: _img.naturalWidth || rec.width,
      h: _img.naturalHeight || rec.height,
    } : null;
    _updateShapesList();   // refresh the toolbar's clipboard counter
    _flashSave(`⧉ ${_clipboard.length} copied`);
  }

  /** Copy the TRANSCRIPTION of the ticked boxes (or all if none ticked), keyed by box
   *  index. Pasting drops each text back onto the box at the same index on another image
   *  — box 1's text lands on box 1 there. Does not touch geometry. */
  function copyText() {
    const idxs = _selected.size ? [..._selected].sort((a, b) => a - b)
               : _shapes.map((_, i) => i);
    _textClip = idxs.map(i => ({ idx: i, text: _shapes[i].transcription || '' }));
    if (!_textClip.length) { _flashSave('No text to copy'); return; }
    _updateShapesList();
    _flashSave(`${_textClip.length} text copied`);
  }

  /** Apply copied transcriptions to THIS image's boxes by matching index. Boxes without a
   *  counterpart in the clipboard (or vice-versa) are left alone. */
  async function pasteText() {
    if (!_textClip.length) return;
    let applied = 0;
    _textClip.forEach(({ idx, text }) => {
      if (_shapes[idx]) { _shapes[idx].transcription = text; applied++; }
    });
    if (!applied) { _flashSave('No matching box'); return; }
    _dirty = true;
    _updateShapesList();
    _render();
    await save();
    _flashSave(`${applied} text pasted`);
  }

  /** Apply the copied transcriptions to boxes on EVERY image in the project, matched by
   *  index. Reads each image's boxes, fills text where an index lines up, writes it back.
   *  Images with no box at a copied index are skipped. */
  async function pasteTextToAll() {
    if (!_textClip.length) return;
    if (!confirm(`Apply the copied text to boxes on ALL ${_images.length} image(s), matched by box index (box 1 → box 1)?\n`
               + `Text on matching boxes is overwritten; geometry is untouched.`)) return;
    if (_dirty) await save();

    let done = 0, skipped = 0, failed = 0;
    for (const rec of _images) {
      let ann;
      try { ann = await API.get(`/api/annotations/load/${rec.id}`); } catch (e) { failed++; continue; }
      const quads = (ann.shapes || []).filter(s => Array.isArray(s.points) && s.points.length === 4);
      if (!quads.length) { skipped++; continue; }
      let applied = 0;
      _textClip.forEach(({ idx, text }) => {
        if (quads[idx]) { quads[idx].transcription = text; quads[idx].description = text; applied++; }
      });
      if (!applied) { skipped++; continue; }
      const payload = {
        version: '5.0.0', flags: {},
        shapes: quads.map(s => ({
          label: s.label || 'text',
          points: s.points,
          group_id: null, shape_type: 'polygon', flags: {},
          transcription: s.transcription || '',
          difficult: !!s.difficult,
          description: s.transcription || '',
        })),
        imagePath: rec.filename, imageData: null,
        imageHeight: rec.height, imageWidth: rec.width,
      };
      try { await API.post(`/api/annotations/save/${rec.id}`, payload); done++; }
      catch (e) { failed++; }
    }
    await _loadImage(_imgIdx);   // reflect changes on the current image
    alert(`Text applied to ${done} image(s). Skipped ${skipped} (no matching box)${failed ? `, ${failed} failed` : ''}.`);
  }

  /** Duplicate one box directly (the row's ⧉ button), leaving the clipboard untouched. */
  function _duplicateShape(i) {
    if (!_shapes[i]) return;
    const off = 18;
    _shapes.push({
      label: _shapes[i].label || 'text',
      shape_type: 'polygon',
      transcription: _shapes[i].transcription || '',
      difficult: !!_shapes[i].difficult,
      points: _shapes[i].points.map(([x, y]) => imgClamp(x + off, y + off)),
    });
    _selectedIdx = _shapes.length - 1;
    _selected.clear();
    _dirty = true;
    _updateShapesList();
    _render();
    save();
  }

  /** Paste the clipboard.
   *
   *  Onto a DIFFERENT image: the boxes land at the same place on the part, because that
   *  is the whole point — the same jig photographed again. Nudging them would mean
   *  re-dragging every one. (Sizes are scaled if the target image differs.)
   *
   *  Onto the SAME image: nudge down-right and cascade, or the copy would sit exactly on
   *  top of the original and look like nothing happened.
   */
  async function paste() {
    if (!_clipboard.length) return;
    const rec = _images[_imgIdx];
    if (!rec) return;

    const sameImage = _clipboardSrc && _clipboardSrc.imageId === rec.id;
    const off = sameImage ? 18 : 0;

    // Different image, different resolution → keep the boxes on the same features.
    let sx = 1, sy = 1;
    if (!sameImage && _clipboardSrc) {
      const tw = _img.naturalWidth || rec.width;
      const th = _img.naturalHeight || rec.height;
      if (_clipboardSrc.w && _clipboardSrc.h && tw && th) {
        sx = tw / _clipboardSrc.w;
        sy = th / _clipboardSrc.h;
      }
    }

    const start = _shapes.length;
    _clipboard.forEach(c => {
      _shapes.push({
        label: c.label,
        shape_type: 'polygon',
        transcription: c.transcription,
        difficult: c.difficult,
        points: c.points.map(([x, y]) => imgClamp(x * sx + off, y * sy + off)),
      });
    });

    // Only cascade within one image. Pasting the same clipboard onto image after image
    // must put the boxes in the same spot each time, so leave it untouched there.
    if (sameImage) {
      _clipboard = _clipboard.map(c => ({
        ...c, points: c.points.map(([x, y]) => [x + off, y + off]),
      }));
    }

    const n = _clipboard.length;
    _selected = new Set(_clipboard.map((_, k) => start + k));
    _selectedIdx = _shapes.length - 1;
    _dirty = true;
    _updateShapesList();
    _render();
    await save();                       // save() flashes "Saved" — replace it after
    _flashSave(`${n} pasted`);
  }

  /** Apply the clipboard to every still-unlabeled image in one pass — the payoff for a
   *  jig where the same parts sit in the same place shot after shot. Only touches images
   *  with no shapes yet, so real labelling is never clobbered. Each target is scaled from
   *  the source resolution and saved straight to disk without navigating to it. */
  async function pasteToAllRemaining() {
    if (!_clipboard.length) { _flashSave('Nothing copied'); return; }
    const targets = _images.filter(r => !r.annotated);
    if (!targets.length) { alert('No unlabeled images left to fill.'); return; }
    if (!confirm(`Apply ${_clipboard.length} box(es) to ${targets.length} unlabeled image(s)?\n`
               + `Already-labelled images are left untouched.`)) return;

    const srcW = _clipboardSrc?.w, srcH = _clipboardSrc?.h;
    let done = 0, failed = 0;
    let currentTouched = false;
    for (const rec of targets) {
      const tw = rec.width, th = rec.height;
      const sx = (srcW && tw) ? tw / srcW : 1;
      const sy = (srcH && th) ? th / srcH : 1;
      const shapes = _clipboard.map(c => ({
        label: c.label || 'text',
        points: c.points.map(([x, y]) => [
          clamp(x * sx, 0, tw), clamp(y * sy, 0, th),
        ]),
        group_id: null,
        shape_type: 'polygon',
        flags: {},
        transcription: c.transcription || '',
        difficult: !!c.difficult,
        description: c.transcription || '',
      }));
      const payload = {
        version: '5.0.0', flags: {}, shapes,
        imagePath: rec.filename, imageData: null,
        imageHeight: th, imageWidth: tw,
      };
      try {
        await API.post(`/api/annotations/save/${rec.id}`, payload);
        rec.annotated = true;
        if (rec.id === _images[_imgIdx]?.id) currentTouched = true;
        done++;
      } catch { failed++; }
    }

    _buildThumbList();
    if (currentTouched) await _loadImage(_imgIdx);   // reflect the boxes just written here
    alert(`Applied to ${done} image(s)${failed ? `, ${failed} failed` : ''}.`);
  }

  /** Paste so the first clipboard box's centre lands at image point (ix,iy) — used by
   *  "Paste here" so a copied label drops straight onto the next identical part. */
  function pasteAt(ix, iy) {
    if (!_clipboard.length) return;
    const p0 = _clipboard[0].points;
    const cx = p0.reduce((s, p) => s + p[0], 0) / 4;
    const cy = p0.reduce((s, p) => s + p[1], 0) / 4;
    const dx = ix - cx, dy = iy - cy;
    const start = _shapes.length;
    _clipboard.forEach(c => {
      _shapes.push({
        label: c.label,
        shape_type: 'polygon',
        transcription: c.transcription,
        difficult: c.difficult,
        points: c.points.map(([x, y]) => imgClamp(x + dx, y + dy)),
      });
    });
    _selected = new Set(_clipboard.map((_, k) => start + k));
    _selectedIdx = _shapes.length - 1;
    _dirty = true;
    _updateShapesList();
    _render();
    save();
  }

  // ── Canvas right-click menu ──────────────────────────────────────────────────
  function _onCanvasCtx(e) {
    e.preventDefault();
    const [cx, cy] = evPos(e);
    const [ix, iy] = toImg(cx, cy);
    const hit = _hitVertex(cx, cy) ? _hitVertex(cx, cy)[0] : _hitShape(ix, iy);
    if (hit >= 0) { _selectedIdx = hit; _highlightRows(); _render(); }

    const items = [];
    if (hit >= 0) {
      items.push(['Copy', `OcrAnnotator._ctxCopy(${hit})`]);
      items.push(['⧉ Duplicate', `OcrAnnotator._duplicateShape(${hit})`]);
    }
    if (_clipboard.length) {
      // Round the image point so the inline handler string stays clean.
      items.push([`Paste here${_clipboard.length > 1 ? ` (${_clipboard.length})` : ''}`,
                  `OcrAnnotator._ctxPasteAt(${Math.round(ix)}, ${Math.round(iy)})`]);
    }
    if (hit >= 0) items.push(['Delete', `OcrAnnotator._deleteShape(${hit})`, true]);
    if (!items.length) return;
    _showCanvasMenu(e.clientX, e.clientY, items);
  }

  function _showCanvasMenu(x, y, items) {
    let menu = document.getElementById('ocr-ctx-menu');
    if (!menu) {
      menu = document.createElement('div');
      menu.id = 'ocr-ctx-menu';
      menu.style.cssText = 'position:fixed;z-index:99999;background:var(--surface,#16213e);border:1px solid ' +
        'var(--border,#1f4068);border-radius:6px;padding:4px;min-width:150px;' +
        'box-shadow:0 8px 24px rgba(0,0,0,0.6);font-size:13px';
      document.body.appendChild(menu);
      document.addEventListener('click', () => { menu.style.display = 'none'; });
    }
    menu.innerHTML = items.map(([label, action, danger]) => `
      <button onclick="document.getElementById('ocr-ctx-menu').style.display='none';${action}"
              style="display:block;width:100%;text-align:left;padding:7px 14px;background:none;border:none;
                     color:${danger ? '#f87171' : '#eee'};cursor:pointer;border-radius:5px"
              onmouseenter="this.style.background='rgba(255,255,255,0.08)'"
              onmouseleave="this.style.background='none'">${label}</button>`).join('');
    menu.style.display = 'block';
    menu.style.left = `${Math.min(x, window.innerWidth - 170)}px`;
    menu.style.top = `${Math.min(y, window.innerHeight - items.length * 34 - 10)}px`;
  }

  // Context-menu → action bridges (copy a specific box, paste at a point).
  function _ctxCopy(i) { _selectedIdx = i; _selected.clear(); copy(); }
  function _ctxPasteAt(ix, iy) { pasteAt(ix, iy); }

  function undo() {
    if (_pendingPts.length) { _pendingPts.pop(); _render(); return; }
    if (!_shapes.length) return;
    _shapes.pop();
    _selectedIdx = Math.min(_selectedIdx, _shapes.length - 1);
    _dirty = true;
    _updateShapesList();
    _render();
    save();
  }

  // ── Keyboard ────────────────────────────────────────────────────────────────
  function _onKeyDown(e) {
    if (document.getElementById('ocr-annotator-overlay').classList.contains('hidden')) return;

    // The transcription inputs live in the same document as the shortcuts. Without
    // this guard, typing "quad" into a box would switch tools on the q, and Backspace
    // would delete the shape you are describing. Everything is swallowed while typing.
    const ae = document.activeElement;
    if (ae && (ae.tagName === 'INPUT' || ae.tagName === 'TEXTAREA' || ae.isContentEditable)) {
      if (e.key === 'Enter')  { e.preventDefault(); ae.blur(); save(); }
      if (e.key === 'Escape') { ae.blur(); }
      return;
    }

    if (e.code === 'Space') { _spaceHeld = true; _canvas.style.cursor = 'grab'; e.preventDefault(); return; }

    if (e.key === 'Escape') { _pendingPts = []; _dragStart = null; _mode = null; setTool('quad'); return; }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); return; }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') { e.preventDefault(); save(); return; }
    // Copy/paste whole boxes. Only reachable when NOT typing (the input guard above
    // returned already), so Ctrl+C/V inside a transcription field stays native text copy.
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'c') { e.preventDefault(); copy(); return; }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'v') { e.preventDefault(); paste(); return; }
    if (e.key === 'Delete' || e.key === 'Backspace') {
      if (_selected.size) { e.preventDefault(); _deleteSelected(); }
      else if (_selectedIdx >= 0) { e.preventDefault(); _deleteShape(_selectedIdx); }
      return;
    }
    if (e.key.toLowerCase() === 'q') { setTool(_tool === 'quad' ? 'poly4' : 'quad'); return; }
    if (e.key.toLowerCase() === 'd' && _selectedIdx >= 0) {
      _setDifficult(_selectedIdx, !_shapes[_selectedIdx].difficult);
      _updateShapesList();
      return;
    }
    if (e.key === '0') { _fit(); _render(); return; }
    if (e.key === 'Enter' && _selectedIdx >= 0) { e.preventDefault(); _focusTx(_selectedIdx); return; }
    if (e.key === 'ArrowRight') { next(); return; }
    if (e.key === 'ArrowLeft')  { prev(); return; }
  }

  function _onKeyUp(e) {
    if (e.code === 'Space') {
      _spaceHeld = false;
      if (_mode === 'pan') { _mode = null; _panOrigin = null; }
      _canvas.style.cursor = _tool === 'poly4' ? 'cell' : 'crosshair';
    }
  }

  function setTool(t) {
    _tool = t;
    _pendingPts = [];
    document.getElementById('ocr-tool-quad')?.classList.toggle('ann-tool-active', t === 'quad');
    document.getElementById('ocr-tool-poly4')?.classList.toggle('ann-tool-active', t === 'poly4');
    if (_canvas) _canvas.style.cursor = t === 'poly4' ? 'cell' : 'crosshair';
    const hint = document.getElementById('ocr-hint');
    if (hint) {
      hint.textContent = t === 'poly4'
        ? 'Click 4 corners (clockwise from top-left), then type the text'
        : 'Drag a box around text, then type what it says';
    }
    _render();
  }

  // ── Persistence ─────────────────────────────────────────────────────────────
  async function save() {
    clearTimeout(_saveTimer);
    if (!_images[_imgIdx]) return;
    const rec = _images[_imgIdx];
    const payload = {
      version: '5.0.0',
      flags: {},
      shapes: _shapes.map(s => ({
        label: s.label || 'text',
        points: s.points,
        group_id: null,
        shape_type: 'polygon',
        flags: {},
        transcription: s.transcription || '',
        difficult: !!s.difficult,
        description: s.transcription || '',   // mirror into a real LabelMe field
      })),
      imagePath: rec.filename,
      imageData: null,
      imageHeight: _img.naturalHeight,
      imageWidth: _img.naturalWidth,
    };
    try {
      await API.post(`/api/annotations/save/${rec.id}`, payload);
      _dirty = false;
      const wasAnnotated = rec.annotated;
      rec.annotated = _shapes.length > 0;
      if (rec.annotated !== wasAnnotated) _buildThumbList();

      _flashSave('Saved');
    } catch (e) {
      alert('Save failed: ' + e.message);
    }
  }

  let _flashTimer = null;
  function _flashSave(msg) {
    const btn = document.getElementById('ocr-save-btn');
    if (!btn) return;
    if (!btn.dataset.orig) btn.dataset.orig = btn.innerHTML;
    clearTimeout(_flashTimer);
    btn.innerHTML = msg;
    _flashTimer = setTimeout(() => { btn.innerHTML = btn.dataset.orig; }, 900);
  }

  async function _loadImage(idx) {
    if (idx < 0 || idx >= _images.length) return;
    _imgIdx = idx;
    const rec = _images[idx];

    try {
      const ann = await API.get(`/api/annotations/load/${rec.id}`);
      _shapes = (ann.shapes || [])
        // Only quads are meaningful here. A detection-shaped file (2-point rect,
        // N-point polygon) would otherwise be silently mangled into a bad crop.
        .filter(s => Array.isArray(s.points) && s.points.length === 4)
        .map(s => ({
          label: s.label || 'text',
          shape_type: 'polygon',
          points: s.points,
          // Read `description` too: it is where LabelMe desktop would have put the
          // text, and where our own mirror lands.
          transcription: s.transcription ?? s.description ?? '',
          difficult: !!s.difficult,
        }));
    } catch { _shapes = []; }

    // Clear the tick-box selection: it holds indices into the PREVIOUS image's shapes, so
    // carrying it over would delete/copy the wrong boxes here. (_clipboard is deliberately
    // NOT cleared — copying to another image is the point.)
    _selected.clear();
    _selectedIdx = -1; _pendingPts = []; _dirty = false; _mode = null;
    _updateShapesList();
    _updateCounter();

    _img = new Image();
    _img.onload = () => { _fit(); _render(); };
    // ?t=mtime busts the browser cache when the image content changes but the id stays
    // (resize / crop / rotate) — otherwise the canvas shows the stale cached pixels.
    _img.src = `/api/images/file/${rec.id}?t=${rec.mtime || 0}`;

    document.querySelectorAll('.ocr-thumb').forEach((el, i) => {
      const on = i === idx;
      el.style.outline = on ? `2px solid ${ACCENT}` : 'none';
      el.style.outlineOffset = '-2px';
      if (on) el.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    });
  }

  // ── Auto-label ──────────────────────────────────────────────────────────────
  async function autoLabel() {
    const rec = _images[_imgIdx];
    if (!rec) return;
    const btn = document.getElementById('ocr-ai-btn');
    const conf = parseFloat(document.getElementById('ocr-ai-conf')?.value || '0.5');
    const orig = btn ? btn.innerHTML : '';
    if (btn) { btn.disabled = true; btn.innerHTML = 'Reading…'; }

    try {
      const r = await API.post(`/api/ocr/auto-label/${rec.id}?min_score=${conf}`, {});
      const added = (r.shapes || []).filter(s => s.points?.length === 4);
      // Append, never replace: the user's own boxes are ground truth and the model's
      // are a suggestion.
      added.forEach(s => _shapes.push({
        label: 'text',
        shape_type: 'polygon',
        points: s.points,
        transcription: s.transcription || '',
        difficult: false,
      }));
      _dirty = true;
      _updateShapesList();
      _render();
      if (added.length) _focusTx(_shapes.length - added.length);
      await save();
      if (btn) btn.innerHTML = `${added.length} added`;
    } catch (e) {
      alert('Auto-label failed: ' + e.message);
      if (btn) btn.innerHTML = orig;
    } finally {
      setTimeout(() => {
        if (btn) { btn.disabled = false; btn.innerHTML = orig; }
      }, 1100);
    }
  }

  // ── Batch auto-label (with progress) ────────────────────────────────────────
  // Driven image-by-image from here rather than via /auto-label-batch, because that
  // endpoint only answers once it has finished — there is nothing to show a progress bar
  // with, and no way to stop it. Looping per image gives real progress, live thumbnail
  // updates, and a working Cancel. The HTTP overhead is irrelevant next to the OCR pass.
  async function batchAutoLabel(scope = 'new') {
    if (_batchRunning) return;

    const targets = scope === 'new' ? _images.filter(i => !i.annotated) : _images.slice();
    if (!targets.length) {
      alert(scope === 'new' ? 'Every image already has boxes.' : 'No images.');
      return;
    }
    if (scope === 'all') {
      const done = _images.filter(i => i.annotated).length;
      if (done && !confirm(
        `Re-label all ${targets.length} image(s)?\n\n` +
        `This OVERWRITES the ${done} image(s) that already have boxes — including any ` +
        `text you corrected by hand.\n\nUse “New” to label only the untouched ones.`
      )) return;
    }

    if (_dirty) await save();          // don't lose the current image's edits
    const conf = parseFloat(document.getElementById('ocr-ai-conf')?.value || '0.5');

    _batchRunning = true;
    _batchCancel = false;
    _setBatchUI(true);

    let labelled = 0, boxes = 0, failed = 0;
    for (let i = 0; i < targets.length; i++) {
      if (_batchCancel) break;
      const rec = targets[i];
      _showProgress(i, targets.length, rec.filename);
      try {
        const r = await API.post(`/api/ocr/auto-label/${rec.id}?min_score=${conf}`, {});
        const shapes = (r.shapes || []).filter(s => s.points?.length === 4);
        await _writeShapes(rec, shapes);
        rec.annotated = shapes.length > 0;
        labelled++;
        boxes += shapes.length;
        // Repaint this thumbnail's "has boxes" dot as we go, so progress is visible in
        // the strip too, not just the bar.
        _buildThumbList();
      } catch (e) {
        failed++;
      }
      _showProgress(i + 1, targets.length, rec.filename);
    }

    _batchRunning = false;
    _setBatchUI(false);
    _hideProgress();
    _buildThumbList();
    await _loadImage(_imgIdx);         // the current image may have just been relabelled

    alert(`${_batchCancel ? 'Cancelled.' : 'Auto-label done.'}\n\n` +
          `Images labelled: ${labelled} / ${targets.length}\n` +
          `Boxes found: ${boxes}\n` +
          (failed ? `Failed: ${failed}\n` : '') +
          `\nNow correct the text.`);
  }

  function cancelBatch() { _batchCancel = true; }

  /** Persist auto-labelled shapes for an image that is not the one on screen. */
  async function _writeShapes(rec, shapes) {
    await API.post(`/api/annotations/save/${rec.id}`, {
      version: '5.0.0',
      flags: {},
      shapes: shapes.map(s => ({
        label: 'text',
        points: s.points,
        group_id: null,
        shape_type: 'polygon',
        flags: {},
        transcription: s.transcription || '',
        difficult: false,
        description: s.transcription || '',
      })),
      imagePath: rec.filename,
      imageData: null,
      imageHeight: rec.height,
      imageWidth: rec.width,
    });
  }

  function _setBatchUI(on) {
    ['ocr-ai-btn', 'ocr-ai-new-btn', 'ocr-ai-all-btn', 'ocr-save-btn'].forEach(id => {
      const b = document.getElementById(id);
      if (b) b.disabled = on;
    });
  }

  function _showProgress(done, total, filename) {
    const bar = document.getElementById('ocr-progress');
    const fill = document.getElementById('ocr-progress-fill');
    const lab = document.getElementById('ocr-progress-label');
    const pct = document.getElementById('ocr-progress-pct');
    if (!bar) return;
    bar.classList.remove('hidden');
    const f = total ? done / total : 0;
    if (fill) fill.style.width = `${f * 100}%`;
    if (pct) pct.textContent = `${Math.round(f * 100)}%`;
    if (lab) {
      lab.textContent = `Auto-labelling ${done} / ${total}` +
        (filename ? ` — ${filename.slice(0, 26)}` : '');
    }
  }

  function _hideProgress() {
    document.getElementById('ocr-progress')?.classList.add('hidden');
  }

  // ── Navigation ──────────────────────────────────────────────────────────────
  function _updateCounter() {
    const el = document.getElementById('ocr-counter');
    const fn = document.getElementById('ocr-filename');
    if (el) el.textContent = `${_imgIdx + 1} / ${_images.length}`;
    if (fn && _images[_imgIdx]) fn.textContent = _images[_imgIdx].filename;
  }

  function _buildThumbList() {
    // Keep the "New" button's count honest as images get labelled.
    const pending = _images.filter(i => !i.annotated).length;
    const nb = document.getElementById('ocr-ai-new-btn');
    if (nb) {
      nb.innerHTML = pending ? `New (${pending})` : 'New';
      nb.style.opacity = pending ? '1' : '0.45';
    }

    const el = document.getElementById('ocr-img-list');
    if (!el) return;
    el.innerHTML = _images.map((img, i) => `
      <div class="ocr-thumb" onclick="OcrAnnotator._goToImage(${i})" title="${img.filename}"
           style="position:relative;flex-shrink:0;height:68px;margin:4px;border-radius:4px;overflow:hidden;cursor:pointer;
                  background:#1a1a2e;outline:${i === _imgIdx ? `2px solid ${ACCENT}` : 'none'};outline-offset:-2px">
        <img src="/api/images/thumb/${img.id}?t=${img.mtime || 0}" loading="lazy" decoding="async"
             style="width:100%;height:100%;object-fit:cover;opacity:0.85;display:block">
        <div style="position:absolute;bottom:0;left:0;right:0;padding:2px 4px;background:rgba(0,0,0,0.65);
                    font-size:9px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#ccc">
          ${img.filename}
        </div>
        ${img.annotated ? '<div style="position:absolute;top:3px;right:3px;width:7px;height:7px;border-radius:50%;background:#4ECDC4"></div>' : ''}
      </div>`).join('');
  }

  async function _goToImage(i) {
    if (i === _imgIdx) return;
    if (_dirty) await save();
    await _loadImage(i);
    _buildThumbList();
  }

  async function prev() { if (_imgIdx > 0) await _goToImage(_imgIdx - 1); }
  async function next() { if (_imgIdx < _images.length - 1) await _goToImage(_imgIdx + 1); }

  function _resizeCanvas() {
    const wrapper = document.getElementById('ocr-canvas-wrapper');
    if (!wrapper || !_canvas) return;
    _canvas.width = wrapper.clientWidth;
    _canvas.height = wrapper.clientHeight;
    _fit();
    _render();
  }

  // ── Lifecycle ───────────────────────────────────────────────────────────────
  async function open(projectId) {
    _projectId = projectId;
    _shapes = []; _pendingPts = []; _dirty = false;
    _selectedIdx = -1; _mode = null; _allImages = [];

    try { _allImages = await API.get(`/api/images/${projectId}`); }
    catch { _allImages = []; }
    // Alphabetical (natural: img2 before img10) so the strip reads in a predictable order.
    _allImages.sort((a, b) => a.filename.localeCompare(b.filename, undefined, { numeric: true }));
    _images = [..._allImages];

    if (!_images.length) {
      alert('No images in this project. Upload images first.');
      return;
    }

    document.getElementById('ocr-annotator-overlay').classList.remove('hidden');

    _canvas = document.getElementById('ocr-canvas');
    _ctx = _canvas.getContext('2d');
    _canvas.onmousedown = _onMouseDown;
    _canvas.onmousemove = _onMouseMove;
    _canvas.onmouseup   = _onMouseUp;
    _canvas.onclick     = _onClick;
    _canvas.onwheel     = _onWheel;
    _canvas.oncontextmenu = _onCanvasCtx;
    document.addEventListener('keydown', _onKeyDown);
    document.addEventListener('keyup', _onKeyUp);
    window.addEventListener('resize', _resizeCanvas);

    _buildThumbList();
    _resizeCanvas();
    await _loadImage(0);
    setTool('quad');
  }

  /** Delete the image on screen from the project (file + annotation + DB row). */
  async function deleteImage() {
    const rec = _images[_imgIdx];
    if (!rec) return;
    if (!confirm(`Delete "${rec.filename}"?\nThis removes the image and its annotation. Cannot be undone.`)) return;
    try {
      await API.delete(`/api/images/${rec.id}`);
    } catch (e) {
      alert('Delete failed: ' + e.message);
      return;
    }
    _allImages = _allImages.filter(x => x.id !== rec.id);
    _images = _images.filter(x => x.id !== rec.id);
    if (_images.length === 0) { close(); alert('No more images in project.'); return; }
    if (_imgIdx >= _images.length) _imgIdx = _images.length - 1;
    _dirty = false;   // the removed image's unsaved state is moot
    _buildThumbList();
    await _loadImage(_imgIdx);
  }

  async function close() {
    if (_batchRunning) {
      if (!confirm('Auto-labelling is still running. Stop it and close?')) return;
      _batchCancel = true;
      return;   // the batch loop unwinds and restores the UI; close again when it has
    }
    if (_dirty) await save();
    const menu = document.getElementById('ocr-ctx-menu');
    if (menu) menu.style.display = 'none';
    document.getElementById('ocr-annotator-overlay').classList.add('hidden');
    const thumbList = document.getElementById('ocr-img-list');
    if (thumbList) thumbList.innerHTML = '';
    if (_img) _img.src = '';
    document.removeEventListener('keydown', _onKeyDown);
    document.removeEventListener('keyup', _onKeyUp);
    window.removeEventListener('resize', _resizeCanvas);
    if (_canvas) {
      _canvas.onmousedown = _canvas.onmousemove = _canvas.onmouseup =
        _canvas.onclick = _canvas.onwheel = _canvas.oncontextmenu = null;
    }
    if (typeof renderPage === 'function') renderPage('annotate');
  }

  return {
    open, close, save, undo, setTool, autoLabel, batchAutoLabel, cancelBatch,
    prev, next, copy, paste, pasteAt, pasteToAllRemaining, deleteImage, copyText, pasteText, pasteTextToAll,
    _selectShape, _deleteShape, _duplicateShape, _setText, _setDifficult, _goToImage,
    _toggleSelect, _toggleSelectAll, _deleteSelected, _ctxCopy, _ctxPasteAt,
  };
})();
