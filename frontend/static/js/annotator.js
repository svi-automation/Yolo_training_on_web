/**
 * VisionForge Web Annotator — Canvas-based LabelMe-compatible annotation
 * Works from any browser on any PC on the network.
 */
const Annotator = (() => {
  let _canvas, _ctx, _img = new Image();
  let _scale = 1, _offX = 0, _offY = 0, _fitScale = 1;

  // ── Edit mode ───────────────────────────────────────────────────────────────
  // Drawing and editing cannot share the left button: a drag on the canvas has to mean
  // "new rectangle" in a draw tool and "move that shape" in edit. So editing is its own
  // tool, reached from the toolbar, the E key, or right-click → Edit shape.
  let _editMode = null;        // null | 'move' | 'vertex'
  let _editVertex = -1;        // which handle is being dragged
  let _editOrigin = null;      // {pts, at} snapshot at drag start
  let _panOrigin = null, _spaceHeld = false;
  const HANDLE_PX = 7;         // grab radius in canvas px — constant on screen at any zoom
  let _shapes = [], _tool = 'rectangle';
  let _labels = [], _selectedLabel = '';
  let _dragging = false, _dragStart = null, _mousePos = null, _polyPts = [];
  let _allImages = [], _images = [], _imgIdx = 0, _projectId = null, _dirty = false;
  let _selectedIdx = -1;
  let _selected = new Set();   // multi-select (Ctrl/Shift+click in edit tool) for copy/delete
  let _history = [], _future = [];   // undo / redo — JSON snapshots of _shapes
  let _editPre = null, _editSnapped = false;   // pre-drag snapshot, pushed on first real move
  let _ctxImgPos = null;       // image-space [x,y] of the last right-click, for "Paste here"
  let _labelMap = {};   // {image_id: [label, ...]}
  let _aiModelPath = '';
  let _classConf = {};  // {className: threshold} for AI auto-label; unlisted classes use global conf
  // Clipboard survives image changes on purpose: copy on one image, paste onto the next.
  let _clipboard = [];       // copied shape snapshots {label, shape_type, points}
  let _clipboardSrc = null;  // {imageId, w, h} the copy came from — drives paste scaling
  let _filterLabel = '';
  let _splitFileSet = new Set(); // filenames already converted into train/val/test split
  let _splitIdSet = new Set();   // image IDs already converted into train/val/test split
  let _nameQuery = '';      // filename search (case-insensitive substring)
  let _nameTimer = null;

  function _isInSplit(img) {
    return (img.id != null && _splitIdSet.has(img.id)) || _splitFileSet.has(img.filename);
  }

  function _isUnannotated(img) {
    if (img.annotated) return false;
    const labels = (_labelMap[img.id] || []).filter(l => l && l !== '__ignore__');
    return labels.length === 0;
  }

  function _populateFilterSelect() {
    const fsel = document.getElementById('ann-filter-select');
    if (!fsel) return;
    const allAnnotatedLabels = [...new Set(Object.values(_labelMap).flat())]
      .filter(l => l && l !== '__ignore__').sort();
    const unsplitCount = _allImages.filter(img => !_isInSplit(img)).length;
    const unannCount = _allImages.filter(_isUnannotated).length;
    fsel.innerHTML =
      '<option value="">-- All images --</option>' +
      `<option value="__unsplit__">Not in Split (new) (${unsplitCount})</option>` +
      `<option value="__unannotated__">Unannotated only (${unannCount})</option>` +
      allAnnotatedLabels.map(l => `<option value="${l}">${l}</option>`).join('');
    fsel.value = _filterLabel;
  }

  const COLORS = ['#38bdf8','#FF6B6B','#4ECDC4','#FFE66D','#A8E6CF','#FF8B94','#B5D8EB','#D4A5A5','#F7D794','#C3ACE8'];
  const labelColor = l => {
    const i = _labels.indexOf(l);
    return COLORS[(i >= 0 ? i : 0) % COLORS.length];
  };

  // ── Coordinate helpers ──────────────────────────────────────────────────────
  const toImg = (cx, cy) => [(cx - _offX) / _scale, (cy - _offY) / _scale];
  const toCvs = (ix, iy) => [ix * _scale + _offX, iy * _scale + _offY];
  const clamp  = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const imgClamp = (ix, iy) => [
    clamp(ix, 0, _img.naturalWidth  || 1e6),
    clamp(iy, 0, _img.naturalHeight || 1e6),
  ];

  // ── Fit image to canvas ──────────────────────────────────────────────────────
  function _fit() {
    if (!_img.naturalWidth) return;
    const cw = _canvas.width, ch = _canvas.height;
    _scale = _fitScale = Math.min(cw / _img.naturalWidth, ch / _img.naturalHeight) * 0.97;
    _offX = (cw - _img.naturalWidth  * _scale) / 2;
    _offY = (ch - _img.naturalHeight * _scale) / 2;
    _updateZoomLabel();
  }

  function _updateZoomLabel() {
    const el = document.getElementById('ann-zoom-label');
    if (el) el.textContent = `${Math.round((_scale / (_fitScale || 1)) * 100)}%`;
  }

  /** Wheel zoom, anchored on the cursor so the pixel under the pointer stays put. */
  function _onWheel(e) {
    e.preventDefault();
    const [cx, cy] = _getPos(e);
    const [ix, iy] = toImg(cx, cy);
    _scale = clamp(_scale * (e.deltaY < 0 ? 1.15 : 1 / 1.15), _fitScale * 0.2, _fitScale * 40);
    _offX = cx - ix * _scale;
    _offY = cy - iy * _scale;
    _updateZoomLabel();
    _render();
  }

  // ── Shape geometry (the handles you can grab) ───────────────────────────────
  // Each shape type stores its points differently, so expose one uniform list of draggable
  // handles and one way to write a dragged handle back.

  function _handles(s) {
    if (s.shape_type === 'rectangle' && s.points.length === 2) {
      const [[x1, y1], [x2, y2]] = s.points;
      return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];      // 4 corners
    }
    if (s.shape_type === 'circle' && s.points.length === 2) {
      return [s.points[0], s.points[1]];                     // centre, rim
    }
    return s.points;                                         // polygon: its vertices
  }

  function _setHandle(s, idx, pt) {
    if (s.shape_type === 'rectangle') {
      // Dragging a corner keeps the OPPOSITE corner pinned, then re-normalises to the
      // [min, max] pair the format stores.
      const h = _handles(s);
      const [ox, oy] = h[(idx + 2) % 4];
      s.points = [[Math.min(ox, pt[0]), Math.min(oy, pt[1])],
                  [Math.max(ox, pt[0]), Math.max(oy, pt[1])]];
      return;
    }
    if (s.shape_type === 'circle') {
      if (idx === 0) {
        // Moving the centre carries the rim with it, or the radius would jump.
        const dx = pt[0] - s.points[0][0], dy = pt[1] - s.points[0][1];
        s.points = [pt, imgClamp(s.points[1][0] + dx, s.points[1][1] + dy)];
      } else {
        s.points = [s.points[0], pt];                        // rim → radius
      }
      return;
    }
    s.points[idx] = pt;
  }

  function _translate(s, dx, dy, base) {
    s.points = base.map(([x, y]) => imgClamp(x + dx, y + dy));
  }

  /** Handle under the cursor (canvas coords), searched topmost-first. */
  function _hitHandle(cx, cy) {
    for (let i = _shapes.length - 1; i >= 0; i--) {
      const h = _handles(_shapes[i]);
      for (let v = 0; v < h.length; v++) {
        const [hx, hy] = toCvs(h[v][0], h[v][1]);
        if (Math.hypot(hx - cx, hy - cy) <= HANDLE_PX + 2) return [i, v];
      }
    }
    return null;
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

  /** Index of the shape containing this image point, or -1. */
  function _hitShape(ix, iy) {
    for (let i = _shapes.length - 1; i >= 0; i--) {
      const s = _shapes[i];
      if (s.shape_type === 'rectangle' && s.points.length === 2) {
        const [[x1, y1], [x2, y2]] = s.points;
        if (ix >= x1 && ix <= x2 && iy >= y1 && iy <= y2) return i;
      } else if (s.shape_type === 'circle' && s.points.length === 2) {
        const [c, e] = s.points;
        const r = Math.hypot(e[0] - c[0], e[1] - c[1]);
        if (Math.hypot(ix - c[0], iy - c[1]) <= r) return i;
      } else if (s.points.length >= 3 && _pointInPoly(ix, iy, s.points)) {
        return i;
      }
    }
    return -1;
  }

  // ── Render ───────────────────────────────────────────────────────────────────
  function _render() {
    if (!_canvas) return;
    _ctx.clearRect(0, 0, _canvas.width, _canvas.height);
    _ctx.fillStyle = '#16213e';
    _ctx.fillRect(0, 0, _canvas.width, _canvas.height);

    if (_img.naturalWidth) {
      _ctx.drawImage(_img, _offX, _offY, _img.naturalWidth * _scale, _img.naturalHeight * _scale);
    }

    // Completed shapes
    _shapes.forEach((s, i) => {
      const col = labelColor(s.label);
      const hot = (i === _selectedIdx) || _selected.has(i);
      _ctx.save();
      _ctx.strokeStyle = hot ? '#fff' : col;
      _ctx.lineWidth   = hot ? 2.5 : 1.5;
      _ctx.fillStyle   = col + (hot ? '3d' : '28');

      if (s.shape_type === 'rectangle' && s.points.length === 2) {
        const [x1,y1] = toCvs(...s.points[0]);
        const [x2,y2] = toCvs(...s.points[1]);
        _ctx.fillRect(x1, y1, x2-x1, y2-y1);
        _ctx.strokeRect(x1, y1, x2-x1, y2-y1);
        _drawLabel(s.label, col, x1, y1);
      } else if (s.shape_type === 'circle' && s.points.length === 2) {
        // LabelMe circle = [centre, a point on the rim]; the radius is their distance.
        const [cx, cy] = toCvs(...s.points[0]);
        const [ex, ey] = toCvs(...s.points[1]);
        const r = Math.hypot(ex - cx, ey - cy);
        _ctx.beginPath();
        _ctx.arc(cx, cy, r, 0, Math.PI * 2);
        _ctx.fill();
        _ctx.stroke();
        _drawLabel(s.label, col, cx - r, cy - r);
      } else if (s.shape_type === 'polygon' && s.points.length >= 2) {
        _ctx.beginPath();
        s.points.forEach(([px,py], j) => {
          const [cx,cy] = toCvs(px, py);
          j === 0 ? _ctx.moveTo(cx,cy) : _ctx.lineTo(cx,cy);
        });
        _ctx.closePath();
        _ctx.fill();
        _ctx.stroke();
        _drawLabel(s.label, col, ...toCvs(...s.points[0]));
      }

      // Grab handles — only in edit mode, and only on the selected shape. Showing them on
      // everything at once would bury a densely-labelled image.
      if (_tool === 'edit' && i === _selectedIdx) {
        _handles(s).forEach(([hx, hy], k) => {
          const [x, y] = toCvs(hx, hy);
          _ctx.setLineDash([]);
          _ctx.fillStyle = '#fff';
          _ctx.strokeStyle = col;
          _ctx.lineWidth = 1.5;
          _ctx.beginPath();
          // The circle's centre handle is round, to say "this moves it" rather than
          // "this resizes it".
          if (s.shape_type === 'circle' && k === 0) _ctx.arc(x, y, HANDLE_PX / 2 + 1, 0, Math.PI * 2);
          else _ctx.rect(x - HANDLE_PX / 2, y - HANDLE_PX / 2, HANDLE_PX, HANDLE_PX);
          _ctx.fill();
          _ctx.stroke();
        });
      }
      _ctx.restore();
    });

    // In-progress shapes
    const col = labelColor(_selectedLabel);
    if (_tool === 'rectangle' && _dragging && _dragStart && _mousePos) {
      const [x1,y1] = toCvs(..._dragStart);
      const [x2,y2] = toCvs(..._mousePos);
      _ctx.save();
      _ctx.strokeStyle = col; _ctx.lineWidth = 1.5; _ctx.fillStyle = col + '20';
      _ctx.setLineDash([5,3]);
      _ctx.fillRect(x1,y1,x2-x1,y2-y1);
      _ctx.strokeRect(x1,y1,x2-x1,y2-y1);
      _ctx.restore();
    }

    if (_tool === 'circle' && _dragging && _dragStart && _mousePos) {
      const [ccx, ccy] = toCvs(..._dragStart);
      const [mx, my] = toCvs(..._mousePos);
      const r = Math.hypot(mx - ccx, my - ccy);
      _ctx.save();
      _ctx.strokeStyle = col; _ctx.lineWidth = 1.5; _ctx.fillStyle = col + '20';
      _ctx.setLineDash([5, 3]);
      _ctx.beginPath();
      _ctx.arc(ccx, ccy, r, 0, Math.PI * 2);
      _ctx.fill();
      _ctx.stroke();
      // Centre dot — makes it obvious the drag starts at the middle, not a corner.
      _ctx.setLineDash([]);
      _ctx.fillStyle = col;
      _ctx.beginPath(); _ctx.arc(ccx, ccy, 2.5, 0, Math.PI * 2); _ctx.fill();
      _ctx.restore();
    }

    if (_tool === 'sam') {
      _ctx.save();
      // preview polygon
      if (_sam.poly && _sam.poly.length >= 3) {
        _ctx.strokeStyle = '#38bdf8'; _ctx.fillStyle = 'rgba(56,189,248,0.18)'; _ctx.lineWidth = 2;
        _ctx.beginPath();
        _sam.poly.forEach((p, j) => { const [x, y] = toCvs(p[0], p[1]); j === 0 ? _ctx.moveTo(x, y) : _ctx.lineTo(x, y); });
        _ctx.closePath(); _ctx.fill(); _ctx.stroke();
      }
      // box prompt (committed or being dragged)
      let bx = _sam.box;
      if (_sam.drag && _sam.drag.moved && _mousePos) {
        const [x1, y1] = imgClamp(...toImg(_sam.drag.x, _sam.drag.y));
        bx = [Math.min(x1, _mousePos[0]), Math.min(y1, _mousePos[1]), Math.max(x1, _mousePos[0]), Math.max(y1, _mousePos[1])];
      }
      if (bx) {
        const [ax, ay] = toCvs(bx[0], bx[1]), [bx2, by2] = toCvs(bx[2], bx[3]);
        _ctx.strokeStyle = '#38bdf8'; _ctx.lineWidth = 1.5; _ctx.setLineDash([5, 3]);
        _ctx.strokeRect(ax, ay, bx2 - ax, by2 - ay); _ctx.setLineDash([]);
      }
      // prompt points: green + (include), red − (exclude)
      _sam.pts.forEach(p => {
        const [x, y] = toCvs(p.x, p.y);
        _ctx.fillStyle = p.label ? '#38bdf8' : '#f87171';
        _ctx.beginPath(); _ctx.arc(x, y, 5, 0, Math.PI * 2); _ctx.fill();
        _ctx.strokeStyle = '#000'; _ctx.lineWidth = 1;
        _ctx.beginPath(); _ctx.moveTo(x - 3, y); _ctx.lineTo(x + 3, y);
        if (p.label) { _ctx.moveTo(x, y - 3); _ctx.lineTo(x, y + 3); }
        _ctx.stroke();
      });
      _ctx.restore();
    }

    if (_tool === 'polygon' && _polyPts.length > 0) {
      _ctx.save();
      _ctx.strokeStyle = col; _ctx.lineWidth = 1.5;
      _ctx.setLineDash([4,2]);
      _ctx.beginPath();
      _polyPts.forEach(([px,py], j) => {
        const [cx,cy] = toCvs(px,py);
        j === 0 ? _ctx.moveTo(cx,cy) : _ctx.lineTo(cx,cy);
      });
      if (_mousePos) {
        const [mx,my] = toCvs(..._mousePos);
        _ctx.lineTo(mx,my);
      }
      _ctx.stroke();
      _ctx.setLineDash([]);
      // Point dots
      _polyPts.forEach(([px,py]) => {
        const [cx,cy] = toCvs(px,py);
        _ctx.fillStyle = col;
        _ctx.beginPath(); _ctx.arc(cx,cy,4,0,Math.PI*2); _ctx.fill();
      });
      _ctx.restore();

      // Hint
      const hint = document.getElementById('ann-hint');
      if (hint) hint.textContent = `${_polyPts.length} points — double-click or Enter to close`;
    } else {
      const hint = document.getElementById('ann-hint');
      if (hint) {
        hint.textContent = _tool === 'edit'    ? 'Drag to move / reshape · Alt+click a polygon point to delete it'
                         : _tool === 'polygon' ? 'Click to add points'
                         : _tool === 'circle'  ? 'Drag from the centre outwards'
                         : _tool === 'sam'     ? (_sam.busy ? 'Auto Polygon: segmenting…'
                             : _sam.poly ? `Auto Polygon preview (${_sam.poly.length} pts) — Enter accept · click=include · Shift+click=exclude · drag=box · Ctrl+Z undo · Esc reset`
                             : 'Auto Polygon — click or drag a box on an object · Shift+click to exclude · Enter to accept')
                         : 'Click and drag to draw';
      }
    }
  }

  function _drawLabel(text, col, x, y) {
    _ctx.font = 'bold 11px "Segoe UI", sans-serif';
    _ctx.fillStyle = 'rgba(0,0,0,0.55)';
    const w = _ctx.measureText(text).width;
    _ctx.fillRect(x, y - 14, w + 6, 14);
    _ctx.fillStyle = col;
    _ctx.fillText(text, x + 3, y - 3);
  }

  // ── Canvas event helpers ─────────────────────────────────────────────────────
  function _getPos(e) {
    const r = _canvas.getBoundingClientRect();
    return [
      (e.clientX - r.left) * (_canvas.width  / r.width),
      (e.clientY - r.top)  * (_canvas.height / r.height),
    ];
  }

  function _onMouseDown(e) {
    const [cx, cy] = _getPos(e);

    // Pan works in every tool — space-drag or middle button.
    if (_spaceHeld || e.button === 1) {
      _panOrigin = { cx, cy, offX: _offX, offY: _offY };
      e.preventDefault();
      return;
    }
    if (e.button !== 0) return;

    if (_tool === 'sam') { _samDown(e); return; }

    if (_tool === 'edit') {
      const [ix, iy] = toImg(cx, cy);
      const h = _hitHandle(cx, cy);
      if (h) {                                   // grabbed a corner / vertex / rim
        const sh = _shapes[h[0]];
        // Alt+click a polygon vertex deletes just that point (keeping ≥3 so it stays a polygon).
        if (e.altKey && sh && sh.shape_type === 'polygon' && sh.points.length > 3) {
          _snapshot();
          sh.points.splice(h[1], 1);
          _dirty = true;
          _selectedIdx = h[0]; _editMode = null; _editVertex = -1;
          _updateShapesList(); _render(); save();
          return;
        }
        _editPre = JSON.stringify(_shapes); _editSnapped = false;   // for undo, on first move
        _selectedIdx = h[0];
        _editMode = 'vertex';
        _editVertex = h[1];
        _updateShapesList();
        _render();
        return;
      }
      const hit = _hitShape(ix, iy);
      if (hit >= 0) {
        if (e.ctrlKey || e.shiftKey) {           // add/remove this box to the multi-selection
          if (_selected.has(hit)) _selected.delete(hit); else _selected.add(hit);
          _selectedIdx = hit;
          _updateShapesList();
          _render();
          return;
        }
        _selected.clear();                       // plain click → single-select + move
        _editPre = JSON.stringify(_shapes); _editSnapped = false;   // for undo, on first move
        _selectedIdx = hit;
        _editMode = 'move';
        _editOrigin = { pts: _shapes[hit].points.map(p => [...p]), at: [ix, iy] };
        _updateShapesList();
        _render();
        return;
      }
      _selectedIdx = -1; _selected.clear();       // clicked empty space → deselect all
      _updateShapesList();
      _render();
      return;
    }

    if (_tool !== 'rectangle' && _tool !== 'circle') return;
    _dragging = true;
    _dragStart = imgClamp(...toImg(cx,cy));   // circle: this is the CENTRE
  }

  function _onMouseMove(e) {
    const [cx,cy] = _getPos(e);
    _mousePos = imgClamp(...toImg(cx,cy));

    if (_panOrigin) {
      _offX = _panOrigin.offX + (cx - _panOrigin.cx);
      _offY = _panOrigin.offY + (cy - _panOrigin.cy);
      _render();
      return;
    }

    if (_tool === 'sam' && _sam.drag) { _samMove(e); return; }

    if (_tool === 'edit') {
      const s = _shapes[_selectedIdx];
      if (_editMode === 'vertex' && s) {
        _commitEditSnapshot();
        _setHandle(s, _editVertex, _mousePos);
        _dirty = true;
      } else if (_editMode === 'move' && s && _editOrigin) {
        _commitEditSnapshot();
        const [ix, iy] = toImg(cx, cy);
        _translate(s, ix - _editOrigin.at[0], iy - _editOrigin.at[1], _editOrigin.pts);
        _dirty = true;
      } else {
        // Cursor tells you what the mouse is over before you commit to a drag.
        _canvas.style.cursor = _hitHandle(cx, cy) ? 'grab'
                             : (_hitShape(...toImg(cx, cy)) >= 0 ? 'move' : 'default');
      }
    }
    _render();
  }

  function _onMouseUp(e) {
    if (_panOrigin) { _panOrigin = null; return; }

    if (_tool === 'sam') { _samUp(e); return; }

    if (_tool === 'edit') {
      if (_editMode) { _editMode = null; _editVertex = -1; _editOrigin = null; save(); }
      return;
    }

    if (!_dragging) return;
    _dragging = false;
    if (!_dragStart || !_mousePos) return;
    const [x1,y1] = _dragStart, [x2,y2] = _mousePos;

    if (_tool === 'circle') {
      const r = Math.hypot(x2 - x1, y2 - y1);
      _dragStart = null;
      if (r < 4 / _scale) { _render(); return; }      // reject an accidental click
      // LabelMe circle: [centre, a point on the rim].
      _addShape({ shape_type: 'circle', points: [[x1, y1], [x2, y2]] });
      return;
    }

    _dragStart = null;
    if (Math.abs(x2-x1) < 4 / _scale && Math.abs(y2-y1) < 4 / _scale) { _render(); return; }
    _addShape({
      shape_type: 'rectangle',
      points: [[Math.min(x1,x2), Math.min(y1,y2)], [Math.max(x1,x2), Math.max(y1,y2)]],
    });
  }

  /** Push a finished shape, asking for its class first — the way desktop LabelMe does.
   *  Cancelling the dialog discards the shape rather than filing it under the wrong class. */
  async function _addShape(shape) {
    _render();                                   // show the shape while the dialog is up
    let label = await _askLabel(_selectedLabel);
    if (label === null) {
      // Cancel keeps the shape — don't throw away the drawing. File it under the currently
      // selected class (or the first available); the user can re-label it later via Edit.
      const sel = document.getElementById('ann-label-select');
      const firstOpt = sel ? [...sel.options].map(o => o.value).find(v => v) : '';
      label = _selectedLabel || firstOpt || 'object';
    }
    _selectedLabel = label;
    const sel = document.getElementById('ann-label-select');
    if (sel) sel.value = label;
    _snapshot();
    _shapes.push({ label, ...shape });
    _dirty = true;
    _selectedIdx = _shapes.length - 1;
    _updateShapesList();
    _render();
    save();
  }

  function _onClick(e) {
    if (_tool !== 'polygon') return;
    const [cx,cy] = _getPos(e);
    _polyPts.push(imgClamp(...toImg(cx,cy)));
    _render();
  }

  // ── SAM refine mode (Photoshop "Object Selection") ──────────────────────────
  // Accumulate prompts and re-run SAM live, showing a PREVIEW polygon before committing:
  //   click = include point · Shift+click = exclude point · drag = box · Enter = accept ·
  //   Esc = reset. A box prompt (drag a loose rectangle around the object) is usually the
  //   most accurate single prompt; add include/exclude clicks to correct the mask.
  let _sam = { pts: [], box: null, poly: null, drag: null, busy: false };
  // Every _samRun/_samClear bumps this. An in-flight SAM request checks it after awaiting and
  // drops its result if a newer prompt (or a clear/undo) superseded it — otherwise a slow
  // response could write its polygon back onto a state the user has already reset (Ctrl+Z),
  // making the "removed" preview reappear.
  let _samSeq = 0;

  function _samClear() { _samSeq++; _sam = { pts: [], box: null, poly: null, drag: null, busy: false }; _render(); }

  function _samDown(e) {
    const [cx, cy] = _getPos(e);
    _sam.drag = { x: cx, y: cy, moved: false, neg: e.shiftKey };
  }
  function _samMove(e) {
    if (!_sam.drag) return;
    const [cx, cy] = _getPos(e);
    if (Math.abs(cx - _sam.drag.x) > 4 || Math.abs(cy - _sam.drag.y) > 4) _sam.drag.moved = true;
    _mousePos = imgClamp(...toImg(cx, cy));
    _render();
  }
  function _samUp(e) {
    const d = _sam.drag; _sam.drag = null;
    if (!d) return;
    const [cx, cy] = _getPos(e);
    if (d.moved) {
      const [x1, y1] = imgClamp(...toImg(d.x, d.y));
      const [x2, y2] = imgClamp(...toImg(cx, cy));
      _sam.box = [Math.min(x1, x2), Math.min(y1, y2), Math.max(x1, x2), Math.max(y1, y2)];
    } else {
      const [ix, iy] = imgClamp(...toImg(cx, cy));
      _sam.pts.push({ x: ix, y: iy, label: d.neg ? 0 : 1 });
    }
    _mousePos = null;
    _samRun();
  }

  async function _samRun() {
    const rec = _images[_imgIdx];
    const seq = ++_samSeq;
    if (!rec || (!_sam.pts.length && !_sam.box)) { _sam.poly = null; _render(); return; }
    const hint = document.getElementById('ann-hint');
    _sam.busy = true;
    if (hint) hint.textContent = 'Auto Polygon: segmenting…';
    _render();
    try {
      const body = { points: _sam.pts.map(p => [p.x, p.y]), labels: _sam.pts.map(p => p.label), simplify: 0.002 };
      if (_sam.box) body.box = _sam.box;
      const r = await API.post(`/api/annotations/sam/${rec.id}`, body);
      if (seq !== _samSeq) return;   // a newer prompt / clear / undo won — drop this result
      _sam.poly = (r.points && r.points.length >= 3) ? r.points : null;
      if (hint) hint.textContent = _sam.poly
        ? `Auto Polygon preview (${_sam.poly.length} pts) — Enter to accept · click=include · Shift+click=exclude · drag=box · Esc=reset`
        : 'Auto Polygon: nothing found — click directly on the object';
    } catch (err) {
      if (seq !== _samSeq) return;
      if (hint) hint.textContent = 'Auto Polygon failed: ' + (err.message || err);
    } finally {
      if (seq === _samSeq) { _sam.busy = false; _render(); }
    }
  }

  function _samCommit() {
    if (!_sam.poly || _sam.poly.length < 3) return;
    const poly = _sam.poly;
    _samClear();
    _addShape({ shape_type: 'polygon', points: poly });
  }

  let _dblClickPending = false;
  function _onDblClick(e) {
    if (_tool !== 'polygon') return;
    _dblClickPending = true;
    // dblclick fires 2 prior click events; remove those extra points
    if (_polyPts.length >= 2) _polyPts.splice(-2);
    _closePoly();
    setTimeout(() => { _dblClickPending = false; }, 50);
  }

  function _closePoly() {
    if (_polyPts.length < 3) { _polyPts = []; _render(); return; }
    const pts = [..._polyPts];
    _polyPts = [];
    _addShape({ shape_type: 'polygon', points: pts });
  }

  // ── Label dialog (desktop-LabelMe style) ─────────────────────────────────────
  // Asked for right after a shape is finished, instead of silently taking whatever the
  // toolbar dropdown happened to be on — which is how shapes end up under the wrong class.
  let _labelDlgResolve = null;

  function _askLabel(preset) {
    return new Promise((resolve) => {
      _labelDlgResolve = resolve;
      const dlg = _ensureLabelDialog();
      const filter = document.getElementById('ann-lbl-filter');
      filter.value = '';
      _renderLabelOptions('', preset);
      dlg.classList.remove('hidden');
      setTimeout(() => filter.focus(), 0);
    });
  }

  function _ensureLabelDialog() {
    let dlg = document.getElementById('ann-label-dialog');
    if (dlg) return dlg;
    dlg = document.createElement('div');
    dlg.id = 'ann-label-dialog';
    dlg.className = 'hidden';
    // Above the annotator overlay (z 9999), inside it visually.
    dlg.style.cssText = `position:fixed;inset:0;z-index:10050;background:rgba(9,12,18,0.78);backdrop-filter:blur(4px);
      display:flex;align-items:center;justify-content:center;font-family:var(--font-family)`;
    dlg.innerHTML = `
      <div style="background:var(--surface,#16213e);border:1px solid var(--border,#1f4068);border-radius:8px;
                  width:340px;padding:16px;box-shadow:0 20px 60px rgba(0,0,0,0.7)">
        <div style="font-size:13px;font-weight:700;color:#fff;text-transform:uppercase;letter-spacing:0.4px;margin-bottom:10px">Select label</div>
        <input id="ann-lbl-filter" placeholder="Search, or type a new label…"
               autocomplete="off"
               style="width:100%;background:var(--bg-input,#0f3460);border:1px solid var(--border,#1f4068);color:#fff;
                      padding:8px 10px;border-radius:6px;font-size:13px;margin-bottom:8px">
        <div id="ann-lbl-list"
             style="max-height:240px;overflow-y:auto;margin-bottom:10px"></div>
        <div style="display:flex;gap:8px;justify-content:flex-end">
          <button id="ann-lbl-cancel"
                  style="background:rgba(255,255,255,0.06);border:1px solid rgba(255,255,255,0.12);
                         color:rgba(255,255,255,0.7);padding:6px 12px;border-radius:5px;cursor:pointer;font-size:12px">
            Cancel
          </button>
          <button id="ann-lbl-ok"
                  style="background:rgba(56,189,248,0.2);border:1px solid rgba(56,189,248,0.45);
                         color:#38bdf8;padding:6px 14px;border-radius:5px;cursor:pointer;
                         font-size:12px;font-weight:600">
            OK
          </button>
        </div>
      </div>`;
    document.body.appendChild(dlg);

    document.getElementById('ann-lbl-cancel').onclick = () => _closeLabelDialog(null);
    document.getElementById('ann-lbl-ok').onclick = () => _confirmLabelDialog();
    const filter = document.getElementById('ann-lbl-filter');
    filter.oninput = () => _renderLabelOptions(filter.value, null);
    filter.onkeydown = (ev) => {
      // The dialog owns the keyboard while it is open, so the annotator's R/P/C/Del
      // shortcuts cannot fire behind it.
      ev.stopPropagation();
      if (ev.key === 'Enter')  { ev.preventDefault(); _confirmLabelDialog(); }
      if (ev.key === 'Escape') { ev.preventDefault(); _closeLabelDialog(null); }
    };
    return dlg;
  }

  function _renderLabelOptions(query, preset) {
    const list = document.getElementById('ann-lbl-list');
    const q = (query || '').trim().toLowerCase();
    const opts = _labels.filter(l => !q || l.toLowerCase().includes(q));
    if (preset && opts.includes(preset)) _pendingLabel = preset;
    else _pendingLabel = opts[0] || null;

    list.innerHTML = opts.map(l => `
      <div class="ann-lbl-opt" data-label="${l}"
           style="display:flex;align-items:center;gap:8px;padding:7px 9px;border-radius:5px;cursor:pointer;
                  background:${l === _pendingLabel ? 'rgba(56,189,248,0.14)' : 'transparent'}">
        <span style="width:10px;height:10px;border-radius:2px;background:${labelColor(l)};flex-shrink:0"></span>
        <span style="font-size:13px;color:#eee">${l}</span>
      </div>`).join('');

    // Typing something that matches nothing = creating a new class, which is exactly how
    // desktop LabelMe behaves.
    const isNew = q && !_labels.some(l => l.toLowerCase() === q);
    if (isNew) {
      list.innerHTML += `
        <div class="ann-lbl-opt" data-label="__new__"
             style="display:flex;align-items:center;gap:8px;padding:7px 9px;border-radius:5px;cursor:pointer;
                    background:rgba(56,189,248,0.14);border:1px dashed rgba(56,189,248,0.4);margin-top:4px">
          <span style="font-size:13px;color:#38bdf8">+ Create “${query.trim()}”</span>
        </div>`;
      _pendingLabel = '__new__';
    }

    list.querySelectorAll('.ann-lbl-opt').forEach(el => {
      el.onclick = () => {
        _pendingLabel = el.dataset.label;
        if (_pendingLabel === '__new__') _confirmLabelDialog();
        else _confirmLabelDialog();
      };
    });
  }

  let _pendingLabel = null;

  async function _confirmLabelDialog() {
    const raw = (document.getElementById('ann-lbl-filter')?.value || '').trim();
    let label = _pendingLabel;
    if (label === '__new__' || (!label && raw)) label = raw;
    if (!label) return;                     // nothing chosen and nothing typed

    if (!_labels.includes(label)) {
      // Persist the new class on the project so it survives a reload and keeps its colour.
      _labels.splice(_labels.indexOf('__ignore__') >= 0 ? _labels.indexOf('__ignore__') : _labels.length,
                     0, label);
      const sel = document.getElementById('ann-label-select');
      if (sel) sel.innerHTML = _labels.map(l => `<option value="${l}">${l}</option>`).join('');
      try {
        await API.patch(`/api/projects/${_projectId}`,
                        { labels: _labels.filter(l => l !== '__ignore__') });
      } catch (e) { /* the shape still gets the label locally */ }
    }
    _closeLabelDialog(label);
  }

  function _closeLabelDialog(value) {
    document.getElementById('ann-label-dialog')?.classList.add('hidden');
    const r = _labelDlgResolve;
    _labelDlgResolve = null;
    _pendingLabel = null;
    if (r) r(value);
  }

  function _labelDialogOpen() {
    const d = document.getElementById('ann-label-dialog');
    return d && !d.classList.contains('hidden');
  }

  /** Change an existing shape's class (the shapes-panel row). */
  async function _editLabel(i) {
    if (!_shapes[i]) return;
    const label = await _askLabel(_shapes[i].label);
    if (label === null) return;
    _snapshot();
    _shapes[i].label = label;
    _dirty = true;
    _updateShapesList();
    _render();
    save();
  }

  function _onKeyDown(e) {
    const overlay = document.getElementById('annotator-overlay');
    if (!overlay || overlay.classList.contains('hidden')) return;
    // The label dialog owns the keyboard while it is up.
    if (_labelDialogOpen()) return;
    const ae = document.activeElement;
    if (ae && (ae.tagName === 'INPUT' || ae.tagName === 'TEXTAREA' || ae.isContentEditable)) return;

    // Copy/paste boxes — must come before the plain 'c' tool shortcut below, which does
    // not exclude Ctrl, or Ctrl+C would also flip to the circle tool.
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'c') { e.preventDefault(); copyShapes(); return; }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'v') { e.preventDefault(); pasteShapes(); return; }
    // Select-all (Ctrl+A) → tick every box for copy/delete.
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'a') { e.preventDefault(); selectAll(); return; }
    // Ctrl+Z while building an Auto Polygon prompt undoes the last click / box (not the whole
    // shape history) and re-previews — so you can walk back include/exclude points one by one.
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !e.shiftKey
        && _tool === 'sam' && (_sam.pts.length || _sam.box)) {
      e.preventDefault();
      if (_sam.pts.length) _sam.pts.pop(); else _sam.box = null;
      if (_sam.pts.length || _sam.box) _samRun(); else _samClear();
      return;
    }
    // Redo: Ctrl+Y or Ctrl+Shift+Z. Undo: Ctrl+Z. Check redo first (it also carries Z).
    if ((e.ctrlKey || e.metaKey) && (e.key.toLowerCase() === 'y'
        || (e.key.toLowerCase() === 'z' && e.shiftKey))) { e.preventDefault(); redo(); return; }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); return; }

    // SAM refine: Enter accepts the preview polygon, Esc clears the prompts (stays in SAM).
    if (_tool === 'sam') {
      if (e.key === 'Enter')  { e.preventDefault(); _samCommit(); return; }
      if (e.key === 'Escape') { e.preventDefault(); _samClear(); return; }
    }
    if (e.key === 'Enter') { e.preventDefault(); _closePoly(); }
    if (e.key === 'Escape') { _polyPts = []; _dragging = false; _selected.clear(); setTool('edit'); _updateShapesList(); }
    if (e.key === 'Delete' || e.key === 'Backspace') {
      if (_selected.size) { _deleteSelected(); }
      else if (_selectedIdx >= 0) { _deleteShape(_selectedIdx); }
    }
    if (e.code === 'Space') { _spaceHeld = true; if (_canvas) _canvas.style.cursor = 'grab'; e.preventDefault(); return; }
    if (e.key === '0') { _fit(); _render(); return; }
    if (e.key === 'r' || e.key === 'R') setTool('rectangle');
    if (e.key === 'p' || e.key === 'P') setTool('polygon');
    if (e.key === 'c' || e.key === 'C') setTool('circle');
    if (e.key === 'e' || e.key === 'E') setTool('edit');
    if (e.key === 's' || e.key === 'S') setTool('sam');
    if (e.key === 's' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); save(); }
    if (e.key === 'ArrowRight') { e.preventDefault(); next(); }
    if (e.key === 'ArrowLeft')  { e.preventDefault(); prev(); }
  }

  function _onKeyUp(e) {
    if (e.code === 'Space') {
      _spaceHeld = false;
      _panOrigin = null;
      if (_canvas) {
        _canvas.style.cursor = _tool === 'polygon' ? 'cell'
                             : _tool === 'edit' ? 'default' : 'crosshair';
      }
    }
  }

  // ── Canvas context menu ──────────────────────────────────────────────────────
  function _onCanvasCtxMenu(e) {
    e.preventDefault();

    // Right-clicking a shape acts on THAT shape, not on whatever happened to be selected.
    const [cx, cy] = _getPos(e);
    _ctxImgPos = toImg(cx, cy);   // remember where, so "Paste here" lands at the cursor
    const hit = _hitShape(..._ctxImgPos);
    if (hit >= 0) {
      _selectedIdx = hit;
      _updateShapesList();
      _render();
    }
    const onShape = _selectedIdx >= 0;
    const canPaste = _clipboard.length > 0;

    let menu = document.getElementById('ann-canvas-ctx-menu');
    if (!menu) {
      menu = document.createElement('div');
      menu.id = 'ann-canvas-ctx-menu';
      menu.style.cssText = 'display:none;position:fixed;z-index:99999;background:#16213e;border:1px solid #1f4068;border-radius:6px;padding:4px;min-width:180px;box-shadow:0 8px 24px rgba(0,0,0,0.6)';
      document.body.appendChild(menu);
      document.addEventListener('click', () => { menu.style.display = 'none'; });
    }

    const item = (label, action, shortcut, danger) => `
      <button onclick="${action}"
        style="display:block;width:100%;text-align:left;padding:7px 14px;background:none;border:none;
               color:${danger ? '#f87171' : '#fff'};cursor:pointer;border-radius:5px;font-size:13px"
        onmouseenter="this.style.background='rgba(255,255,255,0.08)'"
        onmouseleave="this.style.background='none'">
        ${label}${shortcut ? `<span style="float:right;opacity:.4;font-size:11px">${shortcut}</span>` : ''}
      </button>`;

    menu.innerHTML =
      (onShape
        ? item('Edit Label', 'Annotator._canvasCtxEditLabel()', '') +
          item('Edit Shape', 'Annotator._canvasCtxEditShape()', 'E') +
          item('⧉ Copy', 'Annotator.copyShapes()', 'Ctrl+C') +
          item('Delete Shape', 'Annotator._canvasCtxDelShape()', 'Del', true) +
          '<div style="height:1px;background:rgba(255,255,255,0.08);margin:3px 0"></div>'
        : '') +
      (canPaste
        ? item(`Paste here${_clipboard.length > 1 ? ` (${_clipboard.length})` : ''}`,
               'Annotator._canvasCtxPasteHere()', 'Ctrl+V') +
          '<div style="height:1px;background:rgba(255,255,255,0.08);margin:3px 0"></div>'
        : '') +
      item('↩ Undo', 'Annotator._canvasCtxUndo()', 'Ctrl+Z') +
      item('⤢ Reset Zoom', 'Annotator._canvasCtxResetZoom()', '0') +
      '<div style="height:1px;background:rgba(255,255,255,0.08);margin:3px 0"></div>' +
      item('Delete Image', 'Annotator._canvasCtxDelImage()', '', true);

    menu.style.display = 'block';
    menu.style.left = `${Math.min(e.clientX, window.innerWidth - 195)}px`;
    menu.style.top  = `${Math.min(e.clientY, window.innerHeight - (onShape ? 230 : 130))}px`;
  }

  function _closeCanvasCtx() {
    const m = document.getElementById('ann-canvas-ctx-menu');
    if (m) m.style.display = 'none';
  }

  function _canvasCtxUndo() {
    _closeCanvasCtx();
    undo();
  }
  function _canvasCtxEditLabel() {
    _closeCanvasCtx();
    if (_selectedIdx >= 0) _editLabel(_selectedIdx);
  }
  function _canvasCtxEditShape() {
    _closeCanvasCtx();
    if (_selectedIdx >= 0) setTool('edit');    // handles appear; drag to move or reshape
  }
  function _canvasCtxResetZoom() {
    _closeCanvasCtx();
    _fit();
    _render();
  }
  function _canvasCtxDelShape() {
    _closeCanvasCtx();
    if (_selectedIdx >= 0) _deleteShape(_selectedIdx);
  }
  function _canvasCtxDelImage() {
    _closeCanvasCtx();
    _ctxImgIdx = _imgIdx;
    _deleteCurrentCtxImg();
  }

  // ── Shapes panel ─────────────────────────────────────────────────────────────
  function _updateShapesList() {
    const el = document.getElementById('ann-shapes-list');
    if (!el) return;
    if (_shapes.length === 0) {
      el.innerHTML = '<div style="color:rgba(255,255,255,0.28);font-size:11px;padding:10px 8px;text-align:center">No annotations yet</div>';
      return;
    }
    const nSel = _selected.size;
    const allOn = nSel === _shapes.length && nSel > 0;
    const header = `
      <div style="display:flex;align-items:center;gap:6px;padding:4px 8px;margin-bottom:4px;
                  border-bottom:1px solid rgba(255,255,255,0.07)">
        <label style="display:flex;align-items:center;gap:5px;font-size:10px;cursor:pointer;color:rgba(255,255,255,0.55)">
          <input type="checkbox" ${allOn ? 'checked' : ''}
                 onchange="Annotator.selectAll(this.checked)" style="cursor:pointer">
          Select all
        </label>
        <div style="flex:1"></div>
        ${nSel ? `<span style="font-size:10px;color:#38bdf8">${nSel} selected</span>
        <button onclick="Annotator._deleteSelected()" title="Delete selected (Del)"
                style="background:none;border:none;color:#f87171;cursor:pointer;font-size:11px;padding:0 2px">Del</button>` : ''}
      </div>`;

    const rows = _shapes.map((s, i) => {
      const hot = (i === _selectedIdx) || _selected.has(i);
      const ticked = _selected.has(i);
      return `
      <div onclick="Annotator._selectShape(${i}, event)"
           style="display:flex;align-items:center;gap:6px;padding:5px 8px;border-radius:4px;cursor:pointer;margin-bottom:2px;
                  background:${hot ? 'rgba(56,189,248,0.18)' : 'rgba(255,255,255,0.04)'}">
        <input type="checkbox" ${ticked ? 'checked' : ''}
               title="Select for copy / delete"
               onclick="event.stopPropagation();Annotator._toggleSelect(${i}, this.checked)"
               style="cursor:pointer;flex-shrink:0;margin:0">
        <div style="width:9px;height:9px;border-radius:2px;background:${labelColor(s.label)};flex-shrink:0"></div>
        <div title="Click to change this label"
             onclick="event.stopPropagation();Annotator._editLabel(${i})"
             style="flex:1;font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;cursor:pointer">${s.label}</div>
        <div style="font-size:10px;color:rgba(255,255,255,0.35)">${
          s.shape_type === 'rectangle' ? 'BOX' : s.shape_type === 'circle' ? 'CIR' : 'PLY'}</div>
        <button onclick="event.stopPropagation();Annotator._deleteShape(${i})"
                style="background:none;border:none;color:rgba(255,255,255,0.35);cursor:pointer;font-size:11px;padding:0 2px;line-height:1">&times;</button>
      </div>`;
    }).join('');

    el.innerHTML = header + rows;
  }

  // ── Image loading ─────────────────────────────────────────────────────────────
  async function _loadImage(idx) {
    if (idx < 0 || idx >= _images.length) return;
    _imgIdx = idx;
    const rec = _images[idx];

    try {
      const ann = await API.get(`/api/annotations/load/${rec.id}`);
      _shapes = (ann.shapes || []).map(s => ({
        label: s.label,
        shape_type: s.shape_type || 'polygon',
        points: s.points,
      }));
    } catch { _shapes = []; }

    _selectedIdx = -1; _selected.clear(); _polyPts = []; _dirty = false;
    _history = []; _future = [];   // undo history is per image
    _updateShapesList();
    _updateCounter();

    _img = new Image();
    _img.onload = () => { _fit(); _render(); };
    // ?t=mtime busts the cache when image content changes but the id stays (resize/crop).
    _img.src = `/api/images/file/${rec.id}?t=${rec.mtime || 0}`;

    // Highlight in sidebar and keep the current thumbnail scrolled into view.
    document.querySelectorAll('.ann-thumb').forEach((el, i) => {
      const on = i === idx;
      el.style.outline = on ? '2px solid #38bdf8' : 'none';
      el.style.outlineOffset = '-2px';
      if (on) el.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    });
  }

  function _updateCounter() {
    const el = document.getElementById('ann-counter');
    const fn = document.getElementById('ann-filename');
    const suffix = (_filterLabel || _nameQuery) ? ` (filtered)` : '';
    if (el) el.textContent = `${_imgIdx + 1} / ${_images.length}${suffix}`;
    if (fn && _images[_imgIdx]) fn.textContent = _images[_imgIdx].filename;
  }

  /** Keep the "AI Label New" button showing how many images still lack annotations,
   *  counted over the whole project (the batch ignores the current label filter). */
  function _updateAiNewCount() {
    const btn = document.getElementById('ann-ai-new-btn');
    if (!btn || btn.disabled) return;   // don't stomp the "Labelling…" state mid-run
    const pending = _allImages.filter(i => !i.annotated).length;
    btn.textContent = pending ? `AI Label New (${pending})` : 'AI Label New';
    btn.style.opacity = pending ? '1' : '0.5';
  }

  function _buildThumbList() {
    _updateAiNewCount();
    const el = document.getElementById('ann-img-list');
    if (!el) return;
    el.innerHTML = _images.map((img, i) => `
      <div class="ann-thumb" onclick="Annotator._goToImage(${i})"
           oncontextmenu="Annotator._showImgCtxMenu(event,${i})"
           title="${img.filename}"
           style="position:relative;flex-shrink:0;height:68px;margin:4px;border-radius:4px;overflow:hidden;cursor:pointer;background:#1a1a2e;
                  outline:${i === _imgIdx ? '2px solid #38bdf8' : 'none'};outline-offset:-2px">
        <img src="/api/images/thumb/${img.id}?t=${img.mtime || 0}" loading="lazy" decoding="async"
             style="width:100%;height:100%;object-fit:cover;opacity:0.85;display:block">
        <div style="position:absolute;bottom:0;left:0;right:0;padding:2px 4px;background:rgba(0,0,0,0.65);
                    font-size:9px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#ccc">
          ${img.filename}
        </div>
        ${img.annotated ? '<div style="position:absolute;top:3px;right:3px;width:7px;height:7px;border-radius:50%;background:#4ECDC4"></div>' : ''}
      </div>`).join('');

    // Inject context menu element if not present
    if (!document.getElementById('ann-img-ctx-menu')) {
      const menu = document.createElement('div');
      menu.id = 'ann-img-ctx-menu';
      menu.style.cssText = 'display:none;position:fixed;z-index:99999;background:#16213e;border:1px solid #1f4068;border-radius:6px;padding:4px;min-width:150px;box-shadow:0 8px 24px rgba(0,0,0,0.6)';
      menu.innerHTML = `
        <div id="ann-img-ctx-name" style="padding:5px 12px 6px;font-size:10px;color:rgba(255,255,255,0.35);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:180px"></div>
        <button id="ann-img-ctx-delete" onclick="Annotator._deleteCurrentCtxImg()"
          style="display:block;width:100%;text-align:left;padding:7px 14px;background:none;border:none;color:#f87171;cursor:pointer;border-radius:5px;font-size:13px"
          onmouseenter="this.style.background='rgba(239,68,68,0.15)'" onmouseleave="this.style.background='none'">
          Delete Image
        </button>`;
      document.body.appendChild(menu);
      document.addEventListener('click', () => { menu.style.display = 'none'; });
    }
  }

  let _ctxImgIdx = -1;

  function _showImgCtxMenu(e, idx) {
    e.preventDefault();
    e.stopPropagation();
    _ctxImgIdx = idx;
    const menu = document.getElementById('ann-img-ctx-menu');
    const name = document.getElementById('ann-img-ctx-name');
    if (!menu) return;
    if (name) name.textContent = _images[idx]?.filename || '';
    menu.style.display = 'block';
    menu.style.left = `${Math.min(e.clientX, window.innerWidth  - 170)}px`;
    menu.style.top  = `${Math.min(e.clientY, window.innerHeight - 90)}px`;
  }

  /** Delete the image currently on the canvas (toolbar button). */
  async function deleteImage() { await _deleteImageAt(_imgIdx); }

  async function _deleteCurrentCtxImg() {
    const menu = document.getElementById('ann-img-ctx-menu');
    if (menu) menu.style.display = 'none';
    await _deleteImageAt(_ctxImgIdx);
  }

  async function _deleteImageAt(idx) {
    const img = _images[idx];
    if (!img) return;
    if (!confirm(`Delete "${img.filename}"?\nThis cannot be undone.`)) return;

    try {
      await API.delete(`/api/images/${img.id}`);
    } catch (e) {
      alert('Delete failed: ' + e.message);
      return;
    }

    // Remove from both arrays
    _allImages = _allImages.filter(x => x.id !== img.id);
    _images    = _images.filter(x => x.id !== img.id);

    if (_images.length === 0) {
      close();
      alert('No more images in project.');
      return;
    }

    // Adjust current index
    if (_imgIdx >= _images.length) _imgIdx = _images.length - 1;
    _buildThumbList();
    await _loadImage(_imgIdx);
  }

  function _resizeCanvas() {
    const wrapper = document.getElementById('ann-canvas-wrapper');
    if (!wrapper || !_canvas) return;
    _canvas.width  = wrapper.clientWidth;
    _canvas.height = wrapper.clientHeight;
    _fit();
    _render();
  }

  // ── Public API ────────────────────────────────────────────────────────────────
  async function open(projectId) {
    _projectId = projectId;
    _shapes = []; _polyPts = []; _dirty = false; _selectedIdx = -1;
    _clipboard = []; _clipboardSrc = null;   // fresh clipboard per project
    _filterLabel = ''; _labelMap = {}; _allImages = [];
    _nameQuery = ''; clearTimeout(_nameTimer);
    const nameBox = document.getElementById('ann-name-search');
    if (nameBox) nameBox.value = '';

    try {
      const proj = await API.get(`/api/projects/${projectId}`);
      _labels = proj.labels || [];
      _aiModelPath = proj.ai_model_path || '';
    } catch { _labels = []; }
    if (!_labels.includes('__ignore__')) _labels.push('__ignore__');
    // Per-class conf is remembered per project across sessions.
    try { _classConf = JSON.parse(localStorage.getItem(`vf_classconf_${projectId}`) || '{}'); }
    catch (e) { _classConf = {}; }
    _persistClassConf();   // reflect the saved override count on the button
    _selectedLabel = _labels[0] || '__ignore__';

    try { _allImages = await API.get(`/api/images/${projectId}`); }
    catch { _allImages = []; }
    // Alphabetical (natural: img2 before img10) so the strip reads in a predictable order.
    _allImages.sort((a, b) => a.filename.localeCompare(b.filename, undefined, { numeric: true }));
    _images = [..._allImages];

    if (_allImages.length === 0) {
      alert('No images in this project. Upload images first.');
      return;
    }

    // Load label map & split membership for filters
    _splitFileSet = new Set();
    _splitIdSet = new Set();
    const [lmap, splitInfo] = await Promise.all([
      API.get(`/api/annotations/label-map/${projectId}`).catch(() => ({})),
      API.get(`/api/annotations/split-info/${projectId}`).catch(() => null),
    ]);
    _labelMap = lmap || {};
    if (splitInfo) {
      for (const sp of ['train', 'val', 'test']) {
        for (const item of (splitInfo[sp] || [])) {
          if (item.filename) _splitFileSet.add(item.filename);
          if (item.id != null) _splitIdSet.add(item.id);
        }
      }
    }

    const overlay = document.getElementById('annotator-overlay');
    overlay.classList.remove('hidden');

    // Label select
    const sel = document.getElementById('ann-label-select');
    sel.innerHTML = _labels.map(l => `<option value="${l}">${l}</option>`).join('');
    sel.value = _selectedLabel;
    sel.onchange = () => { _selectedLabel = sel.value; };

    // Persist AI Shape mode selection across sessions
    const shapeSel = document.getElementById('ann-ai-shape');
    if (shapeSel) {
      try {
        const savedShape = localStorage.getItem('vf_ai_shape_mode');
        if (savedShape && ['auto', 'polygon', 'rectangle'].includes(savedShape)) {
          shapeSel.value = savedShape;
        }
      } catch {}
      shapeSel.onchange = () => {
        try { localStorage.setItem('vf_ai_shape_mode', shapeSel.value); } catch {}
      };
    }

    // Filter select — All / Not in Split / Unannotated / distinct labels
    _populateFilterSelect();
    const countEl = document.getElementById('ann-filter-count');
    if (countEl) countEl.textContent = '';

    // Canvas
    _canvas = document.getElementById('ann-canvas');
    _ctx = _canvas.getContext('2d');
    _canvas.onmousedown    = _onMouseDown;
    _canvas.onmousemove    = _onMouseMove;
    _canvas.onmouseup      = _onMouseUp;
    _canvas.onclick        = _onClick;
    _canvas.ondblclick     = _onDblClick;
    _canvas.oncontextmenu  = _onCanvasCtxMenu;
    _canvas.onwheel        = _onWheel;
    document.addEventListener('keydown', _onKeyDown);
    document.addEventListener('keyup', _onKeyUp);
    window.addEventListener('resize', _resizeCanvas);

    _buildThumbList();
    _resizeCanvas();
    await _loadImage(0);
    setTool('rectangle');
  }

  async function close() {
    if (_dirty) await save();
    document.getElementById('annotator-overlay').classList.add('hidden');
    const thumbList = document.getElementById('ann-img-list');
    if (thumbList) thumbList.innerHTML = '';
    if (_img) _img.src = '';
    document.removeEventListener('keydown', _onKeyDown);
    document.removeEventListener('keyup', _onKeyUp);
    window.removeEventListener('resize', _resizeCanvas);
    if (_canvas) {
      _canvas.onmousedown = _canvas.onmousemove = _canvas.onmouseup =
      _canvas.onclick = _canvas.ondblclick = _canvas.oncontextmenu = _canvas.onwheel = null;
    }
    if (typeof renderPage === 'function') renderPage('annotate');
  }

  async function save() {
    if (!_images[_imgIdx]) return;
    const rec = _images[_imgIdx];
    const payload = {
      version: '5.0.0',
      flags: {},
      shapes: _shapes.map(s => ({
        label: s.label,
        points: s.points,
        group_id: null,
        shape_type: s.shape_type,
        flags: {},
      })),
      imagePath: rec.filename,
      imageData: null,
      imageHeight: _img.naturalHeight,
      imageWidth:  _img.naturalWidth,
    };
    try {
      await API.post(`/api/annotations/save/${rec.id}`, payload);
      _dirty = false;
      // Update label map & annotated state so filters stay accurate
      const curId = _images[_imgIdx].id;
      _labelMap[curId] = [...new Set(_shapes.map(s => s.label))];
      _images[_imgIdx].annotated = _shapes.length > 0;
      const allRec = _allImages.find(i => i.id === curId);
      if (allRec) allRec.annotated = _shapes.length > 0;
      _populateFilterSelect();
      _buildThumbList();
      document.querySelectorAll('.ann-thumb')[_imgIdx]?.style.setProperty('outline', '2px solid #38bdf8');

      // Flash save indicator
      const btn = document.getElementById('ann-save-btn');
      if (btn) {
        const orig = btn.textContent;
        btn.textContent = 'Saved';
        btn.style.background = 'rgba(78,205,196,0.25)';
        setTimeout(() => { btn.textContent = orig; btn.style.background = ''; }, 1200);
      }
    } catch(e) { alert('Save failed: ' + e.message); }
  }

  async function prev() {
    if (_dirty) await save();
    if (_imgIdx > 0) await _loadImage(_imgIdx - 1);
  }

  async function next() {
    if (_dirty) await save();
    if (_imgIdx < _images.length - 1) await _loadImage(_imgIdx + 1);
  }

  /** Snapshot _shapes before a mutation so undo can return to it (and redo forward). */
  function _snapshot() {
    _history.push(JSON.stringify(_shapes));
    if (_history.length > 60) _history.shift();
    _future.length = 0;   // a new edit invalidates the redo branch
  }

  /** During a move/vertex drag: push the pre-drag snapshot exactly once, the first time
   *  the shape actually changes — so a plain click-to-select adds no undo step. */
  function _commitEditSnapshot() {
    if (_editSnapped || _editPre === null) return;
    _history.push(_editPre);
    if (_history.length > 60) _history.shift();
    _future.length = 0;
    _editSnapped = true;
  }

  function _restore(json) {
    _shapes = JSON.parse(json);
    _selectedIdx = -1; _selected.clear();
    _dirty = true;
    _updateShapesList();
    _render();
    save();
  }

  function undo() {
    // An in-progress polygon: drop its last point first, before touching history.
    if (_tool === 'polygon' && _polyPts.length > 0) {
      _polyPts.pop();
      _render();
      return;
    }
    if (!_history.length) return;
    _future.push(JSON.stringify(_shapes));
    _restore(_history.pop());
  }

  function redo() {
    if (!_future.length) return;
    _history.push(JSON.stringify(_shapes));
    _restore(_future.pop());
  }

  function setTool(t) {
    _tool = t; _polyPts = []; _dragging = false;
    _editMode = null; _editVertex = -1; _editOrigin = null;
    _sam = { pts: [], box: null, poly: null, drag: null, busy: false };   // drop any SAM preview
    document.getElementById('ann-tool-rect')?.classList.toggle('ann-tool-active', t === 'rectangle');
    document.getElementById('ann-tool-poly')?.classList.toggle('ann-tool-active', t === 'polygon');
    document.getElementById('ann-tool-sam')?.classList.toggle('ann-tool-active', t === 'sam');
    document.getElementById('ann-tool-circle')?.classList.toggle('ann-tool-active', t === 'circle');
    document.getElementById('ann-tool-edit')?.classList.toggle('ann-tool-active', t === 'edit');
    if (_canvas) {
      _canvas.style.cursor = t === 'polygon' ? 'cell' : t === 'edit' ? 'default'
                           : t === 'sam' ? 'pointer' : 'crosshair';
    }
    const hint = document.getElementById('ann-hint');
    if (hint && t === 'edit') hint.textContent = 'Drag to move / reshape · Alt+click a polygon point to delete it';
    _render();
  }

  function _selectShape(i, e) {
    if (e && (e.ctrlKey || e.shiftKey)) {         // add/remove from the multi-selection
      if (_selected.has(i)) _selected.delete(i); else _selected.add(i);
      _selectedIdx = i;
    } else {
      _selected.clear();                          // plain click → single-select (toggle off)
      _selectedIdx = (i === _selectedIdx) ? -1 : i;
    }
    _updateShapesList();
    _render();
  }

  /** Panel checkbox — tick a box into the multi-selection without disturbing others. */
  function _toggleSelect(i, on) {
    if (on) _selected.add(i); else _selected.delete(i);
    _selectedIdx = i;
    _updateShapesList();
    _render();
  }

  /** Select every box (Ctrl+A, or the panel "Select all"). Passing false clears. */
  function selectAll(on = true) {
    if (on && _shapes.length) {
      _selected = new Set(_shapes.map((_, k) => k));
      _selectedIdx = _shapes.length - 1;
    } else {
      _selected.clear();
    }
    _updateShapesList();
    _render();
  }

  function _deleteShape(i) {
    _snapshot();
    _shapes.splice(i, 1);
    if (_selectedIdx >= _shapes.length) _selectedIdx = -1;
    _dirty = true;
    _updateShapesList();
    _render();
    save();
  }

  function _deleteSelected() {
    if (!_selected.size) return;
    _snapshot();
    // splice high→low so earlier indices stay valid as we remove
    [..._selected].sort((a, b) => b - a).forEach(i => _shapes.splice(i, 1));
    _selected.clear();
    _selectedIdx = -1;
    _dirty = true;
    _updateShapesList();
    _render();
    save();
  }

  async function _goToImage(i) {
    if (_dirty) await save();
    await _loadImage(i);
  }

  /** Axis-aligned bounds of any shape, rectangle or polygon. */
  function _bboxOf(points) {
    const xs = points.map(p => p[0]);
    const ys = points.map(p => p[1]);
    return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
  }

  /** [IoU, intersection-over-smaller-area] for two bounding boxes.
   *  The second measure matters as much as the first: a small box wholly inside a large one
   *  has a low IoU but is still the same object labelled twice. */
  function _boxOverlap(a, b) {
    const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
    const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const inter = ix * iy;
    if (inter <= 0) return [0, 0];
    const aa = Math.max(1e-9, (a[2] - a[0]) * (a[3] - a[1]));
    const ab = Math.max(1e-9, (b[2] - b[0]) * (b[3] - b[1]));
    return [inter / (aa + ab - inter), inter / Math.min(aa, ab)];
  }

  const AI_DUP_IOU = 0.5;
  const AI_DUP_CONTAIN = 0.85;

  /** Predictions that do NOT already exist on the canvas.
   *
   *  AI Label adds to the current shapes rather than replacing them — that is what makes it
   *  usable as an assist on a half-labelled image. The cost is that running it on an image
   *  that already has boxes puts a second box on every object; measured on a trained
   *  project, 47 of 47 predictions landed on top of a box that was already there. So drop
   *  the ones that do, and keep only what the image is actually missing. */
  function _dropDuplicates(newShapes, existing) {
    const entries = existing.map(sh => ({ box: _bboxOf(sh.points), label: sh.label }));
    const keep = [];
    for (const s of newShapes) {
      const b = _bboxOf(s.points);
      const dup = entries.some(e => {
        const [iou, contain] = _boxOverlap(b, e.box);
        const sameLabel = s.label === e.label;
        return iou >= AI_DUP_IOU || (sameLabel && contain >= AI_DUP_CONTAIN);
      });
      if (!dup) {
        keep.push(s);
        entries.push({ box: b, label: s.label }); // also guards against two predictions on one object
      }
    }
    return keep;
  }

  function _shapeModeParam() {
    const mode = document.getElementById('ann-ai-shape')?.value || 'auto';
    return `&shape_mode=${encodeURIComponent(mode)}`;
  }

  async function aiLabel() {
    if (!_images[_imgIdx]) return;
    if (!_aiModelPath) {
      alert('No AI model configured for this project.\nGo to Projects -> Settings to set a model path.');
      return;
    }
    const btn = document.getElementById('ann-ai-btn');
    const conf = parseFloat(document.getElementById('ann-ai-conf')?.value || '0.5');
    if (btn) { btn.disabled = true; btn.textContent = 'Running...'; }
    try {
      const rec = _images[_imgIdx];
      const result = await API.post(
        `/api/inference/auto-label/${rec.id}?conf=${conf}${_shapeModeParam()}${_classConfParam()}`, {});
      const predicted = (result.shapes || []).map(s => ({
        label: s.label,
        shape_type: s.shape_type,
        points: s.points,
      }));
      const newShapes = _dropDuplicates(predicted, _shapes);
      const dropped = predicted.length - newShapes.length;
      _shapes.push(...newShapes);
      _dirty = true;
      _updateShapesList();
      _render();
      if (btn) {
        const polyCount = newShapes.filter(s => s.shape_type === 'polygon').length;
        const typeNote = polyCount === newShapes.length && polyCount > 0 ? ' poly' : '';
        btn.textContent = dropped
          ? `+${newShapes.length}${typeNote}, ${dropped} dup`
          : `+${newShapes.length}${typeNote} added`;
        btn.style.background = 'rgba(74, 222, 128, 0.25)';
      }
      setTimeout(() => {
        if (btn) { btn.disabled = false; btn.textContent = 'AI Label'; btn.style.background = ''; }
      }, 2000);
    } catch (e) {
      if (btn) { btn.disabled = false; btn.textContent = 'AI Label'; btn.style.background = ''; }
      alert('AI Label failed: ' + e.message);
    }
  }

  /** Batch-label every image that has no annotation yet, with the project's AI model.
   *  overwrite=false makes the server skip already-annotated images, so this only ever
   *  fills in NEW images and never clobbers hand-corrected work. */
  async function aiLabelNew() {
    if (!_projectId) return;
    if (!_aiModelPath) {
      alert('No AI model configured for this project.\nGo to Projects -> Settings to set a model path.');
      return;
    }
    const pending = _allImages.filter(i => !i.annotated).length;
    if (!pending) { alert('Every image is already annotated — nothing new to label.'); return; }
    const shapeMode = document.getElementById('ann-ai-shape')?.value || 'auto';
    if (!confirm(`Run the AI model (${shapeMode} shape) on ${pending} un-annotated image(s)?\n`
               + `Already-labelled images are skipped.`)) return;

    if (_dirty) await save();   // don't let the batch overwrite unsaved boxes on the current image
    const conf = parseFloat(document.getElementById('ann-ai-conf')?.value || '0.5');
    const btn = document.getElementById('ann-ai-new-btn');
    const orig = btn ? btn.textContent : '';
    if (btn) { btn.disabled = true; btn.textContent = 'Labelling...'; }
    try {
      const r = await API.post(
        `/api/inference/auto-label-batch/${_projectId}?conf=${conf}&overwrite=false${_shapeModeParam()}${_classConfParam()}`, {});

      // Refresh in place: keep the current filter and position, just reflect new labels.
      try { _allImages = await API.get(`/api/images/${_projectId}`); } catch (e) {}
      try { _labelMap = await API.get(`/api/annotations/label-map/${_projectId}`); } catch (e) {}
      _populateFilterSelect();
      _images = _filtered();
      if (_imgIdx >= _images.length) _imgIdx = Math.max(0, _images.length - 1);
      _buildThumbList();
      if (_images.length) await _loadImage(_imgIdx);

      alert(`AI Label New — labelled ${r.processed}, skipped ${r.skipped}, failed ${r.failed}.`);
    } catch (e) {
      alert('AI Label New failed: ' + e.message);
    } finally {
      if (btn) { btn.disabled = false; btn.textContent = orig || 'AI Label New'; }
    }
  }

  // ── Per-class confidence ────────────────────────────────────────────────────
  const _escAttr = (s) => String(s).replace(/&/g, '&amp;').replace(/"/g, '&quot;')
                                   .replace(/</g, '&lt;').replace(/>/g, '&gt;');

  /** URL suffix carrying the per-class thresholds to the auto-label endpoints.
   *  Empty when no class has an override — the endpoints then use the global conf. */
  function _classConfParam() {
    return Object.keys(_classConf).length
      ? `&class_conf=${encodeURIComponent(JSON.stringify(_classConf))}` : '';
  }

  function _persistClassConf() {
    if (!_projectId) return;
    try { localStorage.setItem(`vf_classconf_${_projectId}`, JSON.stringify(_classConf)); } catch (e) {}
    const btn = document.getElementById('ann-classconf-btn');
    if (btn) {
      const n = Object.keys(_classConf).length;
      btn.textContent = n ? `Per-class Conf (${n})` : 'Per-class Conf';
    }
  }

  async function openClassConf() {
    if (!_aiModelPath) {
      alert('No AI model configured for this project.\nGo to Projects → Settings to set a model path.');
      return;
    }
    const panel = document.getElementById('ann-classconf-panel');
    const rows = document.getElementById('ann-classconf-rows');
    if (!panel || !rows) return;
    panel.style.display = 'block';
    rows.innerHTML = '<div style="padding:12px 0;color:rgba(255,255,255,0.5);font-size:12px">Loading classes…</div>';

    let classes = [];
    try {
      const r = await API.get(`/api/inference/model-classes?model_path=${encodeURIComponent(_aiModelPath)}`);
      classes = r.classes || [];
    } catch (e) {
      rows.innerHTML = `<div style="padding:12px 0;color:#f87171;font-size:12px">Could not read model classes: ${e.message}</div>`;
      return;
    }
    if (!classes.length) {
      rows.innerHTML = '<div style="padding:12px 0;color:rgba(255,255,255,0.5);font-size:12px">Model exposes no class names.</div>';
      return;
    }
    const globalConf = document.getElementById('ann-ai-conf')?.value || '0.5';
    rows.innerHTML = classes.map(c => `
      <div style="display:flex;align-items:center;gap:8px;padding:6px 0;border-bottom:1px solid rgba(255,255,255,0.05)">
        <span title="${_escAttr(c)}"
              style="flex:1;font-size:12px;color:#ddd;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${_escAttr(c)}</span>
        <input type="number" min="0.05" max="0.95" step="0.05"
               value="${_classConf[c] ?? ''}" placeholder="${globalConf}"
               data-cls="${_escAttr(c)}"
               oninput="Annotator._setClassConf(this.dataset.cls, this.value)"
               style="width:72px;background:#0f3460;border:1px solid rgba(255,255,255,0.15);color:#fff;
                      padding:4px 6px;border-radius:4px;font-size:12px;text-align:center">
      </div>`).join('');
  }

  function _setClassConf(cls, val) {
    const v = parseFloat(val);
    if (val === '' || isNaN(v)) delete _classConf[cls];
    else _classConf[cls] = Math.min(0.95, Math.max(0.05, v));
    _persistClassConf();
  }

  function resetClassConf() {
    _classConf = {};
    _persistClassConf();
    document.querySelectorAll('#ann-classconf-rows input').forEach(i => { i.value = ''; });
  }

  function closeClassConf() {
    const panel = document.getElementById('ann-classconf-panel');
    if (panel) panel.style.display = 'none';
  }

  // ── Copy / paste boxes across images ────────────────────────────────────────
  function _flashCopyBtn(id, msg) {
    const btn = document.getElementById(id);
    if (!btn) return;
    if (!btn.dataset.orig) btn.dataset.orig = btn.textContent;
    btn.textContent = msg;
    setTimeout(() => { btn.textContent = btn.dataset.orig; }, 900);
  }

  function _updatePasteBtn() {
    const btn = document.getElementById('ann-paste-btn');
    if (!btn) return;
    const n = _clipboard.length;
    btn.textContent = n ? `Paste (${n})` : 'Paste';
    btn.style.opacity = n ? '1' : '0.5';
  }

  /** Copy the selected box, or all boxes when none is selected, remembering the source
   *  image + its size so paste can land them on the same spot of another photo. */
  function copyShapes() {
    // Ticked (multi-select) boxes win; else the single selected one; else every box.
    const idxs = _selected.size ? [..._selected].sort((a, b) => a - b)
               : _selectedIdx >= 0 ? [_selectedIdx]
               : _shapes.map((_, i) => i);
    const src = idxs.map(i => _shapes[i]).filter(Boolean);
    if (!src.length) { _flashCopyBtn('ann-copy-btn', 'Nothing'); return; }
    _clipboard = src.map(s => ({
      label: s.label,
      shape_type: s.shape_type,
      points: s.points.map(p => [...p]),
    }));
    const rec = _images[_imgIdx];
    _clipboardSrc = rec ? { imageId: rec.id, w: _img.naturalWidth, h: _img.naturalHeight } : null;
    _flashCopyBtn('ann-copy-btn', `⧉ ${_clipboard.length}`);
    _updatePasteBtn();
  }

  /** Paste onto the current image. Different image → same place on the part, scaled to
   *  the target resolution (the whole point: same jig photographed again). Same image →
   *  nudge so the copy doesn't hide the original. Saves immediately. */
  async function pasteShapes() {
    if (!_clipboard.length) return;
    const rec = _images[_imgIdx];
    if (!rec || !_img.naturalWidth) return;

    const sameImage = _clipboardSrc && _clipboardSrc.imageId === rec.id;
    let sx = 1, sy = 1;
    if (!sameImage && _clipboardSrc && _clipboardSrc.w && _clipboardSrc.h) {
      sx = _img.naturalWidth / _clipboardSrc.w;
      sy = _img.naturalHeight / _clipboardSrc.h;
    }
    const off = sameImage ? 12 : 0;

    _snapshot();
    const start = _shapes.length;
    _clipboard.forEach(c => {
      _shapes.push({
        label: c.label,
        shape_type: c.shape_type,
        points: c.points.map(([x, y]) => imgClamp(x * sx + off, y * sy + off)),
      });
    });
    _dirty = true;
    _selectedIdx = _shapes.length - 1;
    _updateShapesList();
    _render();
    await save();
    _flashCopyBtn('ann-paste-btn', `${_shapes.length - start} pasted`);
  }

  /** Drop the clipboard at an image point (right-click "Paste here"). The whole group
   *  keeps its relative layout; its top-left corner lands at (ix, iy). No scaling — the
   *  user is choosing the exact spot. */
  async function pasteAt(ix, iy) {
    if (!_clipboard.length) return;
    let minx = Infinity, miny = Infinity;
    _clipboard.forEach(c => c.points.forEach(([x, y]) => {
      if (x < minx) minx = x; if (y < miny) miny = y;
    }));
    const dx = ix - minx, dy = iy - miny;
    _snapshot();
    _selected.clear();
    const start = _shapes.length;
    _clipboard.forEach(c => {
      _shapes.push({
        label: c.label,
        shape_type: c.shape_type,
        points: c.points.map(([x, y]) => imgClamp(x + dx, y + dy)),
      });
    });
    for (let k = start; k < _shapes.length; k++) _selected.add(k);
    _dirty = true;
    _selectedIdx = _shapes.length - 1;
    _updateShapesList();
    _render();
    await save();
    _flashCopyBtn('ann-paste-btn', `${_shapes.length - start} pasted`);
  }

  function _canvasCtxPasteHere() {
    _closeCanvasCtx();
    if (_ctxImgPos) pasteAt(_ctxImgPos[0], _ctxImgPos[1]);
  }

  /** Images passing both the status/label filter and the filename search. */
  function _filtered() {
    const q = _nameQuery.toLowerCase();
    return _allImages.filter(img => {
      if (q && !img.filename.toLowerCase().includes(q)) return false;
      if (!_filterLabel) return true;
      if (_filterLabel === '__unsplit__') return !_isInSplit(img);
      if (_filterLabel === '__unannotated__') return _isUnannotated(img);
      return (_labelMap[img.id] || []).includes(_filterLabel);
    });
  }

  async function applyFilter(label) {
    if (_dirty) await save();
    _filterLabel = label;
    await _refilter();
  }

  /** Filename search box — debounced so typing doesn't reload an image per keystroke. */
  function searchName(q) {
    clearTimeout(_nameTimer);
    _nameTimer = setTimeout(async () => {
      if (_dirty) await save();
      _nameQuery = (q || '').trim();
      await _refilter();
    }, 250);
  }

  async function _refilter() {
    _images = _filtered();

    const countEl = document.getElementById('ann-filter-count');
    if (countEl) {
      countEl.textContent = (_filterLabel || _nameQuery) ? `${_images.length} / ${_allImages.length}` : '';
    }

    _buildThumbList();

    if (_images.length === 0) {
      _shapes = []; _selectedIdx = -1;
      _updateShapesList();
      _updateCounter();
      _img = new Image();
      _render();
      return;
    }
    await _loadImage(0);
  }

  return { open, close, save, prev, next, undo, redo, selectAll, setTool, applyFilter, searchName, aiLabel, aiLabelNew,
           openClassConf, closeClassConf, resetClassConf, _setClassConf,
           copyShapes, pasteShapes, pasteAt, _canvasCtxPasteHere, deleteImage, _selectShape, _toggleSelect, _deleteSelected, _deleteShape, _editLabel, _goToImage, _showImgCtxMenu, _deleteCurrentCtxImg, _canvasCtxUndo, _canvasCtxDelShape, _canvasCtxDelImage, _canvasCtxEditLabel, _canvasCtxEditShape, _canvasCtxResetZoom };
})();
