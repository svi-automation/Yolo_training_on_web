/**
 * VisionForge — Main App
 * Handles routing, state, API calls, and modal management
 */

async function _apiError(r) {
  // A 401 anywhere means the session is gone (expired, or signed out in another tab).
  // Surface the login screen once, centrally, instead of letting every caller decide.
  //
  // /api/auth/* is excluded: those endpoints own their own error UI, and a rejected
  // password there means "you typed it wrong", not "your session died" — bouncing the
  // user to the login overlay for a typo is worse than useless.
  if (r.status === 401 && typeof showLogin === 'function' && !r.url.includes('/api/auth/')) {
    showLogin();
  }
  const text = await r.text();
  try { const j = JSON.parse(text); return new Error(j.detail || j.message || text); }
  catch { return new Error(text); }
}

const API = {
  async get(url) {
    // no-store: these JSON endpoints carry no cache headers, so the browser is free to
    // heuristically cache them and serve a stale list — e.g. an image deleted on the
    // Images page reappearing when the annotator re-fetches /api/images/{id}.
    const r = await fetch(url, { cache: 'no-store' });
    if (!r.ok) throw await _apiError(r);
    return r.json();
  },
  async post(url, body) {
    const r = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!r.ok) throw await _apiError(r);
    return r.json();
  },
  async postForm(url, formData) {
    const r = await fetch(url, { method: 'POST', body: formData });
    if (!r.ok) throw await _apiError(r);
    return r.json();
  },
  async patch(url, body) {
    const r = await fetch(url, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!r.ok) throw await _apiError(r);
    return r.json();
  },
  async put(url, body) {
    const r = await fetch(url, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!r.ok) throw await _apiError(r);
    return r.json();
  },
  async delete(url) {
    const r = await fetch(url, { method: 'DELETE' });
    if (!r.ok) throw await _apiError(r);
    return r.status === 204 ? null : r.json();
  },
};

// ── App State ──────────────────────────────────────────────────────────────
const State = {
  currentPage: 'dashboard',
  activeProjectId: null,
  projects: [],
  currentProject: null,
};

// ── DOM Refs ───────────────────────────────────────────────────────────────
const els = {
  pageContent: () => document.getElementById('page-content'),
  pageTitle: () => document.getElementById('page-title'),
  statusPill: () => document.getElementById('status-pill'),
  statusText: () => document.getElementById('status-text'),
  projectCount: () => document.getElementById('project-count'),
  imageCount: () => document.getElementById('image-count'),
  projectSelect: () => document.getElementById('active-project-select'),
  modalOverlay: () => document.getElementById('modal-overlay'),
  modalTitle: () => document.getElementById('modal-title'),
  modalBody: () => document.getElementById('modal-body'),
};

// ── Modal ──────────────────────────────────────────────────────────────────
function openModal(title, bodyHTML, onOpen) {
  els.modalTitle().textContent = title;
  els.modalBody().innerHTML = bodyHTML;
  els.modalOverlay().classList.remove('hidden');
  if (onOpen) onOpen();
}

function closeModal() {
  els.modalOverlay().classList.add('hidden');
}

// ── Confirm Dialog ──────────────────────────────────────────────────────────
function confirmDialog(title, message, onConfirm) {
  openModal(title, `
    <p style="margin:0 0 24px;color:var(--text-muted);line-height:1.6">${message}</p>
    <div style="display:flex;gap:10px;justify-content:flex-end">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-danger" id="confirm-dialog-ok">Delete</button>
    </div>`);
  document.getElementById('confirm-dialog-ok').addEventListener('click', () => {
    closeModal();
    onConfirm();
  });
}

// ── Status ─────────────────────────────────────────────────────────────────
function setStatus(text, type = 'ready') {
  const pill = els.statusPill();
  pill.className = `status-pill ${type}`;
  els.statusText().textContent = text;
}

// ── Navigation ─────────────────────────────────────────────────────────────
function navigate(page) {
  State.currentPage = page;
  document.querySelectorAll('.nav-item').forEach(el => {
    el.classList.toggle('active', el.dataset.page === page);
  });
  const titles = {
    dashboard: '// DASHBOARD',
    projects: '// PROJECTS',
    images: '// IMAGES',
    labels: '// LABELS',
    annotate: '// ANNOTATE',
    split: '// TRAIN / VAL SPLIT',
    train: '// TRAIN MODEL',
    results: '// RESULTS',
    export: '// EXPORT MODEL',
    inference: '// INFERENCE',
    jobs: '// GPU JOBS',
    users: '// USERS',
  };
  els.pageTitle().textContent = titles[page] || `// ${page.toUpperCase()}`;
  renderPage(page);
}

// ── Project task type ──────────────────────────────────────────────────────
// 'detection' (YOLO) or 'ocr' (PaddleOCR text recognition), fixed at create time.

function _isOcr() {
  // currentProject is the authority, but updateProjectSelect() refreshes State.projects
  // without touching it — so fall back to the list to avoid acting on a stale type.
  const p = State.currentProject
        || State.projects.find(x => x.id === State.activeProjectId);
  return (p?.task_type || 'detection') === 'ocr';
}

// Pages that make no sense for an OCR project: every quad is label "text" (no class
// list), and Configure is a YOLO hyperparameter form — the OCR Train page carries its own.
const OCR_HIDDEN_PAGES = ['labels'];

function applyTaskTypeNav() {
  const ocr = _isOcr();
  document.querySelectorAll('.nav-item').forEach(el => {
    if (OCR_HIDDEN_PAGES.includes(el.dataset.page)) {
      el.classList.toggle('hidden', ocr);
    }
  });
  // Stranded on a page this project doesn't have (e.g. switched projects while on
  // Labels)? Bounce to Images rather than render a page that cannot work.
  if (ocr && OCR_HIDDEN_PAGES.includes(State.currentPage)) navigate('images');
}

// ── Page Renderer ──────────────────────────────────────────────────────────
async function renderPage(page) {
  const content = els.pageContent();
  content.innerHTML = '<div class="flex-center" style="padding:40px;color:var(--muted)">Loading...</div>';
  // The real gate. Hiding nav items alone is bypassable (stale State, direct call),
  // so the dispatcher itself decides which pipeline a page belongs to.
  const ocr = _isOcr();
  try {
    switch (page) {
      case 'dashboard': await renderDashboard(content); break;
      case 'projects': await renderProjects(content); break;
      case 'images': await renderImages(content); break;
      case 'labels': await renderLabels(content); break;
      case 'annotate': await (ocr ? renderOcrAnnotate(content) : renderAnnotate(content)); break;
      case 'split': await (ocr ? renderOcrSplit(content) : renderSplit(content)); break;
      case 'train': await (ocr ? renderOcrTrain(content) : renderTrain(content)); break;
      case 'results': await (ocr ? renderOcrResults(content) : renderResults(content)); break;
      case 'export': await (ocr ? renderOcrExport(content) : renderExport(content)); break;
      case 'inference': await (ocr ? renderOcrInference(content) : renderInference(content)); break;
      // System pages — not tied to a project, so they sit outside the task-type split.
      case 'jobs': await renderJobs(content); break;
      case 'users': await renderUsers(content); break;
      default: content.innerHTML = '<p class="text-muted text-center" style="padding:40px">Page not found</p>';
    }
  } catch (e) {
    content.innerHTML = `<div style="padding:24px;color:var(--error)">Error: ${e.message}</div>`;
  }
}

// ── Dashboard ──────────────────────────────────────────────────────────────
let _dashPoller = null;
let _gpuHistory = {};    // gpu index → [{util, mem}] rolling samples
let _dashSig = null;
const _GPU_CAP = 60;

async function renderDashboard(el) {
  if (_dashPoller) { clearInterval(_dashPoller); _dashPoller = null; }
  const projects = await API.get('/api/projects/');
  State.projects = projects;
  _gpuHistory = {}; _dashSig = null;

  el.innerHTML = `
    <div class="grid-3 section-gap">
      <div class="card"><div class="stat">
        <div class="stat-label">Total Projects</div>
        <div class="stat-value accent">${projects.length}</div>
        <div class="stat-sub">Active workspaces</div>
      </div></div>
      <div class="card"><div class="stat">
        <div class="stat-label">GPU VRAM Available</div>
        <div class="stat-value orange" id="tile-slots">—</div>
        <div class="stat-sub">free now / total</div>
      </div></div>
      <div class="card"><div class="stat">
        <div class="stat-label">Disk Free</div>
        <div class="stat-value purple" id="tile-disk">—</div>
        <div class="stat-sub">on the data volume</div>
      </div></div>
    </div>

    <div class="grid-2 section-gap">
      <div class="card">
        <div class="card-header">
          <div class="card-title">GPU Monitor</div>
          <span class="text-muted" style="font-size:11px">live · this machine</span>
        </div>
        <div class="card-body" id="gpu-mon-body"><div class="empty-state">Loading GPU…</div></div>
      </div>
      <div class="card">
        <div class="card-header"><div class="card-title">System</div></div>
        <div class="card-body" id="system-body"><div class="empty-state">Loading…</div></div>
      </div>
    </div>

    <div class="card section-gap">
      <div class="card-header">
        <div class="card-title">GPU Queue</div>
        <span class="text-muted" style="font-size:11px" id="jobs-mini-sub">what is training now</span>
      </div>
      <div class="card-body" style="padding:0" id="jobs-mini"><div class="empty-state">Loading…</div></div>
    </div>

    <div class="grid-2 section-gap">
      <div class="card">
        <div class="card-header">
          <div class="card-title">Annotation Progress</div>
          <span class="text-muted" style="font-size:11px">annotated / total</span>
        </div>
        <div class="card-body" style="padding:0" id="annot-progress"><div class="empty-state">Loading…</div></div>
      </div>
      <div class="card">
        <div class="card-header">
          <div class="card-title">Training Status</div>
          <span class="text-muted" style="font-size:11px">latest run · your projects</span>
        </div>
        <div class="card-body" style="padding:0" id="train-status-body"><div class="empty-state">Loading…</div></div>
      </div>
    </div>
  `;

  _renderAnnotProgress(projects);   // from the projects already fetched (annotation changes slowly)

  // Poll: GPU + jobs + system every 2s, training summary every 4th tick (~8s). Self-stops off-page.
  let _dashInFlight = false;
  const tick = async (n) => {
    if (State.currentPage !== 'dashboard') {
      if (_dashPoller) { clearInterval(_dashPoller); _dashPoller = null; }
      return;
    }
    if (document.hidden || _dashInFlight) return;
    _dashInFlight = true;
    try {
      try { _paintGpu(await API.get('/api/training/gpu-stats')); } catch (e) { /* ignore */ }
      try { _paintJobsMini(await API.get('/api/jobs/')); } catch (e) { /* ignore */ }
      try { _paintSystem(await API.get('/api/training/system-stats')); } catch (e) { /* ignore */ }
      if (n % 4 === 0) {
        try { _paintTrainStatus(await API.get('/api/training/dashboard-summary')); } catch (e) { /* ignore */ }
      }
    } finally {
      _dashInFlight = false;
    }
  };
  let _n = 0;
  await tick(0);
  _dashPoller = setInterval(() => { _n++; tick(_n); }, 2000);
}

function _bar(pct, color) {
  const w = Math.max(0, Math.min(100, pct));
  return `<div style="height:8px;background:rgba(255,255,255,0.08);border-radius:4px;overflow:hidden">
    <div style="width:${w}%;height:100%;background:${color}"></div></div>`;
}

function _paintJobsMini(j) {
  const body = document.getElementById('jobs-mini');
  const running = Array.isArray(j.running) ? j.running : (j.running ? [j.running] : []);
  // (The VRAM tile is driven by _paintGpu with the real usage; the queue's reserved figure is
  // shown in this card's header instead.)
  const hdr = document.getElementById('jobs-mini-sub');
  if (hdr) hdr.textContent = j.vram_total_gb
    ? `~${j.vram_reserved_gb || 0}/${j.vram_total_gb} GB reserved`
    : '';
  if (!body) return;
  const KIND = { yolo: 'YOLO', anomaly: 'Anomaly', ocr: 'OCR', 'ocr-export': 'OCR export' };
  if (!running.length && !j.queue_length) {
    body.innerHTML = '<div class="empty-state">GPU idle — nothing queued</div>';
    return;
  }
  body.innerHTML =
    running.map(r => {
      const m = r.metrics || {};
      const bits = [];
      if (m.epoch != null && m.epochs != null) bits.push(`epoch ${m.epoch}/${m.epochs}`);
      if (m.map50 != null) bits.push(`best mAP ${m.map50}`);
      if (m.elapsed) bits.push(`${m.elapsed}`);
      if (m.eta && m.eta !== 'calculating...') bits.push(`ETA ${m.eta}`);
      const metaLine = bits.length
        ? `<div class="text-muted" style="font-size:10px;margin-top:3px">${bits.join(' · ')}</div>` : '';
      return `<div style="padding:9px 18px;border-bottom:1px solid var(--border)">
        <div class="flex-between">
          <div style="font-size:12px">${KIND[r.kind] || r.kind} — ${_esc(r.project_name)}
            <span class="text-muted" style="font-size:10px">run ${r.run_id} · ${_esc(r.user)}</span></div>
          <span class="tag orange">running</span>
        </div>${metaLine}</div>`;
    }).join('')
    + (j.queue_length ? `<div class="text-muted" style="padding:9px 18px;font-size:12px">${j.queue_length} queued</div>` : '');
}

function _paintSystem(s) {
  const body = document.getElementById('system-body');
  const tileDisk = document.getElementById('tile-disk');
  if (tileDisk && s.disk) tileDisk.textContent = `${s.disk.free_gb} GB`;
  if (!body) return;
  const row = (label, pct, txt, color) => `
    <div style="margin-bottom:12px">
      <div class="flex-between" style="margin-bottom:4px">
        <div style="font-size:12px;font-weight:600">${label}</div>
        <div class="text-muted" style="font-size:11px">${txt}</div>
      </div>${_bar(pct, color)}</div>`;
  body.innerHTML =
    row('CPU', s.cpu_pct, `${s.cpu_pct}% · ${s.cpu_count} cores`, '#38bdf8')
    + row('RAM', s.mem.pct, `${s.mem.used_gb} / ${s.mem.total_gb} GB`, '#a855f7')
    + row('Disk', s.disk.pct, `${s.disk.used_gb} / ${s.disk.total_gb} GB · ${s.disk.free_gb} free`, '#f59e0b');
}

function _renderAnnotProgress(projects) {
  const body = document.getElementById('annot-progress');
  if (!body) return;
  if (!projects.length) { body.innerHTML = '<div class="empty-state">No projects yet</div>'; return; }
  const rows = projects.map(p => ({
    p, pct: p.image_count ? Math.round(p.annotated_count / p.image_count * 100) : 0,
  })).sort((a, b) => b.pct - a.pct);   // highest % first
  body.innerHTML = rows.map(({ p, pct }) => `
    <div style="padding:10px 18px;border-bottom:1px solid var(--border)">
      <div class="flex-between" style="margin-bottom:4px">
        <div style="font-size:12px;font-weight:600">${_esc(p.name)}</div>
        <div class="text-muted" style="font-size:11px">${p.annotated_count}/${p.image_count} · ${pct}%</div>
      </div>${_bar(pct, pct >= 100 ? '#38bdf8' : '#38bdf8')}</div>`).join('');
}

function _paintGpu(data) {
  const body = document.getElementById('gpu-mon-body');
  if (!body) return;
  const gpus = (data && data.gpus) || [];
  if (!gpus.length) { body.innerHTML = '<div class="empty-state">No GPU detected on this machine</div>'; return; }
  if (body.dataset.n !== String(gpus.length)) {
    body.dataset.n = String(gpus.length);
    body.innerHTML = gpus.map(g => `
      <div style="margin-bottom:14px">
        <div class="flex-between" style="margin-bottom:4px">
          <div style="font-size:13px;font-weight:600">GPU ${g.index} — ${_esc(g.name)}</div>
          <div class="text-muted" id="gpu-txt-${g.index}" style="font-size:11px"></div>
        </div>
        <canvas id="gpu-cv-${g.index}" style="width:100%;height:120px;display:block"></canvas>
      </div>`).join('');
  }
  for (const g of gpus) {
    const mempct = g.mem_total_mb ? (g.mem_used_mb / g.mem_total_mb * 100) : 0;
    const h = (_gpuHistory[g.index] = _gpuHistory[g.index] || []);
    h.push({ util: g.util == null ? null : g.util, mem: mempct });
    if (h.length > _GPU_CAP) h.shift();
    const txt = document.getElementById(`gpu-txt-${g.index}`);
    if (txt) txt.textContent =
      `${g.util == null ? 'util n/a' : 'util ' + g.util.toFixed(0) + '%'}`
      + ` · mem ${(g.mem_used_mb / 1024).toFixed(1)}/${(g.mem_total_mb / 1024).toFixed(1)} GB`
      + `${g.temp == null ? '' : ' · ' + g.temp.toFixed(0) + '°C'}`;
    const cv = document.getElementById(`gpu-cv-${g.index}`);
    if (cv) _drawGpuChart(cv, h);
  }
  // Tile shows AVAILABLE (free) VRAM now. Prefer torch's mem_get_info (matches the Train page);
  // fall back to nvidia-smi total−used.
  const tile = document.getElementById('tile-slots');
  if (tile) {
    if (data.free_vram_gb != null && data.total_vram_gb) {
      tile.textContent = `${data.free_vram_gb}/${data.total_vram_gb.toFixed(0)} GB`;
    } else {
      const used = gpus.reduce((a, g) => a + (g.mem_used_mb || 0), 0) / 1024;
      const total = gpus.reduce((a, g) => a + (g.mem_total_mb || 0), 0) / 1024;
      if (total) tile.textContent = `${Math.max(0, total - used).toFixed(1)}/${total.toFixed(0)} GB`;
    }
  }
}

/** Rolling util%/mem% graph — a compact clone of training.js `_drawTrainChart`. */
function _drawGpuChart(cv, hist) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || 300, hgt = cv.clientHeight || 120;
  cv.width = w * dpr; cv.height = hgt * dpr;
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, hgt);
  const padL = 26, padR = 8, padT = 10, padB = 6;
  const pw = w - padL - padR, ph = hgt - padT - padB;
  const yFor = v => padT + ph * (1 - v / 100);
  ctx.font = '9px monospace'; ctx.lineWidth = 1;
  [0, 50, 100].forEach(v => {
    const y = yFor(v);
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillStyle = 'rgba(255,255,255,0.4)'; ctx.fillText(String(v), 2, y + 3);
  });
  const n = hist.length;
  const xFor = i => padL + pw * (i / Math.max(1, n - 1));
  const line = (key, color) => {
    ctx.strokeStyle = color; ctx.lineWidth = 1.5;
    ctx.beginPath(); let started = false;
    hist.forEach((s, i) => {
      const v = s[key];
      if (v == null) { started = false; return; }
      const x = xFor(i), y = yFor(v);
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  if (n >= 2) { line('mem', '#a855f7'); line('util', '#38bdf8'); }
  ctx.fillStyle = '#38bdf8'; ctx.fillText('util', w - 74, 9);
  ctx.fillStyle = '#a855f7'; ctx.fillText('mem%', w - 42, 9);
}

function _paintTrainStatus(list) {
  const body = document.getElementById('train-status-body');
  if (!body) return;
  const sig = JSON.stringify((list || []).map(p => [p.project_id, p.latest_run && p.latest_run.status, p.latest_model && p.latest_model.run_id]));
  if (sig === _dashSig && body.innerHTML) return;
  _dashSig = sig;
  if (!list || !list.length) { body.innerHTML = '<div class="empty-state">No projects yet</div>'; return; }
  const badge = st => {
    const m = {
      done: ['green', 'success'], failed: ['error', 'failed'],
      running: ['orange', 'running'], queued: ['orange', 'pending'], pending: ['orange', 'pending'],
      stopped: ['muted', 'stopped'], cancelled: ['muted', 'cancelled'], interrupted: ['error', 'interrupted'],
    };
    const [c, l] = m[st] || ['muted', '— no runs'];
    return `<span class="tag ${c}">${l}</span>`;
  };
  body.innerHTML = list.map(p => {
    const lr = p.latest_run;
    const sub = lr
      ? `${_esc(lr.model_variant || '')}${lr.status === 'done' && lr.best_map != null ? ` · mAP ${lr.best_map}` : ''} · run ${lr.id}`
      : 'no runs yet';
    return `<div class="flex-between" style="padding:12px 18px;border-bottom:1px solid var(--border)">
      <div style="min-width:0">
        <div style="font-size:13px;font-weight:600">${_esc(p.name)} <span class="text-muted" style="font-size:10px">${_esc(p.task_type || '')}</span></div>
        <div class="text-muted" style="font-size:11px;margin-top:2px">${sub}</div>
      </div>
      <div style="text-align:right">${badge(lr && lr.status)}</div>
    </div>`;
  }).join('');
}

function statusTag(s) {
  return { created: 'muted', annotating: 'purple', training: 'orange', done: 'green' }[s] || 'muted';
}

// ── Projects Page ──────────────────────────────────────────────────────────
async function renderProjects(el) {
  const projects = await API.get('/api/projects/');
  el.innerHTML = `
    <div class="flex-between mb-16">
      <div class="text-muted">${projects.length} project(s) total</div>
      <div style="display:flex;gap:6px">
        <button class="btn btn-secondary btn-sm" onclick="importProject()" title="Import a .vfproj archive">↑ Import .vfproj</button>
        <button class="btn btn-secondary btn-sm" onclick="openFolderImportModal()" title="Import an images/ + annotations/ folder from disk">Import Folder</button>
        <button class="btn btn-primary btn-sm" onclick="openNewProjectModal()">+ New Project</button>
      </div>
    </div>
    <input type="file" id="import-project-input" accept=".vfproj,.zip" style="display:none"
           onchange="onImportProjectFile(event)">
    </input>
    <div class="card">
      <table class="table">
        <thead>
          <tr><th>Name</th><th>Type</th><th>Images</th><th>Annotated</th><th>Status</th><th>Created</th><th></th></tr>
        </thead>
        <tbody>
          ${projects.length === 0 ? `<tr><td colspan="7"><div class="empty-state"><div class="empty-icon">DIR</div><p>No projects yet</p></div></td></tr>` :
      projects.map(p => `
              <tr>
                <td style="font-weight:600">${p.name}</td>
                <td>${p.task_type === 'ocr'
                       ? `<span class="tag purple">OCR · ${(p.ocr_lang || 'en').toUpperCase()}</span>`
                       : `<span class="tag muted">Detection</span>`}</td>
                <td>${p.image_count}</td>
                <td>${p.annotated_count}</td>
                <td><span class="tag ${statusTag(p.status)}">${p.status}</span></td>
                <td class="text-muted">${new Date(p.created_at).toLocaleDateString()}</td>
                <td style="display:flex;gap:6px;flex-wrap:wrap">
                  <button class="btn btn-secondary btn-sm" onclick="setActiveProject(${p.id})">Select</button>
                  <button class="btn btn-secondary btn-sm" onclick="openSyncDataDialog(${p.id}, '${p.name.replace(/'/g, "\\'")}')" title="Scan this project's data folder and import any images missing from the database">Sync</button>
                  <button class="btn btn-secondary btn-sm" onclick="openProjectSettings(${p.id})">Settings</button>
                  <button class="btn btn-secondary btn-sm" onclick="exportProject(${p.id}, '${p.name.replace(/'/g, "\\'")}')" title="Download project as .vfproj">↓ .vfproj</button>
                  <button class="btn btn-secondary btn-sm" onclick="mergeVfprojInto(${p.id})" title="Add only the NEW images (+ their labels) from a .vfproj into this project — duplicate filenames / identical images are skipped">↑ Add .vfproj</button>
                  ${p.task_type === 'ocr' ? '' :
                    `<button class="btn btn-secondary btn-sm" onclick="exportYoloDataset(${p.id}, '${p.name.replace(/'/g, "\\'")}')" title="Download YOLO-ready ZIP (images + labels + classes.txt + data.yaml)">↓ YOLO</button>`}
                  <button class="btn btn-danger btn-sm" onclick="deleteProject(${p.id}, '${p.name.replace(/'/g, "\\'")}')">Delete</button>
                </td>
              </tr>`).join('')}
        </tbody>
      </table>
    </div>`;
}

// ── Images Page ────────────────────────────────────────────────────────────
let _selectedImageIds = new Set();
let _allImageIds = [];
let _imgDragJustEnded = false;

// Scan a project's data folder → import images the DB is missing, with a live 0-100% dialog
// (SSE) that ends on a summary of images + annotations + how many were newly imported.
function openSyncDataDialog(pid, name) {
  openModal(`Sync data — ${name}`, `
    <div style="margin-bottom:8px">
      <div style="font-size:12px;color:var(--text-muted);margin-bottom:8px">
        Scanning the folder and importing any images missing from the database…
      </div>
      <div style="height:10px;background:var(--panel,#11131a);border:1px solid var(--border-dark,#0f3460);border-radius:4px;overflow:hidden">
        <div id="sync-bar" style="height:100%;width:0%;background:linear-gradient(90deg,#0284c7,#38bdf8);transition:width .2s"></div>
      </div>
      <div style="display:flex;justify-content:space-between;margin-top:6px;font-size:12px">
        <span id="sync-pct">0%</span><span id="sync-added" class="text-muted"></span>
      </div>
      <div id="sync-detail" style="margin-top:14px"></div>
    </div>
    <div class="flex gap-8" style="justify-content:flex-end">
      <button class="btn btn-secondary" id="sync-close-btn"
              onclick="closeModal(); renderPage('projects')" disabled>Close</button>
    </div>`);

  const bar = document.getElementById('sync-bar');
  const pct = document.getElementById('sync-pct');
  const addedEl = document.getElementById('sync-added');
  const detail = document.getElementById('sync-detail');
  const finish = () => { const b = document.getElementById('sync-close-btn'); if (b) b.disabled = false; };

  const es = new EventSource(`/api/images/${pid}/sync-stream`);
  es.onmessage = (ev) => {
    let d; try { d = JSON.parse(ev.data); } catch (e) { return; }
    if (typeof d.progress === 'number') { bar.style.width = d.progress + '%'; pct.textContent = d.progress + '%'; }
    if (typeof d.added === 'number') addedEl.textContent = `+${d.added} new`;
    if (d.done) {
      es.close();
      bar.style.width = '100%'; pct.textContent = '100%';
      const tile = (v, label, col) => `
        <div style="flex:1;min-width:100px;padding:12px;background:${col}14;border:1px solid ${col}44;border-radius:8px;text-align:center">
          <div style="font-size:22px;font-weight:700;font-family:var(--font-mono);color:${col}">${v}</div>
          <div style="font-size:11px;color:var(--muted)">${label}</div>
        </div>`;
      detail.innerHTML = `<div style="display:flex;gap:10px;flex-wrap:wrap">
        ${tile(d.images, 'images', '#38bdf8')}
        ${tile(d.annotated, 'annotations', '#4ade80')}
        ${tile('+' + d.added, 'imported', d.added ? '#fbbf24' : '#6c7a9c')}
      </div>`;
      finish();
    }
  };
  es.onerror = () => {
    es.close();
    detail.innerHTML = '<div style="color:var(--error);font-size:12px">Sync failed — check the server log.</div>';
    finish();
  };
}

// Windowed thumbnail rendering. A project with thousands of images would build ~7 DOM nodes
// each up front (tens of thousands of nodes) — that, not the list API, is what makes the grid
// feel slow. Render one batch, then append more as the user scrolls (IntersectionObserver on
// a sentinel). Keeps the DOM small and the initial paint fast regardless of project size.
const _THUMB_BATCH = 250;
let _thumbWindow = { list: [], shown: 0, observer: null };

function _renderThumbs(grid, images) {
  if (!grid) return;
  if (_thumbWindow.observer) { _thumbWindow.observer.disconnect(); _thumbWindow.observer = null; }
  _thumbWindow.list = images || [];
  _thumbWindow.shown = 0;
  if (!_thumbWindow.list.length) { grid.innerHTML = _thumbsHTML(_thumbWindow.list); return; }
  grid.innerHTML = '';
  _appendThumbBatch(grid);
}

function _appendThumbBatch(grid) {
  const old = document.getElementById('thumb-sentinel');
  if (old) old.remove();
  const { list, shown } = _thumbWindow;
  const next = list.slice(shown, shown + _THUMB_BATCH);
  if (next.length) {
    grid.insertAdjacentHTML('beforeend', _thumbsHTML(next));
    _thumbWindow.shown += next.length;
  }
  if (_thumbWindow.shown < list.length) {
    const sentinel = document.createElement('div');
    sentinel.id = 'thumb-sentinel';
    sentinel.style.cssText = 'grid-column:1/-1;height:1px';
    grid.appendChild(sentinel);
    if (!_thumbWindow.observer) {
      _thumbWindow.observer = new IntersectionObserver(
        (es) => { if (es.some(e => e.isIntersecting)) _appendThumbBatch(grid); },
        { rootMargin: '800px' });
    }
    _thumbWindow.observer.observe(sentinel);
  } else if (_thumbWindow.observer) {
    _thumbWindow.observer.disconnect(); _thumbWindow.observer = null;
  }
}

function _thumbsHTML(images) {
  if (images.length === 0)
    return '<div class="text-muted text-center" style="grid-column:1/-1;padding:24px">No images yet</div>';
  return images.map(img => `
    <div class="thumb ${img.annotated ? 'annotated' : ''}" id="thumb-${img.id}" title="${img.filename}"
         onclick="toggleImageSelect(${img.id})"
         style="cursor:pointer;position:relative;padding:0;overflow:hidden;user-select:none">
      <img src="/api/images/thumb/${img.id}?t=${img.mtime || 0}" alt="${img.filename}" draggable="false"
           loading="lazy" decoding="async" width="160" height="160"
           style="width:100%;height:100%;object-fit:cover;display:block;pointer-events:none;user-select:none">
      ${img.annotated ? '<div class="thumb-badge" style="position:absolute;bottom:4px;right:4px">OK</div>' : ''}
      <div class="thumb-select-overlay" id="sel-${img.id}"
           style="display:none;position:absolute;inset:0;background:rgba(56,189,248,0.35);border:2px solid var(--accent);pointer-events:none">
        <div style="position:absolute;top:4px;left:4px;background:var(--accent);color:#fff;border-radius:50%;width:20px;height:20px;display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:700">OK</div>
      </div>
      <button onclick="event.stopPropagation();deleteImage(${img.id})" title="Delete image" class="img-del-btn"
              style="position:absolute;top:4px;right:4px;background:rgba(220,38,38,0.9);border:none;color:#fff;border-radius:4px;width:22px;height:22px;cursor:pointer;font-size:13px;display:flex;align-items:center;justify-content:center;opacity:0;transition:opacity .15s;z-index:10">&times;</button>
    </div>`).join('');
}

let _stagingSelected = new Set();

function _stagingThumbsHTML(files, projectId) {
  if (files.length === 0) return '<div class="text-muted" style="font-size:12px;padding:8px 0">No staged images yet.</div>';
  return `
    <div style="display:flex;align-items:center;gap:8px;margin-top:10px;margin-bottom:4px;flex-wrap:wrap">
      <span style="font-size:11px;font-weight:600;color:var(--text-muted);text-transform:uppercase;letter-spacing:.06em">
        Staged (${files.length} image${files.length !== 1 ? 's' : ''})
      </span>
      <button class="btn btn-secondary btn-sm" onclick="toggleStagingSelectAll()" id="staging-sel-all-btn">Select All</button>
      <button class="btn btn-danger btn-sm" id="staging-del-sel-btn" style="display:none" onclick="deleteSelectedStaging()">Delete Selected</button>
    </div>
    <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(90px,1fr));gap:6px;max-height:260px;overflow-y:auto">
      ${files.map(f => {
        const enc = encodeURIComponent(f.filename);
        const esc = f.filename.replace(/'/g, "\\'");
        const bust = `?t=${f.mtime || 0}`;   // refetch after rotate/resize/crop
        return `
        <div class="staging-thumb" id="stg-${enc}"
             onclick="toggleStagingSelect('${esc}')"
             title="${f.filename}"
             style="position:relative;aspect-ratio:1;border-radius:6px;overflow:hidden;background:#1a1a2e;cursor:pointer;box-sizing:border-box;border:2px solid transparent;transition:border-color .15s">
          <img src="/api/images/staging/file/${projectId}/${enc}${bust}"
               style="width:100%;height:100%;object-fit:cover;display:block;pointer-events:none">
          <div style="position:absolute;bottom:0;left:0;right:0;background:rgba(0,0,0,0.65);font-size:9px;color:#fff;padding:2px 4px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;pointer-events:none">${f.filename}</div>
          <div class="stg-sel-check" style="display:none;position:absolute;top:3px;left:3px;width:16px;height:16px;border-radius:50%;background:var(--accent);color:#fff;font-size:9px;font-weight:700;align-items:center;justify-content:center;pointer-events:none">OK</div>
          <button onclick="event.stopPropagation();openStagingEditor('${esc}')" title="Edit / retouch"
                  class="stg-del-btn"
                  style="position:absolute;top:3px;right:49px;background:rgba(90,90,220,0.9);border:none;color:#fff;border-radius:4px;width:20px;height:20px;cursor:pointer;font-size:11px;display:flex;align-items:center;justify-content:center;opacity:0;transition:opacity .15s;z-index:10">E</button>
          <a href="/api/images/staging/file/${projectId}/${enc}" download="${f.filename}"
             onclick="event.stopPropagation()" title="Download"
             class="stg-del-btn"
             style="position:absolute;top:3px;right:26px;background:rgba(30,100,220,0.85);border:none;color:#fff;border-radius:4px;width:20px;height:20px;cursor:pointer;font-size:11px;display:flex;align-items:center;justify-content:center;opacity:0;transition:opacity .15s;z-index:10;text-decoration:none">DL</a>
          <button onclick="event.stopPropagation();deleteStagingFile('${esc}')" title="Delete"
                  class="stg-del-btn"
                  style="position:absolute;top:3px;right:3px;background:rgba(220,38,38,0.9);border:none;color:#fff;border-radius:4px;width:20px;height:20px;cursor:pointer;font-size:11px;display:flex;align-items:center;justify-content:center;opacity:0;transition:opacity .15s;z-index:10">&times;</button>
        </div>`;
      }).join('')}
    </div>`;
}

let _allProjectImages = [];
let _imageLabelMap = {};   // {image_id: [label, ...]}
let _imageSplitFileSet = new Set();
let _imageSplitIdSet = new Set();

function _imgIsInSplit(img) {
  return (img.id != null && _imageSplitIdSet.has(img.id)) || _imageSplitFileSet.has(img.filename);
}

async function renderImages(el) {
  if (!State.activeProjectId) {
    el.innerHTML = '<div class="empty-state"><div class="empty-icon">DIR</div><p>Select a project first</p></div>';
    return;
  }
  _selectedImageIds = new Set();

  const [images, stagingData, labelMap, splitInfo] = await Promise.all([
    API.get(`/api/images/${State.activeProjectId}`),
    API.get(`/api/images/staging/list/${State.activeProjectId}`).catch(() => ({ files: [], count: 0 })),
    API.get(`/api/annotations/label-map/${State.activeProjectId}`).catch(() => ({})),
    API.get(`/api/annotations/split-info/${State.activeProjectId}`).catch(() => null),
  ]);
  _allProjectImages = images;
  _imageLabelMap = labelMap;
  _imageSplitFileSet = new Set();
  _imageSplitIdSet = new Set();
  if (splitInfo) {
    for (const sp of ['train', 'val', 'test']) {
      for (const item of (splitInfo[sp] || [])) {
        if (item.filename) _imageSplitFileSet.add(item.filename);
        if (item.id != null) _imageSplitIdSet.add(item.id);
      }
    }
  }
  const unsplitCount = images.filter(img => !_imgIsInSplit(img)).length;
  _allImageIds = images.map(i => i.id);
  const staged = stagingData.files || [];
  const pid = State.activeProjectId;

  // Collect all distinct labels used across annotations
  const usedLabels = [...new Set(Object.values(labelMap).flat())].filter(l => l !== '__ignore__').sort();
  // The camera folder is configured per project; surface it so it is obvious which one
  // this page would pull from.
  API.get(`/api/projects/${pid}`).then(pr => {
    const h = document.getElementById('pi-dir-hint');
    const host = (pr.pi_sftp || {}).host;
    if (h) h.textContent = host ? `→ ${host}` : 'no camera set — Project Settings';
  }).catch(() => {});

  el.innerHTML = `
    <!-- ── STAGING INBOX ── -->
    <div class="card section-gap">
      <div class="card-header">
        <div class="card-title">Staging Inbox</div>
        <span class="text-muted">${staged.length} staged · prepare before adding to project</span>
      </div>
      <div class="card-body" style="display:flex;flex-direction:column;gap:16px">

        <!-- Upload drop zone -->
        <div class="drop-zone" id="staging-drop-zone">
          <div class="drop-icon">UP</div>
          <p>Click to pick image(s), or drag &amp; drop here</p>
          <small>Pick one or many images, or drop them here. For a whole folder use “Upload from Folder”. JPG, PNG, BMP, WebP, TIFF</small>
          <input type="file" id="staging-file-input" multiple accept="image/*" style="display:none">
          <input type="file" id="staging-folder-input" webkitdirectory directory multiple style="display:none">
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
          <button class="btn btn-secondary btn-sm" onclick="pickStagingFolder()"
                  title="Choose a folder — every image inside it (sub-folders included) is staged in one go">Upload from Folder</button>
          <span class="text-muted" style="font-size:11px">Uploads all images inside the chosen folder (sub-folders included).</span>
          <button class="btn btn-secondary btn-sm" onclick="openPiPicker(${pid})" style="margin-left:auto"
                  title="Browse the camera over SFTP and pick which images to import">Pi (SFTP)</button>
          <span class="text-muted" style="font-size:11px" id="pi-dir-hint"></span>
        </div>
        <div id="staging-upload-progress"></div>

        <!-- Staged thumbnails -->
        <div id="staging-thumbs-wrap">
          ${staged.length > 0 ? _stagingThumbsHTML(staged, pid) : ''}
        </div>

        <!-- Optional: Crop -->
        <details id="staging-crop-details" style="border:1px solid var(--border);border-radius:8px;padding:10px 14px"
          ontoggle="if(this.open && document.getElementById('sc-ref-img')?.value) loadCropPreview(document.getElementById('sc-ref-img').value)">
          <summary style="cursor:pointer;font-weight:600;font-size:13px;color:var(--accent);user-select:none">
            Crop (optional)
          </summary>
          <div style="margin-top:12px;display:flex;flex-direction:column;gap:12px">
            ${staged.length === 0 ? '<p style="font-size:12px;color:var(--text-muted);margin:0">No staged images yet.</p>' : `
            <!-- Image picker -->
            <div class="form-group" style="margin:0">
              <label class="form-label">Reference image — drag to define ROI</label>
              <select class="form-select" id="sc-ref-img" onchange="loadCropPreview(this.value)">
                ${staged.map(f => `<option value="${encodeURIComponent(f.filename)}">${f.filename} (${f.width}×${f.height})</option>`).join('')}
              </select>
            </div>

            <!-- Canvas ROI -->
            <div style="position:relative;border-radius:8px;overflow:hidden;background:#11131a;border:1px solid rgba(255,255,255,0.1)">
              <canvas id="sc-canvas"
                style="display:block;cursor:crosshair"
                onmousedown="cropCanvasDown(event)"
                onmousemove="cropCanvasMove(event)"
                onmouseup="cropCanvasUp(event)"
                onmouseleave="cropCanvasUp(event)">
              </canvas>
              <div id="sc-roi-hint" style="position:absolute;top:8px;left:8px;font-size:11px;color:#fff;background:rgba(0,0,0,0.55);padding:2px 10px;border-radius:4px;pointer-events:none">
                Drag to select crop region
              </div>
            </div>

            <!-- Numeric ROI inputs -->
            <div class="config-grid">
              <div class="form-group">
                <label class="form-label">X <span style="color:var(--text-muted);font-size:10px">left px</span></label>
                <input class="form-input" id="sc-x" type="number" value="0" min="0" oninput="redrawCropRect()">
              </div>
              <div class="form-group">
                <label class="form-label">Y <span style="color:var(--text-muted);font-size:10px">top px</span></label>
                <input class="form-input" id="sc-y" type="number" value="0" min="0" oninput="redrawCropRect()">
              </div>
              <div class="form-group">
                <label class="form-label">Width <span style="color:var(--text-muted);font-size:10px">px</span></label>
                <input class="form-input" id="sc-w" type="number" value="640" min="1" oninput="redrawCropRect()">
              </div>
              <div class="form-group">
                <label class="form-label">Height <span style="color:var(--text-muted);font-size:10px">px</span></label>
                <input class="form-input" id="sc-h" type="number" value="640" min="1" oninput="redrawCropRect()">
              </div>
              <div class="form-group" style="grid-column:1/-1">
                <label style="display:flex;align-items:center;gap:8px;cursor:pointer;font-size:13px">
                  <input type="checkbox" id="sc-keep" style="width:14px;height:14px;accent-color:var(--accent)"
                    onchange="document.getElementById('sc-suffix-row').style.display=this.checked?'flex':'none'">
                  Save As new files (keep originals)
                </label>
              </div>
              <div class="form-group" id="sc-suffix-row" style="display:none;grid-column:1/-1;align-items:center;gap:8px">
                <label class="form-label" style="white-space:nowrap;margin:0">Suffix</label>
                <input class="form-input" id="sc-suffix" type="text" value="_crop" placeholder="_crop" style="max-width:160px">
                <span style="font-size:11px;color:var(--text-muted)">e.g. image<b>_crop</b>.jpg</span>
              </div>
            </div>
            <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
              <button class="btn btn-secondary btn-sm" onclick="applyStagingCrop()">
                Apply Crop to ${staged.length} staged image(s)
              </button>
              <button class="btn btn-secondary btn-sm" onclick="resetCropROI()" style="opacity:0.7">↺ Reset ROI</button>
            </div>
            <div id="sc-result"></div>
            `}
          </div>
        </details>

        <!-- Optional: Resize -->
        <details id="staging-resize-details" style="border:1px solid var(--border);border-radius:8px;padding:10px 14px">
          <summary style="cursor:pointer;font-weight:600;font-size:13px;color:var(--accent);user-select:none">
            Resize (optional)
          </summary>
          <div style="margin-top:12px">
            <p style="font-size:12px;color:var(--text-muted);margin:0 0 12px">
              Shrink staged images before they enter the project. Runs before transfer, so no annotations exist yet — nothing to rescale.
            </p>
            <div class="config-grid">
              <div class="form-group">
                <label class="form-label">Mode</label>
                <select class="form-select" id="sr-mode" onchange="_srToggleMode(this.value)">
                  <option value="max_side" selected>Longest side → N px (keep aspect)</option>
                  <option value="scale">Scale by factor</option>
                  <option value="exact">Exact W × H</option>
                </select>
              </div>
              <div class="form-group" id="sr-grp-maxside">
                <label class="form-label">Longest side (px)</label>
                <input class="form-input" id="sr-max-side" type="number" value="1280" min="32" step="32">
              </div>
              <div class="form-group" id="sr-grp-scale" style="display:none">
                <label class="form-label">Scale factor <span class="text-muted" style="font-size:10px">0.5 = half</span></label>
                <input class="form-input" id="sr-scale" type="number" value="0.5" step="0.05" min="0.05" max="4">
              </div>
              <div class="form-group" id="sr-grp-w" style="display:none">
                <label class="form-label">Width</label>
                <input class="form-input" id="sr-width" type="number" value="1280" min="1">
              </div>
              <div class="form-group" id="sr-grp-h" style="display:none">
                <label class="form-label">Height</label>
                <input class="form-input" id="sr-height" type="number" value="960" min="1">
              </div>
              <div class="form-group" style="grid-column:1/-1" id="sr-grp-onlylarger">
                <label style="display:flex;align-items:center;gap:8px;cursor:pointer;font-size:13px">
                  <input type="checkbox" id="sr-only-larger" checked style="width:14px;height:14px;accent-color:var(--accent)">
                  Only downscale (skip images already smaller)
                </label>
              </div>
            </div>
            <button class="btn btn-secondary btn-sm" onclick="applyStagingResize()" ${staged.length === 0 ? 'disabled' : ''}>
              Apply Resize to ${staged.length} staged image(s)
            </button>
            <div id="sr-result" style="margin-top:8px"></div>
          </div>
        </details>

        <!-- Optional: Pre-tile -->
        <details id="staging-tile-details" style="border:1px solid var(--border);border-radius:8px;padding:10px 14px">
          <summary style="cursor:pointer;font-weight:600;font-size:13px;color:var(--accent);user-select:none">
            Pre-tile (optional)
          </summary>
          <div style="margin-top:12px">
            <p style="font-size:12px;color:var(--text-muted);margin:0 0 12px">
              Slice staged images into overlapping tiles. Best for very small defects (&lt;1% of image area).
            </p>
            <div class="config-grid">
              <div class="form-group">
                <label class="form-label">Tile Size (px)</label>
                <select class="form-select" id="st-size">
                  <option value="320">320 — very small defects</option>
                  <option value="416">416</option>
                  <option value="512">512</option>
                  <option value="640" selected>640 (recommended)</option>
                  <option value="1024">1024</option>
                </select>
              </div>
              <div class="form-group">
                <label class="form-label">Overlap — <span id="st-overlap-lbl" style="color:var(--accent);font-weight:700">20%</span></label>
                <input class="form-input" id="st-overlap" type="range" min="0" max="0.5" step="0.05" value="0.2"
                  oninput="document.getElementById('st-overlap-lbl').textContent=Math.round(this.value*100)+'%'">
              </div>
              <div class="form-group" style="grid-column:1/-1">
                <label style="display:flex;align-items:center;gap:8px;cursor:pointer;font-size:13px">
                  <input type="checkbox" id="st-keep" style="width:14px;height:14px;accent-color:var(--accent)">
                  Keep original images after tiling
                </label>
              </div>
              <div class="form-group" style="grid-column:1/-1;display:flex;align-items:center;gap:8px">
                <label class="form-label" style="white-space:nowrap;margin:0">Output prefix (Save As)</label>
                <input class="form-input" id="st-prefix" type="text" value="" placeholder="e.g. batch01"
                  style="max-width:180px">
                <span style="font-size:11px;color:var(--text-muted)">leave blank to use original name</span>
              </div>
            </div>
            <button class="btn btn-secondary btn-sm" onclick="applyStagingTile()" ${staged.length === 0 ? 'disabled' : ''}>
              Apply Tiling to ${staged.length} staged image(s)
            </button>
            <div id="st-result" style="margin-top:8px"></div>
          </div>
        </details>

        <!-- Optional: Rotate -->
        <details id="staging-rotate-details" style="border:1px solid var(--border);border-radius:8px;padding:10px 14px">
          <summary style="cursor:pointer;font-weight:600;font-size:13px;color:var(--accent);user-select:none">
            Rotate (optional)
          </summary>
          <div style="margin-top:12px;display:flex;flex-direction:column;gap:14px">
            <!-- Controls row -->
            <div style="display:flex;align-items:flex-start;gap:20px;flex-wrap:wrap">
              <!-- Angle picker -->
              <div>
                <div class="form-label" style="margin-bottom:6px">Angle (clockwise)</div>
                <div style="display:flex;gap:8px;flex-wrap:wrap">
                  ${[90, 180, 270].map(deg => `
                  <label style="display:flex;align-items:center;gap:6px;cursor:pointer;font-size:13px;
                                background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.12);
                                border-radius:6px;padding:6px 14px">
                    <input type="radio" name="sr-angle" value="${deg}" ${deg === 90 ? 'checked' : ''}
                      style="accent-color:var(--accent)"
                      onchange="document.getElementById('sr-preview-img').style.transform='rotate(${deg}deg)'">
                    ${deg}°
                  </label>`).join('')}
                </div>
              </div>

              <!-- Real image preview -->
              ${staged.length > 0 ? `
              <div style="display:flex;flex-direction:column;align-items:center;gap:6px">
                <div class="form-label">Preview</div>
                <div style="width:130px;height:130px;border-radius:8px;overflow:hidden;
                            background:#11131a;border:1px solid rgba(255,255,255,0.1);
                            display:flex;align-items:center;justify-content:center">
                  <img id="sr-preview-img"
                       src="/api/images/staging/file/${pid}/${encodeURIComponent(staged[0].filename)}?t=${staged[0].mtime || 0}"
                       style="max-width:100%;max-height:100%;object-fit:contain;
                              transition:transform 0.35s cubic-bezier(.4,0,.2,1);
                              transform:rotate(90deg)">
                </div>
                <select style="font-size:11px;background:#0f3460;border:1px solid rgba(255,255,255,0.12);
                               color:#fff;padding:2px 6px;border-radius:4px;max-width:130px;cursor:pointer"
                        onchange="document.getElementById('sr-preview-img').src=this.value">
                  ${staged.map(f => `<option value="/api/images/staging/file/${pid}/${encodeURIComponent(f.filename)}?t=${f.mtime || 0}">${f.filename}</option>`).join('')}
                </select>
              </div>` : ''}
            </div>

            <div>
              <button class="btn btn-secondary btn-sm" onclick="applyStagingRotate()" ${staged.length === 0 ? 'disabled' : ''}>
                Apply Rotation to ${staged.length} staged image(s)
              </button>
              <div id="srot-result" style="margin-top:8px"></div>
            </div>
          </div>
        </details>

        <!-- Transfer + Clear + Download -->
        <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
          <button class="btn btn-primary" onclick="transferStaging()" ${staged.length === 0 ? 'disabled' : ''} id="transfer-btn">
            Transfer ${staged.length} image(s) to Project
          </button>
          <a href="/api/images/staging/download/${pid}" download
             class="btn btn-secondary" id="staging-download-btn"
             style="${staged.length === 0 ? 'pointer-events:none;opacity:0.4;' : ''}text-decoration:none">
            ↓ Save As (Download All)
          </a>
          <button class="btn btn-secondary" onclick="clearStaging()" ${staged.length === 0 ? 'disabled' : ''}>
            Clear Staging
          </button>
        </div>
        <div id="staging-transfer-result"></div>
      </div>
    </div>

    <!-- ── PROJECT IMAGES ── -->
    <div class="card">
      <div class="card-header" style="flex-wrap:wrap;gap:8px">
        <div class="card-title">Project Images</div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <span class="tag green">${images.filter(i => i.annotated).length} annotated</span>
          <span class="tag muted">${images.filter(i => !i.annotated).length} pending</span>
          <div style="display:flex;align-items:center;gap:5px">
            <span style="font-size:11px;color:var(--text-muted)">Filter class:</span>
            <select id="img-class-filter" onchange="_applyImageFilters()"
                    style="background:#1a1a2e;border:1px solid rgba(255,165,0,0.4);color:#fbbf24;
                           padding:4px 8px;border-radius:4px;font-size:12px">
              <option value="">-- All --</option>
              <option value="__unsplit__">Not in Split (new) (${unsplitCount})</option>
              <option value="__none__">No label (unannotated)</option>
              ${usedLabels.map(l => `<option value="${l}">${l}</option>`).join('')}
            </select>
          </div>
          <div style="display:flex;align-items:center;gap:5px">
            <span style="font-size:11px;color:var(--text-muted)">Date:</span>
            <input id="img-date-from" type="date" onchange="_applyImageFilters()"
                   style="background:#1a1a2e;border:1px solid rgba(255,255,255,0.15);color:#fff;
                          padding:3px 7px;border-radius:4px;font-size:12px;color-scheme:dark">
            <span style="font-size:11px;color:var(--text-muted)">–</span>
            <input id="img-date-to" type="date" onchange="_applyImageFilters()"
                   style="background:#1a1a2e;border:1px solid rgba(255,255,255,0.15);color:#fff;
                          padding:3px 7px;border-radius:4px;font-size:12px;color-scheme:dark">
            <button onclick="_clearDateFilter()"
                    style="background:none;border:none;color:rgba(255,255,255,0.35);cursor:pointer;font-size:13px;padding:0 2px"
                    title="Clear date filter">&times;</button>
          </div>
          <span id="img-filter-count" style="font-size:11px;color:var(--text-muted)"></span>
          ${images.length > 0 ? `<button id="select-all-btn" class="btn btn-secondary btn-sm" onclick="toggleSelectAll()">Select All</button>` : ''}
          ${images.length > 0 ? `<button class="btn btn-secondary btn-sm" onclick="openResizeModal(false)" title="Resize all images (annotations scale too)">Resize</button>` : ''}
          <button id="delete-selected-btn" class="btn btn-danger btn-sm" style="display:none" onclick="deleteSelectedImages()">Delete Selected</button>
        </div>
      </div>
      <div class="card-body">
        <div class="image-grid" id="image-grid"></div>
      </div>
    </div>

    <!-- ── FLOATING SELECTION BAR ── -->
    <div id="img-select-bar" style="display:none;position:fixed;bottom:20px;left:50%;transform:translateX(-50%);z-index:500;
         background:#16213e;border:1px solid #1f4068;border-radius:8px;padding:10px 16px;
         box-shadow:0 12px 36px rgba(0,0,0,0.6);align-items:center;gap:12px">
      <span style="color:#38bdf8;font-weight:700;font-family:var(--font-mono)">
        <span id="img-select-count">0</span> selected
      </span>
      <button class="btn btn-secondary btn-sm" onclick="clearImageSelection()">Clear</button>
      <button class="btn btn-secondary btn-sm" onclick="openResizeModal(true)">Resize Selected</button>
      <button class="btn btn-danger btn-sm" onclick="deleteSelectedImages()">Delete Selected</button>
    </div>`;

  _renderThumbs(document.getElementById('image-grid'), images);
  setupStagingDropZone();
  setupImageGridDragSelect();
}

function filterImagesByClass(label) { _applyImageFilters(); }

function _clearDateFilter() {
  const f = document.getElementById('img-date-from');
  const t = document.getElementById('img-date-to');
  if (f) f.value = '';
  if (t) t.value = '';
  _applyImageFilters();
}

function _applyImageFilters() {
  _selectedImageIds = new Set();
  const grid    = document.getElementById('image-grid');
  const countEl = document.getElementById('img-filter-count');
  if (!grid) return;

  const label    = document.getElementById('img-class-filter')?.value || '';
  const dateFrom = document.getElementById('img-date-from')?.value || '';
  const dateTo   = document.getElementById('img-date-to')?.value || '';

  let filtered = _allProjectImages;

  // class / split filter
  if (label === '__unsplit__') {
    filtered = filtered.filter(img => !_imgIsInSplit(img));
  } else if (label === '__none__') {
    filtered = filtered.filter(img => {
      const labels = (_imageLabelMap[img.id] || []).filter(l => l && l !== '__ignore__');
      return labels.length === 0;
    });
  } else if (label) {
    filtered = filtered.filter(img => (_imageLabelMap[img.id] || []).includes(label));
  }

  // date filter — compare date portion only (YYYY-MM-DD)
  if (dateFrom) {
    filtered = filtered.filter(img => {
      if (!img.created_at) return true;
      return img.created_at.slice(0, 10) >= dateFrom;
    });
  }
  if (dateTo) {
    filtered = filtered.filter(img => {
      if (!img.created_at) return true;
      return img.created_at.slice(0, 10) <= dateTo;
    });
  }

  const hasFilter = label || dateFrom || dateTo;
  if (countEl) countEl.textContent = hasFilter ? `${filtered.length} / ${_allProjectImages.length}` : '';

  _allImageIds = filtered.map(i => i.id);
  _renderThumbs(grid, filtered);
  _updateImageSelectBar();
}

function _updateImageSelectBar() {
  const n = _selectedImageIds.size;
  const bar = document.getElementById('img-select-bar');
  const count = document.getElementById('img-select-count');
  const delBtn = document.getElementById('delete-selected-btn');
  if (count) count.textContent = n;
  if (bar) bar.style.display = n > 0 ? 'flex' : 'none';
  if (delBtn) delBtn.style.display = n > 0 ? 'inline-block' : 'none';
  const saBtn = document.getElementById('select-all-btn');
  if (saBtn) saBtn.textContent =
    _allImageIds.length && _allImageIds.every(id => _selectedImageIds.has(id)) ? 'Deselect All' : 'Select All';
}

function clearImageSelection() {
  _selectedImageIds.forEach(id => {
    const o = document.getElementById(`sel-${id}`); if (o) o.style.display = 'none';
  });
  _selectedImageIds.clear();
  _updateImageSelectBar();
}

function toggleSelectAll() {
  const allSelected = _allImageIds.every(id => _selectedImageIds.has(id));
  if (allSelected) {
    _allImageIds.forEach(id => {
      _selectedImageIds.delete(id);
      const o = document.getElementById(`sel-${id}`); if (o) o.style.display = 'none';
    });
  } else {
    _allImageIds.forEach(id => {
      _selectedImageIds.add(id);
      const o = document.getElementById(`sel-${id}`); if (o) o.style.display = 'block';
    });
  }
  _updateImageSelectBar();
}

function toggleImageSelect(id) {
  if (_imgDragJustEnded) return;  // suppress click fired after a rubber-band drag
  if (_selectedImageIds.has(id)) {
    _selectedImageIds.delete(id);
    document.getElementById(`sel-${id}`).style.display = 'none';
    document.getElementById(`thumb-${id}`).style.outline = '';
  } else {
    _selectedImageIds.add(id);
    document.getElementById(`sel-${id}`).style.display = 'block';
  }
  _updateImageSelectBar();
}

function setupImageGridDragSelect() {
  const grid = document.getElementById('image-grid');
  if (!grid) return;

  const THRESHOLD = 5;   // px before a press counts as a drag
  let state = null;

  function onMove(e) {
    if (!state) return;
    const dx = e.clientX - state.x;
    const dy = e.clientY - state.y;
    if (!state.active && Math.hypot(dx, dy) < THRESHOLD) return;

    if (!state.active) {
      state.active = true;
      state.box = document.createElement('div');
      state.box.style.cssText =
        'position:fixed;z-index:400;pointer-events:none;' +
        'border:1.5px dashed var(--accent);background:rgba(56,189,248,0.10);border-radius:2px';
      document.body.appendChild(state.box);
    }

    const left = Math.min(e.clientX, state.x);
    const top  = Math.min(e.clientY, state.y);
    const w = Math.abs(dx);
    const h = Math.abs(dy);
    Object.assign(state.box.style, {
      left: left + 'px', top: top + 'px',
      width: w + 'px', height: h + 'px',
    });

    const sx = left, sy = top, ex = left + w, ey = top + h;
    grid.querySelectorAll('.thumb').forEach(t => {
      const r = t.getBoundingClientRect();
      const hit = r.left < ex && r.right > sx && r.top < ey && r.bottom > sy;
      const id = parseInt(t.id.slice('thumb-'.length), 10);
      if (Number.isNaN(id)) return;
      const sel = document.getElementById(`sel-${id}`);
      if (hit) {
        if (!_selectedImageIds.has(id)) {
          _selectedImageIds.add(id);
          if (sel) sel.style.display = 'block';
        }
      } else if (!state.initial.has(id) && _selectedImageIds.has(id)) {
        // Only deselect images that were NOT part of the initial selection
        _selectedImageIds.delete(id);
        if (sel) sel.style.display = 'none';
      }
    });
    _updateImageSelectBar();
  }

  function onUp() {
    if (!state) return;
    if (state.active) {
      _imgDragJustEnded = true;
      setTimeout(() => { _imgDragJustEnded = false; }, 0);
    }
    if (state.box) state.box.remove();
    state = null;
    document.removeEventListener('mousemove', onMove);
    document.removeEventListener('mouseup', onUp);
  }

  grid.addEventListener('mousedown', (e) => {
    if (e.button !== 0) return;
    if (e.target.closest('.img-del-btn')) return;  // don't start on delete button
    state = {
      x: e.clientX, y: e.clientY,
      active: false, box: null,
      initial: new Set(_selectedImageIds),  // additive — existing selections stay
    };
    document.addEventListener('mousemove', onMove);
    document.addEventListener('mouseup', onUp);
    e.preventDefault();  // stop text/image selection
  });
}

function deleteImage(id) {
  confirmDialog('Delete Image', 'Are you sure you want to delete this image?', async () => {
    try {
      await API.delete(`/api/images/${id}`);
      _selectedImageIds.delete(id);
      renderPage('images');
    } catch (e) {
      alert('Error deleting image: ' + e.message);
    }
  });
}

// ── Resize images (annotations scale with them) ──────────────────────────────
function openResizeModal(selectedOnly) {
  const ids = selectedOnly ? [..._selectedImageIds] : null;
  if (selectedOnly && ids.length === 0) return alert('No images selected');
  const scope = selectedOnly ? `${ids.length} selected image(s)` : `all ${_allImageIds.length} image(s)`;

  openModal('Resize Images', `
    <div style="padding:4px 0 0">
      <p class="text-muted" style="font-size:12px;margin:0 0 12px">
        Resizes <strong>${scope}</strong> in place and scales their annotations by the same factor.
        Thumbnails regenerate automatically. <span style="color:#fbbf24">This overwrites the originals.</span>
      </p>
      <div class="form-group">
        <label class="form-label">Mode</label>
        <select class="form-select" id="rs-mode" onchange="_rsToggleMode(this.value)">
          <option value="max_side" selected>Longest side → N px (keep aspect)</option>
          <option value="scale">Scale by factor</option>
          <option value="exact">Exact W × H (may distort)</option>
        </select>
      </div>
      <div class="form-group" id="rs-grp-maxside">
        <label class="form-label">Longest side (px)</label>
        <input class="form-input" id="rs-max-side" type="number" value="1280" min="32" step="32">
      </div>
      <div class="form-group" id="rs-grp-scale" style="display:none">
        <label class="form-label">Scale factor <span class="text-muted" style="font-size:10px">0.5 = half size</span></label>
        <input class="form-input" id="rs-scale" type="number" value="0.5" step="0.05" min="0.05" max="4">
      </div>
      <div id="rs-grp-exact" style="display:none;gap:10px" class="config-grid">
        <div class="form-group"><label class="form-label">Width</label>
          <input class="form-input" id="rs-width" type="number" value="1280" min="1"></div>
        <div class="form-group"><label class="form-label">Height</label>
          <input class="form-input" id="rs-height" type="number" value="960" min="1"></div>
      </div>
      <div class="form-group" id="rs-grp-onlylarger">
        <label style="display:flex;align-items:center;gap:8px;cursor:pointer;font-size:13px">
          <input type="checkbox" id="rs-only-larger" checked style="width:14px;height:14px;accent-color:var(--accent)">
          Only downscale (skip images already smaller)
        </label>
      </div>
      <div id="rs-result" style="margin-top:10px"></div>
      <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:14px">
        <button class="btn btn-secondary btn-sm" onclick="closeModal()">Cancel</button>
        <button class="btn btn-primary btn-sm" id="rs-go" onclick='submitResize(${JSON.stringify(ids)})'>Resize</button>
      </div>
    </div>`);
}

function _rsToggleMode(m) {
  document.getElementById('rs-grp-maxside').style.display = m === 'max_side' ? '' : 'none';
  document.getElementById('rs-grp-scale').style.display   = m === 'scale'    ? '' : 'none';
  document.getElementById('rs-grp-exact').style.display   = m === 'exact'    ? 'grid' : 'none';
  // "only downscale" is meaningless for exact dimensions
  document.getElementById('rs-grp-onlylarger').style.display = m === 'exact' ? 'none' : '';
}

async function submitResize(ids) {
  const mode = document.getElementById('rs-mode').value;
  const btn = document.getElementById('rs-go');
  const res = document.getElementById('rs-result');
  const body = {
    mode, ids,
    max_side: parseInt(document.getElementById('rs-max-side')?.value || '1280'),
    scale:    parseFloat(document.getElementById('rs-scale')?.value || '0.5'),
    width:    parseInt(document.getElementById('rs-width')?.value || '0'),
    height:   parseInt(document.getElementById('rs-height')?.value || '0'),
    only_if_larger: mode !== 'exact' && (document.getElementById('rs-only-larger')?.checked ?? true),
  };
  btn.disabled = true; btn.textContent = 'Resizing...';
  res.innerHTML = '<div class="text-muted" style="font-size:12px">Processing images and scaling annotations…</div>';
  try {
    const r = await API.post(`/api/images/resize/${State.activeProjectId}`, body);
    res.innerHTML = `<div class="tag green">Resized ${r.resized}</div>
      <span class="text-muted" style="font-size:12px;margin-left:8px">skipped ${r.skipped}</span>`;
    setTimeout(() => { closeModal(); renderPage('images'); }, 900);
  } catch (e) {
    res.innerHTML = `<div style="color:var(--error);font-size:12px">${e.message}</div>`;
    btn.disabled = false; btn.textContent = 'Resize';
  }
}

function deleteSelectedImages() {
  const ids = [..._selectedImageIds];
  if (ids.length === 0) return;
  confirmDialog('Delete Images', `Are you sure you want to delete <strong>${ids.length}</strong> selected image(s)? This cannot be undone.`, async () => {
    const bar = document.getElementById('img-select-bar');
    const countEl = document.getElementById('img-select-count');
    if (countEl) countEl.textContent = `deleting ${ids.length}…`;
    if (bar) bar.style.pointerEvents = 'none';
    try {
      const r = await API.post('/api/images/bulk-delete', { ids });
      _selectedImageIds.clear();
      renderPage('images');
      if (r && typeof r.deleted === 'number' && r.deleted < ids.length) {
        alert(`Deleted ${r.deleted} of ${ids.length} images (some were already gone).`);
      }
    } catch (e) {
      if (bar) bar.style.pointerEvents = '';
      alert('Error deleting images: ' + e.message);
    }
  });
}

// ── Staging: resize before transfer ──────────────────────────────────────────
function _srToggleMode(m) {
  const show = (id, on, disp) => {
    const el = document.getElementById(id);
    if (el) el.style.display = on ? (disp || '') : 'none';
  };
  show('sr-grp-maxside', m === 'max_side');
  show('sr-grp-scale',   m === 'scale');
  show('sr-grp-w',       m === 'exact');
  show('sr-grp-h',       m === 'exact');
  show('sr-grp-onlylarger', m !== 'exact');
}

async function applyStagingResize() {
  const mode = document.getElementById('sr-mode').value;
  const res  = document.getElementById('sr-result');
  const body = {
    mode,
    max_side: parseInt(document.getElementById('sr-max-side')?.value || '1280'),
    scale:    parseFloat(document.getElementById('sr-scale')?.value || '0.5'),
    width:    parseInt(document.getElementById('sr-width')?.value || '0'),
    height:   parseInt(document.getElementById('sr-height')?.value || '0'),
    only_if_larger: mode !== 'exact' && (document.getElementById('sr-only-larger')?.checked ?? true),
  };
  res.innerHTML = '<div class="text-muted" style="font-size:12px">Resizing staged images…</div>';
  try {
    const r = await API.post(`/api/images/staging/resize/${State.activeProjectId}`, body);
    res.innerHTML = `<div class="tag green">Resized ${r.resized}</div>
      <span class="text-muted" style="font-size:12px;margin-left:8px">skipped ${r.skipped}</span>`;
    setTimeout(() => renderPage('images'), 800);
  } catch (e) {
    res.innerHTML = `<div style="color:var(--error);font-size:12px">${e.message}</div>`;
  }
}

function setupStagingDropZone() {
  const zone = document.getElementById('staging-drop-zone');
  const input = document.getElementById('staging-file-input');
  const folderInput = document.getElementById('staging-folder-input');
  if (!zone) return;
  // Clicking the zone picks one or more IMAGE FILES; drag & drop works too. Whole-folder
  // upload lives on its own "Upload from Folder" button (the folderInput below).
  zone.onclick = () => input.click();
  input.onchange = (e) => uploadToStaging(e.target.files);
  // Folder picker: force the directory-picker attributes on in JS so the button ALWAYS opens
  // a "choose folder" dialog (and stages every image inside), never a per-file picker — some
  // renders drop the HTML webkitdirectory attribute, which made it behave like the file box.
  if (folderInput) {
    folderInput.setAttribute('webkitdirectory', '');
    folderInput.setAttribute('directory', '');
    folderInput.onchange = (e) => uploadToStaging(e.target.files);
  }
  zone.ondragover = (e) => { e.preventDefault(); zone.classList.add('drag-over'); };
  zone.ondragleave = () => zone.classList.remove('drag-over');
  zone.ondrop = (e) => { e.preventDefault(); zone.classList.remove('drag-over'); uploadToStaging(e.dataTransfer.files); };
}

const _IMG_EXT = /\.(jpe?g|png|bmp|webp|tiff?)$/i;

// Open a genuine FOLDER picker (not a per-file dialog). A fresh input with webkitdirectory
// set as a PROPERTY is the most reliable trigger — the HTML attribute alone was still opening
// a file dialog for some setups. Every image inside the chosen folder (sub-folders included)
// is staged at once.
function pickStagingFolder() {
  const fi = document.createElement('input');
  fi.type = 'file';
  fi.webkitdirectory = true;
  fi.multiple = true;
  fi.style.display = 'none';
  fi.addEventListener('change', (e) => { uploadToStaging(e.target.files); fi.remove(); });
  document.body.appendChild(fi);
  fi.click();
}

async function uploadToStaging(files) {
  const progress = document.getElementById('staging-upload-progress');
  // A folder pick includes non-image files (and sub-folders) — keep only images.
  const imgs = [...files].filter(f => (f.type && f.type.startsWith('image/')) || _IMG_EXT.test(f.name));
  if (imgs.length === 0) {
    if (progress) progress.innerHTML = '<div style="color:var(--error)">No images found in the selection</div>';
    return;
  }
  if (progress) progress.innerHTML = `<div class="text-muted">Uploading ${imgs.length} image(s) to staging...</div>`;
  const formData = new FormData();
  for (const f of imgs) formData.append('files', f);
  try {
    const result = await API.postForm(`/api/images/staging/upload/${State.activeProjectId}`, formData);
    if (progress) progress.innerHTML = `<div class="tag green">${result.count} images staged</div>`;
    setTimeout(() => renderPage('images'), 800);
  } catch (e) {
    if (progress) progress.innerHTML = `<div style="color:var(--error)">Error: ${e.message}</div>`;
  }
}

// ── Stage images from multiple server-side folders ──────────────────────────
let _stageFolders = [];

function openStageFoldersModal() {
  if (!State.activeProjectId) { alert('Select a project first'); return; }
  _stageFolders = [];
  let m = document.getElementById('vf-stagefolders');
  if (m) m.remove();
  m = document.createElement('div');
  m.id = 'vf-stagefolders';
  m.style.cssText = 'position:fixed;inset:0;z-index:10000;background:rgba(9,12,18,0.78);backdrop-filter:blur(4px);' +
    'display:flex;align-items:center;justify-content:center';
  m.innerHTML = `
    <div style="background:var(--surface,#16213e);border:1px solid var(--border,#1f4068);border-radius:8px;
                padding:22px;width:580px;max-width:92vw;color:var(--text,#e2e8f0);font-family:var(--font-family);
                box-shadow:0 20px 60px rgba(0,0,0,0.65)">
      <div style="font-size:14px;font-weight:700;color:var(--text-primary,#fff);text-transform:uppercase;letter-spacing:0.4px;margin-bottom:6px">Add images from folders</div>
      <div style="font-size:12px;color:var(--muted,#94a3b8);margin-bottom:14px">
        Pick one or more folders on this machine. Images are copied into staging (no upload).</div>
      <div id="sf-list" style="margin-bottom:10px"></div>
      <div style="display:flex;gap:10px;align-items:center;margin-bottom:14px;flex-wrap:wrap">
        <button class="btn btn-secondary btn-sm" onclick="_sfBrowseAdd()">Add folder…</button>
        <label style="font-size:12px;color:var(--text,#e2e8f0);display:flex;align-items:center;gap:6px;cursor:pointer">
          <input type="checkbox" id="sf-recursive" style="accent-color:var(--accent)"> include sub-folders</label>
      </div>
      <div id="sf-err" style="color:var(--error,#f87171);font-size:12px;margin-bottom:6px;display:none"></div>
      <div style="display:flex;gap:8px;justify-content:flex-end">
        <button class="btn btn-secondary btn-sm" onclick="document.getElementById('vf-stagefolders').remove()">Cancel</button>
        <button class="btn btn-primary btn-sm" id="sf-go" onclick="submitStageFolders()" disabled>Add to Staging</button>
      </div>
    </div>`;
  document.body.appendChild(m);
  _sfRender();
}

function _sfRender() {
  const list = document.getElementById('sf-list');
  if (!list) return;
  if (_stageFolders.length === 0) {
    list.innerHTML = `<div style="color:var(--text-muted,#6c7a9c);font-size:12px;padding:8px 0">No folders added yet.</div>`;
  } else {
    list.innerHTML = _stageFolders.map((p, i) =>
      `<div style="display:flex;align-items:center;gap:8px;background:var(--panel,#11131a);border:1px solid var(--border,#1f4068);
                   border-radius:6px;padding:6px 10px;margin-bottom:5px;font-size:12px">
         <span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${p}</span>
         <button onclick="_sfRemove(${i})" style="background:none;border:none;color:var(--error,#f87171);cursor:pointer;font-size:14px">&times;</button>
       </div>`).join('');
  }
  const go = document.getElementById('sf-go');
  if (go) go.disabled = _stageFolders.length === 0;
}

function _sfBrowseAdd() {
  openDirPickerFor((path) => {
    if (path && !_stageFolders.includes(path)) _stageFolders.push(path);
    _sfRender();
  }, _stageFolders.length ? _stageFolders[_stageFolders.length - 1] : '');
}

function _sfRemove(i) { _stageFolders.splice(i, 1); _sfRender(); }

async function submitStageFolders() {
  const err = document.getElementById('sf-err');
  if (_stageFolders.length === 0) return;
  const recursive = document.getElementById('sf-recursive')?.checked || false;
  const go = document.getElementById('sf-go');
  go.disabled = true; go.textContent = 'Adding…';
  try {
    const res = await API.post(`/api/images/staging/add-folders/${State.activeProjectId}`,
      { folders: _stageFolders, recursive });
    document.getElementById('vf-stagefolders').remove();
    const progress = document.getElementById('staging-upload-progress');
    if (progress) progress.innerHTML =
      `<div class="tag green">${res.count} images staged from ${res.folders} folder(s)${res.skipped ? ` · ${res.skipped} skipped` : ''}</div>`;
    setTimeout(() => renderPage('images'), 800);
  } catch (e) {
    err.style.display = ''; err.textContent = e.message;
    go.disabled = false; go.textContent = 'Add to Staging';
  }
}

async function applyStagingCrop() {
  const result = document.getElementById('sc-result');
  const x = parseInt(document.getElementById('sc-x')?.value || '0');
  const y = parseInt(document.getElementById('sc-y')?.value || '0');
  const width = parseInt(document.getElementById('sc-w')?.value || '640');
  const height = parseInt(document.getElementById('sc-h')?.value || '640');
  const keep_originals = document.getElementById('sc-keep')?.checked || false;
  const output_suffix = document.getElementById('sc-suffix')?.value.trim() || '_crop';
  const saveAsNote = keep_originals ? ` (Save As *${output_suffix}.jpg)` : ' (overwrite)';
  if (!confirm(`Crop all staged images to x=${x}, y=${y}, ${width}×${height}px${saveAsNote}?`)) return;
  if (result) result.innerHTML = '<span style="color:var(--text-muted)">Cropping staged images...</span>';
  try {
    const data = await API.post(`/api/images/staging/crop/${State.activeProjectId}`, { x, y, width, height, keep_originals, output_suffix });
    const note = keep_originals ? ` → saved as *${output_suffix}.jpg` : '';
    if (result) result.innerHTML = `
      <span style="color:var(--accent)">${data.count} images cropped to ${width}×${height}px${note}</span>
      <a href="/api/images/staging/download/${State.activeProjectId}" download
         class="btn btn-secondary btn-sm" style="margin-left:10px;text-decoration:none">↓ Save As (Download)</a>`;
    setTimeout(() => renderPage('images'), 600);
  } catch (e) {
    if (result) result.innerHTML = `<span style="color:var(--error)">Error: ${e.message}</span>`;
  }
}

let _cropImg = null, _cropDragging = false, _cropStart = null, _cropRect = null, _cropScale = 1;

function loadCropPreview(encodedFilename) {
  const canvas = document.getElementById('sc-canvas');
  if (!canvas || !encodedFilename) return;
  _cropImg = new Image();
  _cropImg.onload = () => {
    // Scale canvas pixel dims to fit display area — no CSS scaling needed
    const wrapper = canvas.parentElement;
    const maxW = (wrapper ? wrapper.clientWidth : 700) - 2;
    const maxH = 440;
    _cropScale = Math.min(1, maxW / _cropImg.naturalWidth, maxH / _cropImg.naturalHeight);
    canvas.width  = Math.round(_cropImg.naturalWidth  * _cropScale);
    canvas.height = Math.round(_cropImg.naturalHeight * _cropScale);
    _cropRect = null;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(_cropImg, 0, 0, canvas.width, canvas.height);
    const hint = document.getElementById('sc-roi-hint');
    if (hint) hint.style.display = '';
    document.getElementById('sc-x').value = 0;
    document.getElementById('sc-y').value = 0;
    document.getElementById('sc-w').value = _cropImg.naturalWidth;
    document.getElementById('sc-h').value = _cropImg.naturalHeight;
  };
  _cropImg.src = `/api/images/staging/file/${State.activeProjectId}/${encodedFilename}?t=${Date.now()}`;
}

function _canvasEventPos(e) {
  const canvas = document.getElementById('sc-canvas');
  const rect = canvas.getBoundingClientRect();
  // canvas px == display px (no CSS scaling), so direct subtraction is exact
  return { x: e.clientX - rect.left, y: e.clientY - rect.top };
}

function cropCanvasDown(e) {
  if (!_cropImg) return;
  const hint = document.getElementById('sc-roi-hint');
  if (hint) hint.style.display = 'none';
  _cropDragging = true;
  _cropStart = _canvasEventPos(e);
  _cropRect = null;
}

function cropCanvasMove(e) {
  if (!_cropDragging || !_cropStart || !_cropImg) return;
  const pos = _canvasEventPos(e);
  _cropRect = {
    x: Math.min(_cropStart.x, pos.x),
    y: Math.min(_cropStart.y, pos.y),
    w: Math.abs(pos.x - _cropStart.x),
    h: Math.abs(pos.y - _cropStart.y),
  };
  _redrawCanvas();
}

function cropCanvasUp(e) {
  if (!_cropDragging) return;
  _cropDragging = false;
  if (_cropRect && _cropScale > 0) {
    // Convert canvas-display px → original image px
    document.getElementById('sc-x').value = Math.round(_cropRect.x / _cropScale);
    document.getElementById('sc-y').value = Math.round(_cropRect.y / _cropScale);
    document.getElementById('sc-w').value = Math.round(_cropRect.w / _cropScale);
    document.getElementById('sc-h').value = Math.round(_cropRect.h / _cropScale);
  }
}

function _redrawCanvas() {
  const canvas = document.getElementById('sc-canvas');
  if (!canvas || !_cropImg) return;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(_cropImg, 0, 0, canvas.width, canvas.height);
  if (!_cropRect || _cropRect.w < 2 || _cropRect.h < 2) return;
  ctx.fillStyle = 'rgba(56,189,248,0.15)';
  ctx.fillRect(_cropRect.x, _cropRect.y, _cropRect.w, _cropRect.h);
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(_cropRect.x, _cropRect.y, _cropRect.w, _cropRect.h);
}

function redrawCropRect() {
  if (!_cropImg || !_cropScale) return;
  const x = parseFloat(document.getElementById('sc-x')?.value) || 0;
  const y = parseFloat(document.getElementById('sc-y')?.value) || 0;
  const w = parseFloat(document.getElementById('sc-w')?.value) || 0;
  const h = parseFloat(document.getElementById('sc-h')?.value) || 0;
  // Convert original image px → canvas-display px
  _cropRect = { x: x * _cropScale, y: y * _cropScale, w: w * _cropScale, h: h * _cropScale };
  _redrawCanvas();
}

function resetCropROI() {
  if (!_cropImg) return;
  _cropRect = null;
  document.getElementById('sc-x').value = 0;
  document.getElementById('sc-y').value = 0;
  document.getElementById('sc-w').value = _cropImg.naturalWidth;
  document.getElementById('sc-h').value = _cropImg.naturalHeight;
  const canvas = document.getElementById('sc-canvas');
  if (canvas) {
    const ctx = canvas.getContext('2d');
    ctx.drawImage(_cropImg, 0, 0, canvas.width, canvas.height);
  }
  const hint = document.getElementById('sc-roi-hint');
  if (hint) hint.style.display = '';
}

// ── Staging image editor (retouch before transfer) ─────────────────────────
// Client-side WYSIWYG: paint/text on a full-resolution canvas, export the
// composited image, POST it back to overwrite the staged file. Undo replays an
// ops list from the base image (no per-step snapshots), so it is memory-light.
let _ie = null;

function _ensureImgEditOverlay() {
  let ov = document.getElementById('imgedit-overlay');
  if (ov) return ov;
  ov = document.createElement('div');
  ov.id = 'imgedit-overlay';
  ov.style.cssText = 'display:none;position:fixed;inset:0;z-index:9999;background:rgba(8,8,18,0.92);' +
    'flex-direction:column;align-items:stretch';
  ov.innerHTML = `
    <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:10px 14px;background:var(--surface,#16213e);border-bottom:1px solid var(--border,#1f4068)">
      <strong style="color:#fff;font-size:13px;margin-right:6px">Edit</strong>
      <span id="ie-name" style="color:var(--text-muted);font-size:11px;max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"></span>
      <span style="flex:1"></span>
      <button class="btn btn-secondary btn-sm" id="ie-tool-rect"  onclick="_ieSetTool('rect')">Rect</button>
      <button class="btn btn-secondary btn-sm" id="ie-tool-pick"  onclick="_ieSetTool('pick')">Pick</button>
      <button class="btn btn-secondary btn-sm" id="ie-tool-text"  onclick="_ieSetTool('text')">T Text</button>
      <button class="btn btn-secondary btn-sm" id="ie-tool-brush" onclick="_ieSetTool('brush')">Brush</button>
      <button class="btn btn-secondary btn-sm" id="ie-tool-auto" onclick="_ieDetect()" title="Auto-detect text, then click a box to replace it">Detect text</button>
      <label style="display:flex;align-items:center;gap:4px;color:var(--text-muted);font-size:11px" title="Font for auto-replaced text — Arial Bold matches most component printing">font
        <select id="ie-font" class="form-select" style="width:auto;padding:2px 6px;font-size:11px" onchange="_ie&&(_ie.font=this.value)">
          <option value="arial-bold">Arial Bold</option>
          <option value="arial-narrow-bold">Arial Narrow Bold</option>
          <option value="bahnschrift">Bahnschrift</option>
          <option value="arial-black">Arial Black</option>
          <option value="impact">Impact</option>
          <option value="arial">Arial</option>
        </select></label>
      <label style="display:flex;align-items:center;gap:4px;color:var(--text-muted);font-size:11px">color
        <input type="color" id="ie-color" value="#c0392b" onchange="_ie&&(_ie.color=this.value)" style="width:32px;height:24px;padding:0;border:none;background:none;cursor:pointer"></label>
      <label style="display:flex;align-items:center;gap:4px;color:var(--text-muted);font-size:11px">size
        <input type="number" id="ie-size" value="24" min="1" max="400" onchange="_ie&&(_ie.size=Math.max(1,parseInt(this.value)||24))" style="width:56px" class="form-input"></label>
      <button class="btn btn-secondary btn-sm" onclick="_ieUndo()">↶ Undo</button>
      <button class="btn btn-secondary btn-sm" onclick="_ieReset()">Reset</button>
      <button class="btn btn-primary btn-sm" onclick="saveStagingEdit()" id="ie-save">Save</button>
      <button class="btn btn-secondary btn-sm" onclick="closeStagingEditor()">Cancel</button>
    </div>
    <div id="ie-hint" style="padding:4px 14px;font-size:11px;color:var(--muted,#94a3b8);background:var(--panel,#11131a);border-bottom:1px solid var(--border-dark,#0f3460)"></div>
    <div id="ie-stage" style="flex:1;overflow:auto;display:flex;align-items:center;justify-content:center;padding:16px;position:relative">
      <canvas id="ie-canvas"
        style="display:block;max-width:100%;max-height:calc(100vh - 140px);background:#11131a;box-shadow:0 0 0 1px rgba(255,255,255,0.15)"
        onmousedown="_ieDown(event)" onmousemove="_ieMove(event)" onmouseup="_ieUp(event)" onmouseleave="_ieUp(event)">
      </canvas>
    </div>`;
  document.body.appendChild(ov);
  return ov;
}

const _IE_HINTS = {
  rect:  'Drag a rectangle to cover a region with the current color.',
  pick:  'Click the image to sample that color (eyedropper).',
  text:  'Click where the text should start, then type and press Enter.',
  brush: 'Drag to paint freehand with the current color and size.',
  auto:  'Click a detected box — or drag a box over any text — then type the replacement number.',
};

function _ieSetTool(tool) {
  if (!_ie) return;
  _ie.tool = tool;
  for (const t of ['rect', 'pick', 'text', 'brush', 'auto']) {
    const b = document.getElementById('ie-tool-' + t);
    if (b) b.classList.toggle('btn-primary', t === tool);
  }
  const hint = document.getElementById('ie-hint');
  if (hint) hint.textContent = _IE_HINTS[tool] || '';
  const canvas = document.getElementById('ie-canvas');
  if (canvas) canvas.style.cursor = tool === 'text' ? 'text' : 'crosshair';
}

function openStagingEditor(filename) {
  const pid = State.activeProjectId;
  if (!pid) return;
  _ensureImgEditOverlay();
  const ov = document.getElementById('imgedit-overlay');
  const canvas = document.getElementById('ie-canvas');
  const nameEl = document.getElementById('ie-name');
  if (nameEl) nameEl.textContent = filename;
  const img = new Image();
  img.onload = () => {
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    _ie = { file: filename, img, ops: [], tool: 'rect', color: '#c0392b', size: 24,
            drag: false, start: null, preview: null, boxes: null, font: 'arial-bold' };
    const fsel = document.getElementById('ie-font'); if (fsel) _ie.font = fsel.value;
    const c = document.getElementById('ie-color'); if (c) _ie.color = c.value;
    const s = document.getElementById('ie-size'); if (s) _ie.size = Math.max(1, parseInt(s.value) || 24);
    _ieSetTool('rect');
    _ieRender();
    ov.style.display = 'flex';
  };
  img.onerror = () => alert('Could not load image: ' + filename);
  img.src = `/api/images/staging/file/${pid}/${encodeURIComponent(filename)}?t=${Date.now()}`;
}

function closeStagingEditor() {
  const ov = document.getElementById('imgedit-overlay');
  if (ov) ov.style.display = 'none';
  _ieRemoveTextInput();
  _ie = null;
}

function _ieDrawOp(ctx, op) {
  if (op.type === 'rect') {
    ctx.fillStyle = op.color;
    ctx.fillRect(op.x, op.y, op.w, op.h);
  } else if (op.type === 'poly') {
    ctx.fillStyle = op.color;
    ctx.beginPath();
    ctx.moveTo(op.points[0].x, op.points[0].y);
    for (let i = 1; i < op.points.length; i++) ctx.lineTo(op.points[i].x, op.points[i].y);
    ctx.closePath();
    ctx.fill();
  } else if (op.type === 'text') {
    // x,y is the anchor (top-left); op.angle (radians) rotates around it.
    ctx.save();
    ctx.translate(op.x, op.y);
    if (op.angle) ctx.rotate(op.angle);
    ctx.fillStyle = op.color;
    ctx.textBaseline = 'top';
    ctx.font = `bold ${op.size}px sans-serif`;
    ctx.fillText(op.text, 0, 0);
    ctx.restore();
  } else if (op.type === 'brush') {
    if (!op.points.length) return;
    ctx.strokeStyle = op.color;
    ctx.lineWidth = op.size;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(op.points[0].x, op.points[0].y);
    for (let i = 1; i < op.points.length; i++) ctx.lineTo(op.points[i].x, op.points[i].y);
    if (op.points.length === 1) ctx.lineTo(op.points[0].x + 0.01, op.points[0].y + 0.01);
    ctx.stroke();
  }
}

function _ieRender(overlay = true) {
  if (!_ie || !_ie.img) return;
  const canvas = document.getElementById('ie-canvas');
  const ctx = canvas.getContext('2d');
  ctx.drawImage(_ie.img, 0, 0, canvas.width, canvas.height);
  for (const op of _ie.ops) _ieDrawOp(ctx, op);
  if (_ie.preview) _ieDrawOp(ctx, _ie.preview);
  // Detected-box overlay is UI only — never part of the exported image, so it is
  // skipped when overlay=false (i.e. right before toBlob in saveStagingEdit).
  if (overlay && _ie.boxes && _ie.tool === 'auto') {
    ctx.lineWidth = Math.max(2, canvas.width / 500);
    ctx.font = `${Math.max(12, canvas.width / 90)}px sans-serif`;
    ctx.textBaseline = 'bottom';
    for (const b of _ie.boxes) {
      const p = b.points;
      ctx.beginPath();
      ctx.moveTo(p[0][0], p[0][1]);
      for (let i = 1; i < p.length; i++) ctx.lineTo(p[i][0], p[i][1]);
      ctx.closePath();
      ctx.fillStyle = 'rgba(0,220,255,0.15)';
      ctx.fill();
      ctx.strokeStyle = '#00dcff';
      ctx.stroke();
      if (b.text) {
        ctx.fillStyle = '#00dcff';
        ctx.fillText(b.text, p[0][0], p[0][1] - 2);
      }
    }
  }
}

// Map a mouse event to image (canvas) pixel coordinates.
function _iePos(e) {
  const canvas = document.getElementById('ie-canvas');
  const rect = canvas.getBoundingClientRect();
  const sx = canvas.width / rect.width;
  const sy = canvas.height / rect.height;
  return {
    x: Math.round((e.clientX - rect.left) * sx),
    y: Math.round((e.clientY - rect.top) * sy),
  };
}

function _ieDown(e) {
  if (!_ie) return;
  const p = _iePos(e);
  if (_ie.tool === 'auto') {
    if (_ie.boxes) {
      const hit = _ie.boxes.find(b => _iePointInQuad(p, b.points));
      if (hit) { _ieApplyDetectedBox(hit); return; }
    }
    // No OCR box under the cursor (e.g. text too blurry to detect) — let the user
    // drag a box over it; colour + fit are still auto, they only type the number.
    _ie.drag = true;
    _ie.start = p;
    _ie.autoDrag = true;
    _ie.preview = { type: 'rect', color: 'rgba(0,220,255,0.3)', x: p.x, y: p.y, w: 0, h: 0 };
    return;
  }
  if (_ie.tool === 'pick') {
    const ctx = document.getElementById('ie-canvas').getContext('2d');
    const d = ctx.getImageData(Math.min(p.x, _ie.img.naturalWidth - 1),
                               Math.min(p.y, _ie.img.naturalHeight - 1), 1, 1).data;
    const hex = '#' + [d[0], d[1], d[2]].map(v => v.toString(16).padStart(2, '0')).join('');
    _ie.color = hex;
    const c = document.getElementById('ie-color'); if (c) c.value = hex;
    return;
  }
  if (_ie.tool === 'text') {
    _ieOpenTextInput(e, p);
    return;
  }
  _ie.drag = true;
  _ie.start = p;
  if (_ie.tool === 'brush') _ie.preview = { type: 'brush', points: [p], color: _ie.color, size: _ie.size };
}

function _ieMove(e) {
  if (!_ie || !_ie.drag) return;
  const p = _iePos(e);
  if (_ie.tool === 'rect' || _ie.autoDrag) {
    _ie.preview = {
      type: 'rect', color: _ie.autoDrag ? 'rgba(0,220,255,0.3)' : _ie.color,
      x: Math.min(_ie.start.x, p.x), y: Math.min(_ie.start.y, p.y),
      w: Math.abs(p.x - _ie.start.x), h: Math.abs(p.y - _ie.start.y),
    };
  } else if (_ie.tool === 'brush') {
    _ie.preview.points.push(p);
  }
  _ieRender();
}

function _ieUp(e) {
  if (!_ie || !_ie.drag) return;
  _ie.drag = false;
  if (_ie.autoDrag) {
    _ie.autoDrag = false;
    const r = _ie.preview;
    _ie.preview = null;
    if (r && r.w >= 3 && r.h >= 3) {
      const quad = [[r.x, r.y], [r.x + r.w, r.y], [r.x + r.w, r.y + r.h], [r.x, r.y + r.h]];
      _ieApplyDetectedBox({ points: quad });
    } else {
      _ieRender();
    }
    return;
  }
  if (_ie.preview) {
    if (!(_ie.preview.type === 'rect' && (_ie.preview.w < 1 || _ie.preview.h < 1))) {
      _ie.ops.push(_ie.preview);
    }
    _ie.preview = null;
  }
  _ieRender();
}

function _ieRemoveTextInput() {
  const inp = document.getElementById('ie-text-input');
  if (inp) inp.remove();
}

function _ieOpenTextInput(e, imgPos) {
  _ieRemoveTextInput();
  const stage = document.getElementById('ie-stage');
  const canvas = document.getElementById('ie-canvas');
  const rect = canvas.getBoundingClientRect();
  const stageRect = stage.getBoundingClientRect();
  const dispSize = _ie.size * (rect.width / canvas.width); // approx on-screen px
  const inp = document.createElement('input');
  inp.id = 'ie-text-input';
  inp.type = 'text';
  inp.placeholder = 'type…';
  inp.style.cssText = `position:absolute;left:${e.clientX - stageRect.left + stage.scrollLeft}px;` +
    `top:${e.clientY - stageRect.top + stage.scrollTop}px;` +
    `font:bold ${Math.max(10, dispSize)}px sans-serif;color:${_ie.color};` +
    `background:rgba(0,0,0,0.35);border:1px dashed ${_ie.color};padding:0 2px;` +
    `outline:none;z-index:5;min-width:60px`;
  const commit = () => {
    const text = inp.value;
    inp.remove();
    if (text) {
      _ie.ops.push({ type: 'text', x: imgPos.x, y: imgPos.y, text, color: _ie.color, size: _ie.size });
      _ieRender();
    }
  };
  inp.addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter') { ev.preventDefault(); commit(); }
    else if (ev.key === 'Escape') { ev.preventDefault(); inp.remove(); }
  });
  inp.addEventListener('blur', commit);
  stage.appendChild(inp);
  setTimeout(() => inp.focus(), 0);
}

function _ieUndo() {
  if (!_ie || !_ie.ops.length) return;
  _ie.ops.pop();
  _ieRender();
}

function _ieReset() {
  if (!_ie) return;
  _ie.ops = [];
  _ie.preview = null;
  _ieRender();
}

// ── Semi-auto: OCR-detect text boxes, click one to replace ──────────────────
async function _ieDetect() {
  if (!_ie) return;
  const pid = State.activeProjectId;
  const btn = document.getElementById('ie-tool-auto');
  const hint = document.getElementById('ie-hint');
  _ieSetTool('auto'); // enter auto mode now so drag-to-box works even if OCR is slow/unavailable
  if (btn) { btn.disabled = true; btn.textContent = 'Detecting…'; }
  if (hint) hint.textContent = 'Running OCR…';
  try {
    const fd = new FormData();
    fd.append('filename', _ie.file);
    const data = await API.postForm(`/api/images/staging/ocr/${pid}`, fd);
    _ie.boxes = data.boxes || [];
    if (hint) {
      hint.textContent = _ie.boxes.length
        ? `${_ie.boxes.length} boxes found — click one, or drag a box over any (undetected) number, then type the replacement.`
        : 'No text auto-detected — drag a box over the number instead, then type the replacement.';
    }
    _ieRender();
  } catch (err) {
    if (hint) hint.textContent = 'OCR unavailable (' + err.message + ') — drag a box over the number and type the replacement.';
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = 'Detect text'; }
  }
}

// Ray-casting point-in-polygon for the quad hit-test (image px).
function _iePointInQuad(p, quad) {
  let inside = false;
  for (let i = 0, j = quad.length - 1; i < quad.length; j = i++) {
    const xi = quad[i][0], yi = quad[i][1], xj = quad[j][0], yj = quad[j][1];
    if (((yi > p.y) !== (yj > p.y)) &&
        (p.x < (xj - xi) * (p.y - yi) / (yj - yi) + xi)) inside = !inside;
  }
  return inside;
}

// Median RGB inside the quad -> background fill; median of the darker pixels ->
// text ink colour. Solid-colour fill (chosen approach) works well on the flat,
// single-colour component bodies these numbers are printed on.
function _ieSampleBoxColors(quad) {
  const canvas = document.getElementById('ie-canvas');
  const ctx = canvas.getContext('2d');
  const xs = quad.map(q => q[0]), ys = quad.map(q => q[1]);
  const bx = Math.max(0, Math.floor(Math.min(...xs)));
  const by = Math.max(0, Math.floor(Math.min(...ys)));
  const bw = Math.min(canvas.width - bx, Math.ceil(Math.max(...xs) - bx));
  const bh = Math.min(canvas.height - by, Math.ceil(Math.max(...ys) - by));
  const fallback = { fill: _ie.color, ink: '#111111' };
  if (bw < 1 || bh < 1) return fallback;
  const data = ctx.getImageData(bx, by, bw, bh).data;
  const R = [], G = [], B = [], L = [];
  const step = Math.max(1, Math.floor(Math.sqrt(bw * bh) / 40)); // cap samples
  for (let y = 0; y < bh; y += step) {
    for (let x = 0; x < bw; x += step) {
      if (!_iePointInQuad({ x: bx + x, y: by + y }, quad)) continue;
      const i = (y * bw + x) * 4;
      const r = data[i], g = data[i + 1], b = data[i + 2];
      R.push(r); G.push(g); B.push(b); L.push(0.299 * r + 0.587 * g + 0.114 * b);
    }
  }
  if (!R.length) return fallback;
  const med = arr => { const s = [...arr].sort((a, b) => a - b); return s[s.length >> 1]; };
  const hex = (r, g, b) => '#' + [r, g, b].map(v => Math.round(v).toString(16).padStart(2, '0')).join('');
  const fillL = med(L);
  const fill = hex(med(R), med(G), med(B));
  // ink = median of pixels clearly darker than the background
  const dr = [], dg = [], db = [];
  for (let k = 0; k < L.length; k++) if (L[k] < fillL * 0.6) { dr.push(R[k]); dg.push(G[k]); db.push(B[k]); }
  const ink = dr.length > 4 ? hex(med(dr), med(dg), med(db)) : '#111111';
  return { fill, ink };
}

async function _ieApplyDetectedBox(box) {
  const raw = prompt('Replace this text with:', '');
  if (raw == null) return;
  const text = raw.trim();
  const pid = State.activeProjectId;
  const canvas = document.getElementById('ie-canvas');
  const hint = document.getElementById('ie-hint');
  if (hint) hint.textContent = 'Rendering realistic replacement…';
  // Snapshot the current composite (no UI overlay) as the base the server edits.
  _ieRender(false);
  const blob = await new Promise(res => canvas.toBlob(res, 'image/png'));
  try {
    const fd = new FormData();
    fd.append('file', blob, 'edit.png');
    fd.append('replacements', JSON.stringify([{ quad: box.points, text }]));
    fd.append('font', _ie.font || 'arial-bold');
    const r = await fetch(`/api/images/staging/smart-replace/${pid}`, { method: 'POST', body: fd });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || ('HTTP ' + r.status));
    const outUrl = URL.createObjectURL(await r.blob());
    await new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(outUrl);
        _ie.img = img;      // realistic result becomes the new base
        _ie.ops = [];       // any prior ops are baked into the returned image
        _ie.preview = null;
        _ieRender();
        resolve();
      };
      img.onerror = reject;
      img.src = outUrl;
    });
    if (hint) hint.textContent = 'Replaced. Click/drag another box, or Save.';
  } catch (err) {
    if (hint) hint.textContent = 'Realistic replace failed (' + err.message + ') — used flat fill.';
    _ieApplyBoxFlat(box, text);   // last-resort client fallback
  }
}

// Fallback only: flat sampled-colour fill + drawn text (used if the server-side
// realistic replace is unavailable). Less seamless than the inpaint path.
function _ieApplyBoxFlat(box, text) {
  const q = box.points.map(p => ({ x: p[0], y: p[1] }));
  const { fill, ink } = _ieSampleBoxColors(box.points);
  _ie.ops.push({ type: 'poly', points: q, color: fill });
  if (text) {
    const angle = Math.atan2(q[1].y - q[0].y, q[1].x - q[0].x);
    const boxH = Math.hypot(q[3].x - q[0].x, q[3].y - q[0].y);
    const size = Math.max(8, Math.round(boxH * 0.82));
    _ie.ops.push({ type: 'text', x: q[0].x, y: q[0].y, text, color: ink, size, angle });
  }
  _ieRender();
}

async function saveStagingEdit() {
  if (!_ie) return;
  _ieRemoveTextInput();
  const pid = State.activeProjectId;
  const canvas = document.getElementById('ie-canvas');
  const btn = document.getElementById('ie-save');
  const ext = (_ie.file.split('.').pop() || 'jpg').toLowerCase();
  const isPng = ext === 'png';
  const mime = isPng ? 'image/png' : 'image/jpeg';
  if (btn) { btn.disabled = true; btn.textContent = 'Saving…'; }
  _ieRender(false); // strip the detected-box overlay from the exported bitmap
  canvas.toBlob(async (blob) => {
    try {
      const fd = new FormData();
      fd.append('filename', _ie.file);
      fd.append('file', blob, _ie.file);
      await API.postForm(`/api/images/staging/edit/${pid}`, fd);
      closeStagingEditor();
      renderPage('images');
    } catch (err) {
      alert('Save failed: ' + err.message);
      if (btn) { btn.disabled = false; btn.textContent = 'Save'; }
    }
  }, mime, isPng ? undefined : 0.95);
}

async function applyStagingTile() {
  const result = document.getElementById('st-result');
  const tile_size = parseInt(document.getElementById('st-size')?.value || '640');
  const overlap = parseFloat(document.getElementById('st-overlap')?.value || '0.2');
  const keep_originals = document.getElementById('st-keep')?.checked || false;
  const output_prefix = document.getElementById('st-prefix')?.value.trim() || '';
  const prefixNote = output_prefix ? ` (prefix: "${output_prefix}")` : '';
  if (!confirm(`Tile staged images into ${tile_size}px tiles (${Math.round(overlap * 100)}% overlap)${prefixNote}?`)) return;
  if (result) result.innerHTML = '<span style="color:var(--text-muted)">Tiling staged images...</span>';
  try {
    const data = await API.post(`/api/images/staging/tile/${State.activeProjectId}`, { tile_size, overlap, keep_originals, output_prefix });
    const note = output_prefix ? ` (prefix: "${output_prefix}")` : '';
    if (result) result.innerHTML = `
      <span style="color:var(--accent)">${data.original_count} images → ${data.tile_count} tiles${note}</span>
      <a href="/api/images/staging/download/${State.activeProjectId}" download
         class="btn btn-secondary btn-sm" style="margin-left:10px;text-decoration:none">↓ Save As (Download)</a>`;
    setTimeout(() => renderPage('images'), 600);
  } catch (e) {
    if (result) result.innerHTML = `<span style="color:var(--error)">Error: ${e.message}</span>`;
  }
}

async function applyStagingRotate() {
  const result = document.getElementById('srot-result');
  const angle = parseInt(document.querySelector('input[name="sr-angle"]:checked')?.value || '90');
  if (!confirm(`Rotate all staged images ${angle}° clockwise?`)) return;
  if (result) result.innerHTML = '<span style="color:var(--text-muted)">Rotating staged images...</span>';
  try {
    const data = await API.post(`/api/images/staging/rotate/${State.activeProjectId}`, { angle });
    if (result) result.innerHTML = `<span style="color:var(--accent)">Rotated ${data.count} image(s) ${angle}°</span>`;
    setTimeout(() => renderPage('images'), 600);
  } catch (e) {
    if (result) result.innerHTML = `<span style="color:var(--error)">Error: ${e.message}</span>`;
  }
}

async function transferStaging() {
  const btn = document.getElementById('transfer-btn');
  const result = document.getElementById('staging-transfer-result');
  if (result) result.innerHTML = '<span style="color:var(--text-muted)">Transferring to project...</span>';
  if (btn) { btn.disabled = true; btn.textContent = 'Transferring...'; }
  try {
    const data = await API.post(`/api/images/staging/transfer/${State.activeProjectId}`, {});
    const n = Array.isArray(data) ? data.length : (data.count ?? 0);
    if (result) result.innerHTML = `
      <div style="background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.25);border-radius:8px;padding:10px 14px">
        <span style="color:var(--accent);font-weight:700">${n} images transferred to project</span>
      </div>`;
    setTimeout(() => renderPage('images'), 800);
  } catch (e) {
    if (result) result.innerHTML = `<span style="color:var(--error)">Error: ${e.message}</span>`;
    if (btn) { btn.disabled = false; btn.textContent = 'Transfer to Project'; }
  }
}

async function clearStaging() {
  if (!confirm('Clear all staged images? This cannot be undone.')) return;
  try {
    await API.delete(`/api/images/staging/clear/${State.activeProjectId}`);
    _stagingSelected.clear();
    renderPage('images');
  } catch (e) {
    alert('Error clearing staging: ' + e.message);
  }
}

function _updateStagingDelBtn() {
  const btn = document.getElementById('staging-del-sel-btn');
  if (btn) btn.style.display = _stagingSelected.size > 0 ? 'inline-block' : 'none';
  const saBtn = document.getElementById('staging-sel-all-btn');
  if (saBtn) saBtn.textContent = _stagingSelected.size > 0 ? 'Deselect All' : 'Select All';
}

function toggleStagingSelect(filename) {
  const enc = encodeURIComponent(filename);
  const el = document.getElementById(`stg-${enc}`);
  const check = el?.querySelector('.stg-sel-check');
  if (_stagingSelected.has(filename)) {
    _stagingSelected.delete(filename);
    if (el) el.style.borderColor = 'transparent';
    if (check) check.style.display = 'none';
  } else {
    _stagingSelected.add(filename);
    if (el) el.style.borderColor = 'var(--accent)';
    if (check) check.style.display = 'flex';
  }
  _updateStagingDelBtn();
}

function toggleStagingSelectAll() {
  const thumbs = document.querySelectorAll('.staging-thumb');
  const allSelected = thumbs.length > 0 && [...thumbs].every(t => {
    const fname = decodeURIComponent(t.id.replace(/^stg-/, ''));
    return _stagingSelected.has(fname);
  });
  thumbs.forEach(t => {
    const fname = decodeURIComponent(t.id.replace(/^stg-/, ''));
    const check = t.querySelector('.stg-sel-check');
    if (allSelected) {
      _stagingSelected.delete(fname);
      t.style.borderColor = 'transparent';
      if (check) check.style.display = 'none';
    } else {
      _stagingSelected.add(fname);
      t.style.borderColor = 'var(--accent)';
      if (check) check.style.display = 'flex';
    }
  });
  _updateStagingDelBtn();
}

async function deleteStagingFile(filename) {
  if (!confirm(`Delete staged image "${filename}"?`)) return;
  try {
    await API.delete(`/api/images/staging/file/${State.activeProjectId}/${encodeURIComponent(filename)}`);
    _stagingSelected.delete(filename);
    renderPage('images');
  } catch (e) {
    alert('Error deleting staged file: ' + e.message);
  }
}

async function deleteSelectedStaging() {
  const files = [..._stagingSelected];
  if (files.length === 0) return;
  if (!confirm(`Delete ${files.length} selected staged image(s)? This cannot be undone.`)) return;
  try {
    await Promise.all(files.map(f =>
      API.delete(`/api/images/staging/file/${State.activeProjectId}/${encodeURIComponent(f)}`)
    ));
    _stagingSelected.clear();
    renderPage('images');
  } catch (e) {
    alert('Error deleting staged files: ' + e.message);
  }
}

// ── Labels Page ────────────────────────────────────────────────────────────
async function renderLabels(el) {
  if (!State.activeProjectId) {
    el.innerHTML = '<div class="empty-state"><div class="empty-icon">TAG</div><p>Select a project first</p></div>';
    return;
  }
  // Silently pull in any new labels used in LabelMe annotation files
  try { await API.post(`/api/annotations/sync-labels/${State.activeProjectId}`, {}); } catch {}
  const project = await API.get(`/api/projects/${State.activeProjectId}`);
  const PALETTE = ['#38bdf8', '#38bdf8', '#ff6b35', '#f59e0b', '#a855f7', '#ec4899', '#06b6d4', '#84cc16'];

  el.innerHTML = `
    <div class="card">
      <div class="card-header">
        <div class="card-title">Class Labels — ${project.name}</div>
        <div style="display:flex;gap:8px">
          <button class="btn btn-secondary btn-sm" onclick="syncLabelsFromLabelMe()" title="Import any new label classes found in LabelMe annotation files">↺ Sync from LabelMe</button>
          <button class="btn btn-primary btn-sm" onclick="addLabelPrompt()">+ Add Label</button>
        </div>
      </div>
      <div class="card-body">
        <div id="labels-list">
          ${project.labels.length === 0 ? '<div class="empty-state"><div class="empty-icon">TAG</div><p>No labels yet</p><small>Add labels to define object classes</small></div>' :
      project.labels.map((l, i) => `
              <div class="label-chip">
                <div class="color-dot" style="background:${PALETTE[i % PALETTE.length]}"></div>
                <span>${l}</span>
                <button class="btn btn-secondary btn-sm" style="margin-left:auto" onclick="renameLabel('${l.replace(/'/g, "\\'")}')" title="Rename this class everywhere (annotations + LabelMe)">Rename</button>
                <button class="btn btn-danger btn-sm" onclick="deleteLabel(${i})">&times;</button>
              </div>`).join('')}
        </div>
        <div class="mt-16">
          <p class="text-muted">Labels are saved to the project and used during annotation and training.</p>
        </div>
      </div>
    </div>`;
  State.currentProject = project;
}

async function addLabelPrompt() {
  const name = prompt('Enter label name (e.g. "cat", "car", "person"):');
  if (!name) return;
  const labels = [...(State.currentProject?.labels || []), name.trim()];
  await API.patch(`/api/projects/${State.activeProjectId}`, { labels });
  renderPage('labels');
}

async function deleteLabel(idx) {
  const labels = [...(State.currentProject?.labels || [])];
  labels.splice(idx, 1);
  await API.patch(`/api/projects/${State.activeProjectId}`, { labels });
  renderPage('labels');
}

async function renameLabel(oldName) {
  const newName = prompt(`Rename class "${oldName}" to:`, oldName);
  if (newName === null) return;
  const nn = newName.trim();
  if (!nn || nn === oldName) return;
  const labels = State.currentProject?.labels || [];
  if (labels.includes(nn) &&
      !confirm(`"${nn}" already exists. Merge "${oldName}" into "${nn}"? All its annotations will be relabeled.`)) {
    return;
  }
  try {
    const r = await API.post(`/api/annotations/rename-label/${State.activeProjectId}`, { old: oldName, new: nn });
    alert(`Renamed "${oldName}" → "${nn}"\n${r.renamed_shapes} annotation(s) in ${r.renamed_files} file(s) updated.` +
          (r.merged ? `\n(Merged into existing "${nn}".)` : ''));
    renderPage('labels');
  } catch (e) {
    alert('Rename failed: ' + e.message);
  }
}

async function syncLabelsFromLabelMe() {
  try {
    const result = await API.post(`/api/annotations/sync-labels/${State.activeProjectId}`, {});
    if (result.added.length === 0) {
      alert('No new labels found in annotation files.');
    } else {
      alert(`Added ${result.added.length} new label(s): ${result.added.join(', ')}`);
    }
    renderPage('labels');
  } catch (e) {
    alert('Sync failed: ' + e.message);
  }
}

// ── Annotate Page ──────────────────────────────────────────────────────────
async function renderAnnotate(el) {
  if (!State.activeProjectId) {
    el.innerHTML = '<div class="empty-state"><div class="empty-icon">ANN</div><p>Select a project first</p></div>';
    return;
  }
  const status = await API.get(`/api/annotations/status/${State.activeProjectId}`);
  el.innerHTML = `
    <div class="grid-3 section-gap">
      <div class="card"><div class="stat">
        <div class="stat-label">Total Images</div>
        <div class="stat-value accent">${status.total}</div>
      </div></div>
      <div class="card"><div class="stat">
        <div class="stat-label">Annotated</div>
        <div class="stat-value purple">${status.annotated}</div>
      </div></div>
      <div class="card"><div class="stat">
        <div class="stat-label">Remaining</div>
        <div class="stat-value orange">${status.remaining}</div>
      </div></div>
    </div>

    <div class="card section-gap">
      <div class="card-header"><div class="card-title">Annotation Progress</div></div>
      <div class="card-body">
        <div class="metric-bar">
          <div class="metric-bar-header">
            <span class="metric-bar-label">Overall Progress</span>
            <span class="metric-bar-value good">${status.percent}%</span>
          </div>
          <div class="progress-track"><div class="progress-fill green" style="width:${status.percent}%"></div></div>
        </div>
      </div>
    </div>

    <div class="grid-2 section-gap">
      <div class="card">
        <div class="card-header"><div class="card-title">Annotation Tools</div></div>
        <div class="card-body">
          <button class="btn btn-primary btn-full" onclick="openWebAnnotator()">
            Open Web Annotator
          </button>
          <p class="text-muted mt-8" style="font-size:11px">Works from any PC on the network — no install required.</p>

          <div class="mt-12" style="padding:12px;background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.2);border-radius:8px">
            <div style="font-weight:600;font-size:12px;margin-bottom:6px">Ignore Mask Tool</div>
            <div class="text-muted" style="font-size:11px;line-height:1.5">
              Draw a shape over regions to exclude, set label to <code style="background:rgba(255,255,255,0.1);padding:1px 4px;border-radius:3px">__ignore__</code>.
              These will be blacked out during YOLO conversion.
            </div>
          </div>
        </div>
      </div>
      <div class="card">
        <div class="card-header"><div class="card-title">Dataset Preparation</div></div>
        <div class="card-body">

          <!-- Pipeline mode toggle -->
          <div style="display:flex;gap:6px;margin-bottom:16px">
            <button id="ann-mode-yolo"    class="btn btn-primary btn-sm"   onclick="setAnnotateMode('yolo')"   style="flex:1">Supervised (YOLO)</button>
            <button id="ann-mode-anomaly" class="btn btn-secondary btn-sm" onclick="setAnnotateMode('anomaly')" style="flex:1">Unsupervised (Anomaly)</button>
          </div>

          <!-- YOLO convert section -->
          <div id="ann-convert-yolo">
            <p class="text-muted mb-16" style="font-size:12px">Convert LabelMe JSON annotations to YOLO format for supervised training.</p>
            <div class="form-group">
              <label class="form-label">Train / Val Split</label>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
                <input class="form-input" id="split-train" type="number" value="0.8" step="0.05" min="0" max="1" placeholder="Train">
                <input class="form-input" id="split-val" type="number" value="0.2" step="0.05" min="0" max="1" placeholder="Val">
              </div>
            </div>
            <div class="form-group mt-12">
              <label class="form-label">Training Mode Output</label>
              <select class="form-select" id="convert-task">
                <option value="detect">Object Detection (bounding boxes)</option>
                <option value="segment">Instance Segmentation (pixel masks)</option>
              </select>
              <div class="text-muted" style="font-size:11px;margin-top:4px">
                Circle/polygon labels are auto-converted to pixel masks for segmentation.
              </div>
            </div>
            <div class="form-group mt-12">
              <label class="form-label" style="display:flex;align-items:center;gap:8px">
                <input type="checkbox" id="convert-apply-ignore" checked style="width:16px;height:16px">
                Apply Ignore Mask
              </label>
              <div class="text-muted" style="font-size:11px;margin-top:4px">
                Regions labeled <code>__ignore__</code> will be blacked out and excluded from annotations.
              </div>
            </div>
            <button class="btn btn-primary btn-full mt-16" onclick="convertToYolo()">
              Convert to YOLO Dataset
            </button>
          </div>

          <!-- Anomaly split section -->
          <div id="ann-convert-anomaly" style="display:none">
            <p class="text-muted mb-16" style="font-size:12px">
              No labels needed. All images are treated as <b>normal samples</b>.
              Split into train/val for the anomaly autoencoder.
            </p>
            <div class="form-group">
              <label class="form-label">Train / Val Ratio</label>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
                <input class="form-input" id="ann-anom-split-train" type="number" value="0.8" step="0.05" min="0.1" max="0.99" placeholder="Train">
                <input class="form-input" id="ann-anom-split-val"   type="number" value="0.2" step="0.05" min="0.01" max="0.9"  placeholder="Val">
              </div>
            </div>
            <button class="btn btn-primary btn-full mt-16" onclick="convertToAnomalySplitAnnotate()" style="background:rgba(245,158,11,0.85)">
              Split Images for Anomaly Training
            </button>
            <div style="margin-top:8px;font-size:11px;color:rgba(255,255,255,0.4)">
              Images are copied to the anomaly split folder. Start Anomaly Training from the Train page.
            </div>
          </div>

          <div id="convert-result" class="mt-12"></div>
        </div>
      </div>
    </div>

    `;
}


let _annotateMode = 'yolo';

function setAnnotateMode(mode) {
  _annotateMode = mode;
  const isYolo = mode === 'yolo';
  document.getElementById('ann-mode-yolo')?.classList.toggle('btn-primary', isYolo);
  document.getElementById('ann-mode-yolo')?.classList.toggle('btn-secondary', !isYolo);
  document.getElementById('ann-mode-anomaly')?.classList.toggle('btn-primary', !isYolo);
  document.getElementById('ann-mode-anomaly')?.classList.toggle('btn-secondary', isYolo);
  const yoloSec = document.getElementById('ann-convert-yolo');
  const anomSec = document.getElementById('ann-convert-anomaly');
  if (yoloSec) yoloSec.style.display = isYolo ? '' : 'none';
  if (anomSec) anomSec.style.display = isYolo ? 'none' : '';
  document.getElementById('convert-result').innerHTML = '';
}

async function convertToAnomalySplitAnnotate() {
  const result = document.getElementById('convert-result');
  result.innerHTML = '<span class="text-muted">Splitting...</span>';
  const trainRatio = parseFloat(document.getElementById('ann-anom-split-train')?.value || '0.8');
  const valRatio   = parseFloat(document.getElementById('ann-anom-split-val')?.value   || '0.2');
  try {
    const r = await API.post('/api/annotations/unsupervised-split', {
      project_id: State.activeProjectId,
      train_split: trainRatio,
      val_split:   valRatio,
    });
    result.innerHTML = `<div class="tag" style="background:rgba(245,158,11,0.8);color:#000">Done — Train: ${r.train_count} · Val: ${r.val_count}</div>`;
  } catch (e) {
    result.innerHTML = `<div style="color:var(--error)">Error: ${e.message}</div>`;
  }
}

function openWebAnnotator() {
  if (!State.activeProjectId) return alert('Select a project first');
  Annotator.open(State.activeProjectId);
}

async function launchLabelMe() {
  if (!State.activeProjectId) return alert('Select a project first');
  try {
    const r = await API.post(`/api/annotations/launch-labelme/${State.activeProjectId}`);
    alert(`LabelMe launched.\n\nDirectory: ${r.directory}`);
  } catch (e) {
    alert('Error: ' + e.message);
  }
}

async function syncAnnotations() {
  try {
    const r = await API.post(`/api/annotations/sync/${State.activeProjectId}`);
    alert(`Synced ${r.synced} new annotations`);
    renderPage('annotate');
  } catch (e) {
    alert('Error: ' + e.message);
  }
}

async function convertToYolo() {
  const result = document.getElementById('convert-result');
  result.innerHTML = 'Converting...';
  try {
    const r = await API.post('/api/annotations/convert', {
      project_id: State.activeProjectId,
      train_split: parseFloat(document.getElementById('split-train').value),
      val_split: parseFloat(document.getElementById('split-val').value),
      test_split: 0,
      task: document.getElementById('convert-task')?.value || 'detect',
      apply_ignore: document.getElementById('convert-apply-ignore')?.checked ?? true,
    });
    result.innerHTML = `
      <div class="tag green">Conversion complete</div>
      <div class="text-muted mt-8">
        Train: ${r.train_count} · Val: ${r.val_count}<br>
        Dataset: <code style="font-size:10px">${r.dataset_yaml}</code>
      </div>`;
  } catch (e) {
    result.innerHTML = `<div style="color:var(--error)">Error: ${e.message}</div>`;
  }
}

// ── Split Page ─────────────────────────────────────────────────────────────
let _splitSelected = new Set();
let _splitMode = 'yolo'; // 'yolo' | 'anomaly'
// Single-image viewer state for the YOLO split (annotator-style).
let _splitTiles = [];
let _splitAllTiles = [];
let _splitView = 0;
let _splitFocusName = null;
let _splitFilter = 'all'; // 'all' | 'train' | 'val'
let _splitClassSort = 'desc';   // 'desc' | 'asc' | 'name'
let _splitClassCounts = null;   // {train:{lbl:n}, val:{lbl:n}}
let _splitClassLabels = [];     // dataset label order

// Clickable filter chips (All / Train N / Val M).
function splitFilterChipsHTML(total, counts) {
  const items = [
    { k: 'all', label: 'All', col: '#e2e8f0', txt: '#000', cnt: total },
    { k: 'train', label: 'Train', col: _SPLIT_COLORS.train, txt: '#000', cnt: counts.train || 0 },
    { k: 'val', label: 'Val', col: _SPLIT_COLORS.val, txt: '#000', cnt: counts.val || 0 },
  ];
  return `<div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
    ${items.map(it => `
      <button id="split-filter-${it.k}" onclick="splitSetFilter('${it.k}')"
        style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;
               background:rgba(255,255,255,0.04);border:1px solid ${it.col}55;border-radius:8px;padding:5px 12px;
               outline:${_splitFilter === it.k ? '2px solid #fff' : 'none'};outline-offset:1px">
        ${it.k === 'all'
          ? `<span style="font-weight:700;color:${it.col}">All</span>`
          : `<span class="tag" style="background:${it.col};color:${it.txt}">${it.label}</span>`}
        <b style="font-size:15px;font-family:var(--font-mono);color:#fff">${it.cnt}</b>
        <span class="text-muted" style="font-size:11px">images</span>
      </button>`).join('')}
  </div>`;
}

// Right-side vertical panel: per-class shape counts (Train vs Val) + sort.
function splitClassPanelHTML(classCounts, labels) {
  _splitClassCounts = classCounts || null;
  _splitClassLabels = labels || [];
  return `
    <div id="split-class-panel"
         style="width:210px;flex-shrink:0;overflow-y:auto;border-left:1px solid rgba(255,255,255,0.07);background:#11131a">
      ${splitClassPanelBody()}
    </div>`;
}

// Inner body of the class panel — re-rendered on sort change (no refetch).
function splitClassPanelBody() {
  const cc = _splitClassCounts || { train: {}, val: {} };
  const tr = { ...(cc.train || {}) }, va = { ...(cc.val || {}) };
  // "background" = images with NO annotation (negative samples). Counted from the tile list,
  // whose `annotated` flag rides the fast response — so it shows immediately, even before the
  // per-class shape counts (which need the heavy shapes=true fetch) arrive.
  const bgTr = _splitAllTiles.filter(t => t.split === 'train' && !t.annotated).length;
  const bgVa = _splitAllTiles.filter(t => t.split === 'val' && !t.annotated).length;
  if (bgTr) tr.background = bgTr;
  if (bgVa) va.background = bgVa;
  const keys = [...(_splitClassLabels || [])];
  for (const k of [...Object.keys(tr), ...Object.keys(va)])
    if (!keys.includes(k)) keys.push(k);
  if (keys.length === 0)
    return '<div class="text-muted" style="padding:12px;font-size:12px">No labels</div>';

  const tot = (k) => (tr[k] || 0) + (va[k] || 0);
  if (_splitClassSort === 'desc')      keys.sort((a, b) => tot(b) - tot(a));
  else if (_splitClassSort === 'asc')  keys.sort((a, b) => tot(a) - tot(b));
  else                                 keys.sort((a, b) => a.localeCompare(b));

  const trTot = Object.values(tr).reduce((a, b) => a + b, 0);
  const vaTot = Object.values(va).reduce((a, b) => a + b, 0);
  const maxTot = Math.max(1, ...keys.map(tot));
  const sortBtn = (k, label) => `
    <button onclick="splitSetClassSort('${k}')"
      style="flex:1;padding:3px 4px;font-size:10px;cursor:pointer;border:1px solid rgba(255,255,255,0.12);
             border-radius:5px;background:${_splitClassSort === k ? 'rgba(56,189,248,0.25)' : 'rgba(255,255,255,0.04)'};
             color:${_splitClassSort === k ? '#7dd3fc' : 'rgba(255,255,255,0.6)'}">${label}</button>`;

  return `
    <div style="position:sticky;top:0;background:#11131a;padding:8px;border-bottom:1px solid rgba(255,255,255,0.07);z-index:1">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
        <span style="font-size:11px;font-weight:700;letter-spacing:.05em;color:var(--text-muted);text-transform:uppercase">Class counts</span>
        <span style="font-size:10px;color:var(--text-muted)">${keys.length}</span>
      </div>
      <div style="display:flex;gap:4px;margin-bottom:6px">
        ${sortBtn('desc', 'Max')}${sortBtn('asc', 'Min')}${sortBtn('name', 'A–Z')}
      </div>
      <div style="display:flex;justify-content:space-between;font-size:11px">
        <span style="color:var(--text-muted)">total</span>
        <span><span style="color:${_SPLIT_COLORS.train};font-weight:700">T ${trTot}</span> <span style="color:var(--text-muted)">/</span> <span style="color:${_SPLIT_COLORS.val};font-weight:700">V ${vaTot}</span></span>
      </div>
    </div>
    <div style="padding:6px">
      ${keys.map(k => {
        const t = tr[k] || 0, v = va[k] || 0;
        const wT = Math.round(t / maxTot * 100);
        const wV = Math.round(v / maxTot * 100);
        return `
        <div style="padding:5px 6px;border-radius:6px;margin-bottom:3px;background:rgba(255,255,255,0.03)">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
            <span style="font-size:12px;color:var(--text,#e2e8f0);overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${k}">${k}</span>
            <span style="font-size:11px;font-family:var(--font-mono);white-space:nowrap">
              <span style="color:${_SPLIT_COLORS.train}">${t}</span><span style="color:var(--text-muted)">/</span><span style="color:${_SPLIT_COLORS.val}">${v}</span>
            </span>
          </div>
          <div style="display:flex;height:3px;margin-top:3px;background:rgba(255,255,255,0.06);border-radius:2px;overflow:hidden">
            <div style="height:100%;width:${wT}%;background:${_SPLIT_COLORS.train}"></div>
            <div style="height:100%;width:${wV}%;background:${_SPLIT_COLORS.val}"></div>
          </div>
        </div>`;
      }).join('')}
    </div>`;
}

function splitSetClassSort(s) {
  _splitClassSort = s;
  const panel = document.getElementById('split-class-panel');
  if (panel) panel.innerHTML = splitClassPanelBody();
}

// Filter the viewer to only Train / Val / All (client-side, no refetch).
function splitSetFilter(f) {
  _splitFilter = f;
  _splitTiles = (f === 'all') ? _splitAllTiles : _splitAllTiles.filter(t => t.split === f);
  _splitView = 0;
  const strip = document.getElementById('split-thumbs');
  if (strip) strip.innerHTML = _splitTiles.map((t, i) => splitThumbHTML(t, i)).join('');
  ['all', 'train', 'val'].forEach(k => {
    const c = document.getElementById('split-filter-' + k);
    if (c) c.style.outline = (k === f) ? '2px solid #fff' : 'none';
  });
  splitShowImage(0);
}
const _SPLIT_COLORS = { train: '#38bdf8', val: '#fbbf24', test_ok: '#4ade80', test_ng: '#f87171' };
const _SPLIT_LABELS = { train: 'Train', val: 'Val', test_ok: 'Test OK', test_ng: 'Test NG' };
const _LABEL_COLORS = ['#38bdf8', '#4ade80', '#ff6b35', '#f59e0b', '#a855f7', '#ec4899', '#06b6d4', '#84cc16', '#fbbf24', '#f87171'];
const _escLabel = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

// Build the SVG annotation overlay (boxes + labels) for a normalized shape list.
function shapesSVG(shapes, W, H) {
  if (!shapes || !shapes.length) return '';
  const fs = Math.max(W, H) * 0.022;
  const sw = Math.max(W, H) * 0.0035;
  const parts = shapes.map(s => {
    const c = _LABEL_COLORS[(s.cls || 0) % _LABEL_COLORS.length];
    let el = '', tx = 0, ty = 0;
    if (s.type === 'rect') {
      const x = s.x * W, y = s.y * H, w = s.w * W, h = s.h * H;
      el = `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}22" stroke="${c}" stroke-width="${sw}"/>`;
      tx = x; ty = y;
    } else {
      const pts = s.points.map(p => `${p[0] * W},${p[1] * H}`).join(' ');
      el = `<polygon points="${pts}" fill="${c}22" stroke="${c}" stroke-width="${sw}"/>`;
      tx = s.points[0][0] * W; ty = s.points[0][1] * H;
    }
    const lt = `<text x="${tx + sw}" y="${Math.max(ty - sw, fs)}" font-size="${fs}" fill="${c}"
      stroke="#000" stroke-width="${fs * 0.14}" paint-order="stroke"
      font-family="monospace" font-weight="700">${_escLabel(s.label)}</text>`;
    return el + lt;
  }).join('');
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"
    style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none">${parts}</svg>`;
}

function splitThumbHTML(t, i) {
  const c = _SPLIT_COLORS[t.split];
  return `<div id="split-thumb-${i}" onclick="splitShowImage(${i})"
    style="position:relative;margin-bottom:6px;border:2px solid transparent;border-radius:6px;overflow:hidden;cursor:pointer;background:#111">
    ${t.id ? `<img src="/api/images/thumb/${t.id}?t=${t.mtime || 0}" loading="lazy" decoding="async" style="display:block;width:100%;height:auto">`
           : `<div class="sthumb-placeholder" style="height:70px">IMG</div>`}
    <div style="position:absolute;top:3px;left:3px;background:${c};color:#000;font-size:9px;font-weight:700;padding:1px 5px;border-radius:3px;font-family:monospace">${_SPLIT_LABELS[t.split]}</div>
    ${t.annotated ? '' : '<div style="position:absolute;bottom:3px;right:3px;background:rgba(0,0,0,0.6);color:#f87171;font-size:9px;padding:1px 4px;border-radius:3px">no ann</div>'}
  </div>`;
}

// Render the large current image + overlay into the stage, update bar + thumbs.
function splitShowImage(idx) {
  const tiles = _splitTiles;
  if (!tiles.length) {
    const stage = document.getElementById('split-stage');
    if (stage) stage.innerHTML = '<div style="color:var(--text-muted)">No images in this filter</div>';
    const cntEl = document.getElementById('split-counter');
    if (cntEl) cntEl.textContent = '0 / 0';
    const nameEl = document.getElementById('split-cur-name');
    if (nameEl) nameEl.textContent = '';
    const tagEl = document.getElementById('split-cur-tag');
    if (tagEl) tagEl.innerHTML = '';
    return;
  }
  _splitView = Math.max(0, Math.min(idx, tiles.length - 1));
  const t = tiles[_splitView];
  const W = t.width || 1000, H = t.height || 1000;
  const stage = document.getElementById('split-stage');
  if (stage) {
    stage.innerHTML = t.id ? `
      <div style="position:relative;line-height:0;max-width:100%;max-height:74vh">
        <img src="/api/images/file/${t.id}" style="display:block;max-width:100%;max-height:74vh;width:auto;height:auto;border-radius:6px">
        ${shapesSVG(t.shapes, W, H)}
      </div>` : `<div style="color:var(--text-muted)">No image on disk</div>`;
  }
  const nameEl = document.getElementById('split-cur-name');
  if (nameEl) nameEl.textContent = t.filename;
  const cntEl = document.getElementById('split-counter');
  if (cntEl) cntEl.textContent = `${_splitView + 1} / ${tiles.length}`;
  const tagEl = document.getElementById('split-cur-tag');
  if (tagEl) tagEl.innerHTML = `<span class="tag" style="background:${_SPLIT_COLORS[t.split]};color:#000">${_SPLIT_LABELS[t.split]}</span>`;
  tiles.forEach((_, i) => {
    const e = document.getElementById('split-thumb-' + i);
    if (e) e.style.borderColor = (i === _splitView) ? '#fff' : 'transparent';
  });
  document.getElementById('split-thumb-' + _splitView)?.scrollIntoView({ block: 'nearest' });
}

function splitPrev() { splitShowImage(_splitView - 1); }
function splitNext() { splitShowImage(_splitView + 1); }

async function splitMoveCurrent(toSplit) {
  const t = _splitTiles[_splitView];
  if (!t || t.split === toSplit) return;
  try {
    await API.post('/api/annotations/move-split', {
      project_id: State.activeProjectId,
      filename: t.filename, from_split: t.split, to_split: toSplit,
    });
    _splitFocusName = t.filename;   // re-focus this image after reload
    renderPage('split');
  } catch (e) {
    alert('Move failed: ' + e.message);
  }
}

function setSplitMode(mode) {
  _splitMode = mode;
  document.getElementById('split-mode-yolo')?.classList.toggle('btn-primary', mode === 'yolo');
  document.getElementById('split-mode-yolo')?.classList.toggle('btn-secondary', mode !== 'yolo');
  document.getElementById('split-mode-anomaly')?.classList.toggle('btn-primary', mode === 'anomaly');
  document.getElementById('split-mode-anomaly')?.classList.toggle('btn-secondary', mode !== 'anomaly');
  document.getElementById('split-section-yolo')?.style.setProperty('display', mode === 'yolo' ? 'contents' : 'none');
  document.getElementById('split-section-anomaly')?.style.setProperty('display', mode === 'anomaly' ? 'contents' : 'none');
  _splitSelected.clear();
}

async function renderSplit(el) {
  if (!State.activeProjectId) {
    el.innerHTML = '<div class="empty-state"><div class="empty-icon">SPL</div><p>Select a project first</p></div>';
    return;
  }

  _splitSelected = new Set();

  // Fetch both data sets in parallel
  let info      = { has_dataset: false, train: [], val: [], test: [] };
  let anomInfo  = { has_split: false, train: [], val: [] };
  let imgList   = [];
  try { info     = await API.get(`/api/annotations/split-info/${State.activeProjectId}`); } catch (e) {}
  try { anomInfo = await API.get(`/api/annotations/anomaly-split-info/${State.activeProjectId}`); } catch (e) {}
  try { imgList  = await API.get(`/api/images/${State.activeProjectId}`); } catch (e) {}

  // filename → id map for thumbnails
  const fnToId = {};
  for (const img of imgList) fnToId[img.filename] = img.id;

  const SPLIT_COLORS = { train: '#38bdf8', val: '#fbbf24', test_ok: '#4ade80', test_ng: '#f87171' };
  const SPLIT_LABELS = { train: 'Train', val: 'Val', test_ok: 'Test OK', test_ng: 'Test NG' };
  const LABEL_COLORS = ['#38bdf8', '#4ade80', '#ff6b35', '#f59e0b', '#a855f7', '#ec4899', '#06b6d4', '#84cc16', '#fbbf24', '#f87171'];
  const escLabel = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

  // One big tile: original image + read-only annotation overlay (boxes + labels),
  // split tag, when annotated. tile: {split, filename, id, annotated, width, height, shapes}
  // Build the box/polygon overlay SVG for one tile. Shared by the initial (usually empty)
  // render and the background overlay loader below, so a tile can gain its overlay after the
  // page has already painted.
  function buildOverlay(shapes, W, H) {
    if (!shapes || !shapes.length) return '';
    const fs = Math.max(W, H) * 0.038;
    const sw = Math.max(W, H) * 0.008;
    const parts = shapes.map(s => {
      const c = LABEL_COLORS[(s.cls || 0) % LABEL_COLORS.length];
      let el = '', tx = 0, ty = 0;
      if (s.type === 'rect') {
        const x = s.x * W, y = s.y * H, w = s.w * W, h = s.h * H;
        el = `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}22" stroke="${c}" stroke-width="${sw}"/>`;
        tx = x; ty = y;
      } else {
        const pts = s.points.map(p => `${p[0] * W},${p[1] * H}`).join(' ');
        el = `<polygon points="${pts}" fill="${c}22" stroke="${c}" stroke-width="${sw}"/>`;
        tx = s.points[0][0] * W; ty = s.points[0][1] * H;
      }
      const lt = `<text x="${tx + sw}" y="${Math.max(ty - sw, fs)}" font-size="${fs}" fill="${c}"
        stroke="#000" stroke-width="${fs * 0.14}" paint-order="stroke"
        font-family="monospace" font-weight="700">${escLabel(s.label)}</text>`;
      return el + lt;
    }).join('');
    return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"
      style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none">${parts}</svg>`;
  }

  function splitTileHTML(tile) {
    const { split, filename, id, annotated, shapes } = tile;
    const W = tile.width || 1000, H = tile.height || 1000;
    const annBorder = annotated ? 'rgba(56,189,248,0.55)' : 'transparent';

    const overlay = buildOverlay(shapes, W, H);
    const media = id
      ? `<div class="split-media" data-w="${W}" data-h="${H}" style="position:relative;line-height:0">
           <img src="/api/images/thumb/${id}?t=${tile.mtime || 0}" loading="lazy" decoding="async"
                style="display:block;width:100%;height:auto">
           ${overlay}
         </div>`
      : `<div class="sthumb-placeholder" style="height:140px">IMG</div>`;

    return `
      <div class="sthumb stile" data-split="${split}" data-filename="${filename}"
        title="${filename} — ${SPLIT_LABELS[split]}${annotated ? ' · annotated' : ''}"
        onclick="toggleSplitSelect(this)" oncontextmenu="showSplitMenu(event,this)"
        style="border-color:${annBorder}">
        ${media}
        <div class="sthumb-tag" style="background:${SPLIT_COLORS[split]}">${SPLIT_LABELS[split]}</div>
        ${annotated ? `<div class="sthumb-badge">OK</div>` : ''}
        <div class="sthumb-check">OK</div>
      </div>`;
  }

  // Big mixed gallery for a list of tiles.
  function bigGalleryHTML(tiles, gridId) {
    if (tiles.length === 0)
      return '<div class="card"><div class="card-body text-center text-muted" style="padding:32px">No images</div></div>';
    return `<div class="sthumb-grid lg" id="${gridId}">${tiles.map(splitTileHTML).join('')}</div>`;
  }

  // Colored count chips, e.g.  Train 240 · Val 60
  function splitSummaryHTML(counts, keys, extra = {}) {
    return `<div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:14px">
      ${keys.map(k => `
        <span style="display:inline-flex;align-items:center;gap:6px;background:rgba(255,255,255,0.04);
                     border:1px solid ${SPLIT_COLORS[k]}55;border-radius:8px;padding:5px 12px">
          <span class="tag" style="background:${SPLIT_COLORS[k]};color:#000">${SPLIT_LABELS[k]}</span>
          <b style="font-size:15px;font-family:var(--font-mono)">${counts[k] || 0}</b>
          <span class="text-muted" style="font-size:11px">images</span>
          ${extra[k] || ''}
        </span>`).join('')}
    </div>`;
  }

  el.innerHTML = `
    <!-- Pipeline mode toggle -->
    <div style="display:flex;gap:8px;margin-bottom:16px">
      <button id="split-mode-yolo"    class="btn btn-primary"   onclick="setSplitMode('yolo')">Supervised (YOLO)</button>
      <button id="split-mode-anomaly" class="btn btn-secondary" onclick="setSplitMode('anomaly')">Unsupervised (Anomaly)</button>
    </div>

    <!-- ── YOLO SECTION ── -->
    <div id="split-section-yolo" style="display:contents">
      <div class="card section-gap">
        <div class="card-header"><div class="card-title">Convert to YOLO Dataset</div></div>
        <div class="card-body">
          <p class="text-muted mb-16">Set split ratios and convert. Then <b>left-click</b> to select, <b>right-click</b> to move selected to a group.</p>
          <div style="display:grid;grid-template-columns:1fr 1fr 1fr auto;gap:10px;align-items:end">
            <div class="form-group" style="margin:0">
              <label class="form-label">Train</label>
              <input class="form-input" id="split-train" type="number" value="0.8" step="0.05" min="0" max="1">
            </div>
            <div class="form-group" style="margin:0">
              <label class="form-label">Val</label>
              <input class="form-input" id="split-val" type="number" value="0.2" step="0.05" min="0" max="1">
            </div>
            <div class="form-group" style="margin:0">
              <label class="form-label">Mode</label>
              <select class="form-select" id="convert-task">
                <option value="detect">Object Detection</option>
                <option value="segment">Segmentation</option>
              </select>
            </div>
            <button class="btn btn-primary" onclick="convertToYoloSplit()" style="white-space:nowrap">Convert</button>
          </div>
          <div id="convert-result" class="mt-12"></div>
        </div>
      </div>

      ${!info.has_dataset ? `
      <div class="card">
        <div class="card-body text-center text-muted" style="padding:32px">
          No YOLO dataset yet. Run Convert above to generate the split.
        </div>
      </div>` : (() => {
        const allTiles = ['train', 'val'].flatMap(split =>
          (info[split] || []).map(img => ({ ...img, split })));
        _splitAllTiles = allTiles;
        const counts = { train: (info.train || []).length, val: (info.val || []).length };
        // Apply the active filter (All / Train / Val).
        _splitTiles = (_splitFilter === 'all')
          ? allTiles : allTiles.filter(t => t.split === _splitFilter);
        if (_splitFocusName) {
          const fi = _splitTiles.findIndex(x => x.filename === _splitFocusName);
          if (fi >= 0) _splitView = fi;
          _splitFocusName = null;
        }
        _splitView = Math.max(0, Math.min(_splitView, _splitTiles.length - 1));
        return `
        <div class="card">
          <div class="card-body" style="padding:0">
            <div style="display:flex;align-items:center;gap:10px;padding:10px 14px;border-bottom:1px solid rgba(255,255,255,0.07);flex-wrap:wrap">
              ${splitFilterChipsHTML(allTiles.length, counts)}
              <div style="flex:1;min-width:10px"></div>
              <span id="split-cur-tag"></span>
              <span id="split-cur-name" style="font-size:12px;color:var(--text,#e2e8f0);max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"></span>
              <span id="split-counter" style="font-size:12px;color:var(--muted,#94a3b8);font-family:var(--font-mono)"></span>
              <button class="btn btn-secondary btn-sm" onclick="splitPrev()">← Prev</button>
              <button class="btn btn-secondary btn-sm" onclick="splitNext()">Next →</button>
              <button class="btn btn-sm" style="background:${SPLIT_COLORS.train};color:#000;font-weight:700" onclick="splitMoveCurrent('train')">→ Move to Train</button>
              <button class="btn btn-sm" style="background:${SPLIT_COLORS.val};color:#000;font-weight:700" onclick="splitMoveCurrent('val')">→ Move to Val</button>
            </div>
            <div style="display:flex;height:78vh">
              <div id="split-thumbs" style="width:132px;flex-shrink:0;overflow-y:auto;border-right:1px solid rgba(255,255,255,0.07);padding:6px;background:#11131a">
                ${_splitTiles.map((t, i) => splitThumbHTML(t, i)).join('')}
              </div>
              <div id="split-stage" style="flex:1;position:relative;overflow:auto;display:flex;align-items:center;justify-content:center;background:#11131a;padding:12px"></div>
              ${splitClassPanelHTML(info.class_counts, info.labels)}
            </div>
          </div>
        </div>`;
      })()}
    </div>

    <!-- ── ANOMALY SECTION ── -->
    <div id="split-section-anomaly" style="display:none">
      <div class="card section-gap">
        <div class="card-header">
          <div class="card-title">Split Images for Anomaly Training</div>
        </div>
        <div class="card-body">
          <p class="text-muted mb-16">
            All images are treated as <b>normal samples</b>. No labels needed.
            Train split = images the autoencoder learns from.
            Val split = held-out images for threshold calibration.
          </p>
          <div style="display:grid;grid-template-columns:1fr 1fr auto;gap:10px;align-items:end">
            <div class="form-group" style="margin:0">
              <label class="form-label">Train ratio</label>
              <input class="form-input" id="anom-split-train" type="number" value="0.8" step="0.05" min="0.1" max="0.99">
            </div>
            <div class="form-group" style="margin:0">
              <label class="form-label">Val ratio</label>
              <input class="form-input" id="anom-split-val" type="number" value="0.2" step="0.05" min="0.01" max="0.9">
            </div>
            <button class="btn btn-primary" onclick="convertToAnomalySplit()" style="white-space:nowrap;background:rgba(245,158,11,0.85)">Split Images</button>
          </div>
          <div id="anom-split-result" class="mt-12"></div>
          <div style="margin-top:10px;font-size:11px;color:rgba(255,255,255,0.4)">
            When you start Anomaly Training, the train split folder is used automatically if it exists.
          </div>
        </div>
      </div>

      ${!anomInfo.has_split ? `
      <div class="card">
        <div class="card-body text-center text-muted" style="padding:32px">
          No anomaly split yet. Click <b>Split Images</b> above to generate.
        </div>
      </div>` : (() => {
        const keys = ['train', 'val', 'test_ok', 'test_ng'];
        const tiles = keys.flatMap(split =>
          (anomInfo[split] || []).map(fn => ({ split, filename: fn, id: fnToId[fn], annotated: false })));
        const counts = {}; keys.forEach(k => counts[k] = (anomInfo[k] || []).length);
        const importChips = {};
        ['test_ok', 'test_ng'].forEach(split => {
          const c = SPLIT_COLORS[split];
          importChips[split] = `
            <button onclick="openAnomalyImport('${split}')"
              style="margin-left:4px;padding:2px 9px;border-radius:5px;border:1px solid ${c}66;
                     background:${c}18;color:${c};font-size:11px;cursor:pointer;white-space:nowrap">+ Import</button>
            <input type="file" id="anomaly-import-${split}" accept="image/*" multiple style="display:none"
              onchange="uploadAnomalyTestImages('${split}', this.files)">`;
        });
        return `
        <div class="card">
          <div class="card-body">
            <div style="margin-bottom:12px;padding:10px 14px;background:rgba(56,189,248,0.07);border:1px solid rgba(56,189,248,0.2);border-radius:8px;font-size:12px;color:rgba(255,255,255,0.7)">
              <b style="color:#38bdf8">Test set:</b> Right-click images to move to <b>Test OK</b> (normal for testing) or <b>Test NG</b> (defective samples).
              Use Evaluate on the Training page to get precision/recall/F1/AUC.
            </div>
            ${splitSummaryHTML(counts, keys, importChips)}
            ${bigGalleryHTML(tiles, 'split-grid-anom')}
          </div>
        </div>`;
      })()}
    </div>

    <!-- Context menu (shared) -->
    <div id="split-ctx-menu" style="display:none;position:fixed;z-index:9999;background:var(--surface,#16213e);border:1px solid var(--border,#1f4068);border-radius:8px;padding:4px;min-width:170px;box-shadow:0 8px 24px rgba(0,0,0,0.6)">
      <div style="padding:4px 10px 6px;font-size:11px;color:var(--muted,#94a3b8)">Move selected to…</div>
      <button onclick="moveSelectedSplit('train')"   style="display:flex;align-items:center;gap:8px;width:100%;text-align:left;padding:7px 14px;background:none;border:none;color:var(--text-primary,#fff);cursor:pointer;border-radius:5px;font-size:13px" onmouseenter="this.style.background='rgba(56,189,248,0.16)'"   onmouseleave="this.style.background='none'"><span style="width:8px;height:8px;border-radius:50%;background:${SPLIT_COLORS.train};display:inline-block"></span>Train</button>
      <button onclick="moveSelectedSplit('val')"     style="display:flex;align-items:center;gap:8px;width:100%;text-align:left;padding:7px 14px;background:none;border:none;color:var(--text-primary,#fff);cursor:pointer;border-radius:5px;font-size:13px" onmouseenter="this.style.background='rgba(251,191,36,0.16)'"   onmouseleave="this.style.background='none'"><span style="width:8px;height:8px;border-radius:50%;background:${SPLIT_COLORS.val};display:inline-block"></span>Val</button>
      <button onclick="moveSelectedSplit('test_ok')" style="display:flex;align-items:center;gap:8px;width:100%;text-align:left;padding:7px 14px;background:none;border:none;color:var(--text-primary,#fff);cursor:pointer;border-radius:5px;font-size:13px" onmouseenter="this.style.background='rgba(74,222,128,0.16)'"   onmouseleave="this.style.background='none'"><span style="width:8px;height:8px;border-radius:50%;background:${SPLIT_COLORS.test_ok};display:inline-block"></span>Test OK</button>
      <button onclick="moveSelectedSplit('test_ng')" style="display:flex;align-items:center;gap:8px;width:100%;text-align:left;padding:7px 14px;background:none;border:none;color:var(--text-primary,#fff);cursor:pointer;border-radius:5px;font-size:13px" onmouseenter="this.style.background='rgba(248,113,113,0.16)'"  onmouseleave="this.style.background='none'"><span style="width:8px;height:8px;border-radius:50%;background:${SPLIT_COLORS.test_ng};display:inline-block"></span>Test NG</button>
    </div>`;

  // Restore mode
  setSplitMode(_splitMode);
  document.addEventListener('click', closeSplitMenu, { once: false });

  // Populate the YOLO single-image viewer.
  if (info.has_dataset) splitShowImage(_splitView);

  // Arrow-key navigation while on the Split page (YOLO viewer).
  document.removeEventListener('keydown', _splitKeyNav);
  document.addEventListener('keydown', _splitKeyNav);

  // Boxes/polygons load in the BACKGROUND: the grid paints instantly from the fast
  // (shapes-free) split-info, then this fetches the heavy shapes=true response and injects
  // each tile's overlay once it lands — so the user sees boxes automatically without the
  // page blocking for ~5 s on a big segmentation split.
  async function _loadSplitOverlays(pid) {
    let full;
    try { full = await API.get(`/api/annotations/split-info/${pid}?shapes=true`); } catch (e) { return; }
    const byName = {};
    for (const sp of ['train', 'val', 'test'])
      for (const t of (full[sp] || [])) byName[t.filename] = t.shapes || [];
    // The stage + strip read t.shapes off the shared _splitAllTiles objects — merge the
    // loaded shapes in, then redraw the currently-viewed image so its boxes appear.
    let changed = false;
    for (const t of _splitAllTiles) {
      const sh = byName[t.filename];
      if (sh && sh.length) { t.shapes = sh; changed = true; }
    }
    if (changed && document.getElementById('split-stage')) splitShowImage(_splitView);

    // Per-class counts only come with the shapes=true response — refresh the class panel.
    if (full.class_counts) {
      _splitClassCounts = full.class_counts;
      const panel = document.getElementById('split-class-panel');
      if (panel) panel.innerHTML = splitClassPanelBody();
    }
  }
  if (info.has_dataset) _loadSplitOverlays(State.activeProjectId);
}

function _splitKeyNav(e) {
  if (State.currentPage !== 'split' || _splitMode !== 'yolo') return;
  if (!document.getElementById('split-stage')) return;
  const tag = (e.target.tagName || '').toLowerCase();
  if (tag === 'input' || tag === 'select' || tag === 'textarea') return;
  if (e.key === 'ArrowLeft') { e.preventDefault(); splitPrev(); }
  else if (e.key === 'ArrowRight') { e.preventDefault(); splitNext(); }
}

function toggleSplitSelect(el) {
  const key = `${el.dataset.split}:${el.dataset.filename}`;
  if (_splitSelected.has(key)) {
    _splitSelected.delete(key);
    el.classList.remove('selected');
  } else {
    _splitSelected.add(key);
    el.classList.add('selected');
  }
}

function showSplitMenu(e, el) {
  e.preventDefault();
  // Also select the right-clicked image if not already selected
  const key = `${el.dataset.split}:${el.dataset.filename}`;
  if (!_splitSelected.has(key)) toggleSplitSelect(el);

  const menu = document.getElementById('split-ctx-menu');
  menu.style.display = 'block';
  menu.style.left = `${Math.min(e.clientX, window.innerWidth - 180)}px`;
  menu.style.top  = `${Math.min(e.clientY, window.innerHeight - 160)}px`;
}

function closeSplitMenu(e) {
  const menu = document.getElementById('split-ctx-menu');
  if (menu && !menu.contains(e.target)) menu.style.display = 'none';
}

function openAnomalyImport(split) {
  document.getElementById(`anomaly-import-${split}`)?.click();
}

async function uploadAnomalyTestImages(split, fileList) {
  if (!fileList?.length || !State.activeProjectId) return;
  const grid = document.getElementById('split-grid-anom');
  if (grid) grid.insertAdjacentHTML('afterbegin',
    `<div id="anomaly-import-status" style="grid-column:1/-1;padding:8px;font-size:12px;color:var(--text-muted)">Uploading ${fileList.length} file(s)…</div>`);

  try {
    const fd = new FormData();
    for (const f of fileList) fd.append('files', f);
    const result = await fetch(
      `/api/annotations/anomaly-import-test?project_id=${State.activeProjectId}&split=${split}`,
      { method: 'POST', body: fd }
    ).then(r => r.json());

    document.getElementById('anomaly-import-status')?.remove();
    if (result.saved?.length) {
      // Re-render so the new tiles appear tagged in the unified gallery + counts update.
      renderPage('split');
      return;
    }
  } catch (e) {
    document.getElementById('anomaly-import-status')?.remove();
    alert('Upload failed: ' + e.message);
  }
  // Reset input so same files can be re-selected if needed
  const inp = document.getElementById(`anomaly-import-${split}`);
  if (inp) inp.value = '';
}

async function moveSelectedSplit(toSplit) {
  const menu = document.getElementById('split-ctx-menu');
  if (menu) menu.style.display = 'none';
  if (_splitSelected.size === 0) return;

  const moves = [..._splitSelected]
    .filter(key => key.split(':')[0] !== toSplit)
    .map(key => {
      const [fromSplit, ...rest] = key.split(':');
      return { filename: rest.join(':'), from_split: fromSplit };
    });

  const endpoint = _splitMode === 'anomaly'
    ? '/api/annotations/anomaly-move-split'
    : '/api/annotations/move-split';

  try {
    await Promise.all(moves.map(m => API.post(endpoint, {
      project_id: State.activeProjectId,
      filename: m.filename,
      from_split: m.from_split,
      to_split: toSplit,
    })));
    renderPage('split');
  } catch (e) {
    alert('Error moving images: ' + e.message);
  }
}

async function convertToAnomalySplit() {
  const result = document.getElementById('anom-split-result');
  result.innerHTML = '<span class="text-muted">Splitting...</span>';
  const trainRatio = parseFloat(document.getElementById('anom-split-train')?.value || '0.8');
  const valRatio   = parseFloat(document.getElementById('anom-split-val')?.value   || '0.2');
  try {
    const r = await API.post('/api/annotations/unsupervised-split', {
      project_id: State.activeProjectId,
      train_split: trainRatio,
      val_split:   valRatio,
    });
    result.innerHTML = `<span class="tag" style="background:rgba(245,158,11,0.8);color:#000">Done — Train: ${r.train_count} · Val: ${r.val_count}</span>`;
    setTimeout(() => renderPage('split'), 600);
  } catch (e) {
    result.innerHTML = `<span style="color:var(--error)">Error: ${e.message}</span>`;
  }
}

async function convertToYoloSplit() {
  const result = document.getElementById('convert-result');
  result.innerHTML = '<span class="text-muted">Converting...</span>';
  try {
    const r = await API.post('/api/annotations/convert', {
      project_id: State.activeProjectId,
      train_split: parseFloat(document.getElementById('split-train').value),
      val_split: parseFloat(document.getElementById('split-val').value),
      test_split: 0,
      task: document.getElementById('convert-task').value,
      apply_ignore: true,
    });
    result.innerHTML = `<span class="tag green">Done — Train: ${r.train_count} · Val: ${r.val_count}</span>`;
    setTimeout(() => renderPage('split'), 600);
  } catch (e) {
    result.innerHTML = `<span style="color:var(--error)">Error: ${e.message}</span>`;
  }
}

async function moveSplit(filename, fromSplit, toSplit) {
  try {
    await API.post('/api/annotations/move-split', {
      project_id: State.activeProjectId,
      filename,
      from_split: fromSplit,
      to_split: toSplit,
    });
    renderPage('split');
  } catch (e) {
    alert('Error moving image: ' + e.message);
  }
}

// ── Configure Page ─────────────────────────────────────────────────────────
async function renderConfigure(el) {
  el.innerHTML = `
    <div class="card">
      <div class="card-header"><div class="card-title">YOLO Training Configuration</div></div>
      <div class="card-body">
        <div class="config-grid">
          <div class="form-group" style="grid-column:1/-1">
            <label class="form-label">Training Mode</label>
            <select class="form-select" id="cfg-task-mode" onchange="setTrainMode(this.value)">
              <option value="detect">Object Detection — bounding boxes</option>
              <option value="segment">Instance Segmentation — pixel masks</option>
            </select>
          </div>
          <div class="form-group">
            <label class="form-label">Model</label>
            <select class="form-select" id="cfg-model"></select>
          </div>
          <div class="form-group">
            <label class="form-label">Device</label>
            <select class="form-select" id="cfg-device">
              <option value="auto">Auto (GPU if available)</option>
              <option value="cpu">CPU</option>
              <option value="0">GPU 0</option>
              <option value="0,1">GPU 0+1</option>
            </select>
          </div>
          <div class="form-group">
            <label class="form-label">Epochs</label>
            <input class="form-input" id="cfg-epochs" type="number" value="100" min="1" max="1000">
          </div>
          <div class="form-group">
            <label class="form-label">Batch Size</label>
            <input class="form-input" id="cfg-batch" type="number" value="16" min="1" max="512">
          </div>
          <div class="form-group">
            <label class="form-label">Image Size (px)</label>
            <select class="form-select" id="cfg-imgsz">
              <option value="416">416</option>
              <option value="640" selected>640 (recommended)</option>
              <option value="1280">1280</option>
            </select>
          </div>
          <div class="form-group">
            <label class="form-label">Learning Rate</label>
            <input class="form-input" id="cfg-lr0" type="number" value="0.01" step="0.001" min="0.0001">
          </div>
          <div class="form-group">
            <label class="form-label">Early Stop Patience</label>
            <input class="form-input" id="cfg-patience" type="number" value="50" min="1">
          </div>
          <div class="form-group">
            <label class="form-label">Data Augmentation</label>
            <select class="form-select" id="cfg-augment">
              <option value="true" selected>Enabled (recommended)</option>
              <option value="false">Disabled</option>
            </select>
          </div>
        </div>
        <details class="mt-16" id="cfg-tiling-section" style="border:1px solid var(--border);border-radius:6px;padding:12px;">
          <summary style="cursor:pointer;font-weight:600;color:var(--accent);user-select:none;">
            Pre-Tiling — for very small defects
          </summary>
          <div class="config-grid mt-12">
            <div class="form-group" style="grid-column:1/-1">
              <label class="form-label" style="display:flex;align-items:center;gap:8px;">
                <input type="checkbox" id="cfg-tile-enabled" onchange="toggleTilingControls(this.checked)" style="width:16px;height:16px;">
                Enable pre-tiling (slice images into smaller tiles before training)
              </label>
              <p style="font-size:12px;color:var(--text-muted);margin-top:4px;">
                Cuts each image into overlapping tiles so small defects occupy more pixels.
                Recommended when defects are &lt;1% of image area.
              </p>
            </div>
            <div class="form-group" id="cfg-tile-size-group" style="opacity:0.4;pointer-events:none;">
              <label class="form-label">Tile Size (px)</label>
              <select class="form-select" id="cfg-tile-size">
                <option value="320">320 — very small defects</option>
                <option value="416">416</option>
                <option value="512">512</option>
                <option value="640" selected>640 (recommended)</option>
                <option value="1024">1024</option>
              </select>
            </div>
            <div class="form-group" id="cfg-tile-overlap-group" style="opacity:0.4;pointer-events:none;">
              <label class="form-label">Overlap: <span id="cfg-tile-overlap-label">20%</span></label>
              <input class="form-input" id="cfg-tile-overlap" type="range" min="0" max="0.5" step="0.05" value="0.2"
                oninput="document.getElementById('cfg-tile-overlap-label').textContent=Math.round(this.value*100)+'%'">
            </div>
            <div class="form-group" id="cfg-tile-minvis-group" style="opacity:0.4;pointer-events:none;">
              <label class="form-label">Min Visibility: <span id="cfg-tile-minvis-label">10%</span></label>
              <input class="form-input" id="cfg-tile-minvis" type="range" min="0.01" max="0.5" step="0.01" value="0.1"
                oninput="document.getElementById('cfg-tile-minvis-label').textContent=Math.round(this.value*100)+'%'">
              <span style="font-size:11px;color:var(--text-muted);">Minimum fraction of a box that must be inside a tile to keep it</span>
            </div>
          </div>
        </details>
        <div class="mt-16 flex gap-8">
          <button class="btn btn-primary" onclick="saveConfigAndTrain()">Save & Start Training</button>
          <button class="btn btn-secondary" onclick="navigate('train')">View Training</button>
        </div>
      </div>
    </div>`;
  setTrainMode('detect');
}

function getTrainingConfig() {
  const cacheRaw = document.getElementById('cfg-cache')?.value || 'false';
  const cacheVal = cacheRaw === 'false' ? false : cacheRaw;
  const isCentral = (localStorage.getItem('vf_train_method') || 'local') === 'central';
  const customPath = window._customModelPath || null;
  const modelVal = document.getElementById('cfg-model')?.value || 'yolov8s';

  let modelVariant = modelVal;
  if (modelVal === '__custom__' && customPath) {
    modelVariant = customPath;
  } else if (modelVal === '__custom__') {
    modelVariant = 'yolov8s';
  }

  const cfg = {
    project_id: State.activeProjectId,
    run_name: document.getElementById('cfg-run-name')?.value?.trim() || 'weights',
    model_variant: modelVariant,
    custom_model_path: customPath || null,
    task: (document.getElementById('cfg-task-mode') || document.getElementById('cfg-mode'))?.value || 'detect',
    epochs: parseInt(document.getElementById('cfg-epochs')?.value || '100'),
    batch_size: document.getElementById('cfg-batch-auto')?.checked
      ? -1 : parseInt(document.getElementById('cfg-batch')?.value || '16'),
    imgsz: parseInt(document.getElementById('cfg-imgsz')?.value || '640'),
    device: document.getElementById('cfg-device')?.value || 'auto',
    lr0: (parseFloat(document.getElementById('cfg-lr0')?.value) || 0.01),
    patience: parseInt(document.getElementById('cfg-patience')?.value || '50'),
    // advanced
    class_weights: document.getElementById('cfg-class-weights')?.value?.trim() || '',
    augment: (document.getElementById('cfg-augment')?.value ?? 'true') === 'true',
    optimizer: document.getElementById('cfg-optimizer')?.value || 'auto',
    momentum: parseFloat(document.getElementById('cfg-momentum')?.value || '0.937'),
    weight_decay: parseFloat(document.getElementById('cfg-weight-decay')?.value || '0.0005'),
    lrf: parseFloat(document.getElementById('cfg-lrf')?.value || '0.01'),
    warmup_epochs: parseFloat(document.getElementById('cfg-warmup-epochs')?.value || '3'),
    close_mosaic: parseInt(document.getElementById('cfg-close-mosaic')?.value || '10'),
    iou: parseFloat(document.getElementById('cfg-iou')?.value || '0.7'),
    // Blank = let ultralytics use its own val default, so send null rather than 0.
    conf: document.getElementById('cfg-conf')?.value.trim()
      ? parseFloat(document.getElementById('cfg-conf').value) : null,
    max_det: parseInt(document.getElementById('cfg-max-det')?.value || '300'),
    workers: parseInt(document.getElementById('cfg-workers')?.value ?? '8'),
    label_smoothing: parseFloat(document.getElementById('cfg-label-smoothing')?.value || '0.0'),
    dropout: parseFloat(document.getElementById('cfg-dropout')?.value || '0.0'),
    box: (parseFloat(document.getElementById('cfg-box')?.value) || 7.5),
    cls: (parseFloat(document.getElementById('cfg-cls')?.value) || 0.5),
    dfl: (parseFloat(document.getElementById('cfg-dfl')?.value) || 1.5),
    mosaic: parseFloat(document.getElementById('cfg-mosaic')?.value || '1.0'),
    mixup: parseFloat(document.getElementById('cfg-mixup')?.value || '0.0'),
    copy_paste: parseFloat(document.getElementById('cfg-copy-paste')?.value || '0.0'),
    copy_paste_mode: document.getElementById('cfg-copy-paste-mode')?.value || 'flip',
    fliplr: parseFloat(document.getElementById('cfg-fliplr')?.value || '0.5'),
    flipud: parseFloat(document.getElementById('cfg-flipud')?.value || '0.0'),
    degrees: parseFloat(document.getElementById('cfg-degrees')?.value || '0.0'),
    translate: parseFloat(document.getElementById('cfg-translate')?.value || '0.0'),
    scale: parseFloat(document.getElementById('cfg-scale')?.value || '0.5'),
    shear: parseFloat(document.getElementById('cfg-shear')?.value || '0.0'),
    perspective: parseFloat(document.getElementById('cfg-perspective')?.value || '0.0'),
    multi_scale: document.getElementById('cfg-multi-scale')?.checked || false,
    auto_augment: document.getElementById('cfg-auto-augment')?.value || 'randaugment',
    cos_lr: document.getElementById('cfg-cos-lr')?.checked || false,
    retina_masks: document.getElementById('cfg-retina-masks')?.checked || false,
    overlap_mask: document.getElementById('cfg-overlap-mask')?.checked ?? true,
    mask_ratio: parseInt(document.getElementById('cfg-mask-ratio')?.value || '4'),
    hsv_h: parseFloat(document.getElementById('cfg-hsv-h')?.value || '0.015'),
    hsv_s: parseFloat(document.getElementById('cfg-hsv-s')?.value || '0.7'),
    hsv_v: parseFloat(document.getElementById('cfg-hsv-v')?.value || '0.4'),
    erasing: parseFloat(document.getElementById('cfg-erasing')?.value || '0.4'),
    blur: parseFloat(document.getElementById('cfg-blur')?.value || '0.0'),
    cache: cacheVal,
    tile_enabled: document.getElementById('cfg-tile-enabled')?.checked || false,
    tile_size: parseInt(document.getElementById('cfg-tile-size')?.value || '640'),
    tile_overlap: parseFloat(document.getElementById('cfg-tile-overlap')?.value || '0.2'),
    tile_min_visibility: parseFloat(document.getElementById('cfg-tile-minvis')?.value || '0.1'),
    // Only dispatch to the Central GPU Server when that method is selected.
    // The URL input keeps its value (localStorage) even when hidden in Local mode.
    central_server_url:   isCentral ? (document.getElementById('cfg-central-url')?.value || '').trim() : '',
    central_server_token: isCentral ? (document.getElementById('cfg-central-token')?.value || '').trim() : '',
  };

  // Simple mode: the user only set epochs + augmentation. Force the auto choices for
  // everything else (model yolo26n, batch auto, optimizer auto, imgsz 640) and take the aug
  // values from the Simple augmentation controls.
  if (typeof trainUiMode === 'function' && trainUiMode() === 'simple') {
    const sm = (typeof getSimpleModel === 'function')
      ? getSimpleModel() : (cfg.task === 'segment' ? 'yolo26n-seg' : 'yolo26n');
    if (sm === '__custom__') {
      // Uploaded .pt → continue training from it.
      cfg.model_variant = window._customModelPath || (cfg.task === 'segment' ? 'yolo26n-seg' : 'yolo26n');
      cfg.custom_model_path = window._customModelPath || null;
    } else {
      // A pretrained variant, or __run_N__ (the backend resolves the past run's best.pt).
      cfg.model_variant = sm;
      cfg.custom_model_path = null;
    }
    cfg.batch_size = -1;
    cfg.imgsz = parseInt(document.getElementById('simple-imgsz')?.value || '640');
    cfg.device = 'auto';
    cfg.optimizer = 'auto';
    if (typeof getSimpleAugParams === 'function') {
      const a = getSimpleAugParams();
      cfg.augment = true;
      Object.assign(cfg, a);   // fliplr, flipud, degrees, translate, scale, shear, hsv_*, mosaic, blur, erasing
    }
  }
  return cfg;
}

function toggleTilingControls(enabled) {
  ['cfg-tile-size-group', 'cfg-tile-overlap-group', 'cfg-tile-minvis-group'].forEach(id => {
    const el = document.getElementById(id);
    if (el) { el.style.opacity = enabled ? '1' : '0.4'; el.style.pointerEvents = enabled ? '' : 'none'; }
  });
}

// Model lists per mode
// NOTE: plain `yolo26*` and `yolo26*-seg` are standard closed-set models
// suitable for custom training. `yoloe-26*` is a separate open-vocabulary
// line that validates via text prompts — it will NOT learn from a normal
// custom dataset (metrics will stay at 0), so we don't list it here.
const _MODELS = {
  detect: [
    { v: 'yolov8n', l: 'YOLOv8n — nano (fastest)' },
    { v: 'yolov8s', l: 'YOLOv8s — small' },
    { v: 'yolov8m', l: 'YOLOv8m — medium' },
    { v: 'yolov8l', l: 'YOLOv8l — large' },
    { v: 'yolov8x', l: 'YOLOv8x — xlarge (most accurate)' },
    { v: 'yolo11n', l: 'YOLO11n — nano' },
    { v: 'yolo11s', l: 'YOLO11s — small' },
    { v: 'yolo11m', l: 'YOLO11m — medium' },
    { v: 'yolo12n', l: 'YOLO12n — nano' },
    { v: 'yolo12s', l: 'YOLO12s — small' },
    { v: 'yolo12m', l: 'YOLO12m — medium' },
    { v: 'yolo26n', l: 'YOLO26n — nano', sel: true },
    { v: 'yolo26s', l: 'YOLO26s — small' },
    { v: 'yolo26m', l: 'YOLO26m — medium' },
    { v: 'yolo26l', l: 'YOLO26l — large' },
    { v: 'yolo26x', l: 'YOLO26x — xlarge (most accurate)' },
  ],
  segment: [
    { v: 'yolov8n-seg', l: 'YOLOv8n-seg — nano (fastest)' },
    { v: 'yolov8s-seg', l: 'YOLOv8s-seg — small', sel: true },
    { v: 'yolov8m-seg', l: 'YOLOv8m-seg — medium' },
    { v: 'yolov8l-seg', l: 'YOLOv8l-seg — large' },
    { v: 'yolov8x-seg', l: 'YOLOv8x-seg — xlarge (most accurate)' },
    { v: 'yolo11n-seg', l: 'YOLO11n-seg — nano' },
    { v: 'yolo11s-seg', l: 'YOLO11s-seg — small' },
    { v: 'yolo11m-seg', l: 'YOLO11m-seg — medium' },
    { v: 'yolo26n-seg', l: 'YOLO26n-seg — nano' },
    { v: 'yolo26s-seg', l: 'YOLO26s-seg — small' },
    { v: 'yolo26m-seg', l: 'YOLO26m-seg — medium' },
    { v: 'yolo26l-seg', l: 'YOLO26l-seg — large' },
    { v: 'yolo26x-seg', l: 'YOLO26x-seg — xlarge (most accurate)' },
  ],
};

function setTrainMode(mode) {
  // Also sync hidden input so getTrainingConfig can read it
  let inp = document.getElementById('cfg-mode');
  if (!inp) {
    inp = document.createElement('input');
    inp.type = 'hidden'; inp.id = 'cfg-mode';
    document.body.appendChild(inp);
  }
  inp.value = mode;

  // Rebuild model dropdown to match mode, preserving custom option
  const sel = document.getElementById('cfg-model');
  if (!sel) return;
  const models = _MODELS[mode] || _MODELS.detect;

  let html = models.map(m => `<option value="${m.v}"${m.sel ? ' selected' : ''}>${m.l}</option>`).join('');

  if (window._projectRuns && window._projectRuns.length > 0) {
    // Only offer previous runs of the SAME task. Warm-starting a segmentation run from a
    // detection checkpoint (or the reverse) mismatches the model head — training used to
    // start without complaint and then blow up ("index out of bound"). A segment run's
    // model_variant carries a "-seg" suffix; a detect run's does not.
    const wantSeg = mode === 'segment';
    const doneRuns = window._projectRuns.filter(r =>
      r.status === 'done' && (/-seg/i.test(r.model_variant || '') === wantSeg));
    if (doneRuns.length > 0) {
      html += `<optgroup label="Import from Previous Runs (${wantSeg ? 'segmentation' : 'detection'})">`;
      doneRuns.forEach(r => {
        html += `<option value="__run_${r.id}__">Run #${r.id} — ${r.model_variant} (mAP: ${(r.best_map || 0).toFixed(3)})</option>`;
      });
      html += `</optgroup>`;
    }
  }

  html += `<optgroup label="External Models">
    <option value="__custom__">Upload custom model (.pt)…</option>
  </optgroup>`;

  sel.innerHTML = html;
  // Rebuild the Simple-mode model dropdown for this task (detect ↔ segment) too.
  if (typeof renderSimpleModelOptions === 'function') renderSimpleModelOptions();
  // Refresh the pre-run time/VRAM estimate when the model or task changes.
  // Keep onModelSelectChange (custom upload + restoring a past run's config) — assigning
  // onchange replaces the inline handler, which silently broke "load config from run".
  sel.onchange = () => {
    if (typeof onModelSelectChange === 'function') onModelSelectChange(sel.value);
    if (typeof refreshTrainEstimate === 'function') refreshTrainEstimate();
  };
  if (typeof refreshTrainEstimate === 'function') refreshTrainEstimate();

  for (const id of ['cfg-retina-masks-group', 'cfg-overlap-mask-group', 'cfg-mask-ratio-group']) {
    const g = document.getElementById(id);
    if (g) g.style.display = mode === 'segment' ? '' : 'none';
  }
}

async function saveConfigAndTrain() {
  if (!State.activeProjectId) return alert('Select a project first');
  navigate('train');
  await startTraining();
}

// ── Train / Results / Export / Inference pages — in training.js / annotations.js ──

// ── Project helpers ────────────────────────────────────────────────────────
async function setActiveProject(id) {
  State.activeProjectId = id;
  const select = els.projectSelect();
  if (select) select.value = id;
  const proj = await API.get(`/api/projects/${id}`);
  State.currentProject = proj;
  const imageData = await API.get(`/api/images/${id}`);
  const imageCount = els.imageCount();
  if (imageCount) imageCount.textContent = imageData.length;
  applyTaskTypeNav();   // may navigate() away from a page this type doesn't have
  renderPage(State.currentPage);
}

// ── App settings modal (Claude API key) ────────────────────────────────────
async function openSettingsModal() {
  let info = { configured: false, masked: '' };
  let gpuCfg = { remote_gpu_url: '' };
  try {
    info   = await API.get('/api/settings/claude-key');
  } catch (e) { /* ignore */ }
  try {
    gpuCfg = await API.get('/api/settings/gpu-worker');
  } catch (e) { /* ignore */ }

  const status = info.configured
    ? `<span style="color:#86efac">Fallback API key configured (${info.masked})</span>`
    : `<span style="color:#94a3b8">— No fallback API key set —</span>`;

  const gpuStatus = gpuCfg.remote_gpu_url
    ? `<span style="color:#86efac">${gpuCfg.remote_gpu_url}</span>`
    : `<span style="color:#94a3b8">— Not configured (train locally) —</span>`;

  openModal('App Settings', `
    <!-- GPU Worker -->
    <div style="padding:12px 14px;background:rgba(56,189,248,0.07);border:1px solid rgba(56,189,248,0.2);border-radius:8px;margin-bottom:16px">
      <div style="font-size:12px;font-weight:600;color:#38bdf8;margin-bottom:8px">Remote GPU PC (Training Worker)</div>
      <div style="font-size:11px;color:var(--text-muted);margin-bottom:8px">
        Run <code>python backend/services/gpu_worker.py</code> on the GPU PC.<br>
        When set, clicking "Start Training" sends the job to the GPU PC automatically.
      </div>
      <div style="margin-bottom:6px;font-size:11px">${gpuStatus}</div>
      <input class="form-input" id="settings-gpu-url" type="text"
             placeholder="http://192.168.1.50:8001" value="${gpuCfg.remote_gpu_url || ''}"
             autocomplete="off">
      <div style="font-size:11px;color:var(--text-muted);margin-top:4px">
        Leave blank for local training. Enter GPU PC's IP + port 8001.
      </div>
      <div style="margin-top:8px;display:flex;gap:8px">
        <button class="btn btn-secondary btn-sm" onclick="testGpuWorker()">Test Connection</button>
        <span id="gpu-test-result" style="font-size:11px;line-height:28px"></span>
      </div>
    </div>

    <!-- Concurrent training is now gated automatically by free GPU VRAM -->
    <div style="padding:10px 14px;background:rgba(168,85,247,0.07);border:1px solid rgba(168,85,247,0.2);border-radius:8px;margin-bottom:16px;font-size:11px;color:var(--text-muted)">
      <b style="color:#a855f7">Concurrent Training</b> — runs are admitted automatically based
      on free GPU VRAM (a new run starts only when its estimated VRAM fits). No manual slot limit.
    </div>

    <div style="margin-bottom:10px;font-size:12px;color:var(--text-muted)">
      The Claude chat dock inside LabelMe uses the
      <b style="color:#bef264">Claude Code subscription</b> by default.
    </div>

    <div class="form-group">
      <label class="form-label">Fallback Anthropic API Key
        <span style="color:var(--text-muted);font-size:10px">(optional)</span>
      </label>
      <div style="margin-bottom:6px;font-size:11px">${status}</div>
      <input class="form-input" id="settings-claude-key" type="password"
             placeholder="sk-ant-api03-..." autocomplete="off">
    </div>

    <div class="flex gap-8" style="justify-content:flex-end;margin-top:8px">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      ${info.configured
        ? `<button class="btn btn-secondary" onclick="clearClaudeKey()">Clear API Key</button>` : ''}
      <button class="btn btn-primary" onclick="saveAllSettings()">Save</button>
    </div>
  `, () => {
    setTimeout(() => document.getElementById('settings-gpu-url')?.focus(), 50);
  });
}

async function testGpuWorker() {
  const url   = (document.getElementById('settings-gpu-url')?.value || '').trim();
  const badge = document.getElementById('gpu-test-result');
  if (!url) { badge.textContent = 'Enter a URL first'; badge.style.color='#f59e0b'; return; }
  badge.textContent = 'Testing…'; badge.style.color = 'var(--text-muted)';
  try {
    const r = await fetch(`${url}/status/ping`, { signal: AbortSignal.timeout(5000) });
    // 404 = worker running but no such job = that's fine
    if (r.status === 404 || r.ok) {
      badge.textContent = 'GPU worker reachable'; badge.style.color = '#86efac';
    } else {
      badge.textContent = `HTTP ${r.status}`; badge.style.color = '#f87171';
    }
  } catch (e) {
    badge.textContent = 'Not reachable — check IP/port/firewall';
    badge.style.color = '#f87171';
  }
}

async function saveAllSettings() {
  const gpuUrl  = (document.getElementById('settings-gpu-url')?.value  || '').trim();
  const claudeKey = (document.getElementById('settings-claude-key')?.value || '').trim();

  try {
    await API.put('/api/settings/gpu-worker', { remote_gpu_url: gpuUrl });
  } catch (e) { alert('Could not save GPU worker URL: ' + e.message); return; }


  if (claudeKey) {
    if (!claudeKey.startsWith('sk-ant-')) {
      return alert("Anthropic keys start with 'sk-ant-'. Double-check.");
    }
    try {
      await API.put('/api/settings/claude-key', { api_key: claudeKey });
    } catch (e) { alert('Could not save Claude key: ' + e.message); return; }
  }

  closeModal();
  if (gpuUrl) alert(`Settings saved.\nGPU worker: ${gpuUrl}\nTraining jobs will be sent to the GPU PC.`);
  else alert('Settings saved. Training runs locally.');
}

async function saveClaudeKey() {
  const input = document.getElementById('settings-claude-key');
  const key = (input?.value || '').trim();
  if (!key) {
    return alert('Enter an API key, or click Clear to remove the saved one.');
  }
  if (!key.startsWith('sk-ant-')) {
    return alert("Anthropic keys start with 'sk-ant-'. Double-check the key.");
  }
  try {
    await API.put('/api/settings/claude-key', { api_key: key });
    closeModal();
    alert('Claude API key saved. Relaunch LabelMe to activate the chat dock.');
  } catch (e) {
    alert('Could not save: ' + e.message);
  }
}

async function clearClaudeKey() {
  if (!confirm('Remove the saved Anthropic API key?')) return;
  try {
    await fetch('/api/settings/claude-key', { method: 'DELETE' });
    closeModal();
  } catch (e) {
    alert('Could not clear: ' + e.message);
  }
}

// Task type is chosen here and never again — it is immutable server-side.
let _newProjTaskType = 'detection';

function setNewProjTaskType(type) {
  _newProjTaskType = type;
  document.querySelectorAll('.taskcard').forEach(el => {
    const on = el.dataset.type === type;
    el.style.borderColor = on ? 'var(--accent)' : 'var(--border)';
    el.style.background  = on ? 'rgba(56,189,248,0.07)' : 'transparent';
  });
  const ocr = type === 'ocr';
  document.getElementById('new-proj-labels-group').classList.toggle('hidden', ocr);
  document.getElementById('new-proj-ocr-group').classList.toggle('hidden', !ocr);
  const desc = document.getElementById('new-proj-desc');
  if (desc) desc.placeholder = ocr ? 'What text are you reading?' : 'What objects are you detecting?';
}

async function openNewProjectModal() {
  _newProjTaskType = 'detection';

  // Offer only languages whose warm-start checkpoint is actually on disk — picking one
  // without it would fail at Start Training, several steps too late to be a useful error.
  let langs = [];
  try {
    const r = await API.get('/api/ocr/languages');
    langs = r.languages || [];
  } catch (e) { /* OCR runtime unavailable — the mode card explains why */ }
  const usable = langs.filter(l => l.pretrained_available);
  const langOptions = usable.map(l =>
    `<option value="${l.code}">${l.label}</option>`).join('');

  openModal('New Project', `
    <div class="form-group">
      <label class="form-label">Project Type</label>
      <div class="grid-2" style="gap:8px">
        <div class="taskcard" data-type="detection" onclick="setNewProjTaskType('detection')"
             style="border:1px solid var(--border);border-radius:6px;padding:10px;cursor:pointer">
          <div style="font-weight:600;font-size:13px">Detection</div>
          <div class="text-muted" style="font-size:11px;margin-top:2px">
            Boxes / polygons → YOLO
          </div>
        </div>
        <div class="taskcard" data-type="ocr" onclick="setNewProjTaskType('ocr')"
             style="border:1px solid var(--border);border-radius:6px;padding:10px;cursor:pointer">
          <div style="font-weight:600;font-size:13px">OCR</div>
          <div class="text-muted" style="font-size:11px;margin-top:2px">
            Quads + text → PaddleOCR
          </div>
        </div>
      </div>
    </div>
    <div class="form-group">
      <label class="form-label">Project Name</label>
      <input class="form-input" id="new-proj-name" placeholder="e.g. Vehicle Detection" autofocus>
    </div>
    <div class="form-group">
      <label class="form-label">Description</label>
      <textarea class="form-textarea" id="new-proj-desc" placeholder="What objects are you detecting?"></textarea>
    </div>
    <div class="form-group" id="new-proj-labels-group">
      <label class="form-label">Initial Labels (comma separated)</label>
      <input class="form-input" id="new-proj-labels" placeholder="e.g. car, truck, person">
    </div>
    <div class="form-group hidden" id="new-proj-ocr-group">
      <label class="form-label">OCR Language</label>
      ${usable.length
        ? `<select class="form-select" id="new-proj-ocr-lang">${langOptions}</select>
           <div class="text-muted" style="font-size:11px;margin-top:4px">
             Sets the charset and the pretrained recognition model. Cannot be changed later.
           </div>`
        : `<div class="text-muted" style="font-size:11px">
             No OCR language is ready. Fetch a checkpoint first:
             <code>python scripts/fetch_ppocr_pretrain.py</code>
           </div>`}
    </div>
    <div class="flex gap-8" style="justify-content:flex-end;margin-top:4px">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-primary" onclick="createProject()">Create Project</button>
    </div>
  `);
  setNewProjTaskType('detection');
}

async function deleteProject(id, name) {
  if (!confirm(`Delete project "${name}"? This cannot be undone.`)) return;
  try {
    await API.delete(`/api/projects/${id}`);
    if (State.activeProjectId === id) State.activeProjectId = null;
    State.projects = State.projects.filter(p => p.id !== id);
    const count = els.projectCount();
    if (count) count.textContent = State.projects.length;
    updateProjectSelect();
    navigate('projects');
  } catch (e) {
    alert('Error deleting project: ' + e.message);
  }
}

// ── Project import / export ─────────────────────────────────────────────────
function _exportModal() {
  let el = document.getElementById('vf-export-modal');
  if (!el) {
    el = document.createElement('div');
    el.id = 'vf-export-modal';
    el.innerHTML = `
<div id="vf-export-backdrop" style="
  position:fixed;inset:0;background:rgba(9,12,18,0.78);backdrop-filter:blur(4px);z-index:9998;display:flex;
  align-items:center;justify-content:center;">
  <div style="background:var(--surface,#16213e);border:1px solid var(--border,#1f4068);border-radius:8px;
    padding:24px 28px;min-width:400px;max-width:520px;z-index:9999;color:var(--text,#e2e8f0);
    font-family:var(--font-family);box-shadow:0 20px 60px rgba(0,0,0,0.65);">
    <div id="vf-exp-phase" style="font-size:14px;margin-bottom:14px;color:var(--info,#38bdf8);font-weight:700;text-transform:uppercase;letter-spacing:0.4px;">
      Preparing export…
    </div>
    <!-- progress section -->
    <div id="vf-exp-progress-section">
      <div style="background:var(--panel,#11131a);border:1px solid var(--border-dark,#0f3460);border-radius:4px;height:12px;overflow:hidden;margin-bottom:10px;">
        <div id="vf-exp-bar" style="height:100%;width:0%;background:linear-gradient(90deg,#0284c7,#38bdf8);
          transition:width .3s ease;border-radius:3px;"></div>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:12px;color:var(--muted,#94a3b8);font-family:var(--font-mono);">
        <span id="vf-exp-step">Starting…</span>
        <span id="vf-exp-pct" style="color:var(--text-primary,#fff);font-weight:700;">0%</span>
      </div>
    </div>
    <!-- result section (hidden until done) -->
    <div id="vf-exp-result" style="display:none;margin-top:8px;">
      <table style="width:100%;border-collapse:collapse;font-size:12px;">
        <tbody id="vf-exp-table"></tbody>
      </table>
      <div style="margin-top:14px;background:var(--panel,#11131a);border:1px solid var(--border,#1f4068);border-radius:6px;padding:10px;font-size:11px;color:var(--muted,#94a3b8);">
        <div style="color:var(--warning,#fbbf24);margin-bottom:4px;font-weight:700;text-transform:uppercase;letter-spacing:0.3px;">Verify after transfer (Windows)</div>
        <code id="vf-exp-cmd" style="color:var(--success,#4ade80);font-family:var(--font-mono);word-break:break-all;"></code>
      </div>
      <div style="margin-top:16px;display:flex;gap:8px;justify-content:flex-end;">
        <button class="btn btn-secondary btn-sm" onclick="_copyExportMD5()">Copy MD5</button>
        <button class="btn btn-primary btn-sm" onclick="_closeExportModal()">Close</button>
      </div>
    </div>
  </div>
</div>`;
    document.body.appendChild(el);
  }
  el.style.display = '';
  document.getElementById('vf-exp-bar').style.width = '0%';
  document.getElementById('vf-exp-pct').textContent = '0%';
  document.getElementById('vf-exp-step').textContent = 'Starting…';
  document.getElementById('vf-exp-phase').textContent = 'Exporting project…';
  document.getElementById('vf-exp-progress-section').style.display = '';
  document.getElementById('vf-exp-result').style.display = 'none';
  return el;
}
function _closeExportModal() {
  const el = document.getElementById('vf-export-modal');
  if (el) el.style.display = 'none';
}
let _exportMD5 = '';
function _copyExportMD5() {
  navigator.clipboard.writeText(_exportMD5).then(() => alert('MD5 copied!'));
}
function _fmtBytes(b) {
  if (b < 1024) return b + ' B';
  if (b < 1048576) return (b/1024).toFixed(1) + ' KB';
  return (b/1048576).toFixed(1) + ' MB';
}

async function exportProject(id, currentName) {
  // ── Rename dialog ──────────────────────────────────────────────────────
  const exportName = await new Promise((resolve) => {
    let dlg = document.getElementById('vf-exp-rename-dlg');
    if (!dlg) {
      dlg = document.createElement('div');
      dlg.id = 'vf-exp-rename-dlg';
      dlg.innerHTML = `
<div style="position:fixed;inset:0;background:rgba(9,12,18,0.78);backdrop-filter:blur(4px);z-index:10000;display:flex;
  align-items:center;justify-content:center;">
  <div style="background:var(--surface,#16213e);border:1px solid var(--border,#1f4068);border-radius:8px;
    padding:22px 26px;min-width:360px;color:var(--text,#e2e8f0);font-family:var(--font-family);
    box-shadow:0 20px 60px rgba(0,0,0,0.65);">
    <div style="font-size:14px;font-weight:700;color:var(--text-primary,#fff);text-transform:uppercase;letter-spacing:0.4px;margin-bottom:14px;">Export Project</div>
    <label class="form-label">Project name in export</label>
    <input id="vf-exp-rename-input" type="text" class="form-input" style="margin-top:4px;" />
    <div style="margin-top:16px;display:flex;justify-content:flex-end;gap:8px;">
      <button id="vf-exp-rename-cancel" class="btn btn-secondary btn-sm">Cancel</button>
      <button id="vf-exp-rename-ok" class="btn btn-primary btn-sm">Export</button>
    </div>
  </div>
</div>`;
      document.body.appendChild(dlg);
    }
    const inp = document.getElementById('vf-exp-rename-input');
    inp.value = currentName || '';
    dlg.style.display = '';
    inp.focus(); inp.select();
    const hide = () => { dlg.style.display = 'none'; };
    const ok   = () => { hide(); resolve(inp.value.trim() || currentName || ''); };
    const cancel = () => { hide(); resolve(null); };
    document.getElementById('vf-exp-rename-ok').onclick = ok;
    document.getElementById('vf-exp-rename-cancel').onclick = cancel;
    inp.onkeydown = (e) => { if (e.key === 'Enter') ok(); if (e.key === 'Escape') cancel(); };
  });
  if (exportName === null) return;  // user cancelled

  // ── Progress modal ─────────────────────────────────────────────────────
  _exportModal();
  const bar  = document.getElementById('vf-exp-bar');
  const pct  = document.getElementById('vf-exp-pct');
  const step = document.getElementById('vf-exp-step');

  return new Promise((resolve) => {
    const nameParam = exportName ? `?name=${encodeURIComponent(exportName)}` : '';
    const es = new EventSource(`/api/projects/${id}/export/stream${nameParam}`);

    es.onmessage = (e) => {
      const d = JSON.parse(e.data);

      if (d.type === 'progress') {
        bar.style.width = d.percent + '%';
        pct.textContent = d.percent + '%';
        const detail = (d.current && d.total) ? ` (${d.current}/${d.total})` : '';
        step.textContent = (d.step || '') + detail;

      } else if (d.type === 'done') {
        es.close();
        bar.style.width = '100%';
        pct.textContent = '100%';

        // trigger file download
        const a = document.createElement('a');
        a.href = `/api/projects/${id}/export/file/${d.token}`;
        a.download = d.filename;
        a.click();

        // show result panel
        _exportMD5 = d.md5;
        document.getElementById('vf-exp-progress-section').style.display = 'none';
        document.getElementById('vf-exp-phase').textContent = 'Export complete';
        const rows = [
          ['File',    d.filename],
          ['Images',  `${d.image_count} / ${d.total_count} exported`],
          ['Size',    _fmtBytes(d.zip_size)],
          ['MD5',     `<span style="color:var(--success,#4ade80);font-family:var(--font-mono);word-break:break-all;">${d.md5}</span>`],
        ];
        document.getElementById('vf-exp-table').innerHTML = rows.map(([k,v]) =>
          `<tr><td style="color:var(--muted,#94a3b8);padding:4px 10px 4px 0;white-space:nowrap;">${k}</td>
               <td style="padding:4px 0;color:var(--text,#e2e8f0);">${v}</td></tr>`
        ).join('');
        document.getElementById('vf-exp-cmd').textContent =
          `certutil -hashfile "${d.filename}" MD5`;
        document.getElementById('vf-exp-result').style.display = '';
        resolve(d);

      } else if (d.type === 'error') {
        es.close();
        _closeExportModal();
        alert('Export failed: ' + d.message);
        resolve(null);
      }
    };

    es.onerror = () => {
      es.close();
      _closeExportModal();
      alert('Export connection error');
      resolve(null);
    };
  });
}

async function exportYoloDataset(id, name) {
  const btn = event.target;
  const orig = btn.textContent;
  btn.textContent = 'Building...';
  btn.disabled = true;
  try {
    const res = await fetch(`/api/projects/${id}/export-yolo`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || res.statusText);
    }
    const blob = await res.blob();
    const safe = name.replace(/[^\w\-]/g, '_');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${safe}_yolo.zip`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
  } catch (e) {
    alert('YOLO export failed: ' + e.message);
  } finally {
    btn.textContent = orig;
    btn.disabled = false;
  }
}

// null → the next .vfproj creates a new project; a project id → merge new images into it.
let _importIntoPid = null;

function importProject() {
  _importIntoPid = null;
  document.getElementById('import-project-input')?.click();
}

function mergeVfprojInto(pid) {
  _importIntoPid = pid;
  document.getElementById('import-project-input')?.click();
}

function _importModal() {
  let el = document.getElementById('vf-import-modal');
  if (!el) {
    el = document.createElement('div');
    el.id = 'vf-import-modal';
    el.innerHTML = `
<div style="position:fixed;inset:0;background:rgba(9,12,18,0.78);backdrop-filter:blur(4px);z-index:9998;display:flex;
  align-items:center;justify-content:center;">
  <div style="background:var(--surface,#16213e);border:1px solid var(--border,#1f4068);border-radius:8px;
    padding:24px 28px;min-width:400px;max-width:520px;z-index:9999;color:var(--text,#e2e8f0);
    font-family:var(--font-family);box-shadow:0 20px 60px rgba(0,0,0,0.65);">
    <div id="vf-imp-phase" style="font-size:14px;margin-bottom:14px;color:var(--info,#38bdf8);font-weight:700;text-transform:uppercase;letter-spacing:0.4px;">
      Importing project…
    </div>
    <div id="vf-imp-progress-section">
      <div style="background:var(--panel,#11131a);border:1px solid var(--border-dark,#0f3460);border-radius:4px;height:12px;overflow:hidden;margin-bottom:10px;">
        <div id="vf-imp-bar" style="height:100%;width:0%;background:linear-gradient(90deg,#0284c7,#4ade80);
          transition:width .3s ease;border-radius:3px;"></div>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:12px;color:var(--muted,#94a3b8);font-family:var(--font-mono);">
        <span id="vf-imp-step">Starting…</span>
        <span id="vf-imp-pct" style="color:var(--text-primary,#fff);font-weight:700;">0%</span>
      </div>
    </div>
    <div id="vf-imp-result" style="display:none;margin-top:8px;">
      <table style="width:100%;border-collapse:collapse;font-size:12px;">
        <tbody id="vf-imp-table"></tbody>
      </table>
      <div id="vf-imp-warn" style="display:none;margin-top:10px;padding:10px;
        background:rgba(248,113,113,0.12);border:1px solid rgba(248,113,113,0.35);border-radius:6px;
        color:var(--error,#f87171);font-size:12px;"></div>
      <div style="margin-top:16px;display:flex;justify-content:flex-end;">
        <button id="vf-imp-close-btn" class="btn btn-primary btn-sm" onclick="_closeImportModal()">Go to Project</button>
      </div>
    </div>
  </div>
</div>`;
    document.body.appendChild(el);
  }
  el.style.display = '';
  document.getElementById('vf-imp-bar').style.width = '0%';
  document.getElementById('vf-imp-pct').textContent = '0%';
  document.getElementById('vf-imp-step').textContent = 'Uploading…';
  document.getElementById('vf-imp-phase').textContent = 'Importing project…';
  document.getElementById('vf-imp-progress-section').style.display = '';
  document.getElementById('vf-imp-result').style.display = 'none';
  document.getElementById('vf-imp-warn').style.display = 'none';
  return el;
}

let _importDoneData = null;
function _closeImportModal() {
  const el = document.getElementById('vf-import-modal');
  if (el) el.style.display = 'none';
  if (_importDoneData) {
    const d = _importDoneData;
    _importDoneData = null;
    updateProjectSelect().then(() => setActiveProject(d.project_id)).then(() => navigate('projects'));
  }
}

async function onImportProjectFile(event) {
  const input = event.target;
  const file = input.files && input.files[0];
  if (!file) return;
  input.value = '';
  const intoPid = _importIntoPid;
  _importIntoPid = null;

  _importModal();
  if (intoPid) document.getElementById('vf-imp-phase').textContent = 'Adding new images to project…';
  const bar  = document.getElementById('vf-imp-bar');
  const pct  = document.getElementById('vf-imp-pct');
  const step = document.getElementById('vf-imp-step');

  try {
    // Step 1: upload file
    const fd = new FormData();
    fd.append('file', file);
    const upRes = await fetch('/api/projects/import/upload', { method: 'POST', body: fd });
    if (!upRes.ok) {
      const err = await upRes.json().catch(() => ({}));
      throw new Error(err.detail || upRes.statusText);
    }
    const { token } = await upRes.json();

    // Step 2: SSE stream
    await new Promise((resolve) => {
      const es = new EventSource(`/api/projects/import/stream/${token}` + (intoPid ? `?into=${intoPid}` : ''));

      es.onmessage = async (e) => {
        const d = JSON.parse(e.data);

        if (d.type === 'progress') {
          bar.style.width = d.percent + '%';
          pct.textContent = d.percent + '%';
          const detail = (d.current && d.total) ? ` (${d.current}/${d.total})` : '';
          step.textContent = (d.step || '') + detail;

        } else if (d.type === 'done') {
          es.close();
          bar.style.width = '100%';
          pct.textContent = '100%';

          document.getElementById('vf-imp-progress-section').style.display = 'none';
          document.getElementById('vf-imp-phase').textContent = d.merged ? 'New images added' : 'Import complete';

          const rows = [
            ['Project', d.name],
            ['Images imported', `${d.image_count} / ${d.images_total}`],
            ...(d.merged ? [['Duplicates skipped', `${d.images_skipped_dup}`]] : []),
            ['Annotations', `${d.annotations_ok} imported`],
            ['Labels', (d.labels || []).join(', ') || '—'],
          ];
          document.getElementById('vf-imp-table').innerHTML = rows.map(([k, v]) =>
            `<tr><td style="color:var(--muted,#94a3b8);padding:4px 10px 4px 0;white-space:nowrap;">${k}</td>
                 <td style="padding:4px 0;color:var(--text,#e2e8f0);">${v}</td></tr>`
          ).join('');

          if (d.images_corrupt > 0) {
            const w = document.getElementById('vf-imp-warn');
            w.style.display = '';
            w.textContent = `${d.images_corrupt} image(s) skipped — corrupt (MD5 mismatch or bad zip entry). Re-export and copy again to recover.`;
          }
          if (d.annotations_skipped > 0) {
            const w = document.getElementById('vf-imp-warn');
            w.style.display = '';
            w.textContent += (w.textContent ? '\n' : '') +
              `${d.annotations_skipped} annotation(s) skipped — corrupt.`;
          }

          document.getElementById('vf-imp-result').style.display = '';
          _importDoneData = d;
          resolve(d);

        } else if (d.type === 'error') {
          es.close();
          document.getElementById('vf-import-modal').style.display = 'none';
          alert('Import failed: ' + d.message);
          resolve(null);
        }
      };

      es.onerror = () => {
        es.close();
        document.getElementById('vf-import-modal').style.display = 'none';
        alert('Import connection error');
        resolve(null);
      };
    });

  } catch (e) {
    document.getElementById('vf-import-modal').style.display = 'none';
    alert('Import failed: ' + e.message);
  }
}

// ── Import from a server-side folder (images/ + annotations/ + _labels.txt) ──
// ── Pi image picker ────────────────────────────────────────────────────────
// Browse the folder the camera writes to, look at the images, import the ones wanted.
// Nothing is copied until Import: the source is the camera's live output directory.
let _pi = { pid: null, dir: '', parent: null, dirs: [], files: [], sel: new Set() };

async function openPiPicker(pid) {
  const proj = await API.get(`/api/projects/${pid}`);
  const name = proj.name;
  const host = (proj.pi_sftp || {}).host;
  if (!host) return alert('Set the camera (Pi) SFTP connection in Project Settings first.');
  // pi_images_dir may still hold a local path from the old mounted-folder picker.
  const last = proj.pi_images_dir || '';
  _pi = { pid, dir: last.startsWith('/') ? last : '', parent: null, dirs: [], files: [], sel: new Set(),
          folders: (proj.pi_sftp || {}).folders || [] };

  let m = document.getElementById('vf-pi-modal');
  if (m) m.remove();
  m = document.createElement('div');
  m.id = 'vf-pi-modal';
  m.style.cssText = 'position:fixed;inset:0;z-index:10000;background:rgba(9,12,18,0.78);backdrop-filter:blur(4px);' +
    'display:flex;align-items:center;justify-content:center';
  m.innerHTML = `
    <div style="background:var(--surface,#16213e);border:1px solid var(--border,#1f4068);border-radius:8px;
                width:1180px;max-width:96vw;height:86vh;color:var(--text,#e2e8f0);
                font-family:var(--font-family);display:flex;flex-direction:column;box-shadow:0 20px 60px rgba(0,0,0,0.65)">
      <div style="padding:16px 18px 10px;background:var(--panel,#11131a);border-bottom:1px solid var(--border,#1f4068);border-radius:8px 8px 0 0">
        <div style="font-size:14px;font-weight:700;color:var(--text-primary,#fff);text-transform:uppercase;letter-spacing:0.4px;margin-bottom:10px">Pi Images (SFTP) — ${_esc(name)}
          <span style="font-size:12px;font-weight:400;text-transform:none;letter-spacing:0;color:var(--muted,#94a3b8);margin-left:6px">${_esc(host)}</span></div>
        <div style="display:flex;gap:6px;align-items:center">
          <button class="btn btn-secondary btn-sm" onclick="piLoad('')" title="Home folder">Home</button>
          <button class="btn btn-secondary btn-sm" id="pi-up" onclick="piLoad(_pi.parent)" title="Up one level">Up</button>
          <input id="pi-dir" value="${_esc(_pi.dir)}" placeholder="/home/pi/captures"
                 onkeydown="if(event.key==='Enter')piLoad()"
                 style="flex:1;padding:7px 10px;background:var(--bg-input,#0f3460);border:1px solid var(--border,#1f4068);
                        border-radius:6px;color:var(--text-primary,#fff);font-size:13px;font-family:var(--font-mono)">
          <button class="btn btn-secondary btn-sm" onclick="piLoad()">Load</button>
          <button class="btn btn-secondary btn-sm" id="pi-save-folder" onclick="piSaveFolder()"
                  title="Save this folder as a shortcut">Save folder</button>
        </div>
        <div id="pi-folders" style="display:flex;gap:6px;flex-wrap:wrap;margin-top:8px"></div>
      </div>
      <div style="display:flex;flex:1;min-height:0;gap:12px;padding:10px 18px 0">
        <div style="width:420px;display:flex;flex-direction:column;min-height:0">
          <div style="display:flex;gap:6px;align-items:center;margin-bottom:8px">
            <button class="btn btn-secondary btn-sm" onclick="piSelectAll(true)">Select all</button>
            <button class="btn btn-secondary btn-sm" onclick="piSelectAll(false)">Clear</button>
            <button class="btn btn-secondary btn-sm" onclick="_pi.sel.clear();piRender()"
                    title="Clear the selection in every folder">Clear all</button>
            <span id="pi-count" style="font-size:12px;color:var(--muted,#94a3b8);margin-left:auto"></span>
          </div>
          <div id="pi-grid" style="flex:1;overflow-y:auto;display:grid;
               grid-template-columns:repeat(auto-fill,minmax(120px,1fr));grid-auto-rows:max-content;gap:8px;
               align-content:start;padding-right:4px"></div>
        </div>
        <div style="flex:1;min-width:0;display:flex;flex-direction:column;
                    background:var(--panel,#11131a);border:1px solid var(--border,#1f4068);border-radius:8px">
          <div id="pi-big-name" style="font-size:12px;color:var(--muted,#94a3b8);padding:8px 12px;
               border-bottom:1px solid var(--border-dark,#0f3460);white-space:nowrap;
               overflow:hidden;text-overflow:ellipsis">select an image</div>
          <div style="flex:1;min-height:0;display:flex;align-items:center;justify-content:center;padding:10px">
            <img id="pi-big" style="max-width:100%;max-height:100%;object-fit:contain;display:none">
          </div>
        </div>
      </div>
      <div style="display:flex;gap:8px;justify-content:flex-end;align-items:center;padding:14px 18px">
        <div style="margin-right:auto;flex:1;min-width:0;display:flex;flex-direction:column;gap:5px">
          <span id="pi-msg" style="font-size:12px;color:var(--muted,#94a3b8)"></span>
          <div id="pi-progress" style="display:none;align-items:center;gap:8px">
            <div style="flex:1;max-width:520px;height:8px;background:var(--panel,#11131a);border-radius:4px;overflow:hidden;
                        border:1px solid var(--border-dark,#0f3460)">
              <div id="pi-progress-bar" style="height:100%;width:0%;background:linear-gradient(90deg,#0284c7,#38bdf8);
                   transition:width .2s"></div>
            </div>
            <span id="pi-progress-pct" style="font-size:12px;color:var(--text-primary,#fff);font-family:var(--font-mono);min-width:38px">0%</span>
          </div>
        </div>
        <button class="btn btn-secondary btn-sm" onclick="document.getElementById('vf-pi-modal').remove()">Close</button>
        <button class="btn btn-primary btn-sm" id="pi-import" onclick="piImport()">Import selected</button>
      </div>
    </div>`;
  document.body.appendChild(m);
  piRenderFolders();
  piLoad(_pi.dir);
}

// Saved folder shortcuts, stored per project in pi_sftp.folders.
function piRenderFolders() {
  const box = document.getElementById('pi-folders');
  if (!box) return;
  box.innerHTML = _pi.folders.length ? _pi.folders.map((f, i) => {
    const on = f === _pi.dir;
    return `<span title="${_esc(f)}" style="display:inline-flex;align-items:center;border-radius:14px;
        font-size:12px;background:${on ? 'rgba(56,189,248,0.22)' : 'var(--surface,#16213e)'};
        border:1px solid ${on ? 'var(--info,#38bdf8)' : 'var(--border,#1f4068)'}">
      <span onclick="piLoad(_pi.folders[${i}])" style="cursor:pointer;padding:4px 4px 4px 10px">${_esc(f)}</span>
      <span onclick="piRemoveFolder(${i})" title="Remove shortcut"
            style="cursor:pointer;padding:4px 10px 4px 4px;color:var(--muted,#94a3b8)">&times;</span>
    </span>`;
  }).join('') : '<span style="font-size:11px;color:var(--text-muted,#6c7a9c)">No saved folders — open one and press Save folder.</span>';
  const btn = document.getElementById('pi-save-folder');
  if (btn) btn.disabled = !_pi.dir || _pi.folders.includes(_pi.dir);
}

async function piStoreFolders(folders) {
  try {
    const pr = await API.patch(`/api/projects/${_pi.pid}`, { pi_sftp: { folders } });
    _pi.folders = (pr.pi_sftp || {}).folders || folders;
  } catch (e) {
    alert(`Could not save folders: ${e.message}`);
  }
  piRenderFolders();
}

function piSaveFolder() {
  if (_pi.dir && !_pi.folders.includes(_pi.dir)) piStoreFolders([..._pi.folders, _pi.dir]);
}

function piRemoveFolder(i) {
  piStoreFolders(_pi.folders.filter((_, j) => j !== i));
}

// dir undefined = whatever is typed in the path box; '' = the login's home folder.
async function piLoad(dir) {
  if (dir === undefined) dir = document.getElementById('pi-dir')?.value.trim() || '';
  if (dir === null) return;
  const grid = document.getElementById('pi-grid');
  grid.innerHTML = '<div style="color:var(--muted,#94a3b8);font-size:12px">Connecting…</div>';
  try {
    const d = await API.get(`/api/images/pi/browse/${_pi.pid}?path=${encodeURIComponent(dir)}`);
    _pi.dir = d.current;
    _pi.parent = d.parent;
    _pi.dirs = d.dirs || [];
    _pi.files = d.files || [];
    document.getElementById('pi-up').disabled = !d.parent;
    piRenderFolders();
    document.getElementById('pi-dir').value = d.current;
    piRender();
    // Remember the folder so the next visit opens here.
    API.patch(`/api/projects/${_pi.pid}`, { pi_images_dir: d.current }).catch(() => {});
  } catch (e) {
    grid.innerHTML = `<div style="color:var(--error,#f87171);font-size:12px">${_esc(e.message)}</div>`;
  }
}

function piRender() {
  const grid = document.getElementById('pi-grid');
  const folders = _pi.dirs.map((d, i) => `<div onclick="piLoad(_pi.dirs[${i}].path)" title="${_esc(d.name)}"
      style="cursor:pointer;border-radius:6px;background:var(--panel,#11131a);border:1px solid var(--border-dark,#0f3460);text-align:center;padding:14px 4px 6px">
      <div style="font-size:13px;font-weight:700;color:#38bdf8;font-family:var(--font-mono);line-height:2.4">[DIR]</div>
      <div style="font-size:10px;color:var(--muted,#94a3b8);margin-top:6px;white-space:nowrap;
                  overflow:hidden;text-overflow:ellipsis">${_esc(d.name)}</div>
    </div>`).join('');
  if (!_pi.files.length && !_pi.dirs.length) {
    grid.innerHTML = '<div style="color:var(--text-muted,#6c7a9c);font-size:12px">Empty folder.</div>';
  } else {
    grid.innerHTML = folders + _pi.files.map((f, i) => {
      const on = _pi.sel.has(f.path);
      return `<div onclick="piToggle(${i})" title="${_esc(f.name)}"
              style="cursor:pointer;border:2px solid ${on ? 'var(--accent,#e94560)' : 'transparent'};
                     border-radius:6px;overflow:hidden;background:var(--panel,#11131a);position:relative">
        <img src="/api/images/pi/file/${_pi.pid}?w=200&path=${encodeURIComponent(f.path)}&t=${f.mtime || 0}"
             loading="lazy" style="width:100%;height:84px;object-fit:cover;display:block">
        <div style="font-size:10px;color:var(--muted,#94a3b8);padding:3px 4px;white-space:nowrap;
                    overflow:hidden;text-overflow:ellipsis">${_esc(f.name)}</div>
        ${on ? '<div style="position:absolute;top:3px;right:4px;font-size:9px;font-weight:700;padding:1px 4px;border-radius:3px;background:#e94560;color:#fff">SEL</div>' : ''}
      </div>`;
    }).join('');
  }
  const c = document.getElementById('pi-count');
  // Selection is kept per full path, so it survives moving between folders.
  const here = _pi.files.filter(f => _pi.sel.has(f.path)).length;
  if (c) c.textContent = `${here} / ${_pi.files.length} here · ${_pi.sel.size} selected in total`;
}

function piToggle(i) {
  const f = _pi.files[i];
  if (_pi.sel.has(f.path)) _pi.sel.delete(f.path); else _pi.sel.add(f.path);
  piShow(f);
  piRender();
}

function piShow(f) {
  const img = document.getElementById('pi-big');
  const nm = document.getElementById('pi-big-name');
  if (!img) return;
  img.src = `/api/images/pi/file/${_pi.pid}?w=1600&path=${encodeURIComponent(f.path)}&t=${f.mtime || 0}`;
  img.style.display = '';
  if (nm) nm.textContent = f.name;
}

function piSelectAll(on) {
  _pi.files.forEach(f => on ? _pi.sel.add(f.path) : _pi.sel.delete(f.path));
  piRender();
}

async function piImport() {
  const paths = [..._pi.sel];
  const btn = document.getElementById('pi-import');
  const msg = document.getElementById('pi-msg');
  if (!paths.length) return alert('Select at least one image.');
  if (btn) { btn.disabled = true; btn.textContent = 'Importing…'; }
  const bar = document.getElementById('pi-progress-bar');
  const pct = document.getElementById('pi-progress-pct');
  document.getElementById('pi-progress').style.display = 'flex';
  const setPct = done => {
    const v = Math.round(done / paths.length * 100);
    if (bar) bar.style.width = `${v}%`;
    if (pct) pct.textContent = `${v}%`;
  };
  setPct(0);
  // One file per request: the only way to know how far along a download from the camera is.
  let ok = 0, lastErr = '';
  for (let i = 0; i < paths.length; i++) {
    if (msg) msg.textContent = `Downloading ${i + 1} / ${paths.length}: ${paths[i].split('/').pop()}`;
    try {
      const res = await API.post(`/api/images/pi/import/${_pi.pid}`, { paths: [paths[i]] });
      if (res.length) { ok++; _pi.sel.delete(paths[i]); } else lastErr = 'could not download';
    } catch (e) {
      lastErr = e.message;
    }
    setPct(i + 1);
  }
  const failed = paths.length - ok;
  if (msg) msg.innerHTML = failed
    ? `<span style="color:var(--error,#f87171)">${ok} imported · ${failed} failed (still selected — retry) — ${_esc(lastErr)}</span>`
    : `<span style="color:var(--success,#4ade80)">imported ${ok} image(s)</span>`;
  piRender();
  if (btn) { btn.disabled = false; btn.textContent = 'Import selected'; }
  if (ok && State.activeProjectId === _pi.pid) navigate('images');
}

function openFolderImportModal() {
  const inp = `width:100%;box-sizing:border-box;margin:4px 0 12px;padding:8px 10px;
    background:var(--bg-input,#0f3460);border:1px solid var(--border,#1f4068);border-radius:6px;
    color:var(--text-primary,#fff);font-size:13px;font-family:var(--font-family)`;
  let m = document.getElementById('vf-folder-modal');
  if (m) { m.style.display = 'flex'; return; }
  m = document.createElement('div');
  m.id = 'vf-folder-modal';
  m.style.cssText = 'position:fixed;inset:0;z-index:10000;background:rgba(9,12,18,0.78);backdrop-filter:blur(4px);' +
    'display:flex;align-items:center;justify-content:center';
  m.innerHTML = `
    <div style="background:var(--surface,#16213e);border:1px solid var(--border,#1f4068);border-radius:8px;
                padding:22px;width:560px;max-width:92vw;color:var(--text,#e2e8f0);font-family:var(--font-family);
                box-shadow:0 20px 60px rgba(0,0,0,0.65)">
      <div style="font-size:14px;font-weight:700;color:var(--text-primary,#fff);text-transform:uppercase;letter-spacing:0.4px;margin-bottom:6px">Import from Folder</div>
      <div style="font-size:12px;color:var(--muted,#94a3b8);margin-bottom:16px">
        Point to a folder on <b>this machine</b> holding images and (optionally) LabelMe
        annotations. Files are copied into a new project — nothing is uploaded.</div>
      <label style="font-size:12px;color:var(--muted,#94a3b8)">Images folder *</label>
      <div style="display:flex;gap:6px;align-items:stretch;margin:4px 0 12px">
        <input id="fi-images" placeholder="D:\\visionforge\\test_import\\images\\2" style="${inp};margin:0">
        <button class="btn btn-secondary btn-sm" style="white-space:nowrap" onclick="openDirPicker('fi-images')">Browse</button>
      </div>
      <label style="font-size:12px;color:var(--muted,#94a3b8)">Annotations folder (optional)</label>
      <div style="display:flex;gap:6px;align-items:stretch;margin:4px 0 12px">
        <input id="fi-ann" placeholder="D:\\visionforge\\test_import\\annotations\\2" style="${inp};margin:0">
        <button class="btn btn-secondary btn-sm" style="white-space:nowrap" onclick="openDirPicker('fi-ann')">Browse</button>
      </div>
      <label style="font-size:12px;color:var(--muted,#94a3b8)">Project name *</label>
      <input id="fi-name" placeholder="My Project" style="${inp}">
      <label style="font-size:12px;color:var(--muted,#94a3b8)">Labels (comma-separated — optional, else read from _labels.txt)</label>
      <input id="fi-labels" placeholder="cat, dog, ng" style="${inp}">
      <div id="fi-err" style="color:var(--error,#f87171);font-size:12px;margin:2px 0 6px;display:none"></div>
      <div style="display:flex;gap:8px;justify-content:flex-end;margin-top:8px">
        <button class="btn btn-secondary btn-sm" onclick="document.getElementById('vf-folder-modal').remove()">Cancel</button>
        <button class="btn btn-primary btn-sm" id="fi-start" onclick="startFolderImport()">Start Import</button>
      </div>
    </div>`;
  document.body.appendChild(m);
}

// ── Server-side directory picker ──────────────────────────────────────────
let _fsTarget = null;
let _fsCurrent = '';
let _fsOnPick = null;

// Open the picker in callback mode: onPick(absolutePath) runs on "Select".
function openDirPickerFor(onPick, seedPath) {
  _fsOnPick = onPick;
  _fsTarget = null;
  _openDirPickerUI(seedPath || '');
}

function openDirPicker(targetInputId) {
  _fsOnPick = null;
  _fsTarget = targetInputId;
  const seed = (document.getElementById(targetInputId)?.value || '').trim();
  _openDirPickerUI(seed);
}

function _openDirPickerUI(seed) {
  let p = document.getElementById('vf-dir-picker');
  if (!p) {
    p = document.createElement('div');
    p.id = 'vf-dir-picker';
    p.style.cssText = 'position:fixed;inset:0;z-index:10001;background:rgba(9,12,18,0.78);backdrop-filter:blur(4px);' +
      'display:flex;align-items:center;justify-content:center';
    p.innerHTML = `
      <div style="background:var(--surface,#16213e);border:1px solid var(--border,#1f4068);border-radius:8px;
                  width:560px;max-width:92vw;color:var(--text,#e2e8f0);font-family:var(--font-family);
                  display:flex;flex-direction:column;max-height:80vh;box-shadow:0 20px 60px rgba(0,0,0,0.65)">
        <div style="padding:14px 18px 10px;background:var(--panel,#11131a);border-bottom:1px solid var(--border,#1f4068);border-radius:8px 8px 0 0">
          <div style="font-size:14px;font-weight:700;color:var(--text-primary,#fff);text-transform:uppercase;letter-spacing:0.4px;margin-bottom:8px">Select folder</div>
          <div style="display:flex;gap:6px;align-items:center">
            <button class="btn btn-secondary btn-sm" onclick="_fsUp()" title="Up one level">Up</button>
            <div id="vf-dir-path" style="flex:1;font-size:12px;color:var(--text,#e2e8f0);background:var(--bg-input,#0f3460);
                 border:1px solid var(--border,#1f4068);border-radius:6px;padding:7px 10px;font-family:var(--font-mono);
                 overflow:hidden;text-overflow:ellipsis;white-space:nowrap"></div>
          </div>
        </div>
        <div id="vf-dir-list" style="flex:1;overflow-y:auto;padding:8px 18px 0;min-height:200px"></div>
        <div id="vf-dir-info" style="font-size:11px;color:var(--muted,#94a3b8);padding:6px 18px 0"></div>
        <div style="display:flex;gap:8px;justify-content:flex-end;padding:14px 18px">
          <button class="btn btn-secondary btn-sm" onclick="document.getElementById('vf-dir-picker').remove()">Cancel</button>
          <button class="btn btn-primary btn-sm" onclick="_fsSelect()">Select This Folder</button>
        </div>
      </div>`;
    document.body.appendChild(p);
  } else {
    p.style.display = 'flex';
  }
  _fsBrowse(seed);
}

async function _fsBrowse(path) {
  try {
    const res = await fetch('/api/projects/fs/list?path=' + encodeURIComponent(path || ''));
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
    const d = await res.json();
    _fsCurrent = d.path || '';
    _fsParent = d.parent;
    document.getElementById('vf-dir-path').textContent = _fsCurrent || '(drives)';
    const list = document.getElementById('vf-dir-list');
    if (!d.dirs.length) {
      list.innerHTML = `<div style="color:var(--text-muted,#6c7a9c);padding:14px 2px;font-size:13px">No sub-folders here.</div>`;
    } else {
      list.innerHTML = d.dirs.map(x =>
        `<div onclick="_fsBrowse('${x.path.replace(/\\/g, '\\\\').replace(/'/g, "\\'")}')"
              style="padding:8px 10px;border-radius:6px;cursor:pointer;font-size:13px;display:flex;gap:8px"
              onmouseover="this.style.background='var(--bg-hover,#1f4068)'"
              onmouseout="this.style.background='none'">
           <span style="color:var(--info,#38bdf8);font-family:var(--font-mono);font-size:11px;font-weight:700">${x.path.match(/^[A-Za-z]:\\?$/) ? '[DRV]' : '[DIR]'}</span><span>${x.name}</span></div>`
      ).join('');
    }
    const info = document.getElementById('vf-dir-info');
    info.textContent = (d.image_count > 0) ? `${d.image_count} image(s) in this folder` : '';
  } catch (e) {
    document.getElementById('vf-dir-list').innerHTML =
      `<div style="color:var(--error,#f87171);padding:14px 2px;font-size:13px">${e.message}</div>`;
  }
}

let _fsParent = null;
function _fsUp() {
  if (_fsParent === null || _fsParent === undefined) {
    if (_fsCurrent) _fsBrowse('');   // drive root → drive list
    return;
  }
  _fsBrowse(_fsParent);
}

function _fsSelect() {
  const picked = _fsCurrent;
  const cb = _fsOnPick;
  if (cb) {
    _fsOnPick = null;
    document.getElementById('vf-dir-picker').remove();
    if (picked) cb(picked);
    return;
  }
  if (_fsTarget && picked) {
    const el = document.getElementById(_fsTarget);
    if (el) el.value = picked;
  }
  document.getElementById('vf-dir-picker').remove();
}

async function startFolderImport() {
  const images_dir = document.getElementById('fi-images').value.trim();
  const annotations_dir = document.getElementById('fi-ann').value.trim();
  const name = document.getElementById('fi-name').value.trim();
  const labelsRaw = document.getElementById('fi-labels').value.trim();
  const labels = labelsRaw ? labelsRaw.split(',').map(s => s.trim()).filter(Boolean) : null;
  const err = document.getElementById('fi-err');
  if (!images_dir || !name) {
    err.style.display = ''; err.textContent = 'Images folder and project name are required.';
    return;
  }
  const btn = document.getElementById('fi-start');
  btn.disabled = true;
  try {
    const res = await fetch('/api/projects/import/folder', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ images_dir, annotations_dir, name, labels }),
    });
    if (!res.ok) {
      const e = await res.json().catch(() => ({}));
      throw new Error(e.detail || res.statusText);
    }
    const { token } = await res.json();
    document.getElementById('vf-folder-modal').remove();
    await _streamImport(`/api/projects/import/folder/stream/${token}`);
  } catch (e) {
    err.style.display = ''; err.textContent = e.message; btn.disabled = false;
  }
}

// Shared SSE consumer — drives the import progress modal for any import stream.
function _streamImport(url) {
  _importModal();
  const bar  = document.getElementById('vf-imp-bar');
  const pct  = document.getElementById('vf-imp-pct');
  const step = document.getElementById('vf-imp-step');
  return new Promise((resolve) => {
    const es = new EventSource(url);
    es.onmessage = (e) => {
      const d = JSON.parse(e.data);
      if (d.type === 'progress') {
        bar.style.width = d.percent + '%';
        pct.textContent = d.percent + '%';
        const detail = (d.current && d.total) ? ` (${d.current}/${d.total})` : '';
        step.textContent = (d.step || '') + detail;
      } else if (d.type === 'done') {
        es.close();
        bar.style.width = '100%'; pct.textContent = '100%';
        document.getElementById('vf-imp-progress-section').style.display = 'none';
        document.getElementById('vf-imp-phase').textContent = 'Import complete';
        const rows = [
          ['Project', d.name],
          ['Images imported', `${d.image_count} / ${d.images_total}`],
          ['Annotated', `${d.annotations_ok}`],
          ['Labels', (d.labels || []).join(', ') || '—'],
        ];
        document.getElementById('vf-imp-table').innerHTML = rows.map(([k, v]) =>
          `<tr><td style="color:var(--muted,#94a3b8);padding:4px 10px 4px 0;white-space:nowrap;">${k}</td>
               <td style="padding:4px 0;color:var(--text,#e2e8f0);">${v}</td></tr>`).join('');
        if (d.images_corrupt > 0) {
          const w = document.getElementById('vf-imp-warn');
          w.style.display = '';
          w.textContent = `${d.images_corrupt} image(s) failed to copy.`;
        }
        document.getElementById('vf-imp-result').style.display = '';
        _importDoneData = d;
        resolve(d);
      } else if (d.type === 'error') {
        es.close();
        document.getElementById('vf-import-modal').style.display = 'none';
        alert('Import failed: ' + d.message);
        resolve(null);
      }
    };
    es.onerror = () => {
      es.close();
      document.getElementById('vf-import-modal').style.display = 'none';
      alert('Import connection error');
      resolve(null);
    };
  });
}

async function createProject() {
  const name = document.getElementById('new-proj-name')?.value.trim();
  const desc = document.getElementById('new-proj-desc')?.value.trim();
  const labels = (document.getElementById('new-proj-labels')?.value || '')
    .split(',').map(l => l.trim()).filter(Boolean);
  if (!name) return alert('Project name is required');

  const taskType = _newProjTaskType || 'detection';
  const body = { name, description: desc, labels, task_type: taskType };
  if (taskType === 'ocr') {
    const lang = document.getElementById('new-proj-ocr-lang')?.value;
    if (!lang) return alert('No OCR language available. Run: python scripts/fetch_ppocr_pretrain.py');
    body.ocr_lang = lang;
    body.labels = [];      // backend seeds ["text"] — OCR boxes carry text, not a class
  }

  try {
    const proj = await API.post('/api/projects/', body);
    closeModal();
    State.projects.push(proj);
    const count = els.projectCount();
    if (count) count.textContent = State.projects.length;
    await setActiveProject(proj.id);
    updateProjectSelect();
    navigate('images');
  } catch (e) {
    alert('Error creating project: ' + e.message);
  }
}

async function openProjectSettings(projectId) {
  const proj = await API.get(`/api/projects/${projectId}`);
  if ((proj.task_type || 'detection') === 'ocr') return openOcrProjectSettings(proj);

  let models = [];
  try { models = await API.get(`/api/inference/models/${projectId}`); } catch {}

  const modelOptions = models.map(m =>
    `<option value="${m.model_path}" ${proj.ai_model_path === m.model_path ? 'selected' : ''}>${m.label}</option>`
  ).join('');

  openModal(`Project Settings — ${proj.name}`, `
    <div class="form-group">
      <label class="form-label">Project Name</label>
      <input class="form-input" id="ps-name" value="${proj.name}">
    </div>
    <div class="form-group">
      <label class="form-label">Labels <span style="color:var(--text-muted);font-size:10px">comma separated</span></label>
      <input class="form-input" id="ps-labels" value="${(proj.labels || []).join(', ')}">
    </div>

    <div style="font-size:10px;text-transform:uppercase;letter-spacing:1.2px;color:var(--text-muted);
                padding:10px 0 6px;border-bottom:1px solid rgba(255,255,255,0.06);margin-bottom:12px">
      AI Auto-Label Model
    </div>

    ${models.length > 0 ? `
    <div class="form-group">
      <label class="form-label">Select from trained models</label>
      <select class="form-select" id="ps-model-select" onchange="document.getElementById('ps-model-path').value=this.value">
        <option value="">— pick a run —</option>
        ${modelOptions}
      </select>
    </div>` : '<p style="font-size:12px;color:var(--text-muted);margin:0 0 10px">No completed training runs yet.</p>'}

    <div class="form-group">
      <label class="form-label">Model path <span style="color:var(--text-muted);font-size:10px">.pt file</span></label>
      <div style="display:flex;gap:6px">
        <input class="form-input" id="ps-model-path" value="${proj.ai_model_path || ''}"
               placeholder="D:\\path\\to\\best.pt" style="flex:1"
               oninput="document.getElementById('ps-browser').style.display='none'">
        <button class="btn btn-secondary btn-sm" onclick="autoDetectLabels()"
                style="white-space:nowrap;flex-shrink:0">Auto-detect</button>
        <button class="btn btn-secondary btn-sm" onclick="toggleModelBrowser('ps', '.pt')"
                style="white-space:nowrap;flex-shrink:0">Browse</button>
      </div>
      <div id="ps-detect-result" style="font-size:11px;color:var(--text-muted);margin-top:4px"></div>
      <!-- inline file browser -->
      ${_browserPanelHtml('ps')}
    </div>

    <div style="font-size:10px;text-transform:uppercase;letter-spacing:1.2px;color:var(--text-muted);
                padding:10px 0 6px;border-bottom:1px solid rgba(255,255,255,0.06);margin-bottom:12px">
      Batch AI Label
    </div>
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:12px">
      <div>
        <label class="form-label" style="margin-bottom:3px">Confidence</label>
        <input class="form-input" id="ps-batch-conf" type="number" value="0.5" step="0.05" min="0.05" max="0.95"
               style="width:80px">
      </div>
      <div style="display:flex;align-items:center;gap:6px;padding-top:18px">
        <input type="checkbox" id="ps-overwrite" style="width:14px;height:14px;accent-color:var(--accent)">
        <label for="ps-overwrite" style="font-size:12px;color:var(--text-muted)">Overwrite existing annotations</label>
      </div>
    </div>
    <button class="btn btn-secondary" id="ps-batch-btn" onclick="batchAiLabel(${projectId})">
      Batch Label All Images
    </button>
    <div id="ps-batch-result" style="font-size:12px;color:var(--text-muted);margin-top:8px"></div>

    ${_piSftpHtml(proj)}

    <div class="flex gap-8" style="justify-content:flex-end;margin-top:16px">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-primary" onclick="saveProjectSettings(${projectId})">Save</button>
    </div>
  `);
}


/** SFTP settings for this project's camera. Shown in both project-settings modals. */
function _piSftpHtml(proj) {
  const c = proj.pi_sftp || {};
  return `
    <div style="font-size:10px;text-transform:uppercase;letter-spacing:1.2px;color:var(--text-muted);
                padding:10px 0 6px;border-bottom:1px solid rgba(255,255,255,0.06);margin-bottom:12px">
      Camera (Pi) — SFTP
    </div>
    <div style="display:flex;gap:10px;flex-wrap:wrap">
      <div style="flex:2;min-width:180px">
        <label class="form-label">Host name</label>
        <input class="form-input" id="ps-pi-host" value="${_esc(c.host || '')}" placeholder="192.168.1.50">
      </div>
      <div style="width:110px">
        <label class="form-label">Port</label>
        <input class="form-input" id="ps-pi-port" type="number" value="${c.port || 22}" min="1" max="65535">
      </div>
    </div>
    <div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:10px">
      <div style="flex:1;min-width:160px">
        <label class="form-label">User name</label>
        <input class="form-input" id="ps-pi-user" value="${_esc(c.user || '')}" placeholder="pi">
      </div>
      <div style="flex:1;min-width:160px">
        <label class="form-label">Password</label>
        <input class="form-input" id="ps-pi-pass" type="password" autocomplete="new-password"
               placeholder="${c.has_password ? '•••••• (stored — leave blank to keep)' : ''}">
      </div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;margin:10px 0 14px">
      <button class="btn btn-secondary btn-sm" id="ps-pi-test"
              onclick="testPiConnection(${proj.id})">Test connection</button>
      <span id="ps-pi-result" style="font-size:12px;color:var(--text-muted)"></span>
    </div>`;
}

/** Read the SFTP fields. Blank password means "keep what is stored". */
function _piSftpBody() {
  const v = id => document.getElementById(id)?.value ?? '';
  const b = {
    host: v('ps-pi-host').trim(),
    port: parseInt(v('ps-pi-port'), 10) || 22,
    user: v('ps-pi-user').trim(),
  };
  const pw = v('ps-pi-pass');
  if (pw) b.password = pw;
  return b;
}

async function testPiConnection(pid) {
  const btn = document.getElementById('ps-pi-test');
  const out = document.getElementById('ps-pi-result');
  if (btn) { btn.disabled = true; btn.textContent = 'Connecting…'; }
  if (out) { out.style.color = 'var(--text-muted)'; out.textContent = ''; }
  try {
    // Send what is on screen, so Test works before Save.
    const r = await API.post(`/api/projects/${pid}/pi/test`, _piSftpBody());
    if (out) {
      if (r.ok) {
        const where = `home ${r.cwd || ''}`;
        out.style.color = 'var(--success,#4ade80)';
        out.textContent = `connected in ${r.ms} ms — ${where}`;
      } else {
        out.style.color = 'var(--error,#f87171)';
        out.textContent = `${r.error}`;
      }
    }
  } catch (e) {
    if (out) { out.style.color = 'var(--error,#f87171)'; out.textContent = `${e.message}`; }
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = 'Test connection'; }
  }
}

/** Markup for one inline file browser, keyed by an id prefix so a modal can host several. */
function _browserPanelHtml(prefix) {
  return `<div id="${prefix}-browser" style="display:none;margin-top:6px;background:#11131a;
                border:1px solid rgba(255,255,255,0.12);border-radius:6px;max-height:240px;
                overflow-y:auto;font-size:12px">
            <div id="${prefix}-browser-path"
                 style="padding:6px 10px;background:rgba(255,255,255,0.04);
                        border-bottom:1px solid rgba(255,255,255,0.08);color:var(--text-muted);
                        font-size:11px;word-break:break-all"></div>
            <div id="${prefix}-browser-list"></div>
          </div>`;
}

/** OCR projects pick TWO models — a detector and a recognizer — and neither is a .pt,
 *  so the YOLO settings modal above does not apply. Leaving either blank keeps the
 *  server's auto-pick: the newest exported run of that kind, else the stock PP-OCR model. */
async function openOcrProjectSettings(proj) {
  const projectId = proj.id;
  let models = { det: [], rec: [], effective_det: null, effective_rec: null };
  try { models = await API.get(`/api/ocr/models/${projectId}`); } catch {}

  const section = (kind, title, hint, current, list, effective) => {
    const prefix = `ps-${kind}`;
    const opts = (list || []).map(m =>
      `<option value="${_esc(m.model_path)}" ${current === m.model_path ? 'selected' : ''}>${_esc(m.label)}</option>`
    ).join('');
    const eff = effective
      ? `<span style="color:#86efac">auto → ${_esc(effective.split(/[\\/]/).pop())}</span>`
      : '<span style="color:var(--text-muted)">auto → stock PP-OCR model</span>';
    return `
    <div class="form-group">
      <label class="form-label">${title} <span style="color:var(--text-muted);font-size:10px">${hint}</span></label>
      <select class="form-select" id="${prefix}-select" style="margin-bottom:6px"
              onchange="document.getElementById('${prefix}-model-path').value=this.value">
        <option value="">— auto (newest trained, else stock) —</option>
        <option value="__stock__" ${current === '__stock__' ? 'selected' : ''}>— force stock PP-OCR model —</option>
        ${opts}
      </select>
      <div style="display:flex;gap:6px">
        <input class="form-input" id="${prefix}-model-path" value="${_esc(current || '')}"
               placeholder="leave empty for auto — or point at an .onnx" style="flex:1"
               oninput="document.getElementById('${prefix}-browser').style.display='none'">
        <button class="btn btn-secondary btn-sm" onclick="toggleModelBrowser('${prefix}', '.onnx')"
                style="white-space:nowrap;flex-shrink:0">Browse</button>
      </div>
      <div style="font-size:11px;margin-top:4px">
        ${(list || []).length ? `${list.length} exported run(s) available · ` : 'No exported runs of this kind yet · '}${eff}
      </div>
      ${_browserPanelHtml(prefix)}
    </div>`;
  };

  openModal(`Project Settings — ${proj.name}`, `
    <div class="form-group">
      <label class="form-label">Project Name</label>
      <input class="form-input" id="ps-name" value="${_esc(proj.name)}">
    </div>
    <div style="font-size:11px;color:var(--text-muted);margin-bottom:12px">
      OCR project · language <b>${_esc((proj.ocr_lang || 'en').toUpperCase())}</b> ·
      labels are fixed to <code>text</code>
    </div>

    <div style="font-size:10px;text-transform:uppercase;letter-spacing:1.2px;color:var(--text-muted);
                padding:10px 0 6px;border-bottom:1px solid rgba(255,255,255,0.06);margin-bottom:12px">
      OCR Models — Detection + Recognition
    </div>

    ${section('det', 'Detection model (det)', 'finds the text boxes · .onnx',
              models.det_model_path, models.det, models.effective_det)}
    ${_detTuningHtml(models.det_params || {})}
    ${section('rec', 'Recognition model (rec)', 'reads each box · .onnx',
              models.rec_model_path, models.rec, models.effective_rec)}

    <div style="font-size:10px;text-transform:uppercase;letter-spacing:1.2px;color:var(--text-muted);
                padding:10px 0 6px;border-bottom:1px solid rgba(255,255,255,0.06);margin-bottom:12px">
      Batch Auto-Label
    </div>
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:12px">
      <div>
        <label class="form-label" style="margin-bottom:3px">Min score</label>
        <input class="form-input" id="ps-ocr-score" type="number" value="0.5" step="0.05" min="0.05" max="0.95"
               style="width:80px">
      </div>
      <div>
        <label class="form-label" style="margin-bottom:3px">Scope</label>
        <select class="form-select" id="ps-ocr-scope" style="width:220px">
          <option value="new">new — only images with no boxes</option>
          <option value="all">all — re-label everything</option>
        </select>
      </div>
    </div>
    <button class="btn btn-secondary" id="ps-ocr-batch-btn" onclick="batchOcrLabel(${projectId})">
      Batch Auto-Label Images
    </button>
    <div id="ps-ocr-batch-result" style="font-size:12px;color:var(--text-muted);margin-top:8px"></div>

    ${_piSftpHtml(proj)}

    <div class="flex gap-8" style="justify-content:flex-end;margin-top:16px">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-primary" onclick="saveOcrProjectSettings(${projectId})">Save</button>
    </div>
  `);
}

/** Box-fit controls for the detector.
 *
 *  DBNet predicts a SHRUNK polygon per text region and expands it back by unclip_ratio, so
 *  that one number is what decides whether a box hugs the glyphs, clips them, or swallows
 *  the gap to the next word. The defaults mirror config/ocr/det_ppocrv4_mobile.yml — the
 *  values the model was validated against during training. */
function _detTuningHtml(p) {
  const num = (id, label, val, step, min, max, hint) => `
    <div style="flex:1;min-width:132px">
      <label class="form-label" style="margin-bottom:3px">${label}</label>
      <input class="form-input" id="ps-det-${id}" type="number" value="${val}"
             step="${step}" min="${min}" max="${max}">
      <div style="font-size:10px;color:var(--text-muted);margin-top:3px">${hint}</div>
    </div>`;
  return `
    <div style="border:1px solid rgba(255,255,255,0.08);border-radius:6px;padding:10px 12px;margin-bottom:14px">
      <div style="font-size:11px;color:var(--text-muted);margin-bottom:8px">
        Box fit — applies to the trained det model only (the stock detector keeps its own defaults).
        Unclip grows the box in every direction at once; the pads below add margin on one axis only.
      </div>
      <div style="display:flex;gap:10px;flex-wrap:wrap">
        ${num('unclip', 'Unclip ratio', p.unclip_ratio ?? 2.0, 0.05, 0.5, 4,
              'bigger = looser box. Raise if letters are clipped, lower if boxes merge.')}
        ${num('boxthresh', 'Box threshold', p.box_thresh ?? 0.5, 0.05, 0.05, 0.95,
              'drops weak boxes')}
        ${num('thresh', 'Binarize threshold', p.thresh ?? 0.3, 0.05, 0.05, 0.95,
              'lower = fatter text regions')}
        ${num('side', 'Resize side', p.limit_side_len ?? 736, 32, 128, 2048,
              'must match training scale')}
      </div>
      <div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:10px">
        ${num('padv', 'Pad top/bottom', p.pad_v ?? 0.15, 0.01, 0, 1,
              'fraction of box height. Raise until ascenders/descenders fit.')}
        ${num('padh', 'Pad left/right', p.pad_h ?? 0.03, 0.01, 0, 1,
              'also a fraction of box HEIGHT')}
        ${num('minchars', 'Min characters', p.min_chars ?? 0, 1, 0, 20,
              'drop lines shorter than this. 0 = off. Clears CE / UKCA / recycling marks.')}
      </div>
      <div style="display:flex;gap:10px;align-items:flex-end;margin-top:10px;flex-wrap:wrap">
        <div style="min-width:132px">
          <label class="form-label" style="margin-bottom:3px">Resize mode</label>
          <select class="form-select" id="ps-det-sidetype">
            <option value="min" ${(p.limit_type || 'min') === 'min' ? 'selected' : ''}>min — scale short side up</option>
            <option value="max" ${p.limit_type === 'max' ? 'selected' : ''}>max — cap the long side</option>
          </select>
        </div>
        <button class="btn btn-secondary btn-sm" onclick="_resetDetTuning()">↺ Reset to defaults</button>
      </div>
    </div>`;
}

function _resetDetTuning() {
  const set = (id, v) => { const el = document.getElementById(id); if (el) el.value = v; };
  set('ps-det-unclip', 2.0);
  set('ps-det-boxthresh', 0.5);
  set('ps-det-thresh', 0.3);
  set('ps-det-side', 736);
  set('ps-det-sidetype', 'min');
  set('ps-det-padv', 0.15);
  set('ps-det-padh', 0.03);
  set('ps-det-minchars', 0);
}

function _detParamsJson() {
  const num = id => parseFloat(document.getElementById(id)?.value);
  const p = {
    unclip_ratio: num('ps-det-unclip'),
    box_thresh: num('ps-det-boxthresh'),
    thresh: num('ps-det-thresh'),
    limit_side_len: parseInt(document.getElementById('ps-det-side')?.value, 10),
    limit_type: document.getElementById('ps-det-sidetype')?.value || 'min',
    pad_v: num('ps-det-padv'),
    pad_h: num('ps-det-padh'),
    min_chars: parseInt(document.getElementById('ps-det-minchars')?.value, 10),
  };
  // A blank or non-numeric field would otherwise be stored as null and silently fall back
  // to the default on the server — say so instead of pretending the value was saved.
  for (const [k, v] of Object.entries(p)) {
    if (typeof v === 'number' && !Number.isFinite(v)) throw new Error(`${k} is not a number`);
  }
  return JSON.stringify(p);
}

function _ocrModelPaths() {
  return {
    ocr_det_model_path: document.getElementById('ps-det-model-path')?.value.trim() || '',
    ocr_rec_model_path: document.getElementById('ps-rec-model-path')?.value.trim() || '',
    ocr_det_params: _detParamsJson(),
  };
}

async function saveOcrProjectSettings(projectId) {
  const name = document.getElementById('ps-name')?.value.trim();
  if (!name) return alert('Project name required');
  let body;
  try { body = { name, ..._ocrModelPaths(), pi_sftp: _piSftpBody() }; }
  catch (e) { return alert('Box fit: ' + e.message); }
  try {
    await API.patch(`/api/projects/${projectId}`, body);
    closeModal();
    await updateProjectSelect();
    navigate('projects');
  } catch (e) {
    alert('Save failed: ' + e.message);
  }
}

async function batchOcrLabel(projectId) {
  const score = parseFloat(document.getElementById('ps-ocr-score')?.value || '0.5');
  const scope = document.getElementById('ps-ocr-scope')?.value || 'new';
  const btn = document.getElementById('ps-ocr-batch-btn');
  const result = document.getElementById('ps-ocr-batch-result');

  // Persist the model choice first — the batch reads it from the project row, not the form.
  try {
    await API.patch(`/api/projects/${projectId}`, _ocrModelPaths());
  } catch (e) {
    return alert('Could not save model selection: ' + e.message);
  }

  if (btn) { btn.disabled = true; btn.textContent = 'Labeling...'; }
  if (result) result.textContent = 'Running OCR on the project images…';
  try {
    const res = await API.post(
      `/api/ocr/auto-label-batch/${projectId}?min_score=${score}&scope=${scope}`, {}
    );
    if (result) result.innerHTML =
      `<span style="color:#86efac">Done — ${res.processed} labeled (${res.boxes} boxes), `
      + `${res.skipped} skipped, ${res.failed} failed</span>`;
  } catch (e) {
    if (result) result.innerHTML = `<span style="color:#ef4444">Error: ${e.message}</span>`;
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = 'Batch Auto-Label Images'; }
  }
}

async function saveProjectSettings(projectId) {
  const name = document.getElementById('ps-name')?.value.trim();
  const labels = (document.getElementById('ps-labels')?.value || '')
    .split(',').map(l => l.trim()).filter(Boolean);
  const modelPath = document.getElementById('ps-model-path')?.value.trim() || '';
  if (!name) return alert('Project name required');
  try {
    await API.patch(`/api/projects/${projectId}`, {
      name,
      labels,
      ai_model_path: modelPath,
      pi_sftp: _piSftpBody(),
    });
    closeModal();
    await updateProjectSelect();
    navigate('projects');
  } catch (e) {
    alert('Save failed: ' + e.message);
  }
}

async function batchAiLabel(projectId) {
  const conf = parseFloat(document.getElementById('ps-batch-conf')?.value || '0.5');
  const overwrite = document.getElementById('ps-overwrite')?.checked || false;
  const btn = document.getElementById('ps-batch-btn');
  const result = document.getElementById('ps-batch-result');

  // Save model path first so backend has it
  const modelPath = document.getElementById('ps-model-path')?.value.trim() || '';
  if (!modelPath) return alert('Set a model path first');
  try {
    await API.patch(`/api/projects/${projectId}`, { ai_model_path: modelPath });
  } catch (e) {
    return alert('Could not save model path: ' + e.message);
  }

  if (btn) { btn.disabled = true; btn.textContent = 'Labeling...'; }
  if (result) result.textContent = 'Running inference on all images…';
  try {
    const res = await API.post(
      `/api/inference/auto-label-batch/${projectId}?conf=${conf}&overwrite=${overwrite}`, {}
    );
    if (result) result.innerHTML =
      `<span style="color:#86efac">Done — ${res.processed} labeled, ${res.skipped} skipped, ${res.failed} failed</span>`;
  } catch (e) {
    if (result) result.innerHTML = `<span style="color:#ef4444">Error: ${e.message}</span>`;
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = 'Batch Label All Images'; }
  }
}

async function autoDetectLabels() {
  const modelPath = document.getElementById('ps-model-path')?.value.trim();
  const resultEl = document.getElementById('ps-detect-result');
  if (!modelPath) { if (resultEl) resultEl.textContent = 'Enter model path first'; return; }
  if (resultEl) resultEl.textContent = 'Loading model…';
  try {
    const res = await API.get(`/api/inference/model-classes?model_path=${encodeURIComponent(modelPath)}`);
    const classes = res.classes || [];
    const labelsInput = document.getElementById('ps-labels');
    if (labelsInput) labelsInput.value = classes.join(', ');
    if (resultEl) resultEl.innerHTML = `<span style="color:#86efac">Found ${classes.length} class(es): ${classes.join(', ')}</span>`;
  } catch (e) {
    if (resultEl) resultEl.innerHTML = `<span style="color:#ef4444">Error: ${e.message}</span>`;
  }
}

// The settings modal can host more than one browser (OCR needs a det and a rec one), so
// every panel is addressed by an id prefix and the open one is remembered here — the
// row-click handlers below are inline HTML and have no other way to know which it is.
let _browseCtx = { prefix: 'ps', ext: '.pt' };

async function toggleModelBrowser(prefix = 'ps', ext = '.pt') {
  const panel = document.getElementById(`${prefix}-browser`);
  if (!panel) return;
  if (panel.style.display !== 'none') { panel.style.display = 'none'; return; }
  _browseCtx = { prefix, ext };
  const currentPath = document.getElementById(`${prefix}-model-path`)?.value.trim() || '';
  await _renderBrowser(currentPath);
  panel.style.display = '';
}

async function _renderBrowser(path) {
  const { prefix, ext } = _browseCtx;
  const pathEl = document.getElementById(`${prefix}-browser-path`);
  const listEl = document.getElementById(`${prefix}-browser-list`);
  if (!pathEl || !listEl) return;
  pathEl.textContent = 'Loading…';
  listEl.innerHTML = '';
  try {
    const data = await API.get(
      `/api/inference/browse?path=${encodeURIComponent(path)}&ext=${encodeURIComponent(ext)}`);
    pathEl.textContent = data.current;

    let html = '';
    if (data.parent) {
      html += `<div onclick="_renderBrowser('${data.parent.replace(/\\/g, '\\\\')}')"
                    style="padding:6px 12px;cursor:pointer;color:var(--text-muted);display:flex;align-items:center;gap:8px;
                           border-bottom:1px solid rgba(255,255,255,0.05)"
                    onmouseenter="this.style.background='rgba(255,255,255,0.04)'"
                    onmouseleave="this.style.background=''">
                 <span>↑</span><span>.. (up)</span>
               </div>`;
    }
    for (const d of data.dirs) {
      const esc = d.path.replace(/\\/g, '\\\\');
      html += `<div onclick="_renderBrowser('${esc}')"
                    style="padding:6px 12px;cursor:pointer;display:flex;align-items:center;gap:8px;
                           border-bottom:1px solid rgba(255,255,255,0.04)"
                    onmouseenter="this.style.background='rgba(255,255,255,0.04)'"
                    onmouseleave="this.style.background=''">
                 <span style="color:#38bdf8;font-family:var(--font-mono);font-size:10px;font-weight:700">[DIR]</span><span>${d.name}</span>
               </div>`;
    }
    for (const f of data.files) {
      const esc = f.path.replace(/\\/g, '\\\\');
      html += `<div onclick="selectModelFile('${esc}')"
                    style="padding:6px 12px;cursor:pointer;display:flex;align-items:center;gap:8px;
                           border-bottom:1px solid rgba(255,255,255,0.04)"
                    onmouseenter="this.style.background='rgba(56,189,248,0.12)'"
                    onmouseleave="this.style.background=''">
                 <span style="color:#4ade80;font-family:var(--font-mono);font-size:10px;font-weight:700">[PT]</span><span style="color:#7dd3fc">${f.name}</span>
               </div>`;
    }
    if (!data.dirs.length && !data.files.length) {
      html = `<div style="padding:10px 12px;color:var(--text-muted)">No folders or ${ext} files found</div>`;
    }
    listEl.innerHTML = html;
  } catch (e) {
    pathEl.textContent = 'Error';
    listEl.innerHTML = `<div style="padding:8px 12px;color:#ef4444">${e.message}</div>`;
  }
}

function selectModelFile(path) {
  const { prefix } = _browseCtx;
  const input = document.getElementById(`${prefix}-model-path`);
  if (input) input.value = path;
  // A hand-picked file is not one of the trained runs, so clear the dropdown rather than
  // leaving it pointing at a model that is no longer the one in the box.
  const select = document.getElementById(`${prefix}-select`) ||
                 document.getElementById(`${prefix}-model-select`);
  if (select) select.value = '';
  const panel = document.getElementById(`${prefix}-browser`);
  if (panel) panel.style.display = 'none';
  const resultEl = document.getElementById(`${prefix}-detect-result`);
  if (resultEl) resultEl.textContent = '';
}

async function updateProjectSelect() {
  const select = els.projectSelect();
  if (!select) return;
  const projects = await API.get('/api/projects/');
  State.projects = projects;
  select.innerHTML = '<option value="">— Select project —</option>' +
    projects.map(p => `<option value="${p.id}" ${p.id === State.activeProjectId ? 'selected' : ''}>${p.name}</option>`).join('');
  const count = els.projectCount();
  if (count) count.textContent = projects.length;
}

// ── Init ───────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', async () => {
  // Navigation
  document.querySelectorAll('.nav-item').forEach(el => {
    el.addEventListener('click', () => navigate(el.dataset.page));
  });

  // Modal close
  document.getElementById('modal-close').addEventListener('click', closeModal);
  document.getElementById('modal-overlay').addEventListener('click', (e) => {
    if (e.target.id === 'modal-overlay') closeModal();
  });

  // New project button
  document.getElementById('new-project-btn').addEventListener('click', openNewProjectModal);

  // App settings button (Claude API key etc.)
  document.getElementById('settings-btn').addEventListener('click', openSettingsModal);

  // Project selector
  const select = els.projectSelect();
  if (select) {
    select.addEventListener('change', (e) => {
      if (e.target.value) setActiveProject(parseInt(e.target.value));
    });
  }

  // Nothing loads until we know who is asking — every /api call would 401 anyway.
  try {
    Me = await API.get('/api/auth/me');
    hideLogin();
    await startApp();
  } catch (e) {
    showLogin();
  }
});

/** Everything that needs a signed-in user. Called after login, and on a warm reload. */
async function startApp() {
  applyIdentity();
  startJobsPoller();

  await updateProjectSelect();
  const projects = State.projects;
  if (projects.length > 0) {
    await setActiveProject(projects[0].id);
  }
  navigate('dashboard');
}
