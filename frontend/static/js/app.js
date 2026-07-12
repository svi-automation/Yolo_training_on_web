/**
 * VisionForge — Main App
 * Handles routing, state, API calls, and modal management
 */

function apiCheck(r) {
  // Session expired / not logged in — reload so the server shows the login page
  if (r.status === 401) {
    location.reload();
    throw new Error('Not authenticated');
  }
}

const API = {
  async get(url) {
    const r = await fetch(url);
    apiCheck(r);
    if (!r.ok) throw new Error(await r.text());
    return r.json();
  },
  async post(url, body) {
    const r = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    apiCheck(r);
    if (!r.ok) throw new Error(await r.text());
    return r.json();
  },
  async postForm(url, formData) {
    const r = await fetch(url, { method: 'POST', body: formData });
    apiCheck(r);
    if (!r.ok) throw new Error(await r.text());
    return r.json();
  },
  async patch(url, body) {
    const r = await fetch(url, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    apiCheck(r);
    if (!r.ok) throw new Error(await r.text());
    return r.json();
  },
  async delete(url) {
    const r = await fetch(url, { method: 'DELETE' });
    apiCheck(r);
    if (!r.ok) throw new Error(await r.text());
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
    split: '// TRAIN / VAL / TEST SPLIT',
    configure: '// TRAINING CONFIG',
    train: '// TRAIN MODEL',
    results: '// RESULTS',
    export: '// EXPORT MODEL',
    inference: '// INFERENCE',
  };
  els.pageTitle().textContent = titles[page] || `// ${page.toUpperCase()}`;
  renderPage(page);
}

// ── Page Renderer ──────────────────────────────────────────────────────────
async function renderPage(page) {
  const content = els.pageContent();
  content.innerHTML = '<div class="flex-center" style="padding:40px;color:var(--muted)">Loading...</div>';
  try {
    switch (page) {
      case 'dashboard': await renderDashboard(content); break;
      case 'projects': await renderProjects(content); break;
      case 'images': await renderImages(content); break;
      case 'labels': await renderLabels(content); break;
      case 'annotate': await renderAnnotate(content); break;
      case 'split': await renderSplit(content); break;
      case 'configure': await renderConfigure(content); break;
      case 'train': await renderTrain(content); break;
      case 'results': await renderResults(content); break;
      case 'export': await renderExport(content); break;
      case 'inference': await renderInference(content); break;
      default: content.innerHTML = '<p class="text-muted text-center" style="padding:40px">Page not found</p>';
    }
  } catch (e) {
    content.innerHTML = `<div style="padding:24px;color:var(--error)">Error: ${e.message}</div>`;
  }
}

// ── Dashboard ──────────────────────────────────────────────────────────────
async function renderDashboard(el) {
  const projects = await API.get('/api/projects/');
  State.projects = projects;

  let stats = { totalImages: 0, annotated: 0, trainings: 0 };
  for (const p of projects) {
    stats.totalImages += p.image_count;
    stats.annotated += p.annotated_count;
  }

  const activeProj = projects.find(p => p.id === State.activeProjectId) || projects[0];

  el.innerHTML = `
    <!-- Pipeline -->
    <div id="pipeline-container"></div>

    <!-- Stats -->
    <div class="grid-3 section-gap">
      <div class="card"><div class="stat">
        <div class="stat-label">Total Projects</div>
        <div class="stat-value accent">${projects.length}</div>
        <div class="stat-sub">Active workspaces</div>
      </div></div>
      <div class="card"><div class="stat">
        <div class="stat-label">Images Annotated</div>
        <div class="stat-value purple">${stats.annotated} <span style="font-size:14px;color:var(--muted)">/ ${stats.totalImages}</span></div>
        <div class="stat-sub">${stats.totalImages ? Math.round(stats.annotated / stats.totalImages * 100) : 0}% complete</div>
      </div></div>
      <div class="card"><div class="stat">
        <div class="stat-label">Active Project</div>
        <div class="stat-value orange" style="font-size:18px">${activeProj ? activeProj.name : '—'}</div>
        <div class="stat-sub">${activeProj ? activeProj.status : 'No project selected'}</div>
      </div></div>
    </div>

    <!-- Quick actions -->
    <div class="grid-2 section-gap">
      <div class="card">
        <div class="card-header"><div class="card-title">Quick Actions</div></div>
        <div class="card-body">
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px">
            <button class="btn btn-secondary btn-full" onclick="openNewProjectModal()">📁 New Project</button>
            <button class="btn btn-secondary btn-full" onclick="navigate('images')">📤 Upload Images</button>
            <button class="btn btn-secondary btn-full" onclick="launchLabelMe()">✏️ Open LabelMe</button>
            <button class="btn btn-secondary btn-full" onclick="navigate('train')">🚀 Start Training</button>
          </div>
        </div>
      </div>
      <div class="card">
        <div class="card-header"><div class="card-title">Recent Projects</div></div>
        <div class="card-body" style="padding:0">
          ${projects.length === 0 ? '<div class="empty-state"><div class="empty-icon">📁</div><p>No projects yet</p></div>' :
      projects.slice(0, 4).map(p => `
              <div class="flex-between" style="padding:12px 18px;border-bottom:1px solid var(--border)">
                <div>
                  <div style="font-size:13px;font-weight:600">${p.name}</div>
                  <div class="text-muted">${p.annotated_count}/${p.image_count} annotated</div>
                </div>
                <span class="tag ${statusTag(p.status)}">${p.status}</span>
              </div>`).join('')}
        </div>
      </div>
    </div>
  `;
  renderPipeline(activeProj);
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
      <button class="btn btn-primary btn-sm" onclick="openNewProjectModal()">+ New Project</button>
    </div>
    <div class="card">
      <table class="table">
        <thead>
          <tr><th>Name</th><th>Images</th><th>Annotated</th><th>Status</th><th>Created</th><th></th></tr>
        </thead>
        <tbody>
          ${projects.length === 0 ? `<tr><td colspan="6"><div class="empty-state"><div class="empty-icon">📁</div><p>No projects yet</p></div></td></tr>` :
      projects.map(p => `
              <tr>
                <td style="font-weight:600">${p.name}</td>
                <td>${p.image_count}</td>
                <td>${p.annotated_count}</td>
                <td><span class="tag ${statusTag(p.status)}">${p.status}</span></td>
                <td class="text-muted">${new Date(p.created_at).toLocaleDateString()}</td>
                <td style="display:flex;gap:6px">
                  <button class="btn btn-secondary btn-sm" onclick="setActiveProject(${p.id})">Select</button>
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

async function renderImages(el) {
  if (!State.activeProjectId) {
    el.innerHTML = '<div class="empty-state"><div class="empty-icon">📁</div><p>Select a project first</p></div>';
    return;
  }
  _selectedImageIds = new Set();
  const images = await API.get(`/api/images/${State.activeProjectId}`);
  _allImageIds = images.map(i => i.id);
  el.innerHTML = `
    <div class="card section-gap">
      <div class="card-header">
        <div class="card-title">Upload Images</div>
        <div style="display:flex;align-items:center;gap:8px">
          <button id="browse-server-btn" class="btn btn-secondary btn-sm" style="display:none" onclick="openBrowseModal()">📂 Import from Server</button>
          <span class="text-muted">${images.length} images loaded</span>
        </div>
      </div>
      <div class="card-body">
        <div class="drop-zone" id="drop-zone">
          <div class="drop-icon">📁</div>
          <p>Drag & drop images here, or click to browse</p>
          <small>Supports: JPG, PNG, BMP, WebP, TIFF</small>
          <input type="file" id="file-input" multiple accept="image/*" style="display:none">
        </div>
        <div class="mt-12" id="upload-progress"></div>
      </div>
    </div>
    <div class="card">
      <div class="card-header">
        <div class="card-title">Images</div>
        <div style="display:flex;align-items:center;gap:8px">
          <span class="tag green">${images.filter(i => i.annotated).length} annotated</span>
          <span class="tag muted">${images.filter(i => !i.annotated).length} pending</span>
          ${images.length > 0 ? `<button id="select-all-btn" class="btn btn-secondary btn-sm" onclick="toggleSelectAll()">Select All</button>` : ''}
          <button id="delete-selected-btn" class="btn btn-danger btn-sm" style="display:none" onclick="deleteSelectedImages()">Delete Selected</button>
        </div>
      </div>
      <div class="card-body">
        <div class="image-grid" id="image-grid">
          ${images.length === 0
            ? '<div class="text-muted text-center" style="grid-column:1/-1;padding:24px">No images yet</div>'
            : images.map(img => `
            <div class="thumb ${img.annotated ? 'annotated' : ''}" id="thumb-${img.id}" title="${img.filename}" onclick="toggleImageSelect(${img.id})" style="cursor:pointer;position:relative;padding:0;overflow:hidden">
              <img src="/api/images/file/${img.id}" alt="${img.filename}" style="width:100%;height:100%;object-fit:cover;display:block">
              ${img.annotated ? '<div class="thumb-badge" style="position:absolute;bottom:4px;right:4px">✓</div>' : ''}
              <div class="thumb-select-overlay" id="sel-${img.id}" style="display:none;position:absolute;inset:0;background:rgba(0,229,160,0.35);border:2px solid var(--accent)">
                <div style="position:absolute;top:4px;left:4px;background:var(--accent);color:#000;border-radius:50%;width:20px;height:20px;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:700">✓</div>
              </div>
              <button onclick="event.stopPropagation();deleteImage(${img.id})" title="Delete" style="position:absolute;top:4px;right:4px;background:rgba(220,38,38,0.85);border:none;color:#fff;border-radius:4px;width:22px;height:22px;cursor:pointer;font-size:13px;display:flex;align-items:center;justify-content:center;opacity:0;transition:opacity .15s" class="img-del-btn">✕</button>
            </div>`).join('')}
        </div>
      </div>
    </div>`;
  setupDropZone();
  if (typeof initBrowseButton === 'function') initBrowseButton();
  // Show delete button on thumb hover
  document.querySelectorAll('.thumb').forEach(t => {
    t.addEventListener('mouseenter', () => { const b = t.querySelector('.img-del-btn'); if (b) b.style.opacity = '1'; });
    t.addEventListener('mouseleave', () => { const b = t.querySelector('.img-del-btn'); if (b) b.style.opacity = '0'; });
  });
}

function toggleSelectAll() {
  const allSelected = _allImageIds.every(id => _selectedImageIds.has(id));
  if (allSelected) {
    // Deselect all
    _allImageIds.forEach(id => {
      _selectedImageIds.delete(id);
      const o = document.getElementById(`sel-${id}`); if (o) o.style.display = 'none';
    });
    const btn = document.getElementById('select-all-btn'); if (btn) btn.textContent = 'Select All';
  } else {
    // Select all
    _allImageIds.forEach(id => {
      _selectedImageIds.add(id);
      const o = document.getElementById(`sel-${id}`); if (o) o.style.display = 'block';
    });
    const btn = document.getElementById('select-all-btn'); if (btn) btn.textContent = 'Deselect All';
  }
  const delBtn = document.getElementById('delete-selected-btn');
  if (delBtn) delBtn.style.display = _selectedImageIds.size > 0 ? 'inline-block' : 'none';
}

function toggleImageSelect(id) {
  if (_selectedImageIds.has(id)) {
    _selectedImageIds.delete(id);
    document.getElementById(`sel-${id}`).style.display = 'none';
    document.getElementById(`thumb-${id}`).style.outline = '';
  } else {
    _selectedImageIds.add(id);
    document.getElementById(`sel-${id}`).style.display = 'block';
  }
  const btn = document.getElementById('delete-selected-btn');
  if (btn) btn.style.display = _selectedImageIds.size > 0 ? 'inline-block' : 'none';
  const saBtn = document.getElementById('select-all-btn');
  if (saBtn) saBtn.textContent = _allImageIds.every(id => _selectedImageIds.has(id)) ? 'Deselect All' : 'Select All';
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

function deleteSelectedImages() {
  const ids = [..._selectedImageIds];
  if (ids.length === 0) return;
  confirmDialog('Delete Images', `Are you sure you want to delete <strong>${ids.length}</strong> selected image(s)? This cannot be undone.`, async () => {
    try {
      await Promise.all(ids.map(id => API.delete(`/api/images/${id}`)));
      renderPage('images');
    } catch (e) {
      alert('Error deleting images: ' + e.message);
    }
  });
}

function setupDropZone() {
  const zone = document.getElementById('drop-zone');
  const input = document.getElementById('file-input');
  if (!zone) return;
  zone.onclick = () => input.click();
  input.onchange = (e) => uploadFiles(e.target.files);
  zone.ondragover = (e) => { e.preventDefault(); zone.classList.add('drag-over'); };
  zone.ondragleave = () => zone.classList.remove('drag-over');
  zone.ondrop = (e) => { e.preventDefault(); zone.classList.remove('drag-over'); uploadFiles(e.dataTransfer.files); };
}

async function uploadFiles(files) {
  const progress = document.getElementById('upload-progress');
  if (progress) progress.innerHTML = '<div class="text-muted">Uploading...</div>';
  const formData = new FormData();
  for (const f of files) formData.append('files', f);
  try {
    const result = await API.postForm(`/api/images/upload/${State.activeProjectId}`, formData);
    if (progress) progress.innerHTML = `<div class="tag green">✓ ${result.length} images uploaded</div>`;
    setTimeout(() => renderPage('images'), 1000);
  } catch (e) {
    if (progress) progress.innerHTML = `<div style="color:var(--error)">Error: ${e.message}</div>`;
  }
}

// ── Labels Page ────────────────────────────────────────────────────────────
async function renderLabels(el) {
  if (!State.activeProjectId) {
    el.innerHTML = '<div class="empty-state"><div class="empty-icon">🏷</div><p>Select a project first</p></div>';
    return;
  }
  const project = await API.get(`/api/projects/${State.activeProjectId}`);
  const PALETTE = ['#00e5a0', '#7c6fff', '#ff6b35', '#f59e0b', '#a855f7', '#ec4899', '#06b6d4', '#84cc16'];

  el.innerHTML = `
    <div class="card">
      <div class="card-header">
        <div class="card-title">Class Labels — ${project.name}</div>
        <button class="btn btn-primary btn-sm" onclick="addLabelPrompt()">+ Add Label</button>
      </div>
      <div class="card-body">
        <div id="labels-list">
          ${project.labels.length === 0 ? '<div class="empty-state"><div class="empty-icon">🏷</div><p>No labels yet</p><small>Add labels to define object classes</small></div>' :
      project.labels.map((l, i) => `
              <div class="label-chip">
                <div class="color-dot" style="background:${PALETTE[i % PALETTE.length]}"></div>
                <span>${l}</span>
                <button class="btn btn-danger btn-sm" style="margin-left:auto" onclick="deleteLabel(${i})">✕</button>
              </div>`).join('')}
        </div>
        <div class="mt-16">
          <p class="text-muted">Labels are saved to the project and used during annotation and training.</p>
        </div>
      </div>
    </div>`;
  window._currentProject = project;
}

async function addLabelPrompt() {
  const name = prompt('Enter label name (e.g. "cat", "car", "person"):');
  if (!name) return;
  const labels = [...(window._currentProject?.labels || []), name.trim()];
  await API.patch(`/api/projects/${State.activeProjectId}`, { labels });
  renderPage('labels');
}

async function deleteLabel(idx) {
  const labels = [...(window._currentProject?.labels || [])];
  labels.splice(idx, 1);
  await API.patch(`/api/projects/${State.activeProjectId}`, { labels });
  renderPage('labels');
}

// ── Annotate Page ──────────────────────────────────────────────────────────
async function renderAnnotate(el) {
  if (!State.activeProjectId) {
    el.innerHTML = '<div class="empty-state"><div class="empty-icon">✏️</div><p>Select a project first</p></div>';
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
        <div class="card-header"><div class="card-title">LabelMe Annotation</div></div>
        <div class="card-body">
          <p class="text-muted mb-16">LabelMe is a graphical annotation tool. Clicking the button below will launch it in a separate window, pointed at your project's image directory.</p>
          <button class="btn btn-primary btn-full" onclick="launchLabelMe()">
            ✏️ Launch LabelMe
          </button>
          <div class="mt-12">
            <button class="btn btn-secondary btn-full" onclick="syncAnnotations()">
              🔄 Sync Annotations from LabelMe
            </button>
          </div>
          <div class="mt-12">
            <button class="btn btn-secondary btn-full" onclick="document.getElementById('ann-upload-input').click()">
              📤 Upload LabelMe JSONs
            </button>
            <input type="file" id="ann-upload-input" multiple accept=".json" style="display:none"
                   onchange="uploadAnnotationFiles(this.files)">
            <p class="text-muted" style="font-size:11px;margin-top:6px">
              Annotating from another machine? Run LabelMe locally, then upload the resulting .json files here.
            </p>
          </div>
          <div class="mt-12" style="padding:12px;background:rgba(124,111,255,0.08);border:1px solid rgba(124,111,255,0.2);border-radius:8px">
            <div style="font-weight:600;font-size:12px;margin-bottom:6px">Ignore Mask Tool</div>
            <div class="text-muted" style="font-size:11px;line-height:1.5">
              To exclude areas from training (e.g. mounting holes, logos, labels):<br>
              1. In LabelMe, draw a shape over the area to ignore<br>
              2. Set the label to <code style="background:rgba(255,255,255,0.1);padding:1px 4px;border-radius:3px">__ignore__</code><br>
              3. During YOLO conversion, these regions will be blacked out in training images and excluded from annotations.
            </div>
          </div>
        </div>
      </div>
      <div class="card">
        <div class="card-header"><div class="card-title">Convert to YOLO Format</div></div>
        <div class="card-body">
          <p class="text-muted mb-16">Once annotation is complete, convert LabelMe JSON files to YOLO format for training.</p>
          <div class="form-group">
            <label class="form-label">Train / Val / Test Split</label>
            <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px">
              <input class="form-input" id="split-train" type="number" value="0.8" step="0.05" min="0" max="1" placeholder="Train">
              <input class="form-input" id="split-val" type="number" value="0.1" step="0.05" min="0" max="1" placeholder="Val">
              <input class="form-input" id="split-test" type="number" value="0.1" step="0.05" min="0" max="1" placeholder="Test">
            </div>
          </div>
          <div class="form-group mt-12">
            <label class="form-label">Training Mode Output</label>
            <select class="form-select" id="convert-task">
              <option value="detect">🎯 Object Detection (bounding boxes)</option>
              <option value="segment">✂️ Instance Segmentation (pixel masks)</option>
            </select>
            <div class="text-muted" style="font-size:11px;margin-top:4px">
              Choose the format matching your labels and intended training mode. Circle/polygon labels will be auto-converted to pixel masks for segmentation.
            </div>
          </div>
          <div class="form-group mt-12">
            <label class="form-label" style="display:flex;align-items:center;gap:8px">
              <input type="checkbox" id="convert-apply-ignore" checked style="width:16px;height:16px">
              Apply Ignore Mask
            </label>
            <div class="text-muted" style="font-size:11px;margin-top:4px">
              Regions labeled <code>__ignore__</code> in LabelMe will be blacked out in training images and excluded from annotations.
            </div>
          </div>
          <button class="btn btn-primary btn-full mt-16" onclick="convertToYolo()">
            ⚙️ Convert to YOLO Dataset
          </button>
          <div id="convert-result" class="mt-12"></div>
        </div>
      </div>
    </div>

    `;
}


async function launchLabelMe() {
  if (!State.activeProjectId) return alert('Select a project first');
  try {
    const r = await API.post(`/api/annotations/launch-labelme/${State.activeProjectId}`);
    alert(`LabelMe launched!\n\nAnnotating: ${r.directory}`);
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

async function uploadAnnotationFiles(files) {
  if (!files || !files.length) return;
  const fd = new FormData();
  for (const f of files) fd.append('files', f);
  try {
    const r = await API.postForm(`/api/annotations/upload/${State.activeProjectId}`, fd);
    alert(`Uploaded ${r.uploaded} annotation file(s), synced ${r.synced}`);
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
      test_split: parseFloat(document.getElementById('split-test').value),
      task: document.getElementById('convert-task')?.value || 'detect',
      apply_ignore: document.getElementById('convert-apply-ignore')?.checked ?? true,
    });
    result.innerHTML = `
      <div class="tag green">✓ Conversion complete</div>
      <div class="text-muted mt-8">
        Train: ${r.train_count} · Val: ${r.val_count} · Test: ${r.test_count}<br>
        Dataset: <code style="font-size:10px">${r.dataset_yaml}</code>
      </div>`;
  } catch (e) {
    result.innerHTML = `<div style="color:var(--error)">Error: ${e.message}</div>`;
  }
}

// ── Split Page ─────────────────────────────────────────────────────────────
// Split page state
let _splitSelected = new Set(); // Set of "split:filename" keys

async function renderSplit(el) {
  if (!State.activeProjectId) {
    el.innerHTML = '<div class="empty-state"><div class="empty-icon">✂️</div><p>Select a project first</p></div>';
    return;
  }

  _splitSelected = new Set();

  let info = { has_dataset: false, train: [], val: [], test: [] };
  try { info = await API.get(`/api/annotations/split-info/${State.activeProjectId}`); } catch (e) {}

  const SPLIT_COLORS = { train: '#00e5a0', val: '#7c6fff', test: '#00b4d8' };
  const SPLIT_LABELS = { train: 'Train', val: 'Val', test: 'Test' };

  function thumbsHTML(split, items) {
    if (items.length === 0)
      return '<div class="text-muted text-center" style="padding:16px;font-size:12px">No images</div>';
    return items.map(img => `
      <div id="sthumb-${split}-${CSS.escape(img.filename)}"
        data-split="${split}" data-filename="${img.filename}"
        title="${img.filename}"
        onclick="toggleSplitSelect(this)"
        oncontextmenu="showSplitMenu(event,this)"
        style="position:relative;aspect-ratio:1;border-radius:8px;overflow:hidden;background:#1a1a2e;cursor:pointer;box-sizing:border-box;border:2px solid transparent;transition:border-color .15s">
        ${img.id
          ? `<img src="/api/images/file/${img.id}" style="width:100%;height:100%;object-fit:cover;display:block;pointer-events:none">`
          : `<div style="width:100%;height:100%;display:flex;align-items:center;justify-content:center;color:var(--text-muted);font-size:20px;pointer-events:none">🖼</div>`}
        <div class="sthumb-check" style="display:none;position:absolute;top:4px;left:4px;width:18px;height:18px;border-radius:50%;background:var(--accent);color:#000;font-size:11px;font-weight:700;align-items:center;justify-content:center;pointer-events:none">✓</div>
      </div>`).join('');
  }

  el.innerHTML = `
    <div class="card section-gap">
      <div class="card-header"><div class="card-title">Convert to YOLO Dataset</div></div>
      <div class="card-body">
        <p class="text-muted mb-16">Set split ratios and convert. Then <b>left-click</b> images to select, <b>right-click</b> to move selected to a group.</p>
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr 1fr auto;gap:10px;align-items:end">
          <div class="form-group" style="margin:0">
            <label class="form-label">Train</label>
            <input class="form-input" id="split-train" type="number" value="0.8" step="0.05" min="0" max="1">
          </div>
          <div class="form-group" style="margin:0">
            <label class="form-label">Val</label>
            <input class="form-input" id="split-val" type="number" value="0.1" step="0.05" min="0" max="1">
          </div>
          <div class="form-group" style="margin:0">
            <label class="form-label">Test</label>
            <input class="form-input" id="split-test" type="number" value="0.1" step="0.05" min="0" max="1">
          </div>
          <div class="form-group" style="margin:0">
            <label class="form-label">Mode</label>
            <select class="form-select" id="convert-task">
              <option value="detect">Object Detection</option>
              <option value="segment">Segmentation</option>
            </select>
          </div>
          <button class="btn btn-primary" onclick="convertToYoloSplit()" style="white-space:nowrap">⚙️ Convert</button>
        </div>
        <div id="convert-result" class="mt-12"></div>
      </div>
    </div>

    ${!info.has_dataset ? `
    <div class="card">
      <div class="card-body text-center text-muted" style="padding:32px">
        No dataset yet. Run Convert above to generate the split.
      </div>
    </div>` : `
    <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px">
      ${['train','val','test'].map(split => `
      <div class="card">
        <div class="card-header">
          <div class="card-title"><span class="tag" style="background:${SPLIT_COLORS[split]};color:#000">${SPLIT_LABELS[split]}</span></div>
          <span class="text-muted">${info[split].length} images</span>
        </div>
        <div class="card-body" style="display:grid;grid-template-columns:repeat(auto-fill,minmax(80px,1fr));gap:6px;max-height:480px;overflow-y:auto">
          ${thumbsHTML(split, info[split])}
        </div>
      </div>`).join('')}
    </div>`}

  <!-- Context menu -->
  <div id="split-ctx-menu" style="display:none;position:fixed;z-index:9999;background:#1e1e2e;border:1px solid rgba(255,255,255,0.12);border-radius:8px;padding:4px;min-width:160px;box-shadow:0 8px 24px rgba(0,0,0,0.5)">
    <div style="padding:4px 10px 6px;font-size:11px;color:var(--text-muted)">Move selected to…</div>
    <button onclick="moveSelectedSplit('train')" style="display:block;width:100%;text-align:left;padding:7px 14px;background:none;border:none;color:#fff;cursor:pointer;border-radius:5px;font-size:13px" onmouseenter="this.style.background='rgba(0,229,160,0.15)'" onmouseleave="this.style.background='none'">🟢 Train</button>
    <button onclick="moveSelectedSplit('val')"   style="display:block;width:100%;text-align:left;padding:7px 14px;background:none;border:none;color:#fff;cursor:pointer;border-radius:5px;font-size:13px" onmouseenter="this.style.background='rgba(124,111,255,0.15)'" onmouseleave="this.style.background='none'">🟣 Val</button>
    <button onclick="moveSelectedSplit('test')"  style="display:block;width:100%;text-align:left;padding:7px 14px;background:none;border:none;color:#fff;cursor:pointer;border-radius:5px;font-size:13px" onmouseenter="this.style.background='rgba(0,180,216,0.15)'" onmouseleave="this.style.background='none'">🔵 Test</button>
  </div>`;

  // Close context menu on outside click
  document.addEventListener('click', closeSplitMenu, { once: false });
}

function toggleSplitSelect(el) {
  const key = `${el.dataset.split}:${el.dataset.filename}`;
  const check = el.querySelector('.sthumb-check');
  if (_splitSelected.has(key)) {
    _splitSelected.delete(key);
    el.style.borderColor = 'transparent';
    if (check) check.style.display = 'none';
  } else {
    _splitSelected.add(key);
    el.style.borderColor = 'var(--accent)';
    if (check) { check.style.display = 'flex'; }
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

  try {
    await Promise.all(moves.map(m => API.post('/api/annotations/move-split', {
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

async function convertToYoloSplit() {
  const result = document.getElementById('convert-result');
  result.innerHTML = '<span class="text-muted">Converting...</span>';
  try {
    const r = await API.post('/api/annotations/convert', {
      project_id: State.activeProjectId,
      train_split: parseFloat(document.getElementById('split-train').value),
      val_split: parseFloat(document.getElementById('split-val').value),
      test_split: parseFloat(document.getElementById('split-test').value),
      task: document.getElementById('convert-task').value,
      apply_ignore: true,
    });
    result.innerHTML = `<span class="tag green">✓ Done — Train: ${r.train_count} · Val: ${r.val_count} · Test: ${r.test_count}</span>`;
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
              <option value="detect">🎯 Object Detection — bounding boxes</option>
              <option value="segment">✂️ Instance Segmentation — pixel masks</option>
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
        <div class="mt-16 flex gap-8">
          <button class="btn btn-primary" onclick="saveConfigAndTrain()">🚀 Save & Start Training</button>
          <button class="btn btn-secondary" onclick="navigate('train')">View Training</button>
        </div>
      </div>
    </div>`;
  setTrainMode('detect');
}

function getTrainingConfig() {
  const cacheRaw = document.getElementById('cfg-cache')?.value || 'false';
  const cacheVal = cacheRaw === 'false' ? false : cacheRaw;
  const customPath = window._customModelPath || null;
  const modelVal = document.getElementById('cfg-model')?.value || 'yolov8s';

  let modelVariant = modelVal;
  if (modelVal === '__custom__' && customPath) {
    modelVariant = customPath;
  } else if (modelVal === '__custom__') {
    modelVariant = 'yolov8s';
  }

  return {
    project_id: State.activeProjectId,
    model_variant: modelVariant,
    custom_model_path: customPath || null,
    task: (document.getElementById('cfg-task-mode') || document.getElementById('cfg-mode'))?.value || 'detect',
    epochs: parseInt(document.getElementById('cfg-epochs')?.value || '100'),
    batch_size: parseInt(document.getElementById('cfg-batch')?.value || '16'),
    imgsz: parseInt(document.getElementById('cfg-imgsz')?.value || '640'),
    device: document.getElementById('cfg-device')?.value || 'auto',
    lr0: parseFloat(document.getElementById('cfg-lr0')?.value || '0.01'),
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
    label_smoothing: parseFloat(document.getElementById('cfg-label-smoothing')?.value || '0.0'),
    dropout: parseFloat(document.getElementById('cfg-dropout')?.value || '0.0'),
    mosaic: parseFloat(document.getElementById('cfg-mosaic')?.value || '1.0'),
    mixup: parseFloat(document.getElementById('cfg-mixup')?.value || '0.0'),
    copy_paste: parseFloat(document.getElementById('cfg-copy-paste')?.value || '0.0'),
    fliplr: parseFloat(document.getElementById('cfg-fliplr')?.value || '0.5'),
    flipud: parseFloat(document.getElementById('cfg-flipud')?.value || '0.0'),
    hsv_h: parseFloat(document.getElementById('cfg-hsv-h')?.value || '0.015'),
    hsv_s: parseFloat(document.getElementById('cfg-hsv-s')?.value || '0.7'),
    hsv_v: parseFloat(document.getElementById('cfg-hsv-v')?.value || '0.4'),
    cache: cacheVal,
  };
}

// Model lists per mode
const _MODELS = {
  detect: [
    { v: 'yolov8n', l: 'YOLOv8n — nano (fastest)' },
    { v: 'yolov8s', l: 'YOLOv8s — small', sel: true },
    { v: 'yolov8m', l: 'YOLOv8m — medium' },
    { v: 'yolov8l', l: 'YOLOv8l — large' },
    { v: 'yolov8x', l: 'YOLOv8x — xlarge (most accurate)' },
    { v: 'yolo11n', l: 'YOLO11n — nano' },
    { v: 'yolo11s', l: 'YOLO11s — small' },
    { v: 'yolo11m', l: 'YOLO11m — medium' },
    { v: 'yolo12n', l: 'YOLO12n — nano' },
    { v: 'yolo12s', l: 'YOLO12s — small' },
    { v: 'yolo12m', l: 'YOLO12m — medium' },
    { v: 'yolo26n', l: 'YOLO26n — nano (open-vocabulary)' },
    { v: 'yolo26l', l: 'YOLO26l — large (open-vocabulary)' },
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
    { v: 'yoloe-26n-seg', l: 'YOLOe-26n-seg — nano (open-vocabulary)' },
    { v: 'yoloe-26l-seg', l: 'YOLOe-26l-seg — large (open-vocabulary)' },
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
    const doneRuns = window._projectRuns.filter(r => r.status === 'done');
    if (doneRuns.length > 0) {
      html += `<optgroup label="Import from Previous Runs">`;
      doneRuns.forEach(r => {
        html += `<option value="__run_${r.id}__">Run #${r.id} — ${r.model_variant} (mAP: ${(r.best_map || 0).toFixed(3)})</option>`;
      });
      html += `</optgroup>`;
    }
  }

  html += `<optgroup label="External Models">
    <option value="__custom__">➕ Upload custom model (.pt)…</option>
  </optgroup>`;

  sel.innerHTML = html;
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
  renderPage(State.currentPage);
}

function openNewProjectModal() {
  openModal('New Project', `
    <div class="form-group">
      <label class="form-label">Project Name</label>
      <input class="form-input" id="new-proj-name" placeholder="e.g. Vehicle Detection" autofocus>
    </div>
    <div class="form-group">
      <label class="form-label">Description</label>
      <textarea class="form-textarea" id="new-proj-desc" placeholder="What objects are you detecting?"></textarea>
    </div>
    <div class="form-group">
      <label class="form-label">Initial Labels (comma separated)</label>
      <input class="form-input" id="new-proj-labels" placeholder="e.g. car, truck, person">
    </div>
    <div class="flex gap-8" style="justify-content:flex-end;margin-top:4px">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-primary" onclick="createProject()">Create Project</button>
    </div>
  `);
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

async function createProject() {
  const name = document.getElementById('new-proj-name')?.value.trim();
  const desc = document.getElementById('new-proj-desc')?.value.trim();
  const labels = (document.getElementById('new-proj-labels')?.value || '')
    .split(',').map(l => l.trim()).filter(Boolean);
  if (!name) return alert('Project name is required');
  try {
    const proj = await API.post('/api/projects/', { name, description: desc, labels });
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

  // Project selector
  const select = els.projectSelect();
  if (select) {
    select.addEventListener('change', (e) => {
      if (e.target.value) setActiveProject(parseInt(e.target.value));
    });
  }

  // Show logout button when password protection is on
  try {
    const auth = await API.get('/api/auth/status');
    if (auth.auth_required) document.getElementById('logout-btn').style.display = 'block';
  } catch { /* auth status is cosmetic — never block app init */ }

  // Load projects and initialize
  await updateProjectSelect();
  const projects = State.projects;
  if (projects.length > 0) {
    await setActiveProject(projects[0].id);
  }

  navigate('dashboard');
});

async function logout() {
  try { await API.post('/api/auth/logout', {}); } catch { /* cookie may already be gone */ }
  location.reload();
}
