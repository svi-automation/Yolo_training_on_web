/**
 * VisionForge — Server Folder Browser
 * Lets the client browse IMAGE_BROWSE_DIR on the server and import
 * selected images into the active project (copied server-side).
 */

const Browse = {
  enabled: null,
  rootName: 'Server',
  path: '',
  selected: new Set(), // rel paths of files and folders
};

function bEsc(s) {
  return String(s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

async function initBrowseButton() {
  const btn = document.getElementById('browse-server-btn');
  if (!btn) return;
  if (Browse.enabled === null) {
    try {
      const s = await API.get('/api/browse/status');
      Browse.enabled = s.enabled;
      if (s.root_name) Browse.rootName = s.root_name;
    } catch {
      Browse.enabled = false;
    }
  }
  if (Browse.enabled) btn.style.display = 'inline-block';
}

function openBrowseModal() {
  if (!State.activeProjectId) {
    alert('Select a project first');
    return;
  }
  Browse.path = '';
  Browse.selected = new Set();
  openModal('📂 Import from Server', `
    <div id="browse-crumbs" style="display:flex;flex-wrap:wrap;gap:4px;align-items:center;margin-bottom:12px;font-size:13px"></div>
    <div id="browse-body" style="max-height:52vh;overflow-y:auto;border:1px solid var(--border,#333);border-radius:8px;padding:10px">Loading…</div>
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-top:16px;flex-wrap:wrap">
      <label style="display:flex;align-items:center;gap:6px;cursor:pointer;font-size:13px" title="When a folder is selected, also import images in its subfolders">
        <input type="checkbox" id="browse-recursive"> Include subfolders
      </label>
      <div style="display:flex;align-items:center;gap:10px">
        <span id="browse-count" class="text-muted"></span>
        <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
        <button class="btn btn-primary" id="browse-import-btn" onclick="browseImport()" disabled>Import selected</button>
      </div>
    </div>`);
  browseNavigate('');
}

async function browseNavigate(path) {
  Browse.path = path;
  const body = document.getElementById('browse-body');
  body.innerHTML = '<div class="text-muted" style="padding:16px">Loading…</div>';
  let data;
  try {
    data = await API.get(`/api/browse/list?path=${encodeURIComponent(path)}`);
  } catch (e) {
    body.innerHTML = `<div class="text-muted" style="padding:16px">Error: ${bEsc(e.message)}</div>`;
    return;
  }
  browseRenderCrumbs(path);

  const dirRows = data.dirs.map(d => {
    const rel = path ? `${path}/${d.name}` : d.name;
    return `
      <div style="display:flex;align-items:center;gap:8px;padding:6px 4px;border-bottom:1px solid var(--border,#2a2a2a)">
        <input type="checkbox" data-rel="${bEsc(rel)}" ${Browse.selected.has(rel) ? 'checked' : ''}
               onchange="browseToggle(this)" title="Select whole folder">
        <a style="cursor:pointer;display:flex;align-items:center;gap:6px;flex:1"
           onclick="browseNavigate('${bEsc(rel).replace(/'/g, '&#39;')}')">
          📁 <span>${bEsc(d.name)}</span>
          <span class="text-muted" style="font-size:12px">${d.image_count} image${d.image_count === 1 ? '' : 's'}</span>
        </a>
      </div>`;
  }).join('');

  const imgCells = data.images.map(f => `
    <div class="thumb" style="cursor:pointer;position:relative;padding:0;overflow:hidden" title="${bEsc(f.name)}"
         onclick="browseToggle(this.querySelector('input'))">
      <input type="checkbox" data-rel="${bEsc(f.rel_path)}" ${Browse.selected.has(f.rel_path) ? 'checked' : ''}
             onchange="browseToggle(this)" onclick="event.stopPropagation()"
             style="position:absolute;top:6px;left:6px;z-index:2;width:16px;height:16px">
      <img loading="lazy" src="/api/browse/thumbnail?path=${encodeURIComponent(f.rel_path)}"
           alt="${bEsc(f.name)}" style="width:100%;height:100%;object-fit:cover;display:block">
      <div style="position:absolute;bottom:0;left:0;right:0;background:rgba(0,0,0,.6);color:#fff;font-size:10px;padding:2px 4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${bEsc(f.name)}</div>
    </div>`).join('');

  body.innerHTML = `
    ${data.dirs.length ? `<div style="margin-bottom:10px">${dirRows}</div>` : ''}
    ${data.images.length ? `
      <div style="display:flex;justify-content:flex-end;margin-bottom:8px">
        <button class="btn btn-secondary btn-sm" onclick="browseSelectAll()">Select all in folder</button>
      </div>
      <div class="image-grid">${imgCells}</div>`
      : (data.dirs.length ? '' : '<div class="text-muted" style="padding:16px">No images or folders here</div>')}
  `;
  browseUpdateFooter();
}

function browseRenderCrumbs(path) {
  const crumbs = document.getElementById('browse-crumbs');
  const parts = path ? path.split('/') : [];
  let html = `<a style="cursor:pointer;color:var(--accent,#00e5a0)" onclick="browseNavigate('')">${bEsc(Browse.rootName)}</a>`;
  let acc = '';
  for (const p of parts) {
    acc = acc ? `${acc}/${p}` : p;
    html += ` <span class="text-muted">/</span> <a style="cursor:pointer;color:var(--accent,#00e5a0)" onclick="browseNavigate('${bEsc(acc).replace(/'/g, '&#39;')}')">${bEsc(p)}</a>`;
  }
  crumbs.innerHTML = html;
}

function browseToggle(input) {
  const rel = input.dataset.rel;
  if (input.checked === undefined) return;
  // When triggered by cell click, flip the checkbox first
  if (event && event.currentTarget !== input && event.target !== input) {
    input.checked = !input.checked;
  }
  if (input.checked) Browse.selected.add(rel);
  else Browse.selected.delete(rel);
  browseUpdateFooter();
}

function browseSelectAll() {
  const boxes = document.querySelectorAll('#browse-body .image-grid input[type=checkbox]');
  const allChecked = [...boxes].every(b => b.checked);
  boxes.forEach(b => {
    b.checked = !allChecked;
    if (b.checked) Browse.selected.add(b.dataset.rel);
    else Browse.selected.delete(b.dataset.rel);
  });
  browseUpdateFooter();
}

function browseUpdateFooter() {
  const count = document.getElementById('browse-count');
  const btn = document.getElementById('browse-import-btn');
  if (!count || !btn) return;
  const n = Browse.selected.size;
  count.textContent = n ? `${n} selected` : '';
  btn.disabled = n === 0;
  btn.textContent = n ? `Import selected (${n})` : 'Import selected';
}

async function browseImport() {
  const btn = document.getElementById('browse-import-btn');
  const recursive = document.getElementById('browse-recursive').checked;
  btn.disabled = true;
  btn.textContent = 'Importing…';
  try {
    const res = await API.post('/api/browse/import', {
      project_id: State.activeProjectId,
      paths: [...Browse.selected],
      recursive,
    });
    closeModal();
    alert(`Imported ${res.imported} image(s)${res.skipped ? `, skipped ${res.skipped}` : ''}`);
    renderPage('images');
  } catch (e) {
    btn.disabled = false;
    browseUpdateFooter();
    alert(`Import failed: ${e.message}`);
  }
}
