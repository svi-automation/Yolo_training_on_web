// ocr.js — pages for OCR projects (task_type === 'ocr').
//
// renderPage() in app.js dispatches here instead of the YOLO renderers. The detection
// pipeline never enters this file, and this file never touches its state.
//
// Filled in over Phases 2-7; stubs keep the app fully navigable in the meantime.

// ── Annotate ────────────────────────────────────────────────────────────────
async function renderOcrAnnotate(el) {
  if (!State.activeProjectId) {
    el.innerHTML = _ocrStub('Annotate', 'Select a project first.');
    return;
  }
  const proj = State.currentProject || await API.get(`/api/projects/${State.activeProjectId}`);
  const images = await API.get(`/api/images/${State.activeProjectId}`);
  const annotated = images.filter(i => i.annotated).length;
  const pct = images.length ? Math.round((annotated / images.length) * 100) : 0;
  // Images with no boxes yet — what "auto-label new" would touch. Adding photos to an
  // existing project is the common case, and re-running over corrected images would
  // throw that work away.
  const pending = images.length - annotated;

  el.innerHTML = `
    <div class="card">
      <div class="card-header">
        <span class="card-title">OCR Annotation — ${proj.name}</span>
        <span class="tag purple">${(proj.ocr_lang || 'en').toUpperCase()}</span>
      </div>
      <div class="card-body">
        <div class="flex-between mb-16">
          <div>
            <div style="font-size:22px;font-weight:600">${annotated} / ${images.length}</div>
            <div class="text-muted" style="font-size:11px">
              images with boxes${pending ? ` · <span style="color:var(--accent)">${pending} new</span>` : ''}
            </div>
          </div>
          <div style="display:flex;gap:8px">
            <button class="btn btn-secondary" onclick="ocrBatchAutoLabel('new')"
                    ${pending ? '' : 'disabled'}
                    title="Run the stock PP-OCR model only on images that have no boxes yet">
              Auto-label New${pending ? ` (${pending})` : ''}
            </button>
            <button class="btn btn-secondary" onclick="ocrBatchAutoLabel('all')"
                    ${images.length ? '' : 'disabled'}
                    title="Re-run on EVERY image — overwrites boxes you have already corrected">
              ↻ Re-label All
            </button>
            <button class="btn btn-primary" onclick="openOcrAnnotator()"
                    ${images.length ? '' : 'disabled'}>
              Open OCR Annotator
            </button>
          </div>
        </div>
        <div class="progress-track"><div class="progress-fill purple" style="width:${pct}%"></div></div>
        <div class="text-muted" style="font-size:11px;margin-top:10px">
          Draw a quad around each line of text and type what it says. Boxes with no text
          are drawn in red and are skipped when the dataset is built.
          ${pending ? `<br><strong>Auto-label New</strong> only touches the ${pending} image(s)
             without boxes — your corrected ones are left alone.` : ''}
        </div>
      </div>
    </div>

    <div class="section-gap"></div>
    <div id="ocr-convert-card"></div>
  `;
  await renderOcrConvertCard(document.getElementById('ocr-convert-card'));
}

function openOcrAnnotator() {
  OcrAnnotator.open(State.activeProjectId);
}

async function ocrBatchAutoLabel(scope = 'new') {
  // Only "all" is destructive — it overwrites boxes a human has already fixed. "new"
  // touches nothing that exists, so it does not need a confirmation.
  if (scope === 'all') {
    const info = await API.get(`/api/ocr/auto-label-pending/${State.activeProjectId}`);
    if (info.labelled && !confirm(
      `Re-label ALL ${info.total} image(s)?\n\n` +
      `This OVERWRITES the ${info.labelled} image(s) you have already labelled or ` +
      `corrected — that work will be lost.\n\n` +
      `To label only the ${info.pending} new one(s), cancel and use “Auto-label New”.`
    )) return;
  }

  setStatus('WORKING', 'training');
  try {
    const r = await API.post(
      `/api/ocr/auto-label-batch/${State.activeProjectId}?min_score=0.5&scope=${scope}`, {});
    alert(`Auto-label (${r.scope}) done.\n\n` +
          `Images labelled: ${r.processed}\nBoxes found: ${r.boxes}\n` +
          `Left alone: ${r.skipped}\nFailed: ${r.failed}\n\n` +
          `Open the annotator and correct the text.`);
    renderPage('annotate');
  } catch (e) {
    alert('Auto-label failed: ' + e.message);
  } finally {
    setStatus('READY', 'ready');
  }
}

// ── Convert (quads → crops → rec_gt → train/val) ────────────────────────────
async function renderOcrConvertCard(el) {
  if (!el) return;
  let info = { converted: false };
  try { info = await API.get(`/api/ocr/dataset-info/${State.activeProjectId}`); } catch (e) {}

  el.innerHTML = `
    <div class="card">
      <div class="card-header"><span class="card-title">Build Recognition Dataset</span></div>
      <div class="card-body">
        <div class="text-muted" style="font-size:11px;margin-bottom:12px">
          Crops each transcribed quad, writes <code>rec_gt.txt</code>, and splits into
          train / val.
        </div>
        <div class="config-grid">
          <div class="form-group">
            <label class="form-label">Train Split</label>
            <input class="form-input" id="ocr-cv-split" type="number" value="0.8" step="0.05" min="0.5" max="0.95">
          </div>
          <div class="form-group">
            <label class="form-label">Seed</label>
            <input class="form-input" id="ocr-cv-seed" type="number" value="42">
          </div>
        </div>
        <div class="form-group">
          <label style="display:flex;align-items:center;gap:6px;font-size:12px;cursor:pointer">
            <input type="checkbox" id="ocr-cv-group" checked>
            Split by source image (recommended)
          </label>
          <div class="text-muted" style="font-size:11px;margin-top:2px">
            Keeps every crop from one photo on the same side. Crops from one photo share
            print, lighting and pose — splitting them across train/val leaks and makes
            val accuracy look better than it is.
          </div>
        </div>
        <div class="form-group">
          <label style="display:flex;align-items:center;gap:6px;font-size:12px;cursor:pointer">
            <input type="checkbox" id="ocr-cv-difficult">
            Include boxes marked “difficult”
          </label>
        </div>
        <button class="btn btn-primary btn-full" onclick="runOcrConvert()">Build Dataset</button>
        <div id="ocr-cv-report" style="margin-top:14px">
          ${info.converted ? _ocrReportHtml(info.report) : ''}
        </div>
      </div>
    </div>`;
}

function _ocrReportHtml(r) {
  const oov = r.oov_chars || [];
  const skipped = Object.entries(r.skipped || {});
  return `
    <div style="border-top:1px solid var(--border);padding-top:12px">
      <div class="grid-4" style="gap:10px;margin-bottom:10px">
        ${_stat('Crops', r.crops_total)}
        ${_stat('Train', `${r.train_crops} <span class="text-muted" style="font-size:10px">(${r.train_images} img)</span>`)}
        ${_stat('Val', `${r.val_crops} <span class="text-muted" style="font-size:10px">(${r.val_images} img)</span>`)}
        ${_stat('Max text len', r.max_text_length)}
      </div>

      ${r.leaked_images?.length ? `
        <div class="tag orange" style="display:block;margin-bottom:8px">
          ${r.leaked_images.length} image(s) appear in BOTH splits — val accuracy is not trustworthy.
        </div>` : ''}

      ${oov.length ? `
        <div style="background:rgba(239,68,68,0.1);border:1px solid rgba(239,68,68,0.3);
                    border-radius:6px;padding:9px;margin-bottom:8px;font-size:11px">
          <strong style="color:#f87171">${oov.length} character(s) outside the charset.</strong>
          PaddleOCR silently drops these, so the model can never learn them:
          <div style="margin-top:5px;font-family:var(--font-mono)">
            ${oov.map(o => `<span class="tag muted">${_esc(o.char)} ×${o.count}</span>`).join(' ')}
          </div>
        </div>` : ''}

      ${skipped.length ? `
        <div class="text-muted" style="font-size:11px">
          Skipped: ${skipped.map(([k, v]) => `${k}=${v}`).join(' · ')}
          ${r.skipped?.no_text ? ' — boxes with no transcription cannot be trained on.' : ''}
        </div>` : `<div class="text-muted" style="font-size:11px">Nothing skipped.</div>`}

      <div style="margin-top:10px">
        <button class="btn btn-secondary btn-sm" onclick="navigate('split')">Review crops →</button>
      </div>
    </div>`;
}

const _stat = (label, val) => `
  <div style="background:var(--panel2,rgba(255,255,255,0.03));border-radius:6px;padding:8px 10px">
    <div style="font-size:18px;font-weight:600">${val}</div>
    <div class="text-muted" style="font-size:10px;text-transform:uppercase;letter-spacing:.05em">${label}</div>
  </div>`;

const _esc = (s) => String(s)
  .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

async function runOcrConvert() {
  const body = {
    project_id: State.activeProjectId,
    train_split: parseFloat(document.getElementById('ocr-cv-split').value) || 0.8,
    seed: parseInt(document.getElementById('ocr-cv-seed').value) || 42,
    group_by_image: document.getElementById('ocr-cv-group').checked,
    include_difficult: document.getElementById('ocr-cv-difficult').checked,
  };
  const out = document.getElementById('ocr-cv-report');
  out.innerHTML = '<div class="text-muted" style="font-size:12px">Cropping…</div>';
  setStatus('WORKING', 'training');
  try {
    const r = await API.post('/api/ocr/convert', body);
    out.innerHTML = _ocrReportHtml(r);
  } catch (e) {
    out.innerHTML = `<div style="color:var(--error);font-size:12px">${_esc(e.message)}</div>`;
  } finally {
    setStatus('READY', 'ready');
  }
}

// ── Split (crop browser) ────────────────────────────────────────────────────
async function renderOcrSplit(el) {
  if (!State.activeProjectId) {
    el.innerHTML = _ocrStub('Train / Val Split', 'Select a project first.');
    return;
  }
  const info = await API.get(`/api/ocr/dataset-info/${State.activeProjectId}`);
  if (!info.converted) {
    el.innerHTML = _ocrStub('Train / Val Split',
      'No dataset yet. Build one from the Annotate page first.');
    return;
  }
  const pid = State.activeProjectId;
  // Eyeballing the crops is the fastest way to catch a broken warp or a mislabelled
  // box — a bad crop is obvious in a second and invisible in a metric.
  const grid = (rows) => rows.length ? `
    <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:8px">
      ${rows.map(r => `
        <div style="background:var(--panel2,rgba(255,255,255,0.03));border-radius:6px;padding:6px">
          <img src="/api/ocr/crop/${pid}?path=${encodeURIComponent(r.crop)}" loading="lazy"
               style="width:100%;background:#fff;border-radius:3px;display:block">
          <div style="font-family:var(--font-mono);font-size:11px;margin-top:5px;
                      word-break:break-all">${_esc(r.transcription)}</div>
        </div>`).join('')}
    </div>` : '<div class="empty-state">empty</div>';

  el.innerHTML = `
    ${_ocrReportSummary(info.report)}
    <div class="section-gap"></div>
    <div class="card">
      <div class="card-header">
        <span class="card-title" style="display:inline-flex;align-items:center;gap:8px"><span class="tag" style="background:#38bdf8;color:#000">Train</span> ${info.train.length} crops</span>
      </div>
      <div class="card-body">${grid(info.train)}</div>
    </div>
    <div class="section-gap"></div>
    <div class="card">
      <div class="card-header">
        <span class="card-title" style="display:inline-flex;align-items:center;gap:8px"><span class="tag" style="background:#fbbf24;color:#000">Val</span> ${info.val.length} crops</span>
      </div>
      <div class="card-body">${grid(info.val)}</div>
    </div>`;
}

function _ocrReportSummary(r) {
  return `
    <div class="card"><div class="card-body">
      <div class="grid-4" style="gap:10px">
        ${_stat('Crops', r.crops_total)}
        ${_stat('Train / Val', `${r.train_crops} / ${r.val_crops}`)}
        ${_stat('Split by', r.group_by_image ? 'image' : 'crop')}
        ${_stat('Max text len', r.max_text_length)}
      </div>
    </div></div>`;
}

// ── Train ───────────────────────────────────────────────────────────────────
let _ocrWS = null, _ocrPoller = null, _ocrRunId = null;

async function renderOcrTrain(el) {
  const pid = State.activeProjectId;
  if (!pid) { el.innerHTML = _ocrStub('Train', 'Select a project first.'); return; }

  const proj = State.currentProject || await API.get(`/api/projects/${pid}`);
  const lang = proj.ocr_lang || 'en';
  let langInfo = {}, runtime = { can_train: false };
  try {
    const r = await API.get('/api/ocr/languages');
    langInfo = (r.languages || []).find(l => l.code === lang) || {};
    runtime = r;
  } catch (e) {}
  let ds = { converted: false };
  try { ds = await API.get(`/api/ocr/dataset-info/${pid}`); } catch (e) {}
  let runs = [];
  try { runs = await API.get(`/api/ocr/runs/${pid}`); } catch (e) {}
  window._ocrRuns = runs;
  const active = runs.find(r => ['running', 'exporting'].includes(r.status));

  // Warm-start options: cold start, plus any previous finished run OF THE SAME KIND.
  const kindOf = (r) => (r.kind || 'rec');
  const doneRuns = runs.filter(r => r.status === 'done');
  const warmFor = (k) => doneRuns
    .filter(r => kindOf(r) === k)
    .map(r => `<option value="__run_${r.id}__">↩ Resume from run ${r.id} (${(r.best_acc||0).toFixed(3)})</option>`)
    .join('');

  // 'both' queues a det run and a rec run from one press. The form it shows is the rec
  // one plus a det block, because the two stages share no meaningful hyper-parameters.
  const mode = ['det', 'both'].includes(window._ocrTrainKind) ? window._ocrTrainKind : 'rec';
  const kind = mode === 'det' ? 'det' : 'rec';   // which form the shared markup renders
  const both = mode === 'both';
  const warmOpts = warmFor(kind);

  const detReady = runtime.det?.pretrained_available && runtime.det?.base_yml_exists;
  // det trains on whole-image labels; rec on crops. Both come from the same convert.
  const detDsReady = (ds.report?.det_train_images || 0) > 0;
  const recDsReady = ds.converted && langInfo.pretrained_available;
  const dsReady = kind === 'det' ? detDsReady : recDsReady;
  const canTrainOne = runtime.can_train && ds.converted && dsReady &&
    (kind === 'det' ? detReady : langInfo.pretrained_available);
  // Both halves have to be trainable before the combined button is worth offering.
  const canTrain = both
    ? (runtime.can_train && ds.converted && detDsReady && recDsReady &&
       detReady && langInfo.pretrained_available)
    : canTrainOne;
  // Everything the converter measured off the actual crops. The rec input size is the
  // one setting the images really determine — guessing 320 silently squashes long lines.
  const rep = ds.converted ? (ds.report || {}) : {};
  const dsMaxLen = rep.max_text_length || 0;
  const autoW = rep.suggested_rec_width || null;
  const autoH = rep.suggested_rec_height || langInfo.rec_height || 48;
  const selW = autoW || 320;
  const cov = rep.width_coverage || {};
  // Stashed for updateOcrWidthNote(), which reruns whenever the width is changed by hand.
  window._ocrSizing = { cov, autoW, report: rep };

  el.innerHTML = `
    ${ocrRuntimeBanner(runtime)}
    ${!langInfo.pretrained_available ? `
      <div class="card" style="border-color:#f59e0b"><div class="card-body" style="font-size:12px">
        No pretrained checkpoint for <strong>${lang.toUpperCase()}</strong>. Fetch it:
        <code>python scripts/fetch_ppocr_pretrain.py ${lang}</code>
      </div></div>` : ''}
    ${!ds.converted ? `
      <div class="card" style="border-color:#f59e0b"><div class="card-body" style="font-size:12px">
        No dataset yet — build one on the <a href="#" onclick="navigate('annotate');return false">Annotate</a> page.
      </div></div>` : ''}

    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <span class="card-title">${both ? '+Detection + Recognition'
            : kind === 'det' ? 'Text Detection Training'
            : `Recognition Training — ${lang.toUpperCase()}`}</span>
        </div>
        <div class="card-body">
          <!-- Two stages: detection finds the boxes, recognition reads them. Train each. -->
          <div style="display:flex;gap:6px;margin-bottom:14px">
            <button class="btn btn-sm ${mode === 'rec' ? 'btn-primary' : 'btn-secondary'}"
                    style="flex:1" onclick="setOcrTrainKind('rec')">Recognition</button>
            <button class="btn btn-sm ${mode === 'det' ? 'btn-primary' : 'btn-secondary'}"
                    style="flex:1" onclick="setOcrTrainKind('det')">Detection</button>
            <button class="btn btn-sm ${mode === 'both' ? 'btn-primary' : 'btn-secondary'}"
                    style="flex:1" onclick="setOcrTrainKind('both')">Both</button>
          </div>
          <div class="text-muted" style="font-size:11px;margin-bottom:12px">
            ${both
              ? 'Queues a detection run and a recognition run in one press. They train side by side when the GPU has room for both, otherwise the second starts as the first finishes.'
              : kind === 'det'
              ? 'Trains a box detector on your images. Use it when the stock detector misses boxes (skewed / faint / unusual text). Language-agnostic.'
              : 'Trains the reader for your language + charset. This is the usual one — the stock detector already finds most boxes.'}
          </div>
          ${both ? '<div style="font-size:10px;text-transform:uppercase;letter-spacing:1.2px;color:var(--text-muted);padding:2px 0 8px;border-bottom:1px solid rgba(255,255,255,0.06);margin-bottom:12px">Recognition half</div>' : ''}

          <div class="config-grid">
            <div class="form-group">
              <label class="form-label">Run Name</label>
              <input class="form-input" id="ocr-t-name" value="${kind}" placeholder="${kind}">
            </div>
            <div class="form-group">
              <label class="form-label">Epochs</label>
              <input class="form-input" id="ocr-t-epochs" type="number"
                     value="${kind === 'det' ? 150 : (langInfo.epochs || 150)}" min="1">
            </div>
            <div class="form-group">
              <label class="form-label">Batch Size</label>
              <input class="form-input" id="ocr-t-batch" type="number" value="${kind === 'det' ? 4 : 8}" min="1">
            </div>
            <div class="form-group">
              <label class="form-label">Learning Rate</label>
              <input class="form-input" id="ocr-t-lr" type="number"
                     value="${kind === 'det' ? 0.0001 : (langInfo.learning_rate ?? 0.0001)}" step="0.0001">
              ${kind === 'det' ? `<div class="text-muted" style="font-size:11px;margin-top:2px">
                Keep this at 1e-4 or lower. 1e-3 collapses the fine-tune.</div>` : ''}
            </div>
            ${kind === 'det' ? `
            <div class="form-group">
              <label class="form-label">Image Size</label>
              <select class="form-select" id="ocr-t-width">
                ${[640, 960].map(w => `<option value="${w}" ${w===640?'selected':''}>${w}</option>`).join('')}
              </select>
            </div>` : `
            <div class="form-group">
              <label class="form-label">Rec Height ${autoH ? '<span class="tag green" style="font-size:9px">auto</span>' : ''}</label>
              <select class="form-select" id="ocr-t-height">
                ${[32, 48, 64].map(h =>
                  `<option value="${h}" ${autoH === h ? 'selected' : ''}>${h}</option>`).join('')}
              </select>
            </div>
            <div class="form-group">
              <label class="form-label">Rec Width ${autoW ? '<span class="tag green" style="font-size:9px">auto</span>' : ''}</label>
              <select class="form-select" id="ocr-t-width" onchange="updateOcrWidthNote()">
                ${[320, 640, 960, 1280, 1600].map(w => {
                  const c = cov[String(w)];
                  const pct = c != null ? ` — fits ${Math.round(c * 100)}%` : '';
                  return `<option value="${w}" ${w === selW ? 'selected' : ''}>${w}${pct}</option>`;
                }).join('')}
              </select>
            </div>`}
          </div>
          ${kind === 'det' ? '' :
            '<div id="ocr-width-note" class="text-muted" style="font-size:11px;margin:-6px 0 12px"></div>'}

          <div class="form-group">
            <label class="form-label">Start from</label>
            <select class="form-select" id="ocr-t-pretrained">
              <option value="">${kind === 'det'
                ? 'Pretrained detection model (cold start)'
                : `Pretrained ${lang.toUpperCase()} model (cold start)`}</option>
              ${warmOpts}
            </select>
          </div>

          ${kind === 'det' ? `
          <div class="config-grid">
            <div class="form-group">
              <label class="form-label">Warmup Epochs</label>
              <input class="form-input" id="ocr-t-warmup" type="number" value="0" min="0">
              <div class="text-muted" style="font-size:11px;margin-top:2px">0 = default (2).</div>
            </div>
            <div class="form-group">
              <label class="form-label">Eval Interval (iters)</label>
              <input class="form-input" id="ocr-t-eval" type="number" value="0" min="0">
              <div class="text-muted" style="font-size:11px;margin-top:2px">0 = once per epoch.</div>
            </div>
          </div>` : `
          <button class="btn btn-secondary btn-sm" id="ocr-adv-btn"
                  onclick="toggleOcrAdvanced()" style="width:100%;margin-bottom:10px">
            Advanced           </button>
          <div id="ocr-adv" class="hidden">
            <div class="config-grid">
              <div class="form-group">
                <label class="form-label">Max Text Length</label>
                <input class="form-input" id="ocr-t-maxlen" type="number" value="0" min="0">
                <div class="text-muted" style="font-size:11px;margin-top:2px">
                  0 = from the data${dsMaxLen ? ` (longest label: ${dsMaxLen})` : ''}.
                  Shorter than a label truncates it.
                </div>
              </div>
              <div class="form-group">
                <label class="form-label">Warmup Epochs</label>
                <input class="form-input" id="ocr-t-warmup" type="number" value="0" min="0">
                <div class="text-muted" style="font-size:11px;margin-top:2px">
                  0 = default. Capped at ¼ of the run.
                </div>
              </div>
              <div class="form-group">
                <label class="form-label">L2 Regularizer</label>
                <input class="form-input" id="ocr-t-l2" type="number" value="0" step="0.00001">
                <div class="text-muted" style="font-size:11px;margin-top:2px">0 = default (3e-5).</div>
              </div>
              <div class="form-group">
                <label class="form-label">Eval Interval (iters)</label>
                <input class="form-input" id="ocr-t-eval" type="number" value="0" min="0">
                <div class="text-muted" style="font-size:11px;margin-top:2px">0 = once per epoch.</div>
              </div>
            </div>
            <div class="form-group">
              <label style="display:flex;align-items:center;gap:6px;font-size:12px;cursor:pointer">
                <input type="checkbox" id="ocr-t-augment" checked> Augmentation (RecAug)
              </label>
              <div class="text-muted" style="font-size:11px;margin-top:2px">
                Warps and splices crops. Helps on varied data; on a small, uniform set
                (one part, one camera) it can blur the exact glyphs — turn it off there.
              </div>
            </div>
          </div>`}

          ${both ? `
          <div style="font-size:10px;text-transform:uppercase;letter-spacing:1.2px;color:var(--text-muted);
                      padding:10px 0 8px;border-bottom:1px solid rgba(255,255,255,0.06);margin:8px 0 12px">
            Detection half
          </div>
          <div class="config-grid">
            <div class="form-group">
              <label class="form-label">Run Name</label>
              <input class="form-input" id="ocr-t-det-name" value="det" placeholder="det">
            </div>
            <div class="form-group">
              <label class="form-label">Epochs</label>
              <input class="form-input" id="ocr-t-det-epochs" type="number" value="150" min="1">
            </div>
            <div class="form-group">
              <label class="form-label">Batch Size</label>
              <input class="form-input" id="ocr-t-det-batch" type="number" value="4" min="1">
            </div>
            <div class="form-group">
              <label class="form-label">Learning Rate</label>
              <input class="form-input" id="ocr-t-det-lr" type="number" value="0.0001" step="0.0001">
            </div>
            <div class="form-group">
              <label class="form-label">Image Size</label>
              <select class="form-select" id="ocr-t-det-width">
                ${[640, 960].map(w => `<option value="${w}" ${w===640?'selected':''}>${w}</option>`).join('')}
              </select>
            </div>
            <div class="form-group">
              <label class="form-label">Warmup Epochs</label>
              <input class="form-input" id="ocr-t-det-warmup" type="number" value="0" min="0">
            </div>
          </div>
          <div class="form-group">
            <label class="form-label">Start from</label>
            <select class="form-select" id="ocr-t-det-pretrained">
              <option value="">Pretrained detection model (cold start)</option>
              ${warmFor('det')}
            </select>
          </div>
          <div class="form-group">
            <label class="form-label">Eval Interval (iters)</label>
            <input class="form-input" id="ocr-t-det-eval" type="number" value="0" min="0">
            <div class="text-muted" style="font-size:11px;margin-top:2px">0 = once per epoch.</div>
          </div>` : ''}

          <div class="form-group">
            <label style="display:flex;align-items:center;gap:6px;font-size:12px;cursor:pointer">
              <input type="checkbox" id="ocr-t-gpu" checked> Use GPU
            </label>
          </div>
          ${active
            ? `<button class="btn btn-danger btn-full" onclick="stopOcrRun(${active.id})">Stop Run ${active.id}</button>`
            : both
            ? `<button class="btn btn-primary btn-full" onclick="startOcrTrainingBoth()" ${canTrain?'':'disabled'}>Start Both (det + rec)</button>`
            : `<button class="btn btn-primary btn-full" onclick="startOcrTraining()" ${canTrain?'':'disabled'}>Start Training</button>`}
        </div>
      </div>

      <div class="card">
        <div class="card-header"><span class="card-title">Live Metrics</span></div>
        <div class="card-body">
          ${kind === 'det'
            ? _ocrMetricBar('H-mean (F1)', 'acc', 'good') + _ocrMetricBar('Recall', 'ned', 'med')
            : _ocrMetricBar('Accuracy', 'acc', 'good') + _ocrMetricBar('Norm Edit Dist', 'ned', 'med')}
          <div class="metric-bar">
            <div class="metric-bar-header">
              <span class="metric-bar-label">Epoch</span>
              <span class="metric-bar-value" id="ocr-m-epoch">— / —</span>
            </div>
          </div>
          <div class="metric-bar">
            <div class="metric-bar-header">
              <span class="metric-bar-label">Loss</span>
              <span class="metric-bar-value" id="ocr-m-loss">—</span>
            </div>
          </div>
          <div class="metric-bar">
            <div class="metric-bar-header">
              <span class="metric-bar-label">Elapsed / ETA</span>
              <span class="metric-bar-value" id="ocr-m-time">—</span>
            </div>
          </div>
        </div>
      </div>
    </div>

    <div class="section-gap"></div>
    ${_ocrChartCard()}

    <div class="section-gap"></div>
    <div class="card">
      <div class="card-header"><span class="card-title">Training Log</span></div>
      <div class="card-body"><div class="training-log" id="ocr-log"></div></div>
    </div>

    <div class="section-gap"></div>
    ${_ocrRunsTable(runs)}
  `;

  updateOcrWidthNote();

  // Chart the active run live, or the newest finished one so the curve survives a reload.
  const chartRun = active || runs[0];
  if (chartRun) loadOcrHistory(chartRun.id);
  if (active) connectOcrWS(active.id);
}

// ── Loss curve ──────────────────────────────────────────────────────────────
// Dependency-free canvas chart: training loss (left axis) against eval accuracy
// (right axis), over global steps. The single latest loss number tells you nothing about
// whether the run is actually converging — the shape does.

function _ocrChartCard(title = 'Loss Curve') {
  return `
    <div class="card">
      <div class="card-header">
        <span class="card-title">${title}</span>
        <span id="ocr-chart-note" class="text-muted" style="font-size:11px"></span>
      </div>
      <div class="card-body">
        <canvas id="ocr-chart" style="width:100%;height:240px;display:block"></canvas>
        <div style="display:flex;gap:14px;margin-top:8px;font-size:11px" class="text-muted">
          <span><span style="display:inline-block;width:10px;height:2px;background:#f59e0b;vertical-align:middle"></span> train loss</span>
          <span><span style="display:inline-block;width:10px;height:2px;background:#4ECDC4;vertical-align:middle"></span> eval accuracy</span>
        </div>
      </div>
    </div>`;
}

async function loadOcrHistory(runId) {
  try {
    const h = await API.get(`/api/ocr/history/${runId}`);
    drawOcrChart(h);
    return h;
  } catch (e) { /* run may not exist yet */ }
}

function drawOcrChart(h) {
  const cv = document.getElementById('ocr-chart');
  if (!cv) return;
  const note = document.getElementById('ocr-chart-note');

  const pts = h.points || [];
  const train = pts.filter(p => p.t === 'train' && p.loss != null && isFinite(p.loss));
  const evals = pts.filter(p => p.t === 'eval' && p.acc != null);

  // Hi-DPI: size the backing store to the device, not the CSS box, or the line is fuzzy.
  const dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth, H = 240;
  cv.width = W * dpr; cv.height = H * dpr;
  const c = cv.getContext('2d');
  c.setTransform(dpr, 0, 0, dpr, 0, 0);

  c.clearRect(0, 0, W, H);
  c.fillStyle = '#11131a';
  c.fillRect(0, 0, W, H);

  if (!train.length) {
    c.fillStyle = 'rgba(255,255,255,0.3)';
    c.font = '12px sans-serif';
    c.textAlign = 'center';
    c.fillText('Waiting for the first logged step…', W / 2, H / 2);
    if (note) note.textContent = '';
    return;
  }

  const padL = 46, padR = 42, padT = 12, padB = 24;
  const plotW = W - padL - padR, plotH = H - padT - padB;

  const xs = train.map(p => p.step);
  const xMin = Math.min(...xs), xMax = Math.max(...xs, xMin + 1);
  const losses = train.map(p => p.loss);
  const lMax = Math.max(...losses), lMin = Math.min(...losses);
  // Pad the loss range so a nearly-flat curve isn't drawn as a jittery straight line.
  const span = (lMax - lMin) || Math.max(lMax * 0.1, 1);
  const yTop = lMax + span * 0.1, yBot = Math.max(0, lMin - span * 0.1);

  const X = (s) => padL + ((s - xMin) / (xMax - xMin)) * plotW;
  const YL = (v) => padT + (1 - (v - yBot) / ((yTop - yBot) || 1)) * plotH;
  const YA = (v) => padT + (1 - v) * plotH;          // accuracy is always 0..1

  // Grid + axis labels
  c.strokeStyle = 'rgba(255,255,255,0.07)';
  c.fillStyle = 'rgba(255,255,255,0.4)';
  c.font = '10px monospace';
  c.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = padT + (i / 4) * plotH;
    c.beginPath(); c.moveTo(padL, y); c.lineTo(W - padR, y); c.stroke();
    c.textAlign = 'right';
    c.fillText((yTop - (i / 4) * (yTop - yBot)).toFixed(2), padL - 6, y + 3);
    c.textAlign = 'left';
    c.fillStyle = 'rgba(78,205,196,0.6)';
    c.fillText((1 - i / 4).toFixed(1), W - padR + 6, y + 3);
    c.fillStyle = 'rgba(255,255,255,0.4)';
  }

  const line = (data, xf, yf, colour, width) => {
    if (!data.length) return;
    c.strokeStyle = colour;
    c.lineWidth = width;
    c.beginPath();
    data.forEach((p, i) => {
      const x = xf(p), y = yf(p);
      i === 0 ? c.moveTo(x, y) : c.lineTo(x, y);
    });
    c.stroke();
  };

  line(train, p => X(p.step), p => YL(p.loss), '#f59e0b', 1.8);
  line(evals, p => X(p.step), p => YA(p.acc), '#4ECDC4', 1.8);

  // Mark eval points — there are far fewer of them than loss steps.
  c.fillStyle = '#4ECDC4';
  evals.forEach(p => { c.beginPath(); c.arc(X(p.step), YA(p.acc), 2.5, 0, Math.PI * 2); c.fill(); });

  if (note) {
    const first = h.loss_first, last = h.loss_last, min = h.loss_min;
    const bits = [`step ${xMax}`, `loss ${last?.toFixed(4)}`];
    if (min != null) bits.push(`min ${min.toFixed(4)}`);
    // Loss that never dropped below where it began = not learning. Say so plainly.
    const stuck = first != null && last != null && last >= first;
    note.textContent = bits.join(' · ') + (h.source === 'train.log' ? ' · from train.log' : '');
    note.style.color = stuck ? 'var(--error)' : '';
    if (stuck) note.textContent += ' · loss not falling';
  }
}

function _ocrMetricBar(label, key, cls) {
  return `
    <div class="metric-bar">
      <div class="metric-bar-header">
        <span class="metric-bar-label">${label}</span>
        <span class="metric-bar-value ${cls}" id="ocr-m-${key}">0.000</span>
      </div>
      <div class="progress-track"><div class="progress-fill" id="ocr-bar-${key}" style="width:0%"></div></div>
    </div>`;
}

function _ocrRunsTable(runs) {
  if (!runs.length) return '';
  return `
    <div class="card">
      <div class="card-header"><span class="card-title">Run History</span></div>
      <div class="card-body" style="padding:0">
        <table class="table">
          <thead><tr><th>ID</th><th>Type</th><th>Status</th><th>Epochs</th><th>Best</th><th>ONNX</th><th></th></tr></thead>
          <tbody>
            ${runs.map(r => `
              <tr>
                <td>${r.id} <span class="text-muted" style="font-size:10px">${r.run_name}</span></td>
                <td><span class="tag ${(r.kind||'rec')==='det'?'purple':'muted'}">${(r.kind||'rec')==='det'?'det':'rec'}</span></td>
                <td><span class="tag ${_ocrStatusTag(r.status)}">${r.status}</span></td>
                <td>${r.current_epoch}/${r.epochs}</td>
                <td title="${(r.kind||'rec')==='det'?'H-mean (F1)':'accuracy'}">${(r.best_acc || 0).toFixed(3)}</td>
                <td>${r.onnx_path ? '' : '—'}</td>
                <td style="display:flex;gap:5px;flex-wrap:wrap">
                  ${!['running','exporting'].includes(r.status)
                    ? `<button class="btn btn-danger btn-sm" onclick="deleteOcrRun(${r.id})">Delete</button>` : ''}
                </td>
              </tr>`).join('')}
          </tbody>
        </table>
      </div>
    </div>`;
}

const _ocrStatusTag = (s) => ({
  running: 'orange', exporting: 'orange', done: 'green',
  failed: 'muted', stopped: 'muted', interrupted: 'muted',
}[s] || 'muted');

/** Explain what the chosen rec width does to THIS project's lines.
 *  PaddleOCR squashes any crop wider than the model width, so "fits" is not cosmetic —
 *  a squashed line trains and then reads back as nonsense. */
function updateOcrWidthNote() {
  const el = document.getElementById('ocr-width-note');
  const s = window._ocrSizing;
  if (!el) return;
  if (!s || !s.autoW) {
    el.style.color = '';
    el.textContent = 'Build the dataset first and the size will be measured from your crops.';
    return;
  }
  const w = parseInt(document.getElementById('ocr-t-width')?.value || '0');
  const c = s.cov[String(w)];
  const pct = c != null ? Math.round(c * 100) : 100;
  const r = s.report;
  const detail = `Your crops need up to ${r.needed_width_max}px (median ${r.needed_width_median}, p95 ${r.needed_width_p95}) at this height.`;

  if (pct >= 95) {
    el.style.color = '';
    el.textContent = `${w}px fits ${pct}% of your lines. ${detail}`;
  } else {
    el.style.color = 'var(--error)';
    el.textContent = `${w}px only fits ${pct}% of your lines — the rest get squashed ` +
                     `horizontally and will read back as nonsense. Suggested: ${s.autoW}px. ${detail}`;
  }
}

/** Switch the Train page between recognition and detection. */
function setOcrTrainKind(k) {
  window._ocrTrainKind = ['det', 'both'].includes(k) ? k : 'rec';
  renderPage('train');
}

function toggleOcrAdvanced() {
  const box = document.getElementById('ocr-adv');
  const btn = document.getElementById('ocr-adv-btn');
  const open = box.classList.toggle('hidden');
  btn.innerHTML = open ? 'Advanced ' : 'Advanced ';
}

/** Read the recognition half of the form. Shared by the single and the combined start,
 *  so "Both" cannot silently train a differently-configured rec model than "Recognition". */
function _ocrRecBody(num) {
  return {
    project_id: State.activeProjectId,
    kind: 'rec',
    run_name: (document.getElementById('ocr-t-name')?.value || 'rec').trim() || 'rec',
    epochs: num('ocr-t-epochs', 150),
    batch_size: num('ocr-t-batch', 8),
    learning_rate: num('ocr-t-lr', 0.0001),
    rec_height: num('ocr-t-height', 48),
    rec_width: num('ocr-t-width', 320),
    // 0 on any of these means "keep the base config's value" — the backend decides.
    max_text_length: num('ocr-t-maxlen', 0),
    warmup_epoch: num('ocr-t-warmup', 0),
    regularizer_factor: num('ocr-t-l2', 0),
    eval_interval: num('ocr-t-eval', 0),
    augment: document.getElementById('ocr-t-augment')?.checked ?? true,
    use_gpu: document.getElementById('ocr-t-gpu').checked,
    pretrained_model: document.getElementById('ocr-t-pretrained').value || '',
  };
}

/** Queue a detection run and a recognition run in one request. */
async function startOcrTrainingBoth() {
  const num = (id, dflt) => {
    const v = parseFloat(document.getElementById(id)?.value);
    return Number.isFinite(v) ? v : dflt;
  };
  const useGpu = document.getElementById('ocr-t-gpu').checked;
  const rec = _ocrRecBody(num);
  const det = {
    project_id: State.activeProjectId,
    kind: 'det',
    run_name: (document.getElementById('ocr-t-det-name')?.value || 'det').trim() || 'det',
    epochs: num('ocr-t-det-epochs', 150),
    batch_size: num('ocr-t-det-batch', 4),
    learning_rate: num('ocr-t-det-lr', 0.0001),
    // The det config reads its image size off rec_width — 640 or 960 here, not a crop size.
    rec_width: num('ocr-t-det-width', 640),
    warmup_epoch: num('ocr-t-det-warmup', 0),
    eval_interval: num('ocr-t-det-eval', 0),
    use_gpu: useGpu,
    pretrained_model: document.getElementById('ocr-t-det-pretrained')?.value || '',
  };
  if (det.run_name === rec.run_name) {
    return alert('det and rec need different run names — they would share an output folder.');
  }

  setStatus('TRAINING', 'training');
  try {
    const runs = await API.post('/api/ocr/start-both',
      { project_id: State.activeProjectId, use_gpu: useGpu, det, rec });
    // Follow the det run in the live panel; the runs table below shows both.
    _ocrRunId = (runs[0] || {}).id;
    renderPage('train');
  } catch (e) {
    setStatus('READY', 'ready');
    alert('Could not start: ' + e.message);
  }
}

async function startOcrTraining() {
  const num = (id, dflt) => {
    const v = parseFloat(document.getElementById(id)?.value);
    return Number.isFinite(v) ? v : dflt;
  };
  const kind = window._ocrTrainKind === 'det' ? 'det' : 'rec';
  const body = Object.assign(_ocrRecBody(num), {
    kind,
    run_name: (document.getElementById('ocr-t-name')?.value || kind).trim() || kind,
  });
  setStatus('TRAINING', 'training');
  try {
    const run = await API.post('/api/ocr/start', body);
    _ocrRunId = run.id;
    renderPage('train');
  } catch (e) {
    setStatus('READY', 'ready');
    alert('Could not start: ' + e.message);
  }
}

async function stopOcrRun(id) {
  if (!confirm(`Stop run ${id}?`)) return;
  try { await API.post(`/api/ocr/stop/${id}`, {}); } catch (e) { alert(e.message); }
}

async function deleteOcrRun(id) {
  if (!confirm(`Delete run ${id} and its weights?`)) return;
  try { await API.delete(`/api/ocr/runs/${id}`); renderPage('train'); } catch (e) { alert(e.message); }
}

function connectOcrWS(runId) {
  // REST poll is the source of truth; the WS just carries log lines (mirrors the YOLO
  // trainer). Either failing is survivable.
  if (_ocrPoller) clearInterval(_ocrPoller);
  _ocrPoller = setInterval(async () => {
    try {
      const d = await API.get(`/api/ocr/status/${runId}`);
      _updateOcrMetrics(d.metrics || {}, d);
      loadOcrHistory(runId);          // redraw the loss curve as points arrive
      if (['done', 'failed', 'stopped', 'interrupted'].includes(d.status)) {
        clearInterval(_ocrPoller); _ocrPoller = null;
        if (_ocrWS) { _ocrWS.close(); _ocrWS = null; }
        setStatus('READY', 'ready');
        renderPage('train');
      }
    } catch (e) {}
  }, 2000);

  if (_ocrWS) _ocrWS.close();
  try {
    _ocrWS = new WebSocket(`ws://${window.location.host}/api/ocr/ws/${runId}`);
    _ocrWS.onmessage = (e) => {
      const d = JSON.parse(e.data);
      if (d.log_lines) _updateOcrLog(d.log_lines);
    };
    _ocrWS.onerror = () => { _ocrWS = null; };
  } catch (e) {}
}

function _updateOcrMetrics(m, d) {
  const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
  const bar = (id, frac) => { const el = document.getElementById(id); if (el) el.style.width = `${Math.max(0, Math.min(1, frac)) * 100}%`; };
  const acc = m.best_acc ?? m.acc ?? 0;
  const ned = m.norm_edit_dis ?? 0;
  set('ocr-m-acc', acc.toFixed(3)); bar('ocr-bar-acc', acc);
  set('ocr-m-ned', ned.toFixed(3)); bar('ocr-bar-ned', ned);
  set('ocr-m-epoch', `${m.epoch ?? d.current_epoch ?? 0} / ${m.epochs ?? d.total_epochs ?? '—'}`);
  set('ocr-m-loss', m.loss != null ? m.loss.toFixed(4) : '—');
  const fmt = (s) => s == null ? '—' : `${Math.floor(s/60)}m ${s%60}s`;
  set('ocr-m-time', `${fmt(m.elapsed)} / ${fmt(m.eta)}`);
}

function _updateOcrLog(lines) {
  const el = document.getElementById('ocr-log');
  if (!el) return;
  el.innerHTML = lines.map(l => `<div class="log-line">${_esc(l)}</div>`).join('');
  el.scrollTop = el.scrollHeight;
}

// ── Results ─────────────────────────────────────────────────────────────────
async function renderOcrResults(el) {
  const pid = State.activeProjectId;
  let runs = [];
  try { runs = await API.get(`/api/ocr/runs/${pid}`); } catch (e) {}
  const done = runs.filter(r => r.status === 'done');
  if (!done.length) {
    el.innerHTML = _ocrStub('Results', 'No finished runs yet.');
    return;
  }
  el.innerHTML = `
    <div class="card"><div class="card-body">
      <div class="form-group">
        <label class="form-label">Run</label>
        <select class="form-select" id="ocr-res-run" onchange="loadOcrResult()">
          ${done.map(r => `<option value="${r.id}">Run ${r.id} — ${r.run_name} — acc ${(r.best_acc||0).toFixed(3)} ${r.onnx_path?'(ONNX)':''}</option>`).join('')}
        </select>
      </div>
      <div id="ocr-res-body"></div>
    </div></div>
    <div class="section-gap"></div>
    ${_ocrChartCard('Training Curve')}`;
  loadOcrResult();
}

async function loadOcrResult() {
  const id = document.getElementById('ocr-res-run').value;
  const runs = await API.get(`/api/ocr/runs/${State.activeProjectId}`);
  const run = runs.find(r => String(r.id) === String(id));
  const body = document.getElementById('ocr-res-body');
  loadOcrHistory(id);   // rebuilt from train.log for a finished run
  body.innerHTML = `
    <div class="grid-4" style="gap:10px;margin-bottom:12px">
      ${_stat('Best Acc', (run.best_acc||0).toFixed(3))}
      ${_stat('Norm Edit', (run.best_norm_edit_dis||0).toFixed(3))}
      ${_stat('Epochs', `${run.current_epoch}/${run.epochs}`)}
      ${_stat('Height', run.rec_height)}
    </div>
    ${run.onnx_path ? `
      <button class="btn btn-secondary" onclick="evaluateOcr(${run.id})">
        Verify ONNX vs training accuracy
      </button>
      <div class="text-muted" style="font-size:11px;margin-top:6px">
        Re-scores the exported model over the val set. It should match the training
        accuracy — if it is near zero while training was high, the export is broken.
      </div>
      <div id="ocr-eval-out" style="margin-top:12px"></div>`
      : `<div class="text-muted" style="font-size:12px">Not exported yet — go to the Export page.</div>`}`;
}

async function evaluateOcr(runId) {
  const out = document.getElementById('ocr-eval-out');
  out.innerHTML = '<div class="text-muted" style="font-size:12px">Scoring val set…</div>';
  try {
    const r = await API.post(`/api/ocr/evaluate/${runId}`, {});
    const badge = r.consistent
      ? '<span class="tag green">consistent </span>'
      : '<span class="tag orange">ONNX disagrees with training — export may be broken</span>';
    out.innerHTML = `
      <div class="grid-4" style="gap:10px;margin-bottom:10px">
        ${_stat('ONNX Acc', r.onnx_acc.toFixed(3))}
        ${_stat('Train Acc', r.train_acc.toFixed(3))}
        ${_stat('Gap', r.gap.toFixed(3))}
        ${_stat('Samples', r.samples_total)}
      </div>
      <div style="margin-bottom:10px">${badge}</div>
      <table class="table"><thead><tr><th>Expected</th><th>Predicted</th><th>Conf</th></tr></thead>
        <tbody>${r.samples.slice(0, 20).map(s => `
          <tr style="${s.correct ? '' : 'background:rgba(239,68,68,0.08)'}">
            <td style="font-family:var(--font-mono)">${_esc(s.expected)}</td>
            <td style="font-family:var(--font-mono)">${_esc(s.predicted)}</td>
            <td>${s.confidence}</td>
          </tr>`).join('')}</tbody>
      </table>`;
  } catch (e) {
    out.innerHTML = `<div style="color:var(--error);font-size:12px">${_esc(e.message)}</div>`;
  }
}

// ── Export ──────────────────────────────────────────────────────────────────
async function renderOcrExport(el) {
  const pid = State.activeProjectId;
  let runs = [];
  try { runs = await API.get(`/api/ocr/runs/${pid}`); } catch (e) {}
  const exportable = runs.filter(r => ['done', 'stopped', 'interrupted'].includes(r.status));
  if (!exportable.length) {
    el.innerHTML = _ocrStub('Export', 'Train a model first.');
    return;
  }
  el.innerHTML = `
    <div class="card">
      <div class="card-header"><span class="card-title">Export to ONNX</span></div>
      <div class="card-body">
        <div class="text-muted" style="font-size:11px;margin-bottom:12px">
          Runs <code>export_model.py</code> then <code>paddle2onnx</code>, and writes a
          <code>.rec.json</code> sidecar with the charset + input height (without it the
          ONNX cannot be decoded).
        </div>
        <div class="form-group">
          <label class="form-label">Run</label>
          <select class="form-select" id="ocr-exp-run">
            ${exportable.map(r => `<option value="${r.id}">Run ${r.id} — ${r.run_name} — acc ${(r.best_acc||0).toFixed(3)}${r.onnx_path?' (already exported)':''}</option>`).join('')}
          </select>
        </div>
        <div class="form-group">
          <label class="form-label">ONNX Name (optional)</label>
          <input class="form-input" id="ocr-exp-name" placeholder="e.g. my_model">
        </div>
        <button class="btn btn-primary btn-full" onclick="runOcrExport()">Export</button>
        <div id="ocr-exp-out" style="margin-top:12px"></div>
        <div style="margin-top:14px;padding-top:12px;border-top:1px solid rgba(255,255,255,0.08)">
          <div class="text-muted" style="font-size:11px;margin-bottom:8px">
            Download the selected run's artifacts (export first for the model):
          </div>
          <div style="display:flex;gap:8px">
            <button class="btn btn-secondary" onclick="_ocrDownload('onnx')">↓ Model (.onnx)</button>
            <button class="btn btn-secondary" onclick="_ocrDownload('dict')">↓ dict.txt</button>
          </div>
        </div>
      </div>
    </div>`;
}

/** Fetch an artifact as a blob and save it, surfacing a clean alert on 404 instead of
 *  navigating the tab to a raw JSON error (what a plain <a download> would do). */
async function _ocrDownload(what) {
  const runId = document.getElementById('ocr-exp-run').value;
  if (!runId) return;
  try {
    const r = await fetch(`/api/ocr/download/${runId}/${what}`);
    if (!r.ok) {
      let msg = 'Download failed';
      try { msg = (await r.json()).detail || msg; } catch (e) {}
      return alert(msg);
    }
    const blob = await r.blob();
    const cd = r.headers.get('content-disposition') || '';
    const m = cd.match(/filename="?([^"]+)"?/);
    const name = m ? m[1] : (what === 'onnx' ? 'model.onnx' : 'dict.txt');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(a.href);
  } catch (e) {
    alert('Download failed: ' + e.message);
  }
}

async function runOcrExport() {
  const runId = document.getElementById('ocr-exp-run').value;
  const name = document.getElementById('ocr-exp-name').value.trim();
  const out = document.getElementById('ocr-exp-out');
  out.innerHTML = '<div class="text-muted" style="font-size:12px">Exporting… (this takes ~30s)</div>';
  setStatus('WORKING', 'training');
  try {
    await API.post(`/api/ocr/export/${runId}`, { opset: 14, use_gpu: true, custom_name: name });
    // Export runs in the background — poll status until it settles.
    const poll = setInterval(async () => {
      const d = await API.get(`/api/ocr/status/${runId}`);
      if (d.status !== 'exporting') {
        clearInterval(poll);
        setStatus('READY', 'ready');
        out.innerHTML = d.status === 'done'
          ? `<div class="tag green">Exported. See the Results page to verify.</div>`
          : `<div style="color:var(--error);font-size:12px">Export failed: ${_esc(d.error_message||'unknown')}</div>`;
      }
    }, 2000);
  } catch (e) {
    setStatus('READY', 'ready');
    out.innerHTML = `<div style="color:var(--error);font-size:12px">${_esc(e.message)}</div>`;
  }
}

// ── Inference ───────────────────────────────────────────────────────────────
// Skip-detection state. When on, the user draws boxes on the uploaded image and rec
// reads inside them — bypassing the stock detector, whose loose framing makes the
// fine-tuned rec model misread on small single-pattern datasets (see ocr_infer docs).
let _ocrInfFile = null;        // the chosen File
let _ocrInfImg = null;         // decoded Image, for canvas draw
let _ocrInfBoxes = [];         // drawn boxes, [x0,y0,x1,y1] in IMAGE pixels
let _ocrInfScale = 1;          // canvas px per image px
let _ocrInfDrag = null;        // {x0,y0,x1,y1} in canvas px while dragging

async function renderOcrInference(el) {
  const pid = State.activeProjectId;
  let runs = [];
  try { runs = await API.get(`/api/ocr/runs/${pid}`); } catch (e) {}
  const usable = runs.filter(r => r.onnx_path);
  if (!usable.length) {
    el.innerHTML = _ocrStub('Inference', 'Export a model to ONNX first.');
    return;
  }
  const detRuns = usable.filter(r => (r.kind || 'rec') === 'det');   // exported det models
  _ocrInfFile = null; _ocrInfImg = null; _ocrInfBoxes = []; _ocrInfDrag = null;
  el.innerHTML = `
    <div class="card">
      <div class="card-header"><span class="card-title">Test Model</span></div>
      <div class="card-body">
        <div id="ocr-inf-hint" class="text-muted" style="font-size:11px;margin-bottom:10px">
          Stock detector finds the text regions; your fine-tuned model reads them.
        </div>
        <div class="form-group">
          <label class="form-label">Model</label>
          <select class="form-select" id="ocr-inf-run" onchange="_ocrInfRunChanged()">
            ${usable.map(r => {
              const det = (r.kind || 'rec') === 'det';
              return `<option value="${r.id}" data-kind="${det ? 'det' : 'rec'}">Run ${r.id} — ${r.run_name} — ${det ? 'det' : 'rec'} ${(r.best_acc||0).toFixed(3)}</option>`;
            }).join('')}
          </select>
        </div>
        <div class="form-group" id="ocr-inf-detrow">
          <label class="form-label">Detector</label>
          <select class="form-select" id="ocr-inf-det">
            <option value="-1">Auto — your trained detector if any, else stock</option>
            <option value="0">Stock detector</option>
            ${detRuns.map(r => `<option value="${r.id}">Run ${r.id} — ${r.run_name} (trained det)</option>`).join('')}
          </select>
        </div>
        <label id="ocr-inf-skiprow" style="display:flex;align-items:center;gap:8px;font-size:12px;cursor:pointer;margin-bottom:10px">
          <input type="checkbox" id="ocr-inf-skip" onchange="_ocrInfToggleSkip()">
          Skip detection — draw the boxes myself
          <span class="text-muted" style="font-size:10px">(use when the detector misframes small/faint text)</span>
        </label>
        <div class="form-group">
          <label class="form-label">Image</label>
          <input class="form-input" type="file" id="ocr-inf-file" accept="image/*" onchange="_ocrInfFileChosen()">
        </div>
        <div id="ocr-inf-draw" style="display:none;margin-bottom:12px">
          <div class="text-muted" style="font-size:11px;margin-bottom:6px">
            Drag to draw a box around each text line. <span id="ocr-inf-boxcount">0 boxes</span>
            <button class="btn btn-secondary" style="padding:1px 8px;font-size:11px;margin-left:8px"
                    onclick="_ocrInfClearBoxes()">Clear</button>
          </div>
          <canvas id="ocr-inf-canvas" style="max-width:100%;border-radius:6px;cursor:crosshair;touch-action:none"></canvas>
        </div>
        <button class="btn btn-primary btn-full" id="ocr-inf-btn" onclick="runOcrInfer()">Read</button>
        <div id="ocr-inf-out" style="margin-top:14px"></div>
      </div>
    </div>`;
  _ocrInfRunChanged();      // set the panel to match the first run's kind
}

/** A det run reads no text: hide the skip-detection row, relabel the button, and swap the
 *  hint. rec keeps the full read flow. Called on load and whenever the model changes. */
function _ocrInfRunChanged() {
  const sel = document.getElementById('ocr-inf-run');
  if (!sel) return;
  const opt = sel.options[sel.selectedIndex];
  const isDet = opt && opt.dataset.kind === 'det';
  const skipRow = document.getElementById('ocr-inf-skiprow');
  const detRow = document.getElementById('ocr-inf-detrow');
  const btn = document.getElementById('ocr-inf-btn');
  const hint = document.getElementById('ocr-inf-hint');
  const skipOn = document.getElementById('ocr-inf-skip')?.checked;
  if (skipRow) skipRow.style.display = isDet ? 'none' : 'flex';
  // The detector picker is for the rec pipeline only (det + rec together); a det-only run
  // IS the detector, and skip-detection bypasses it.
  if (detRow) detRow.style.display = (isDet || skipOn) ? 'none' : 'block';
  if (btn) btn.textContent = isDet ? 'Detect Boxes' : 'Read';
  if (hint) hint.textContent = isDet
    ? 'Runs your trained detector and draws the boxes it finds — no text is read.'
    : 'Detector finds the text regions; your fine-tuned rec model reads them.';
  if (isDet) {                        // det never uses the draw-your-own-boxes path
    const skip = document.getElementById('ocr-inf-skip');
    if (skip && skip.checked) { skip.checked = false; _ocrInfToggleSkip(); }
  }
}

function _ocrInfToggleSkip() {
  const on = document.getElementById('ocr-inf-skip').checked;
  document.getElementById('ocr-inf-draw').style.display = on && _ocrInfImg ? 'block' : 'none';
  // Drawing your own boxes bypasses detection entirely — hide the detector picker then.
  const detRow = document.getElementById('ocr-inf-detrow');
  if (detRow) detRow.style.display = on ? 'none' : 'block';
  if (on && _ocrInfImg) _ocrInfSetupCanvas();
}

function _ocrInfFileChosen() {
  _ocrInfFile = document.getElementById('ocr-inf-file').files[0] || null;
  _ocrInfBoxes = [];
  if (!_ocrInfFile) { _ocrInfImg = null; _ocrInfToggleSkip(); return; }
  const img = new Image();
  img.onload = () => { _ocrInfImg = img; _ocrInfToggleSkip(); };
  img.src = URL.createObjectURL(_ocrInfFile);
}

function _ocrInfSetupCanvas() {
  const cv = document.getElementById('ocr-inf-canvas');
  if (!cv || !_ocrInfImg) return;
  const dispW = Math.min(_ocrInfImg.naturalWidth, 560);
  _ocrInfScale = dispW / _ocrInfImg.naturalWidth;
  cv.width = Math.round(_ocrInfImg.naturalWidth * _ocrInfScale);
  cv.height = Math.round(_ocrInfImg.naturalHeight * _ocrInfScale);
  cv.onmousedown = _ocrInfDown;
  cv.onmousemove = _ocrInfMove;
  cv.onmouseup = _ocrInfUp;
  cv.onmouseleave = _ocrInfUp;
  _ocrInfDrawCanvas();
}

const _ocrInfEvXY = (e) => {
  const cv = document.getElementById('ocr-inf-canvas');
  const r = cv.getBoundingClientRect();
  // getBoundingClientRect is the CSS size, which max-width may have shrunk below the
  // canvas's pixel size — rescale so a click maps to the right pixel either way.
  return [(e.clientX - r.left) * (cv.width / r.width),
          (e.clientY - r.top) * (cv.height / r.height)];
};

function _ocrInfDown(e) {
  const [x, y] = _ocrInfEvXY(e);
  _ocrInfDrag = { x0: x, y0: y, x1: x, y1: y };
}
function _ocrInfMove(e) {
  if (!_ocrInfDrag) return;
  const [x, y] = _ocrInfEvXY(e);
  _ocrInfDrag.x1 = x; _ocrInfDrag.y1 = y;
  _ocrInfDrawCanvas();
}
function _ocrInfUp() {
  if (!_ocrInfDrag) return;
  const d = _ocrInfDrag; _ocrInfDrag = null;
  const x0 = Math.min(d.x0, d.x1), y0 = Math.min(d.y0, d.y1);
  const x1 = Math.max(d.x0, d.x1), y1 = Math.max(d.y0, d.y1);
  if (x1 - x0 > 6 && y1 - y0 > 6) {   // ignore stray clicks
    _ocrInfBoxes.push([x0 / _ocrInfScale, y0 / _ocrInfScale,
                       x1 / _ocrInfScale, y1 / _ocrInfScale]);
  }
  _ocrInfDrawCanvas();
}
function _ocrInfClearBoxes() { _ocrInfBoxes = []; _ocrInfDrawCanvas(); }

function _ocrInfDrawCanvas() {
  const cv = document.getElementById('ocr-inf-canvas');
  if (!cv || !_ocrInfImg) return;
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(_ocrInfImg, 0, 0, cv.width, cv.height);
  ctx.lineWidth = 2;
  ctx.strokeStyle = '#00dca0';
  ctx.font = '13px sans-serif';
  ctx.fillStyle = '#00dca0';
  _ocrInfBoxes.forEach((b, i) => {
    const [x0, y0, x1, y1] = b.map(v => v * _ocrInfScale);
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    ctx.fillText(String(i + 1), x0 + 2, y0 + 14);
  });
  if (_ocrInfDrag) {
    const d = _ocrInfDrag;
    ctx.strokeStyle = '#38bdf8';
    ctx.strokeRect(Math.min(d.x0, d.x1), Math.min(d.y0, d.y1),
                   Math.abs(d.x1 - d.x0), Math.abs(d.y1 - d.y0));
  }
  const c = document.getElementById('ocr-inf-boxcount');
  if (c) c.textContent = `${_ocrInfBoxes.length} box${_ocrInfBoxes.length === 1 ? '' : 'es'}`;
}

async function runOcrInfer() {
  const sel = document.getElementById('ocr-inf-run');
  const runId = sel.value;
  const isDet = sel.options[sel.selectedIndex]?.dataset.kind === 'det';
  const skip = document.getElementById('ocr-inf-skip')?.checked;
  const file = document.getElementById('ocr-inf-file').files[0];
  if (!file) return alert('Choose an image first');
  const out = document.getElementById('ocr-inf-out');
  out.innerHTML = `<div class="text-muted" style="font-size:12px">${isDet ? 'Detecting…' : 'Reading…'}</div>`;
  try {
    const fd = new FormData();
    fd.append('file', file);
    let url;
    if (isDet) {
      // Detection-only: run the trained det model, show the boxes it finds (no reading).
      url = `/api/ocr/predict-det/${runId}`;
    } else if (skip) {
      if (!_ocrInfBoxes.length) { out.innerHTML = ''; return alert('Draw at least one box first'); }
      // Send each rectangle as a 4-point quad (TL, TR, BR, BL) in image pixels.
      const quads = _ocrInfBoxes.map(([x0, y0, x1, y1]) =>
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]);
      fd.append('boxes', JSON.stringify(quads));
      url = `/api/ocr/predict-boxes/${runId}?min_score=0.3`;
    } else {
      // rec pipeline: det + rec together, with the chosen detector (-1 auto, 0 stock, N run).
      const detId = document.getElementById('ocr-inf-det')?.value ?? '-1';
      url = `/api/ocr/predict/${runId}?min_score=0.3&det_run_id=${detId}`;
    }
    const r = await API.postForm(url, fd);
    const overlay = r.overlay_b64
      ? `<img src="data:image/jpeg;base64,${r.overlay_b64}" style="max-width:100%;border-radius:6px;margin-bottom:12px">` : '';
    if (isDet) {
      out.innerHTML = `
        <div style="margin-bottom:10px">${r.count} box${r.count === 1 ? '' : 'es'} detected — <span class="text-muted">${_esc(r.engine)}</span></div>
        ${overlay}`;
    } else {
      out.innerHTML = `
        <div style="margin-bottom:10px">${r.count} region(s) — <span class="text-muted">${_esc(r.engine)}</span></div>
        ${overlay}
        <table class="table"><thead><tr><th>#</th><th>Text</th><th>Score</th></tr></thead>
          <tbody>${r.boxes.map((b, i) => `
            <tr><td>${i+1}</td>
              <td style="font-family:var(--font-mono)">${_esc(b.text)}</td>
              <td>${b.score}</td></tr>`).join('')}</tbody>
        </table>`;
    }
  } catch (e) {
    out.innerHTML = `<div style="color:var(--error);font-size:12px">${_esc(e.message)}</div>`;
  }
}

// ── Shared ──────────────────────────────────────────────────────────────────
function _ocrStub(title, msg) {
  return `
    <div class="card">
      <div class="card-header"><span class="card-title">OCR — ${title}</span></div>
      <div class="card-body">
        <div class="empty-state">${msg}</div>
      </div>
    </div>`;
}

/** Banner shown when OCR training/export is unavailable because the paddle sidecar
 *  is missing. Everything else (labeling, auto-label, convert) still works, so this
 *  informs rather than blocks. */
function ocrRuntimeBanner(status) {
  if (status?.can_train) return '';
  return `
    <div class="card" style="border-color:var(--warn,#f59e0b)">
      <div class="card-body" style="font-size:12px">
        <strong>PaddleOCR runtime not found.</strong>
        Labeling, auto-label and dataset conversion work; training and export need the
        sidecar interpreter.
        <div class="text-muted" style="margin-top:6px">
          Expected at <code>.venv-paddle</code> (source) or <code>paddle_runtime/</code>
          (frozen build). Create it with:
          <code>python -m venv .venv-paddle</code> then
          <code>.venv-paddle\\Scripts\\pip install -r requirements-paddle.txt</code>
        </div>
      </div>
    </div>`;
}
