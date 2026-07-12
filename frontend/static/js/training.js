/**
 * Training JS — Train page, results page, WebSocket live monitor
 */

let _trainingWS = null;
let _trainingPoller = null;   // setInterval handle for REST polling
let _currentRunId = null;

// ── Train Page ─────────────────────────────────────────────────────────────
async function renderTrain(el) {
  if (!State.activeProjectId) {
    el.innerHTML = '<div class="empty-state"><div class="empty-icon">🚀</div><p>Select a project first</p></div>';
    return;
  }

  // Check for active runs
  let runs = [];
  try { runs = await API.get(`/api/training/runs/${State.activeProjectId}`); } catch (e) { }
  window._projectRuns = runs;
  const activeRun = runs.find(r => r.status === 'running');

  el.innerHTML = `
    <div class="grid-2 section-gap">
      <!-- Config -->
      <div class="card">
        <div class="card-header">
          <div class="card-title">Training Configuration</div>
        </div>
        <div class="card-body">
          <div class="config-grid">
            <!-- Mode toggle -->
            <div class="form-group" style="grid-column:1/-1">
              <label class="form-label">Training Mode</label>
              <select class="form-select" id="cfg-task-mode" onchange="setTrainMode(this.value)">
                <option value="detect">Object Detection — bounding boxes</option>
                <option value="segment">Instance Segmentation — pixel masks</option>
              </select>
            </div>
            <div class="form-group">
              <label class="form-label">Model</label>
              <select class="form-select" id="cfg-model" onchange="onModelSelectChange(this.value)"></select>
            </div>
            <!-- Custom model upload zone (shown when custom selected) -->
            <div class="form-group" style="grid-column:1/-1;display:none" id="custom-model-group">
              <label class="form-label">Upload Custom Model (.pt)</label>
              <div id="custom-model-drop"
                style="border:2px dashed rgba(255,255,255,0.15);border-radius:10px;padding:18px;text-align:center;cursor:pointer;transition:border-color .2s"
                onclick="document.getElementById('custom-model-file').click()"
                ondragover="event.preventDefault();this.style.borderColor='var(--accent)'"
                ondragleave="this.style.borderColor='rgba(255,255,255,0.15)'"
                ondrop="handleCustomModelDrop(event)">
                <div style="font-size:22px;margin-bottom:6px">📦</div>
                <div style="font-size:13px;color:var(--text-muted)">Click or drag a <code>.pt</code> file here</div>
                <div id="custom-model-status" style="margin-top:8px;font-size:12px"></div>
              </div>
              <input type="file" id="custom-model-file" accept=".pt" style="display:none" onchange="uploadCustomModel(this.files[0])">
            </div>
            <div class="form-group">
              <label class="form-label">Device</label>
              <select class="form-select" id="cfg-device">
                <option value="auto">Auto</option>
                <option value="cpu">CPU only</option>
                <option value="0">GPU 0</option>
              </select>
              <div id="gpu-info-badge" style="margin-top:6px;font-size:11px">Loading GPU info...</div>
            </div>
            <div class="form-group">
              <label class="form-label">Epochs</label>
              <input class="form-input" id="cfg-epochs" type="number" value="100" min="1">
            </div>
            <div class="form-group">
              <label class="form-label">Batch Size</label>
              <input class="form-input" id="cfg-batch" type="number" value="16" min="1">
            </div>
            <div class="form-group">
              <label class="form-label">Image Size</label>
              <select class="form-select" id="cfg-imgsz">
                <option value="416">416</option>
                <option value="640" selected>640</option>
                <option value="1280">1280</option>
              </select>
            </div>
            <div class="form-group">
              <label class="form-label">Learning Rate</label>
              <input class="form-input" id="cfg-lr0" type="number" value="0.01" step="0.001">
            </div>
            <div class="form-group">
              <label class="form-label">Early Stop Patience</label>
              <input class="form-input" id="cfg-patience" type="number" value="50" min="0">
            </div>
          </div>

          <!-- ── Advanced Parameters ─────────────────────────────────── -->
          <div style="margin-top:16px;border-top:1px solid rgba(255,255,255,0.08);padding-top:12px">
            <button type="button" id="adv-toggle-btn"
              onclick="toggleAdvancedParams()"
              style="width:100%;display:flex;align-items:center;justify-content:space-between;background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);border-radius:8px;padding:8px 14px;cursor:pointer;color:var(--text-primary);font-family:inherit;font-size:12px;font-weight:600;letter-spacing:0.5px">
              <span>⚙️ Advanced Parameters</span>
              <span id="adv-arrow" style="font-size:10px;opacity:0.55;transition:transform .2s">▼ EXPAND</span>
            </button>
          </div>

          <div id="adv-params" style="display:none;margin-top:10px">
            <div class="config-grid">

              <!-- Optimization group label -->
              <div class="form-group" style="grid-column:1/-1;margin-bottom:0">
                <div style="font-size:10px;text-transform:uppercase;letter-spacing:1.2px;color:var(--text-muted);padding-bottom:6px;border-bottom:1px solid rgba(255,255,255,0.06)">Optimization</div>
              </div>

              <div class="form-group">
                <label class="form-label">Optimizer <span style="color:var(--text-muted);font-size:10px">default: auto</span></label>
                <select class="form-select" id="cfg-optimizer">
                  <option value="auto" selected>Auto</option>
                  <option value="SGD">SGD</option>
                  <option value="Adam">Adam</option>
                  <option value="AdamW">AdamW</option>
                  <option value="RMSProp">RMSProp</option>
                </select>
              </div>
              <div class="form-group">
                <label class="form-label">Momentum <span style="color:var(--text-muted);font-size:10px">default: 0.937</span></label>
                <input class="form-input" id="cfg-momentum" type="number" value="0.937" step="0.001" min="0" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">Weight Decay <span style="color:var(--text-muted);font-size:10px">default: 0.0005</span></label>
                <input class="form-input" id="cfg-weight-decay" type="number" value="0.0005" step="0.0001" min="0">
              </div>
              <div class="form-group">
                <label class="form-label">Final LR Factor <span style="color:var(--text-muted);font-size:10px">lrf default: 0.01</span></label>
                <input class="form-input" id="cfg-lrf" type="number" value="0.01" step="0.001" min="0.0001" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">Warmup Epochs <span style="color:var(--text-muted);font-size:10px">default: 3</span></label>
                <input class="form-input" id="cfg-warmup-epochs" type="number" value="3" step="0.5" min="0">
              </div>
              <div class="form-group">
                <label class="form-label">Close Mosaic (epochs) <span style="color:var(--text-muted);font-size:10px">default: 10</span></label>
                <input class="form-input" id="cfg-close-mosaic" type="number" value="10" min="0">
              </div>
              <div class="form-group">
                <label class="form-label">IOU Threshold <span style="color:var(--text-muted);font-size:10px">default: 0.7</span></label>
                <input class="form-input" id="cfg-iou" type="number" value="0.7" step="0.05" min="0" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">Label Smoothing <span style="color:var(--text-muted);font-size:10px">default: 0.0</span></label>
                <input class="form-input" id="cfg-label-smoothing" type="number" value="0.0" step="0.01" min="0" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">Dropout <span style="color:var(--text-muted);font-size:10px">default: 0.0</span></label>
                <input class="form-input" id="cfg-dropout" type="number" value="0.0" step="0.05" min="0" max="1">
              </div>
              <div class="form-group" style="grid-column:1/-1">
                <label class="form-label">Class Weights <span style="color:var(--text-muted);font-size:10px">comma-separated per class, e.g. 1.0,2.0,1.5 — leave blank for equal weights</span></label>
                <input class="form-input" id="cfg-class-weights" type="text" placeholder="e.g. 1.0, 2.0, 1.5  (one value per class)">
              </div>

              <!-- Augmentation group label -->
              <div class="form-group" style="grid-column:1/-1;margin-bottom:0">
                <div style="font-size:10px;text-transform:uppercase;letter-spacing:1.2px;color:var(--text-muted);padding-bottom:6px;border-bottom:1px solid rgba(255,255,255,0.06)">Augmentation</div>
              </div>

              <div class="form-group">
                <label class="form-label">Augmentation <span style="color:var(--text-muted);font-size:10px">default: on</span></label>
                <select class="form-select" id="cfg-augment">
                  <option value="true" selected>Enabled</option>
                  <option value="false">Disabled</option>
                </select>
              </div>
              <div class="form-group">
                <label class="form-label">Mosaic <span style="color:var(--text-muted);font-size:10px">prob, default: 1.0</span></label>
                <input class="form-input" id="cfg-mosaic" type="number" value="1.0" step="0.1" min="0" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">Mixup <span style="color:var(--text-muted);font-size:10px">prob, default: 0.0</span></label>
                <input class="form-input" id="cfg-mixup" type="number" value="0.0" step="0.1" min="0" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">Copy-Paste <span style="color:var(--text-muted);font-size:10px">prob, default: 0.0</span></label>
                <input class="form-input" id="cfg-copy-paste" type="number" value="0.0" step="0.1" min="0" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">Flip LR <span style="color:var(--text-muted);font-size:10px">prob, default: 0.5</span></label>
                <input class="form-input" id="cfg-fliplr" type="number" value="0.5" step="0.1" min="0" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">Flip UD <span style="color:var(--text-muted);font-size:10px">prob, default: 0.0</span></label>
                <input class="form-input" id="cfg-flipud" type="number" value="0.0" step="0.1" min="0" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">HSV Hue <span style="color:var(--text-muted);font-size:10px">default: 0.015</span></label>
                <input class="form-input" id="cfg-hsv-h" type="number" value="0.015" step="0.005" min="0" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">HSV Saturation <span style="color:var(--text-muted);font-size:10px">default: 0.7</span></label>
                <input class="form-input" id="cfg-hsv-s" type="number" value="0.7" step="0.05" min="0" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">HSV Value <span style="color:var(--text-muted);font-size:10px">default: 0.4</span></label>
                <input class="form-input" id="cfg-hsv-v" type="number" value="0.4" step="0.05" min="0" max="1">
              </div>

              <!-- Data group label -->
              <div class="form-group" style="grid-column:1/-1;margin-bottom:0">
                <div style="font-size:10px;text-transform:uppercase;letter-spacing:1.2px;color:var(--text-muted);padding-bottom:6px;border-bottom:1px solid rgba(255,255,255,0.06)">Data</div>
              </div>

              <div class="form-group">
                <label class="form-label">Cache <span style="color:var(--text-muted);font-size:10px">default: disabled</span></label>
                <select class="form-select" id="cfg-cache">
                  <option value="false" selected>Disabled</option>
                  <option value="disk">Disk cache</option>
                  <option value="ram">RAM cache</option>
                </select>
              </div>
            </div>

            <div style="margin-top:10px">
              <button type="button" class="btn btn-secondary btn-sm" onclick="resetAdvancedParams()" style="font-size:11px;opacity:0.8">↺ Reset to Defaults</button>
            </div>
          </div>

          <div class="flex gap-8 mt-12">
            <button class="btn btn-primary" id="start-btn" onclick="startTraining()" ${activeRun ? 'disabled' : ''}>
              🚀 ${activeRun ? 'Training Running...' : 'Start Training'}
            </button>
            ${activeRun ? `<button class="btn btn-danger" onclick="stopTraining(${activeRun.id})">⏹ Stop</button>` : ''}
          </div>
        </div>
      </div>

      <!-- Live Metrics -->
      <div class="card">
        <div class="card-header">
          <div class="card-title">Live Metrics</div>
          <span class="tag ${activeRun ? 'purple' : 'muted'}" id="run-status">
            ${activeRun ? '⚡ RUNNING' : 'IDLE'}
          </span>
        </div>
        <div class="card-body">
          <div id="metrics-container">
            <div class="metric-bar">
              <div class="metric-bar-header">
                <span class="metric-bar-label">mAP@0.5</span>
                <span class="metric-bar-value good" id="metric-map50">—</span>
              </div>
              <div class="progress-track"><div class="progress-fill green" id="bar-map50" style="width:0%"></div></div>
            </div>
            <div class="metric-bar">
              <div class="metric-bar-header">
                <span class="metric-bar-label">Precision</span>
                <span class="metric-bar-value good" id="metric-precision">—</span>
              </div>
              <div class="progress-track"><div class="progress-fill purple" id="bar-precision" style="width:0%"></div></div>
            </div>
            <div class="metric-bar">
              <div class="metric-bar-header">
                <span class="metric-bar-label">Recall</span>
                <span class="metric-bar-value med" id="metric-recall">—</span>
              </div>
              <div class="progress-track"><div class="progress-fill orange" id="bar-recall" style="width:0%"></div></div>
            </div>
            <div class="metric-bar">
              <div class="metric-bar-header">
                <span class="metric-bar-label">Epoch</span>
                <span class="metric-bar-value good" id="metric-epoch">—</span>
              </div>
              <div class="progress-track"><div class="progress-fill green" id="bar-epoch" style="width:0%"></div></div>
            </div>
            <div class="metric-bar" style="margin-top:12px;border-top:1px solid rgba(255,255,255,0.06);padding-top:12px">
              <div class="metric-bar-header">
                <span class="metric-bar-label">⏱ Elapsed</span>
                <span class="metric-bar-value" id="metric-elapsed" style="color:var(--text-muted)">—</span>
              </div>
            </div>
            <div class="metric-bar">
              <div class="metric-bar-header">
                <span class="metric-bar-label">⏳ ETA</span>
                <span class="metric-bar-value" id="metric-eta" style="color:var(--accent)">—</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- Training Log -->
    <div class="card section-gap">
      <div class="card-header">
        <div class="card-title">Training Log</div>
        <button class="btn btn-secondary btn-sm" onclick="document.getElementById('training-log').scrollTop=9999">↓ Bottom</button>
      </div>
      <div class="card-body" style="padding:0">
        <div class="training-log" id="training-log">
          <div class="log-line dim">Waiting for training to start...</div>
        </div>
      </div>
    </div>

    <!-- Previous Runs -->
    <div class="card">
      <div class="card-header"><div class="card-title">Training History</div></div>
      <div class="card-body" style="padding:0">
        <table class="table">
          <thead><tr><th>#</th><th>Model</th><th>Epochs</th><th>Best mAP</th><th>Status</th><th></th></tr></thead>
          <tbody>
            ${runs.length === 0
      ? '<tr><td colspan="6" class="text-center text-muted" style="padding:20px">No training runs yet</td></tr>'
      : runs.map(r => `
                <tr>
                  <td class="text-muted">${r.id}</td>
                  <td>${r.model_variant}</td>
                  <td>${r.current_epoch}/${r.epochs}</td>
                  <td style="color:var(--accent);font-family:monospace">${r.best_map.toFixed(3)}</td>
                  <td><span class="tag ${runStatusTag(r.status)}">${r.status}</span></td>
                  <td>${r.status !== 'running' ? `<button class="btn btn-danger btn-sm" onclick="deleteRun(${r.id})">Delete</button>` : ''}</td>
                </tr>`).join('')}
          </tbody>
        </table>
      </div>
    </div>`;

  // If there's an active run, connect WebSocket
  if (activeRun) {
    connectTrainingWS(activeRun.id);
  }
  // Initialize model list for default mode
  setTrainMode('detect');
  // Load GPU info
  loadGpuInfo();
}

function runStatusTag(s) {
  return { running: 'purple', stopping: 'muted', done: 'green', failed: 'error', stopped: 'muted', interrupted: 'error', pending: 'muted' }[s] || 'muted';
}

async function startTraining() {
  if (!State.activeProjectId) return alert('Select a project first');
  const modelVal = document.getElementById('cfg-model')?.value;
  if (modelVal === '__custom__' && !window._customModelPath) {
    return alert('Please upload a custom .pt model file before starting training.');
  }
  try {
    setStatus('TRAINING', 'training');
    const config = getTrainingConfig();
    const run = await API.post('/api/training/start', config);
    _currentRunId = run.id;
    alert(`Training started! Run ID: ${run.id}`);
    renderPage('train');
  } catch (e) {
    setStatus('READY', 'ready');
    alert('Error starting training: ' + e.message);
  }
}

async function stopTraining(runId) {
  if (!confirm('Stop training? Training will abort at the next batch boundary.')) return;

  // Give immediate visual feedback — disable button and show stopping state
  const btn = document.querySelector(`button[onclick="stopTraining(${runId})"]`);
  if (btn) { btn.disabled = true; btn.textContent = '⏳ Stopping...'; }
  const statusEl = document.getElementById('run-status');
  if (statusEl) { statusEl.textContent = '⏳ STOPPING'; statusEl.className = 'tag muted'; }

  try {
    await API.post(`/api/training/stop/${runId}`);
  } catch (e) {
    alert('Failed to send stop signal: ' + e.message);
    if (btn) { btn.disabled = false; btn.textContent = '⏹ Stop'; }
    return;
  }

  // Keep the poller running — it will detect status="stopped" when the
  // training thread actually exits and _run_and_finalise updates the DB.
  // Update poller to also watch for "stopping" state.
  setStatus('STOPPING', 'training');
}

async function deleteRun(runId) {
  if (!confirm(`Delete training run #${runId}? This cannot be undone.`)) return;
  try {
    await API.delete(`/api/training/runs/${runId}`);
    await renderTrain(document.getElementById('main-content'));
  } catch (e) {
    alert('Error deleting run: ' + e.message);
  }
}

function connectTrainingWS(runId) {
  // ── 1. REST polling (primary – always reliable) ──────────────────────────
  if (_trainingPoller) clearInterval(_trainingPoller);
  _trainingPoller = setInterval(async () => {
    try {
      const data = await API.get(`/api/training/status/${runId}`);
      // data = { id, status, current_epoch, total_epochs, best_map, metrics }
      if (data.metrics && Object.keys(data.metrics).length > 0) {
        updateMetrics(data.metrics);
      } else if (typeof data.current_epoch === 'number' && data.current_epoch > 0) {
        // Fallback: build fake metrics from top-level fields
        updateMetrics({
          epoch: data.current_epoch,
          epochs: data.total_epochs || 100,
          map50: data.best_map || 0,
          precision: 0, recall: 0,
        });
      }
      updateRunStatus(data.status);
      if (['done', 'failed', 'stopped'].includes(data.status)) {
        clearInterval(_trainingPoller);
        _trainingPoller = null;
        setStatus('READY', 'ready');
        // Re-render to clean up stop button and show final state
        renderPage('train');
      }
    } catch (e) { /* server might be restarting */ }
  }, 2000);

  // ── 2. WebSocket (for live log lines) ────────────────────────────────────
  if (_trainingWS) _trainingWS.close();
  try {
    const wsScheme = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const wsUrl = `${wsScheme}://${window.location.host}/api/training/ws/${runId}`;
    _trainingWS = new WebSocket(wsUrl);
    _trainingWS.onmessage = (e) => {
      const data = JSON.parse(e.data);
      if (data.log_lines) updateLog(data.log_lines);
      // Also update metrics from WS if richer than REST
      if (data.metrics && typeof data.metrics.epoch === 'number') {
        updateMetrics(data.metrics);
      }
    };
    _trainingWS.onerror = () => { _trainingWS = null; }; // polling will carry on
  } catch (e) { /* WS not critical */ }
}


function updateMetrics(m) {
  // Guard: need an epoch value (number), even if map50=0 at start
  if (!m || typeof m.epoch !== 'number') return;
  const pct = (v) => Math.min(100, Math.round((v || 0) * 100));

  const set = (id, barId, val, isPercent = true) => {
    const el = document.getElementById(id);
    const bar = document.getElementById(barId);
    if (el) el.textContent = isPercent ? `${pct(val)}%` : String(val ?? '—');
    if (bar) bar.style.width = (isPercent ? pct(val) : Math.round((val / m.epochs) * 100)) + '%';
  };

  set('metric-map50', 'bar-map50', m.map50 ?? 0);
  set('metric-precision', 'bar-precision', m.precision ?? 0);
  set('metric-recall', 'bar-recall', m.recall ?? 0);

  const epochEl = document.getElementById('metric-epoch');
  const epochBar = document.getElementById('bar-epoch');
  if (epochEl) epochEl.textContent = `${m.epoch} / ${m.epochs}`;
  if (epochBar) epochBar.style.width = Math.round(m.epoch / m.epochs * 100) + '%';

  // ETA & elapsed
  const etaEl = document.getElementById('metric-eta');
  const elapsedEl = document.getElementById('metric-elapsed');
  if (etaEl) etaEl.textContent = m.eta || '—';
  if (elapsedEl) elapsedEl.textContent = m.elapsed || '—';
}

function updateLog(lines) {
  const log = document.getElementById('training-log');
  if (!log || !lines) return;
  log.innerHTML = lines.map(l => {
    const cls = l.includes('✅') || l.includes('best') ? 'success'
      : l.includes('❌') ? 'error-line'
        : l.includes('Epoch') ? ''
          : 'dim';
    return `<div class="log-line ${cls}">${escapeHtml(l)}</div>`;
  }).join('');
  log.scrollTop = log.scrollHeight;
}

function updateRunStatus(status) {
  const el = document.getElementById('run-status');
  if (!el) return;
  const labels = { running: '⚡ RUNNING', stopping: '⏳ STOPPING...', done: '✅ DONE', failed: '❌ FAILED', stopped: '⏹ STOPPED' };
  el.textContent = labels[status] || status.toUpperCase();
}

function escapeHtml(str) {
  return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

// ── Custom model upload ────────────────────────────────────────────────
function onModelSelectChange(val) {
  const group = document.getElementById('custom-model-group');
  if (group) group.style.display = val === '__custom__' ? 'block' : 'none';
  if (val !== '__custom__') {
    window._customModelPath = null;
    const status = document.getElementById('custom-model-status');
    if (status) status.innerHTML = '';
  }

  // Auto-fill parameters from a previous run
  const match = val.match(/^__run_(\d+)__$/);
  if (!match) return;
  const runId = parseInt(match[1]);
  const run = (window._projectRuns || []).find(r => r.id === runId);
  if (!run || !run.config_json) return;

  let cfg;
  try { cfg = JSON.parse(run.config_json); } catch (e) { return; }

  const set = (id, v) => { const el = document.getElementById(id); if (el && v != null) el.value = v; };
  set('cfg-epochs',   cfg.epochs);
  set('cfg-batch',    cfg.batch_size);
  set('cfg-lr0',      cfg.lr0);
  set('cfg-patience', cfg.patience);

  const imgsz = document.getElementById('cfg-imgsz');
  if (imgsz && cfg.imgsz && [...imgsz.options].find(o => o.value == cfg.imgsz))
    imgsz.value = cfg.imgsz;

  const device = document.getElementById('cfg-device');
  if (device && cfg.device && [...device.options].find(o => o.value === cfg.device))
    device.value = cfg.device;
}

function handleCustomModelDrop(event) {
  event.preventDefault();
  const drop = document.getElementById('custom-model-drop');
  if (drop) drop.style.borderColor = 'rgba(255,255,255,0.15)';
  const file = event.dataTransfer?.files?.[0];
  if (file) uploadCustomModel(file);
}

async function uploadCustomModel(file) {
  if (!file || !file.name.endsWith('.pt')) {
    alert('Please select a .pt model file');
    return;
  }
  const status = document.getElementById('custom-model-status');
  const drop = document.getElementById('custom-model-drop');
  if (status) status.innerHTML = `<span style="color:var(--text-muted)"><span style="display:inline-block;width:12px;height:12px;border:2px solid var(--accent);border-top-color:transparent;border-radius:50%;animation:spin .8s linear infinite;margin-right:6px;vertical-align:middle"></span>Uploading ${file.name}...</span>`;

  const formData = new FormData();
  formData.append('file', file);

  try {
    const resp = await fetch('/api/training/upload-model', { method: 'POST', body: formData });
    if (!resp.ok) {
      const err = await resp.json();
      throw new Error(err.detail || resp.statusText);
    }
    const data = await resp.json();
    window._customModelPath = data.path;
    if (drop) drop.style.borderColor = 'var(--accent)';
    if (status) status.innerHTML = `<span style="color:#22c55e">✓ ${data.filename} (${data.size_mb} MB) — ready</span>`;
  } catch (e) {
    window._customModelPath = null;
    if (drop) drop.style.borderColor = 'rgba(239,68,68,0.6)';
    if (status) status.innerHTML = `<span style="color:var(--error)">❌ Upload failed: ${e.message}</span>`;
  }
}

// ── Advanced Parameters Panel ──────────────────────────────────────────────
async function loadGpuInfo() {
  const badge = document.getElementById('gpu-info-badge');
  if (!badge) return;
  try {
    const info = await API.get('/api/training/gpu-info');
    if (info.cuda_available) {
      // Populate GPU options into device select
      const sel = document.getElementById('cfg-device');
      if (sel && info.gpus.length > 0) {
        // Remove old GPU options first
        Array.from(sel.options).forEach(o => { if (/^GPU/.test(o.text) || /^\d+$/.test(o.value)) sel.remove(o.index); });
        info.gpus.forEach(g => {
          const opt = new Option(`GPU ${g.index} — ${g.name} (${g.total_memory_gb} GB)`, String(g.index));
          sel.add(opt);
        });
        sel.value = '0'; // default to first GPU
      }
      const names = info.gpus.map(g => `${g.name} ${g.total_memory_gb}GB`).join(', ');
      badge.innerHTML = `<span style="color:#22c55e">✓ CUDA ${info.cuda_version} &mdash; ${names}</span>`;
    } else if (info.mps_available) {
      badge.innerHTML = `<span style="color:#22c55e">✓ Apple MPS available</span>`;
      const sel = document.getElementById('cfg-device');
      if (sel) { const opt = new Option('Apple MPS', 'mps'); sel.add(opt); sel.value = 'mps'; }
    } else {
      badge.innerHTML = `<span style="color:#f59e0b">⚠ No GPU detected (CPU only) &mdash; PyTorch ${info.torch_version}</span>`;
      if (info.install_hint) {
        badge.innerHTML += `<div style="margin-top:4px;color:var(--text-muted);line-height:1.5">
          To enable GPU: restart the server after running:<br>
          <code style="font-size:10px;color:#94a3b8">pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121</code>
        </div>`;
      }
      // Lock device to cpu
      const sel = document.getElementById('cfg-device');
      if (sel) sel.value = 'cpu';
    }
  } catch (e) {
    if (badge) badge.innerHTML = '<span style="color:var(--text-muted)">GPU info unavailable</span>';
  }
}

function toggleAdvancedParams() {
  const panel = document.getElementById('adv-params');
  const arrow = document.getElementById('adv-arrow');
  if (!panel) return;
  const open = panel.style.display !== 'none';
  panel.style.display = open ? 'none' : 'block';
  if (arrow) arrow.textContent = open ? '▼ EXPAND' : '▲ COLLAPSE';
}

function resetAdvancedParams() {
  const defaults = {
    'cfg-optimizer': 'auto',
    'cfg-momentum': '0.937',
    'cfg-weight-decay': '0.0005',
    'cfg-lrf': '0.01',
    'cfg-warmup-epochs': '3',
    'cfg-close-mosaic': '10',
    'cfg-class-weights': '',
    'cfg-iou': '0.7',
    'cfg-label-smoothing': '0.0',
    'cfg-dropout': '0.0',
    'cfg-augment': 'true',
    'cfg-mosaic': '1.0',
    'cfg-mixup': '0.0',
    'cfg-copy-paste': '0.0',
    'cfg-fliplr': '0.5',
    'cfg-flipud': '0.0',
    'cfg-hsv-h': '0.015',
    'cfg-hsv-s': '0.7',
    'cfg-hsv-v': '0.4',
    'cfg-cache': 'false',
  };
  for (const [id, val] of Object.entries(defaults)) {
    const el = document.getElementById(id);
    if (el) el.value = val;
  }
}

// ── Results Page ───────────────────────────────────────────────────────────
async function renderResults(el) {
  if (!State.activeProjectId) {
    el.innerHTML = '<div class="empty-state"><div class="empty-icon">📊</div><p>Select a project first</p></div>';
    return;
  }
  const runs = await API.get(`/api/training/runs/${State.activeProjectId}`);
  const done = runs.filter(r => r.status === 'done');

  if (done.length === 0) {
    el.innerHTML = `
      <div class="empty-state">
        <div class="empty-icon">📊</div>
        <p>No completed training runs yet</p>
        <p class="text-muted" style="font-size:12px">Finish a training run to see results here</p>
      </div>`;
    return;
  }

  // Render run selector + placeholder
  el.innerHTML = `
    <div class="card section-gap" style="padding:16px 20px">
      <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap">
        <span class="text-muted" style="font-size:13px">Run:</span>
        <select class="form-select" id="result-run-sel" style="width:220px" onchange="loadRunResults(this.value)">
          ${done.map(r => `<option value="${r.id}">#${r.id} — ${r.model_variant} — mAP ${r.best_map.toFixed(3)}</option>`).join('')}
        </select>
      </div>
    </div>
    <div id="results-body" class="section-gap"></div>`;

  // Load the most recent run's results by default
  loadRunResults(done[done.length - 1].id);
}

async function loadRunResults(runId) {
  const container = document.getElementById('results-body');
  if (!container) return;
  container.innerHTML = '<div class="text-muted" style="padding:24px">Loading results...</div>';

  let data;
  try { data = await API.get(`/api/training/results/${runId}`); }
  catch (e) {
    container.innerHTML = `<div class="empty-state"><div class="empty-icon">⚠️</div><p>${e.message}</p></div>`;
    return;
  }

  const csv = data.csv_summary || {};
  const fmt = (k) => parseFloat(csv[k] || 0).toFixed(4);
  const charts = data.available_charts || [];

  // Chart label map for display
  const chartMeta = {
    'results.png': { label: '📈 Training Overview', desc: 'Loss & metrics across all epochs' },
    'confusion_matrix.png': { label: '🔲 Confusion Matrix', desc: 'Raw counts per class' },
    'confusion_matrix_normalized.png': { label: '🔲 Confusion Matrix (norm)', desc: 'Normalized per class' },
    'BoxF1_curve.png': { label: '📉 F1 Curve', desc: 'F1 score vs confidence threshold' },
    'BoxPR_curve.png': { label: '📉 PR Curve', desc: 'Precision-Recall tradeoff' },
    'BoxP_curve.png': { label: '📉 Precision Curve', desc: 'Precision vs confidence' },
    'BoxR_curve.png': { label: '📉 Recall Curve', desc: 'Recall vs confidence' },
    'labels.jpg': { label: '🏷️ Label Distribution', desc: 'Class and bbox distribution' },
    'val_batch0_labels.jpg': { label: '🖼 Val Batch — Labels', desc: 'Ground truth labels on validation batch' },
    'val_batch0_pred.jpg': { label: '🖼 Val Batch — Predictions', desc: 'Model predictions on validation batch' },
  };

  // Summary chips from CSV
  const statMap = [
    { key: 'metrics/mAP50(B)', label: 'mAP@0.5', color: 'var(--accent)' },
    { key: 'metrics/mAP50-95(B)', label: 'mAP@0.5:0.95', color: 'var(--accent)' },
    { key: 'metrics/precision(B)', label: 'Precision', color: '#7c3aed' },
    { key: 'metrics/recall(B)', label: 'Recall', color: '#f59e0b' },
    { key: 'train/box_loss', label: 'Box Loss', color: '#ef4444' },
    { key: 'train/cls_loss', label: 'Cls Loss', color: '#ef4444' },
  ];

  const statChips = statMap.map(s => {
    const val = parseFloat(csv[s.key] || 0);
    return `<div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);border-radius:10px;padding:12px 18px;min-width:120px;text-align:center">
      <div style="font-size:11px;color:var(--text-muted);margin-bottom:4px">${s.label}</div>
      <div style="font-size:22px;font-weight:700;font-family:monospace;color:${s.color}">${val.toFixed(4)}</div>
    </div>`;
  }).join('');

  // Chart cards
  const chartCards = charts.map(filename => {
    const meta = chartMeta[filename] || { label: filename, desc: '' };
    return `
      <div style="break-inside:avoid;background:var(--card-bg);border:1px solid rgba(255,255,255,0.07);border-radius:12px;overflow:hidden;margin-bottom:16px">
        <div style="padding:10px 14px;border-bottom:1px solid rgba(255,255,255,0.06);display:flex;justify-content:space-between;align-items:center">
          <span style="font-size:13px;font-weight:600">${meta.label}</span>
          <span style="font-size:11px;color:var(--text-muted)">${meta.desc}</span>
        </div>
        <div style="padding:10px;text-align:center">
          <img src="/api/training/image/${runId}/${filename}"
               style="max-width:100%;border-radius:6px;cursor:zoom-in"
               onclick="openImgModal(this.src)"
               loading="lazy"
               alt="${meta.label}">
        </div>
      </div>`;
  }).join('');

  container.innerHTML = `
    <!-- Summary stats -->
    <div class="card section-gap">
      <div class="card-header"><div class="card-title">Final Metrics — Run #${runId} (${data.model_variant})</div></div>
      <div class="card-body">
        <div style="display:flex;gap:12px;flex-wrap:wrap">${statChips}</div>
      </div>
    </div>

    <!-- Charts gallery (2-column on wide screens) -->
    <div class="card">
      <div class="card-header"><div class="card-title">Training Charts</div></div>
      <div class="card-body" style="columns:2 400px;column-gap:16px">${chartCards || '<p class="text-muted">No chart images found</p>'}</div>
    </div>`;
}

// Fullscreen image modal
function openImgModal(src) {
  let modal = document.getElementById('img-modal');
  if (!modal) {
    modal = document.createElement('div');
    modal.id = 'img-modal';
    modal.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,0.88);z-index:9999;display:flex;align-items:center;justify-content:center;cursor:zoom-out';
    modal.onclick = () => modal.remove();
    document.body.appendChild(modal);
  }
  modal.innerHTML = `<img src="${src}" style="max-width:90vw;max-height:90vh;border-radius:8px;box-shadow:0 20px 60px rgba(0,0,0,.8)">`;
  document.body.appendChild(modal);
}

// ── Inference Page ─────────────────────────────────────────────────────────
async function renderInference(el) {
  if (!State.activeProjectId) {
    el.innerHTML = '<div class="empty-state"><div class="empty-icon">🔍</div><p>Select a project first</p></div>';
    return;
  }

  const runs = await API.get(`/api/training/runs/${State.activeProjectId}`);
  const done = runs.filter(r => r.status === 'done');

  el.innerHTML = `
    <div class="grid-2 section-gap" style="align-items:start">
      <!-- Left: controls -->
      <div style="display:flex;flex-direction:column;gap:16px">
        <div class="card">
          <div class="card-header"><div class="card-title">Model</div></div>
          <div class="card-body">
            ${done.length === 0
              ? '<p class="text-muted">No completed runs yet. Finish training first.</p>'
              : `<div class="form-group" style="margin:0">
                  <label class="form-label">Run</label>
                  <select class="form-select" id="infer-run">
                    ${done.map(r => `<option value="${r.id}">#${r.id} — ${r.model_variant} — mAP ${r.best_map.toFixed(3)}</option>`).join('')}
                  </select>
                </div>`}
          </div>
        </div>

        <div class="card">
          <div class="card-header"><div class="card-title">Image</div></div>
          <div class="card-body" style="display:flex;flex-direction:column;gap:12px">
            <div id="infer-drop" style="border:2px dashed rgba(255,255,255,0.15);border-radius:10px;padding:28px;text-align:center;cursor:pointer;transition:border-color .2s"
              onclick="document.getElementById('infer-file').click()"
              ondragover="event.preventDefault();this.style.borderColor='var(--accent)'"
              ondragleave="this.style.borderColor='rgba(255,255,255,0.15)'"
              ondrop="handleInferDrop(event)">
              <div style="font-size:32px;margin-bottom:8px">🖼</div>
              <div style="color:var(--text-muted);font-size:13px">Click or drag image here</div>
              <div id="infer-filename" style="margin-top:8px;font-size:12px;color:var(--accent)"></div>
            </div>
            <input type="file" id="infer-file" accept="image/*" style="display:none" onchange="onInferFileChange(this)">
            <div id="infer-preview-wrap" style="display:none;border-radius:8px;overflow:hidden;max-height:220px">
              <img id="infer-preview" style="width:100%;object-fit:contain;display:block">
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-header"><div class="card-title">Settings</div></div>
          <div class="card-body">
            <div class="form-group" style="margin:0">
              <label class="form-label">Confidence Threshold</label>
              <input class="form-input" id="infer-conf" type="number" value="0.5" step="0.05" min="0.01" max="1">
            </div>
          </div>
        </div>

        <button class="btn btn-primary btn-full" onclick="runInference()" ${done.length === 0 ? 'disabled' : ''}>
          🔍 Inference
        </button>
      </div>

      <!-- Right: result -->
      <div class="card" style="min-height:400px">
        <div class="card-header"><div class="card-title">Result</div></div>
        <div class="card-body" id="infer-result" style="display:flex;flex-direction:column;gap:16px;align-items:center;justify-content:center;min-height:340px">
          <div class="text-muted">Run inference to see predictions here</div>
        </div>
      </div>
    </div>`;
}

function handleInferDrop(e) {
  e.preventDefault();
  document.getElementById('infer-drop').style.borderColor = 'rgba(255,255,255,0.15)';
  const file = e.dataTransfer?.files?.[0];
  if (file) setInferFile(file);
}

function onInferFileChange(input) {
  if (input.files?.[0]) setInferFile(input.files[0]);
}

function setInferFile(file) {
  window._inferFile = file;
  document.getElementById('infer-filename').textContent = file.name;
  const preview = document.getElementById('infer-preview');
  const wrap = document.getElementById('infer-preview-wrap');
  const url = URL.createObjectURL(file);
  preview.src = url;
  wrap.style.display = 'block';
}

async function runInference() {
  if (!window._inferFile) return alert('Please select an image first.');
  const runId = document.getElementById('infer-run')?.value;
  if (!runId) return alert('No model selected.');
  const conf = parseFloat(document.getElementById('infer-conf').value) || 0.5;

  const result = document.getElementById('infer-result');
  result.innerHTML = `<div class="text-muted" style="text-align:center">
    <div style="font-size:28px;margin-bottom:8px">⏳</div>Running inference…</div>`;

  const form = new FormData();
  form.append('run_id', runId);
  form.append('conf', conf);
  form.append('file', window._inferFile);

  try {
    const data = await API.postForm('/api/inference/predict', form);

    result.innerHTML = `
      <img src="data:image/jpeg;base64,${data.image_b64}"
        style="width:100%;border-radius:8px;display:block">
      <div style="width:100%">
        <div style="font-weight:600;margin-bottom:8px">${data.count} detection(s)</div>
        ${data.detections.length === 0
          ? '<div class="text-muted" style="font-size:13px">No objects detected above confidence threshold.</div>'
          : `<div style="display:flex;flex-direction:column;gap:6px">
              ${data.detections.map(d => `
                <div style="display:flex;justify-content:space-between;align-items:center;background:rgba(255,255,255,0.05);padding:6px 10px;border-radius:6px;font-size:13px">
                  <span style="font-weight:600">${d.label}</span>
                  <span class="tag green">${(d.confidence * 100).toFixed(1)}%</span>
                </div>`).join('')}
            </div>`}
      </div>`;
  } catch (e) {
    result.innerHTML = `<div style="color:var(--error)">Error: ${e.message}</div>`;
  }
}
