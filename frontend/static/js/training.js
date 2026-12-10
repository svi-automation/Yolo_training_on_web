/**
 * Training JS — Train page, results page, WebSocket live monitor
 */

let _trainingWS = null;
let _trainingPoller = null;   // setInterval handle for REST polling
let _currentRunId = null;

// ── Train Page ─────────────────────────────────────────────────────────────
async function renderTrain(el) {
  if (!State.activeProjectId) {
    el.innerHTML = '<div class="empty-state"><div class="empty-icon">TRN</div><p>Select a project first</p></div>';
    return;
  }

  // Check for active runs
  let runs = [];
  try { runs = await API.get(`/api/training/runs/${State.activeProjectId}`); } catch (e) { }
  window._projectRuns = runs;
  const activeRun = runs.find(r => r.status === 'running');
  let anomalyRuns = [];
  try { anomalyRuns = await API.get(`/api/anomaly/runs/${State.activeProjectId}`); } catch(e) {}
  window._anomalyRuns = anomalyRuns;
  const activeAnomalyRun = anomalyRuns.find(r => r.status === 'running');
  const pipelineMode = window._pipelineMode || 'yolo';

  el.innerHTML = `
    <div class="section-gap">
      <!-- Config -->
      <div class="card">
        <div class="card-header">
          <div class="card-title">Training Configuration</div>
        </div>
        <div class="card-body">
          <!-- Pipeline mode toggle -->
          <div style="display:flex;gap:8px;margin-bottom:14px">
            <button id="mode-yolo-btn" onclick="setTopMode('yolo')"
              style="flex:1;padding:8px 12px;border-radius:8px;border:2px solid ${pipelineMode==='yolo'?'var(--accent)':'rgba(255,255,255,0.12)'};background:${pipelineMode==='yolo'?'rgba(56,189,248,0.18)':'rgba(255,255,255,0.04)'};color:${pipelineMode==='yolo'?'#7dd3fc':'rgba(255,255,255,0.6)'};cursor:pointer;font-size:12px;font-weight:600;transition:all .15s">
              Supervised (YOLO)
            </button>
            <button id="mode-anomaly-btn" onclick="setTopMode('anomaly')"
              style="flex:1;padding:8px 12px;border-radius:8px;border:2px solid ${pipelineMode==='anomaly'?'#f59e0b':'rgba(255,255,255,0.12)'};background:${pipelineMode==='anomaly'?'rgba(245,158,11,0.15)':'rgba(255,255,255,0.04)'};color:${pipelineMode==='anomaly'?'#fcd34d':'rgba(255,255,255,0.6)'};cursor:pointer;font-size:12px;font-weight:600;transition:all .15s">
              Unsupervised (Anomaly)
            </button>
          </div>

          <!-- YOLO config section -->
          <div id="yolo-cfg-section" style="${pipelineMode==='anomaly'?'display:none':''}">

          <!-- Training Method -->
          <div style="margin-bottom:14px">
            <label class="form-label">Training Method</label>
            <div style="display:flex;gap:8px">
              ${(() => { const m = localStorage.getItem('vf_train_method')||'local';
                const localActive = m==='local';
                return `
              <button id="method-local-btn" onclick="setTrainMethod('local')"
                style="flex:1;padding:7px 10px;border-radius:7px;border:2px solid ${localActive?'var(--accent)':'rgba(255,255,255,0.12)'};background:${localActive?'rgba(56,189,248,0.18)':'rgba(255,255,255,0.04)'};color:${localActive?'#7dd3fc':'rgba(255,255,255,0.6)'};cursor:pointer;font-size:12px;font-weight:600">
                Local GPU
              </button>
              <button id="method-central-btn" onclick="setTrainMethod('central')"
                style="flex:1;padding:7px 10px;border-radius:7px;border:2px solid ${!localActive?'#4ade80':'rgba(255,255,255,0.12)'};background:${!localActive?'rgba(34,197,94,0.15)':'rgba(255,255,255,0.04)'};color:${!localActive?'#86efac':'rgba(255,255,255,0.6)'};cursor:pointer;font-size:12px;font-weight:600">
                Central GPU Server
              </button>`; })()}
            </div>
          </div>

          <!-- Central GPU Server fields (hidden when local mode) -->
          <div id="central-server-cfg" style="display:${(localStorage.getItem('vf_train_method')||'local')==='central'?'':'none'};margin-bottom:14px;padding:12px 14px;background:rgba(34,197,94,0.07);border:1px solid rgba(34,197,94,0.2);border-radius:8px">
            <div class="form-group" style="margin-bottom:8px">
              <label class="form-label" style="color:#86efac">Server URL</label>
              <div style="display:flex;gap:6px">
                <input class="form-input" id="cfg-central-url" type="text" placeholder="http://192.168.1.50:8001" style="flex:1"
                  value="${localStorage.getItem('vf_central_url')||''}"
                  oninput="localStorage.setItem('vf_central_url',this.value)">
                <button onclick="testCentralServer()" id="central-test-btn"
                  style="white-space:nowrap;padding:0 14px;background:rgba(34,197,94,0.18);border:1px solid rgba(34,197,94,0.4);color:#86efac;border-radius:6px;cursor:pointer;font-size:12px;font-weight:600">
                  Test
                </button>
              </div>
              <div id="central-test-result" style="margin-top:6px;font-size:11px;display:none"></div>
            </div>
            <div class="form-group" style="margin-bottom:0">
              <label class="form-label" style="color:#86efac">EDGE_TOKEN <span style="font-weight:400;color:rgba(255,255,255,0.4)">(leave blank if auth disabled)</span></label>
              <input class="form-input" id="cfg-central-token" type="password" placeholder="shared bearer token"
                value="${localStorage.getItem('vf_central_token')||''}"
                oninput="localStorage.setItem('vf_central_token',this.value)">
            </div>
          </div>

          <!-- Simple / Advanced UI switch. Simple = only epochs + augmentation; everything else
               (model=yolo26n, batch auto, optimizer auto, imgsz 640) is chosen for the user. -->
          <div style="display:flex;gap:8px;margin-bottom:12px">
            <button type="button" id="ui-simple-btn" class="btn btn-sm" onclick="setTrainUiMode('simple')">Simple</button>
            <button type="button" id="ui-advanced-btn" class="btn btn-sm btn-secondary" onclick="setTrainUiMode('advanced')">Advanced</button>
          </div>

          <div class="config-grid">
            <!-- Task type -->
            <div class="form-group" style="grid-column:1/-1">
              <label class="form-label">Training Mode</label>
              <select class="form-select" id="cfg-task-mode" onchange="setTrainMode(this.value)">
                <option value="detect">Object Detection — bounding boxes</option>
                <option value="segment">Instance Segmentation — pixel masks</option>
              </select>
            </div>
            <div class="form-group" style="grid-column:1/-1">
              <label class="form-label">Load config from run
                <span style="color:var(--text-muted);font-size:10px">copies the settings only — starts from the pretrained model, not the run's weights</span>
              </label>
              <select class="form-select" id="cfg-load-run" onchange="loadConfigFromRun(this.value)">${runConfigOptions()}</select>
              <div id="cfg-load-run-note" style="font-size:11px;color:var(--text-muted);margin-top:4px"></div>
            </div>
            <div class="form-group adv-only">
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
                <div style="font-size:12px;font-weight:700;color:#38bdf8;font-family:var(--font-mono);margin-bottom:6px">[PT MODEL]</div>
                <div style="font-size:13px;color:var(--text-muted)">Click or drag a <code>.pt</code> file here</div>
                <div id="custom-model-status" style="margin-top:8px;font-size:12px"></div>
              </div>
              <input type="file" id="custom-model-file" accept=".pt" style="display:none" onchange="uploadCustomModel(this.files[0])">
            </div>
            <div class="form-group adv-only">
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
              <input class="form-input" id="cfg-epochs" type="number" value="100" min="1" onchange="refreshTrainEstimate()">
            </div>
            <div class="form-group adv-only">
              <label class="form-label">Batch Size</label>
              <input class="form-input" id="cfg-batch" type="number" value="2" min="1" onchange="refreshTrainEstimate()">
              <label style="display:flex;align-items:center;gap:5px;font-size:11px;color:var(--text-muted);margin-top:5px;cursor:pointer">
                <input type="checkbox" id="cfg-batch-auto" onchange="_toggleAutoBatch()"> Auto (fit VRAM ~60%)
              </label>
            </div>
            <div class="form-group adv-only">
              <label class="form-label">Image Size</label>
              <select class="form-select" id="cfg-imgsz" onchange="refreshTrainEstimate()">
                <option value="416">416</option>
                <option value="640" selected>640</option>
                <option value="1280">1280</option>
              </select>
            </div>
            <div class="form-group adv-only">
              <label class="form-label">Learning Rate</label>
              <input class="form-input" id="cfg-lr0" type="number" value="0.0001" step="0.001" min="0.0001">
            </div>
            <div class="form-group adv-only">
              <label class="form-label">Early Stop Patience</label>
              <input class="form-input" id="cfg-patience" type="number" value="50" min="0">
            </div>
            <div class="form-group" style="grid-column:1/-1">
              <label class="form-label">Run Name <span style="color:var(--text-muted);font-size:10px">output folder — auto V1, V2, … ; leave as-is or type your own</span></label>
              <input class="form-input" id="cfg-run-name" type="text" value="" placeholder="V1">
            </div>
          </div>

          <!-- Simple-mode augmentation: per-item enable + value(+unit) + live preview -->
          <div id="simple-fields" style="margin-top:8px">
            <div style="display:grid;grid-template-columns:1.5fr 1fr 1fr;gap:14px;margin-bottom:14px">
              <div class="form-group" style="margin:0">
                <label class="form-label">Model
                  <span style="color:var(--text-muted);font-size:10px">LR auto</span>
                </label>
                <select class="form-select" id="simple-model" onchange="onModelSelectChange(this.value);refreshTrainEstimate()"></select>
              </div>
              <div class="form-group" style="margin:0">
                <label class="form-label">Image Size
                  <span style="color:var(--text-muted);font-size:10px">sharper, slower</span>
                </label>
                <select class="form-select" id="simple-imgsz" onchange="refreshTrainEstimate();refreshAugPreview(false)">
                  <option value="416">416</option>
                  <option value="640" selected>640</option>
                  <option value="960">960</option>
                  <option value="1280">1280</option>
                </select>
              </div>
              <div class="form-group" style="margin:0">
                <label class="form-label">Batch
                  <span style="color:var(--text-muted);font-size:10px">auto (fits VRAM)</span>
                </label>
                <input class="form-input" id="simple-batch-display" value="Auto" disabled
                       title="AutoBatch picks the largest batch that fits ~60% of VRAM at run start"
                       style="opacity:.75;cursor:not-allowed">
              </div>
            </div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;align-items:start">
              <!-- LEFT: live preview (auto-shuffles every 3s) -->
              <div>
                <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px">
                  <div class="form-label" style="margin:0">Preview <span style="color:var(--text-muted);font-size:10px">auto-shuffles · this project</span></div>
                  <button type="button" class="btn btn-sm btn-secondary" onclick="refreshAugPreview(true)">Shuffle</button>
                </div>
                <div style="text-align:center">
                  <img id="aug-preview-img" style="max-width:100%;max-height:360px;border-radius:8px;background:#111;min-height:60px" alt="augmentation preview">
                  <div id="aug-preview-note" style="font-size:11px;color:var(--text-muted);margin-top:4px"></div>
                </div>
              </div>
              <!-- RIGHT: augmentation controls -->
              <div>
                <div class="form-label" style="margin-bottom:6px">Data Augmentation
                  <span style="color:var(--text-muted);font-size:10px">tick to enable · set strength</span>
                </div>
                <div id="simple-aug-list" style="display:grid;grid-template-columns:1fr;gap:6px"></div>
              </div>
            </div>
          </div>

          <!-- ── Advanced Parameters ─────────────────────────────────── -->
          <div class="adv-only" style="margin-top:16px;border-top:1px solid rgba(255,255,255,0.08);padding-top:12px">
            <button type="button" id="adv-toggle-btn"
              onclick="toggleAdvancedParams()"
              style="width:100%;display:flex;align-items:center;justify-content:space-between;background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);border-radius:8px;padding:8px 14px;cursor:pointer;color:var(--text-primary);font-family:inherit;font-size:12px;font-weight:600;letter-spacing:0.5px">
              <span>Advanced Parameters</span>
              <span id="adv-arrow" style="font-size:10px;opacity:0.55;transition:transform .2s">EXPAND</span>
            </button>
          </div>

          <div id="adv-params" style="display:none;margin-top:10px">
            <div class="config-grid">

              <!-- Optimization group label -->
              <div class="form-group" style="grid-column:1/-1;margin-bottom:0">
                <div style="font-size:10px;text-transform:uppercase;letter-spacing:1.2px;color:var(--text-muted);padding-bottom:6px;border-bottom:1px solid rgba(255,255,255,0.06)">Optimization</div>
              </div>

              <div class="form-group">
                <label class="form-label">Optimizer <span style="color:var(--text-muted);font-size:10px">Auto = optimizer + LR auto-tuned</span></label>
                <select class="form-select" id="cfg-optimizer" onchange="_toggleAutoLr()">
                  <option value="auto">Auto (auto LR)</option>
                  <option value="SGD">SGD</option>
                  <option value="Adam">Adam</option>
                  <option value="AdamW" selected>AdamW</option>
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
                <label class="form-label">Cosine LR <span style="color:var(--text-muted);font-size:10px">cos_lr default: off</span></label>
                <label style="display:flex;align-items:center;gap:8px;cursor:pointer;margin:0">
                  <input type="checkbox" id="cfg-cos-lr" style="width:15px;height:15px;accent-color:var(--accent)">
                  <span style="font-size:12px">Use cosine LR scheduler</span>
                </label>
              </div>
              <div class="form-group" id="cfg-retina-masks-group" style="display:none">
                <label class="form-label">Retina Masks <span style="color:var(--text-muted);font-size:10px">segment only, default: off</span></label>
                <label style="display:flex;align-items:center;gap:8px;cursor:pointer;margin:0">
                  <input type="checkbox" id="cfg-retina-masks" style="width:15px;height:15px;accent-color:var(--accent)">
                  <span style="font-size:12px">High-resolution segmentation masks</span>
                </label>
              </div>
              <div class="form-group" id="cfg-overlap-mask-group" style="display:none">
                <label class="form-label">Overlap Mask <span style="color:var(--text-muted);font-size:10px">segment only, default: on</span></label>
                <label style="display:flex;align-items:center;gap:8px;cursor:pointer;margin:0">
                  <input type="checkbox" id="cfg-overlap-mask" checked style="width:15px;height:15px;accent-color:var(--accent)">
                  <span style="font-size:12px">Merge overlapping masks</span>
                </label>
              </div>
              <div class="form-group" id="cfg-mask-ratio-group" style="display:none">
                <label class="form-label">Mask Ratio <span style="color:var(--text-muted);font-size:10px">segment only, default: 4 — lower keeps tiny defects</span></label>
                <select class="form-select" id="cfg-mask-ratio">
                  <option value="1">1 (full resolution)</option>
                  <option value="2">2</option>
                  <option value="4" selected>4 (default)</option>
                  <option value="8">8</option>
                </select>
              </div>
              <div class="form-group">
                <label class="form-label">IOU Threshold <span style="color:var(--text-muted);font-size:10px">default: 0.7</span></label>
                <input class="form-input" id="cfg-iou" type="number" value="0.7" step="0.05" min="0" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">Val Confidence <span style="color:var(--text-muted);font-size:10px">blank = ultralytics default — lower catches faint defects</span></label>
                <input class="form-input" id="cfg-conf" type="number" placeholder="auto" step="0.05" min="0" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">Max Detections <span style="color:var(--text-muted);font-size:10px">max_det default: 300</span></label>
                <input class="form-input" id="cfg-max-det" type="number" value="300" step="10" min="1" max="3000">
              </div>
              <div class="form-group">
                <label class="form-label">Label Smoothing <span style="color:var(--text-muted);font-size:10px">default: 0.0</span></label>
                <input class="form-input" id="cfg-label-smoothing" type="number" value="0.0" step="0.01" min="0" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">Dropout <span style="color:var(--text-muted);font-size:10px">default: 0.0</span></label>
                <input class="form-input" id="cfg-dropout" type="number" value="0.1" step="0.05" min="0" max="1">
              </div>

              <!-- Loss-weight group label -->
              <div class="form-group" style="grid-column:1/-1;margin-bottom:0">
                <div style="font-size:10px;text-transform:uppercase;letter-spacing:1.2px;color:var(--text-muted);padding-bottom:6px;border-bottom:1px solid rgba(255,255,255,0.06)">Loss Weights</div>
              </div>

              <div class="form-group">
                <label class="form-label">Box Loss <span style="color:var(--text-muted);font-size:10px">box default: 7.5</span></label>
                <input class="form-input" id="cfg-box" type="number" value="7.5" step="0.1" min="0">
              </div>
              <div class="form-group">
                <label class="form-label">Cls Loss <span style="color:var(--text-muted);font-size:10px">cls default: 0.5</span></label>
                <input class="form-input" id="cfg-cls" type="number" value="0.5" step="0.05" min="0">
              </div>
              <div class="form-group">
                <label class="form-label">DFL Loss <span style="color:var(--text-muted);font-size:10px">dfl default: 1.5</span></label>
                <input class="form-input" id="cfg-dfl" type="number" value="1.5" step="0.1" min="0">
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
                <label class="form-label">Copy-Paste <span style="color:var(--text-muted);font-size:10px">prob, default: 0.0 — polygon labels only, no-op on boxes</span></label>
                <input class="form-input" id="cfg-copy-paste" type="number" value="0.0" step="0.1" min="0" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">Copy-Paste Mode <span style="color:var(--text-muted);font-size:10px">default: flip</span></label>
                <select class="form-select" id="cfg-copy-paste-mode">
                  <option value="flip" selected>flip</option>
                  <option value="mixup">mixup</option>
                </select>
              </div>
              <div class="form-group">
                <label class="form-label">Flip LR <span style="color:var(--text-muted);font-size:10px">prob, default: 0.5</span></label>
                <input class="form-input" id="cfg-fliplr" type="number" value="0.0" step="0.1" min="0" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">Flip UD <span style="color:var(--text-muted);font-size:10px">prob, default: 0.0</span></label>
                <input class="form-input" id="cfg-flipud" type="number" value="0.0" step="0.1" min="0" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">Degrees <span style="color:var(--text-muted);font-size:10px">rotation °, default: 0.0</span></label>
                <input class="form-input" id="cfg-degrees" type="number" value="0.0" step="5" min="0" max="180">
              </div>
              <div class="form-group">
                <label class="form-label">Translate <span style="color:var(--text-muted);font-size:10px">fraction, default: 0.0</span></label>
                <input class="form-input" id="cfg-translate" type="number" value="0.0" step="0.05" min="0" max="0.9">
              </div>
              <div class="form-group">
                <label class="form-label">Scale <span style="color:var(--text-muted);font-size:10px">gain, default: 0.5</span></label>
                <input class="form-input" id="cfg-scale" type="number" value="0.5" step="0.05" min="0" max="1">
              </div>
              <div class="form-group">
                <label class="form-label">Shear <span style="color:var(--text-muted);font-size:10px">°, default: 0.0</span></label>
                <input class="form-input" id="cfg-shear" type="number" value="0.0" step="0.5" min="0" max="45">
              </div>
              <div class="form-group">
                <label class="form-label">Perspective <span style="color:var(--text-muted);font-size:10px">default: 0.0 — max 0.001</span></label>
                <input class="form-input" id="cfg-perspective" type="number" value="0.0" step="0.0001" min="0" max="0.001">
              </div>
              <div class="form-group">
                <label class="form-label">Multi-Scale <span style="color:var(--text-muted);font-size:10px">default: off — varies imgsz ±50% per batch</span></label>
                <label style="display:flex;align-items:center;gap:8px;cursor:pointer;margin:0">
                  <input type="checkbox" id="cfg-multi-scale" style="width:15px;height:15px;accent-color:var(--accent)">
                  <span style="font-size:12px">Train at varying image sizes</span>
                </label>
              </div>
              <div class="form-group">
                <label class="form-label">Auto Augment <span style="color:var(--text-muted);font-size:10px">default: randaugment — set none if brightness is the defect signal</span></label>
                <select class="form-select" id="cfg-auto-augment">
                  <option value="randaugment" selected>randaugment</option>
                  <option value="autoaugment">autoaugment</option>
                  <option value="augmix">augmix</option>
                  <option value="none">none</option>
                </select>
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
              <div class="form-group">
                <label class="form-label">Random Erasing <span style="color:var(--text-muted);font-size:10px">default: 0.4 — occlusion robustness</span></label>
                <input class="form-input" id="cfg-erasing" type="number" value="0.4" step="0.05" min="0" max="0.9">
              </div>
              <div class="form-group">
                <label class="form-label">Blur <span style="color:var(--text-muted);font-size:10px">prob, default: 0.0 — motion/gaussian, robustness to blurry inputs</span></label>
                <input class="form-input" id="cfg-blur" type="number" value="0.5" step="0.05" min="0" max="1">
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
              <div class="form-group">
                <label class="form-label">Dataloader Workers <span style="color:var(--text-muted);font-size:10px">default: 8 — 0 starves the GPU. Forced to 0 in the .exe build</span></label>
                <input class="form-input" id="cfg-workers" type="number" value="8" step="1" min="0" max="32">
              </div>

              <!-- Pre-Tiling group label -->
              <div class="form-group" style="grid-column:1/-1;margin-bottom:0">
                <div style="font-size:10px;text-transform:uppercase;letter-spacing:1.2px;color:var(--text-muted);padding-bottom:6px;border-bottom:1px solid rgba(255,255,255,0.06)">Pre-Tiling <span style="text-transform:none;letter-spacing:0;font-weight:400;opacity:0.8">— slice images into overlapping tiles for very small defects</span></div>
              </div>

              <div class="form-group" style="grid-column:1/-1">
                <label class="form-label" style="display:flex;align-items:center;gap:8px;cursor:pointer;margin:0">
                  <input type="checkbox" id="cfg-tile-enabled" onchange="toggleTilingControls(this.checked)"
                    style="width:15px;height:15px;accent-color:var(--accent)">
                  <span>Enable pre-tiling</span>
                  <span style="color:var(--text-muted);font-size:10px;font-weight:400">— recommended when defects are &lt;1% of image area</span>
                </label>
              </div>
              <div class="form-group" id="cfg-tile-size-group" style="opacity:0.4;pointer-events:none">
                <label class="form-label">Tile Size (px) <span style="color:var(--text-muted);font-size:10px">default: 640</span></label>
                <select class="form-select" id="cfg-tile-size">
                  <option value="320">320 — very small defects</option>
                  <option value="416">416</option>
                  <option value="512">512</option>
                  <option value="640" selected>640 (recommended)</option>
                  <option value="1024">1024</option>
                </select>
              </div>
              <div class="form-group" id="cfg-tile-overlap-group" style="opacity:0.4;pointer-events:none">
                <label class="form-label">Overlap <span style="color:var(--text-muted);font-size:10px">default: 20%</span> — <span id="cfg-tile-overlap-label" style="color:var(--accent);font-weight:700">20%</span></label>
                <input class="form-input" id="cfg-tile-overlap" type="range" min="0" max="0.5" step="0.05" value="0.2"
                  oninput="document.getElementById('cfg-tile-overlap-label').textContent=Math.round(this.value*100)+'%'">
              </div>
              <div class="form-group" id="cfg-tile-minvis-group" style="opacity:0.4;pointer-events:none">
                <label class="form-label">Min Visibility <span style="color:var(--text-muted);font-size:10px">default: 10%</span> — <span id="cfg-tile-minvis-label" style="color:var(--accent);font-weight:700">10%</span></label>
                <input class="form-input" id="cfg-tile-minvis" type="range" min="0.01" max="0.5" step="0.01" value="0.1"
                  oninput="document.getElementById('cfg-tile-minvis-label').textContent=Math.round(this.value*100)+'%'">
              </div>
            </div>

            <div style="margin-top:10px">
              <button type="button" class="btn btn-secondary btn-sm" onclick="resetAdvancedParams()" style="font-size:11px;opacity:0.8">↺ Reset to Defaults</button>
            </div>
          </div>
          </div><!-- end yolo-cfg-section -->

          <!-- Anomaly config section -->
          <div id="anomaly-cfg-section" style="${pipelineMode==='yolo'?'display:none':''}">
            <!-- Sub-mode toggle: Pi-Sight .npz vs Patch AutoEncoder .onnx -->
            <div style="display:flex;gap:6px;margin-bottom:14px">
              <button type="button" id="anom-sub-ref-btn" onclick="setAnomalySubMode('ref')"
                style="flex:1;padding:7px 10px;border-radius:6px;border:1px solid #38bdf8;background:rgba(56,189,248,0.14);color:#38bdf8;cursor:pointer;font-size:11px;font-weight:700">
                Pi-Sight Reference (.npz) — Fast / Pi 5 Ready
              </button>
              <button type="button" id="anom-sub-ae-btn" onclick="setAnomalySubMode('ae')"
                style="flex:1;padding:7px 10px;border-radius:6px;border:1px solid #1f4068;background:#11131a;color:#94a3b8;cursor:pointer;font-size:11px;font-weight:600">
                Patch AutoEncoder (.onnx)
              </button>
            </div>

            <!-- Sub-mode A: Pi-Sight Reference (.npz) -->
            <div id="anomaly-ref-sub">
              <div class="config-grid">
                <div class="form-group" style="grid-column:1/-1">
                  <div style="font-size:10px;text-transform:uppercase;letter-spacing:1px;color:#38bdf8;padding-bottom:6px;border-bottom:1px solid #1f4068;font-weight:700">
                    Pi-Sight Unsupervised Anomaly (.npz) — Feature Extraction + Mahalanobis Distance
                  </div>
                </div>
                <div class="form-group">
                  <label class="form-label">Backbone</label>
                  <select class="form-select" id="ref-backbone">
                    <option value="efficientnet_b0" selected>EfficientNet-B0 (224px — Pi 5 recommended)</option>
                    <option value="efficientnet_b1">EfficientNet-B1 (240px)</option>
                    <option value="efficientnet_b4">EfficientNet-B4 (380px — sharper, slower)</option>
                    <option value="mobilenet_v3_large">MobileNetV3-Large (224px — fastest)</option>
                    <option value="mobilenet_v3_small">MobileNetV3-Small (224px — ultra fast)</option>
                    <option value="resnet18">ResNet-18 (224px)</option>
                    <option value="resnet50">ResNet-50 (224px)</option>
                  </select>
                </div>
                <div class="form-group">
                  <label class="form-label">Good Images Source</label>
                  <select class="form-select" id="ref-source">
                    <option value="all" selected>All project images (good only)</option>
                    <option value="train_split">Unsupervised Split (train/good)</option>
                  </select>
                </div>
                <div class="form-group">
                  <label class="form-label">Output Filename (.npz)</label>
                  <input class="form-input" id="ref-filename" type="text" value="anomaly_ref_b0.npz" placeholder="coating_front_b0.npz">
                </div>
                <div class="form-group">
                  <label class="form-label">Threshold <span style="color:var(--text-muted);font-size:10px">blank = 1.3x max OK</span></label>
                  <input class="form-input" id="ref-threshold" type="number" step="0.1" min="0.1" placeholder="Auto (1.3x worst OK)">
                </div>
                <div class="form-group" style="grid-column:1/-1;background:#11131a;border:1px solid #1f4068;border-radius:6px;padding:10px 12px">
                  <label class="form-label" style="display:flex;align-items:center;gap:8px;cursor:pointer;margin-bottom:8px">
                    <input type="checkbox" id="ref-crop-enabled" onchange="toggleRefCropFields()" style="width:14px;height:14px;accent-color:#e94560">
                    <span style="color:#e2e8f0">Enable Crop ROI (match Pi-Sight Image Crop coordinates)</span>
                  </label>
                  <div id="ref-crop-fields" style="display:none;grid-template-columns:repeat(4,1fr);gap:8px">
                    <div>
                      <label class="form-label">X</label>
                      <input class="form-input" id="ref-crop-x" type="number" value="0" min="0">
                    </div>
                    <div>
                      <label class="form-label">Y</label>
                      <input class="form-input" id="ref-crop-y" type="number" value="0" min="0">
                    </div>
                    <div>
                      <label class="form-label">Width</label>
                      <input class="form-input" id="ref-crop-w" type="number" value="0" min="0">
                    </div>
                    <div>
                      <label class="form-label">Height</label>
                      <input class="form-input" id="ref-crop-h" type="number" value="0" min="0">
                    </div>
                  </div>
                </div>
              </div>

              <div class="flex gap-8 mt-8">
                <button type="button" class="btn btn-primary" id="ref-build-btn" onclick="buildPiSightRef()">
                  Build Reference (.npz)
                </button>
                <button type="button" class="btn btn-secondary btn-sm" onclick="loadPiSightRefs()">
                  Refresh List
                </button>
              </div>
              <div id="pisight-ref-build-result" style="margin-top:12px"></div>

              <!-- Saved .npz models list -->
              <div style="margin-top:16px;border-top:1px solid #1f4068;padding-top:12px">
                <div class="form-label" style="color:#38bdf8;margin-bottom:8px">Saved Pi-Sight .npz Models</div>
                <div id="pisight-ref-list" style="font-size:12px;color:var(--muted)">Loading...</div>
              </div>

              <!-- Live test scorer -->
              <div style="margin-top:16px;border-top:1px solid #1f4068;padding-top:12px">
                <div class="form-label" style="color:#38bdf8;margin-bottom:8px">Test Images Against .npz</div>
                <div style="display:grid;grid-template-columns:1.5fr 1fr;gap:8px;margin-bottom:8px">
                  <select class="form-select" id="ref-test-model">
                    <option value="">-- Select a .npz model --</option>
                  </select>
                  <input class="form-input" id="ref-test-thr" type="number" step="0.1" placeholder="Threshold override (blank = saved)">
                </div>
                <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
                  <input type="file" id="ref-test-files" accept="image/*" multiple
                         style="font-size:11px;color:#cbd5e1;flex:1;min-width:180px">
                  <label style="display:flex;align-items:center;gap:5px;font-size:11px;color:#94a3b8;cursor:pointer">
                    <input type="checkbox" id="ref-test-apply-crop" checked> Apply saved Crop ROI
                  </label>
                  <button type="button" class="btn btn-secondary btn-sm" id="ref-test-btn" onclick="testPiSightRefImages()">
                    Score Images
                  </button>
                </div>
                <div id="pisight-ref-test-result" style="margin-top:10px"></div>
              </div>
            </div><!-- end anomaly-ref-sub -->

            <!-- Sub-mode B: Patch AutoEncoder (.onnx) -->
            <div id="anomaly-ae-sub" style="display:none">
            <div class="config-grid">
              <div class="form-group" style="grid-column:1/-1">
                <div style="font-size:10px;text-transform:uppercase;letter-spacing:1.2px;color:var(--text-muted);padding-bottom:6px;border-bottom:1px solid rgba(255,255,255,0.06)">Anomaly Detection — train on normal images, detect defects by reconstruction error</div>
              </div>
              <div class="form-group">
                <label class="form-label">Backbone</label>
                <select class="form-select" id="cfg-anomaly-backbone">
                  <option value="mobilenet_v3_small" selected>MobileNetV3-Small (fast)</option>
                  <option value="mobilenet_v3_large">MobileNetV3-Large</option>
                  <option value="efficientnet_b0">EfficientNet-B0</option>
                  <option value="efficientnet_b2">EfficientNet-B2 (best)</option>
                </select>
              </div>
              <div class="form-group">
                <label class="form-label">Patch Size <span style="color:var(--text-muted);font-size:10px">sliding-window</span></label>
                <select class="form-select" id="cfg-anomaly-imgsz">
                  <option value="256" selected>256 × 256 (recommended)</option>
                  <option value="512">512 × 512</option>
                </select>
              </div>
              <div class="form-group">
                <label class="form-label">Patches / Image <span style="color:var(--text-muted);font-size:10px">per epoch</span></label>
                <input class="form-input" id="cfg-anomaly-patches" type="number" value="6" min="1" max="64">
              </div>
              <div class="form-group">
                <label class="form-label">Epochs</label>
                <input class="form-input" id="cfg-anomaly-epochs" type="number" value="100" min="1">
              </div>
              <div class="form-group">
                <label class="form-label">Batch Size</label>
                <input class="form-input" id="cfg-anomaly-batch" type="number" value="16" min="1">
              </div>
              <div class="form-group">
                <label class="form-label">Learning Rate</label>
                <input class="form-input" id="cfg-anomaly-lr" type="number" value="0.001" step="0.0001" min="0.0001">
              </div>
              <div class="form-group">
                <label class="form-label">Device</label>
                <select class="form-select" id="cfg-anomaly-device">
                  <option value="auto">Auto</option>
                  <option value="cpu">CPU only</option>
                  <option value="cuda">GPU (CUDA)</option>
                </select>
              </div>
              <div class="form-group">
                <label class="form-label">Threshold Percentile <span style="color:var(--text-muted);font-size:10px">default: 95</span></label>
                <input class="form-input" id="cfg-anomaly-pct" type="number" value="95" min="50" max="99.9" step="0.5">
              </div>
              <div class="form-group" style="grid-column:1/-1">
                <label class="form-label" style="display:flex;align-items:center;gap:8px;cursor:pointer;margin:0">
                  <input type="checkbox" id="cfg-anomaly-freeze" checked style="width:15px;height:15px;accent-color:var(--accent)">
                  <span>Freeze encoder weights</span>
                  <span style="color:var(--text-muted);font-size:10px">recommended — only decoder trains</span>
                </label>
              </div>
              <div class="form-group" style="grid-column:1/-1">
                <label class="form-label" style="display:flex;align-items:center;gap:8px;cursor:pointer;margin:0">
                  <input type="checkbox" id="cfg-anomaly-amp" checked style="width:15px;height:15px;accent-color:var(--accent)">
                  <span>AMP (Mixed Precision)</span>
                  <span style="color:var(--text-muted);font-size:10px">2-3× faster on CUDA GPU</span>
                </label>
              </div>
              <div class="form-group" style="grid-column:1/-1">
                <label class="form-label">Run Name</label>
                <input class="form-input" id="cfg-anomaly-run-name" type="text" value="anomaly" placeholder="anomaly">
              </div>
            </div>

            <!-- Augmentation section -->
            <div style="margin-top:12px;border:1px solid rgba(56,189,248,0.2);border-radius:8px;overflow:hidden">
              <div style="padding:8px 14px;background:rgba(56,189,248,0.1);display:flex;align-items:center;gap:10px;cursor:pointer" onclick="toggleAnomalyAug()">
                <input type="checkbox" id="cfg-anomaly-aug-enabled" checked style="width:14px;height:14px;accent-color:var(--accent)" onclick="event.stopPropagation();toggleAnomalyAug()">
                <span style="font-size:12px;font-weight:600;color:#7dd3fc">Data Augmentation</span>
                <span style="font-size:11px;color:rgba(255,255,255,0.45);margin-left:4px">expand training variety</span>
              </div>
              <div id="anomaly-aug-fields" style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;padding:12px 14px">
                <div class="form-group">
                  <label class="form-label">H-Flip prob</label>
                  <input class="form-input" id="cfg-anomaly-aug-hflip" type="number" value="0.5" min="0" max="1" step="0.1">
                </div>
                <div class="form-group">
                  <label class="form-label">V-Flip prob</label>
                  <input class="form-input" id="cfg-anomaly-aug-vflip" type="number" value="0.0" min="0" max="1" step="0.1">
                </div>
                <div class="form-group">
                  <label class="form-label">Rotation °</label>
                  <input class="form-input" id="cfg-anomaly-aug-rotation" type="number" value="10" min="0" max="180" step="1">
                </div>
                <div class="form-group">
                  <label class="form-label">Brightness</label>
                  <input class="form-input" id="cfg-anomaly-aug-brightness" type="number" value="0.2" min="0" max="1" step="0.05">
                </div>
                <div class="form-group">
                  <label class="form-label">Contrast</label>
                  <input class="form-input" id="cfg-anomaly-aug-contrast" type="number" value="0.2" min="0" max="1" step="0.05">
                </div>
                <div class="form-group">
                  <label class="form-label">Saturation</label>
                  <input class="form-input" id="cfg-anomaly-aug-saturation" type="number" value="0.2" min="0" max="1" step="0.05">
                </div>
              </div>
            </div>

            <div style="margin-top:10px;padding:10px 14px;background:rgba(245,158,11,0.08);border:1px solid rgba(245,158,11,0.2);border-radius:8px;font-size:12px;color:rgba(255,255,255,0.7);line-height:1.6">
              <strong style="color:#fcd34d">Patch-based training:</strong> Each epoch samples random 256×256 patches from full-res images — trains at full resolution without memory issues. Inference uses sliding-window to produce a full-resolution heatmap. Ideal for PCB / industrial inspection.
            </div>
            </div><!-- end anomaly-ae-sub -->
          </div><!-- end anomaly-cfg-section -->

          <div class="flex gap-8 mt-12" id="train-start-row">
            ${pipelineMode === 'anomaly' ? `
              <button class="btn btn-primary" id="start-btn" onclick="startAnomalyTraining()" ${activeAnomalyRun ? 'disabled' : ''}>
                ${activeAnomalyRun ? 'Training Running...' : 'Start Anomaly Training'}
              </button>
              ${activeAnomalyRun ? `<button class="btn btn-danger" onclick="stopAnomalyTraining(${activeAnomalyRun.id})">Stop</button>` : ''}
            ` : `
              <button class="btn btn-primary" id="start-btn" onclick="startTraining()" ${activeRun ? 'disabled' : ''}>
                ${activeRun ? 'Training Running...' : 'Start Training'}
              </button>
              ${activeRun ? `<button class="btn btn-danger" onclick="stopTraining(${activeRun.id})">Stop</button>` : ''}
            `}
          </div>
          ${pipelineMode !== 'anomaly' ? `<div id="train-estimate" style="margin-top:10px;font-size:12px"></div>` : ''}
        </div>
      </div>

      <!-- Live Metrics (below the config card) -->
      <div class="card" style="margin-top:16px">
        <div class="card-header">
          <div class="card-title">Live Metrics</div>
          <span class="tag ${(activeRun || activeAnomalyRun) ? 'purple' : 'muted'}" id="run-status">
            ${(activeRun || activeAnomalyRun) ? 'RUNNING' : 'IDLE'}
          </span>
        </div>
        <div class="card-body">
          <div id="metrics-container">
            <!-- Real-time training curves (mAP / precision / recall vs epoch). -->
            <canvas id="train-chart" style="width:100%;height:250px;display:block"
                    onmousemove="_trainChartHover(event)" onmouseleave="_trainChartLeave()"></canvas>
            <div id="train-legend"
                 style="display:flex;flex-wrap:wrap;gap:8px 16px;margin:8px 2px 2px;font-size:12px;color:var(--text-secondary)">
              <span style="display:flex;align-items:center;gap:6px">
                <i style="width:13px;height:3px;border-radius:2px;background:#3987e5;display:inline-block"></i>
                mAP@0.5 <b id="metric-map50" style="color:#fff;font-variant-numeric:tabular-nums">—</b></span>
              <span style="display:flex;align-items:center;gap:6px">
                <i style="width:13px;height:3px;border-radius:2px;background:#d95926;display:inline-block"></i>
                mAP@0.5:0.95 <b id="metric-map5095" style="color:#fff;font-variant-numeric:tabular-nums">—</b></span>
              <span style="display:flex;align-items:center;gap:6px">
                <i style="width:13px;height:3px;border-radius:2px;background:#199e70;display:inline-block"></i>
                Precision <b id="metric-precision" style="color:#fff;font-variant-numeric:tabular-nums">—</b></span>
              <span style="display:flex;align-items:center;gap:6px">
                <i style="width:13px;height:3px;border-radius:2px;background:#c98500;display:inline-block"></i>
                Recall <b id="metric-recall" style="color:#fff;font-variant-numeric:tabular-nums">—</b></span>
            </div>
            <div class="metric-bar" style="margin-top:10px">
              <div class="metric-bar-header">
                <span class="metric-bar-label">Epoch</span>
                <span class="metric-bar-value good" id="metric-epoch">—</span>
              </div>
              <div class="progress-track"><div class="progress-fill green" id="bar-epoch" style="width:0%"></div></div>
            </div>
            <div style="display:flex;gap:20px;margin-top:10px;font-size:12px;color:var(--text-secondary)">
              <span>Elapsed <b id="metric-elapsed" style="color:var(--text-muted)">—</b></span>
              <span>ETA <b id="metric-eta" style="color:var(--accent)">—</b></span>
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
      <div class="card-header" style="display:flex;align-items:center;justify-content:space-between">
        <div class="card-title">Training History</div>
        <span id="mlflow-status" style="font-size:12px"></span>
      </div>
      <div class="card-body" style="padding:0">
        <table class="table">
          <thead><tr><th>#</th><th>Run</th><th>Type</th><th>Model / Backbone</th><th>Epochs</th><th>Metric</th><th>Status</th><th></th></tr></thead>
          <tbody>
            ${(runs.length + anomalyRuns.length) === 0
      ? '<tr><td colspan="7" class="text-center text-muted" style="padding:20px">No training runs yet</td></tr>'
      : [
          ...runs.map(r => `
                <tr>
                  <td class="text-muted">${r.id}</td>
                  <td style="font-weight:600">${escapeHtml(runNameOf(r) || '—')}</td>
                  <td><span class="tag purple" style="font-size:10px">YOLO</span></td>
                  <td>${r.model_variant}</td>
                  <td>${r.current_epoch}/${r.epochs}</td>
                  <td style="color:var(--accent);font-family:monospace">mAP ${r.best_map.toFixed(3)}</td>
                  <td><span class="tag ${runStatusTag(r.status)}">${r.status}</span></td>
                  <td style="white-space:nowrap"><span class="mlflow-link" data-run="${r.id}"></span>${r.status !== 'running' ? `<button class="btn btn-danger btn-sm" onclick="deleteRun(${r.id})">Delete</button>` : ''}</td>
                </tr>`),
          ...anomalyRuns.map(r => `
                <tr>
                  <td class="text-muted">${r.id}</td>
                  <td style="font-weight:600">${escapeHtml(runNameOf(r) || '—')}</td>
                  <td><span class="tag" style="font-size:10px;background:rgba(245,158,11,0.2);color:#fcd34d;border:1px solid rgba(245,158,11,0.3)">ANOMALY</span></td>
                  <td>${r.backbone}</td>
                  <td>${r.current_epoch}/${r.epochs}</td>
                  <td style="color:#f59e0b;font-family:monospace">loss ${r.best_loss < 999 ? r.best_loss.toFixed(5) : '—'}</td>
                  <td><span class="tag ${runStatusTag(r.status)}">${r.status}</span></td>
                  <td>${r.status !== 'running' ? `<button class="btn btn-danger btn-sm" onclick="deleteAnomalyRun(${r.id})">Delete</button>` : ''}</td>
                </tr>`)
        ].join('')}
          </tbody>
        </table>
      </div>
    </div>`;

  // Not awaited: the table is already on screen, and MLflow being slow or down
  // must not hold it up — the buttons simply appear when (and if) it answers.
  fillMlflowLinks(State.activeProjectId);

  // Connect to whichever run is active
  if (activeRun) {
    connectTrainingWS(activeRun.id);
  } else if (activeAnomalyRun) {
    connectAnomalyWS(activeAnomalyRun.id);
  }
  // Paint the live chart from whatever history exists (or the "waiting" placeholder),
  // and keep it crisp on window resize.
  requestAnimationFrame(_drawTrainChart);
  if (!window._trainChartResizeHooked) {
    window.addEventListener('resize', () => _drawTrainChart());
    window._trainChartResizeHooked = true;
  }
  // Initialize YOLO model list only when in YOLO mode
  if (pipelineMode !== 'anomaly') {
    setTrainMode('detect');
  } else {
    setAnomalySubMode(window._anomalySubMode || 'ref');
  }
  // Load GPU info
  loadGpuInfo();
  prefillRunName();
  renderSimpleAug();
  renderSimpleModelOptions();
  _toggleAutoLr();   // sync lr0 enabled/disabled with the preset optimizer
  setTrainUiMode(trainUiMode());   // applies Simple/Advanced + fires estimate + aug preview
}

/** Pre-run time + VRAM estimate shown under the Start button. History-calibrated on the
 *  backend (past runs' seconds/epoch), heuristic until any run has completed. Debounced so
 *  typing in the epoch/batch fields does not spam the endpoint. */
let _estTimer = null;
async function refreshTrainEstimate() {
  const el = document.getElementById('train-estimate');
  if (!el) return;
  if (!State.activeProjectId) { el.textContent = ''; return; }
  clearTimeout(_estTimer);
  _estTimer = setTimeout(async () => {
    try {
      const simple = trainUiMode() === 'simple';
      const task   = document.getElementById('cfg-task-mode')?.value
                  || document.getElementById('cfg-mode')?.value || 'detect';
      let model, imgsz, batch;
      if (simple) {
        model = getSimpleModel();
        imgsz = document.getElementById('simple-imgsz')?.value || 640;
        batch = -1;   // batch auto in Simple mode
      } else {
        model = document.getElementById('cfg-model')?.value || 'yolov8s';
        if (model === '__custom__') { el.textContent = ''; return; }
        imgsz = document.getElementById('cfg-imgsz')?.value || 640;
        const autoB = document.getElementById('cfg-batch-auto')?.checked;
        batch = autoB ? -1 : (document.getElementById('cfg-batch')?.value || 16);
      }
      const epochs = document.getElementById('cfg-epochs')?.value || 100;
      const q = new URLSearchParams({ project_id: State.activeProjectId, model_variant: model,
                                      imgsz, batch_size: batch, epochs, task });
      const r = await API.get('/api/training/estimate?' + q.toString());
      el.innerHTML = _fmtEstimate(r);
      const bd = document.getElementById('simple-batch-display');
      if (bd) bd.value = r.est_batch ? `Auto (~${r.est_batch})` : 'Auto';
    } catch (e) { el.textContent = ''; }
  }, 300);
}

/** Auto batch: grey out the number field and let the backend send batch=-1 (ultralytics
 *  AutoBatch picks a size that fits ~60% VRAM at run start). */
function _toggleAutoBatch() {
  const auto = document.getElementById('cfg-batch-auto')?.checked;
  const inp = document.getElementById('cfg-batch');
  if (inp) { inp.disabled = !!auto; inp.style.opacity = auto ? 0.5 : 1; }
  refreshTrainEstimate();
}

/** Auto optimizer tunes the learning rate itself, so lr0 is ignored — grey it out to say so. */
function _toggleAutoLr() {
  const auto = document.getElementById('cfg-optimizer')?.value === 'auto';
  const lr = document.getElementById('cfg-lr0');
  if (lr) {
    lr.disabled = auto; lr.style.opacity = auto ? 0.5 : 1;
    lr.title = auto ? 'Auto optimizer tunes the learning rate — this value is ignored' : '';
  }
}

function _fmtEstimate(r) {
  if (!r || !r.n_train)
    return '<span style="color:var(--text-muted)">estimate — add images / build the dataset first</span>';
  const basis = r.basis === 'history' ? 'from past runs' : 'rough guess';
  let vram = '';
  if (r.free_vram_gb != null) {
    const col = r.fits ? 'var(--success,#4ade80)' : 'var(--error,#f87171)';
    const vb = r.vram_basis === 'history' ? ' measured' : '';
    const need = r.auto_batch
      ? `~${r.est_vram_need_gb} GB (auto ~60% VRAM)`
      : `~${r.est_vram_need_gb} GB${vb}`;
    vram = ` · VRAM ${need} / ${r.free_vram_gb} GB free`
         + ` <span style="color:${col}">${r.fits ? '' : 'may not fit'}</span>`;
  }
  return `<b>~${r.est_human}</b> · ${r.epochs} epochs · ${r.n_train} imgs${vram}`
       + ` <span style="color:var(--text-muted)">(${basis})</span>`;
}

// ── Simple mode: augmentation controls + live preview ────────────────────────
// Each item = enable checkbox + value (with unit). Defaults mirror ultralytics' own sensible
// defaults so an untouched Simple run trains like a normal one.
const _SIMPLE_AUGS = [
  { k: 'fliplr',    label: 'Flip horizontal', unit: 'prob',  def: 0.5,   max: 1,   step: 0.05 },
  { k: 'flipud',    label: 'Flip vertical',   unit: 'prob',  def: 0.0,   max: 1,   step: 0.05 },
  { k: 'degrees',   label: 'Rotate',          unit: '°',     def: 0.0,   max: 180, step: 1 },
  { k: 'translate', label: 'Translate',       unit: '×img',  def: 0.1,   max: 0.9, step: 0.05 },
  { k: 'scale',     label: 'Scale',           unit: '±gain', def: 0.5,   max: 0.9, step: 0.05 },
  { k: 'shear',     label: 'Shear',           unit: '°',     def: 0.0,   max: 45,  step: 1 },
  { k: 'hsv_h',     label: 'Hue',             unit: 'frac',  def: 0.015, max: 1,   step: 0.005 },
  { k: 'hsv_s',     label: 'Saturation',      unit: 'frac',  def: 0.7,   max: 1,   step: 0.05 },
  { k: 'hsv_v',     label: 'Brightness',      unit: 'frac',  def: 0.4,   max: 1,   step: 0.05 },
  { k: 'mosaic',    label: 'Mosaic (4-in-1)', unit: 'prob',  def: 1.0,   max: 1,   step: 0.05 },
  { k: 'blur',      label: 'Blur',            unit: 'prob',  def: 0.0,   max: 1,   step: 0.05 },
  { k: 'erasing',   label: 'Random erase',    unit: 'prob',  def: 0.4,   max: 1,   step: 0.05 },
];

function renderSimpleAug() {
  const host = document.getElementById('simple-aug-list');
  if (!host) return;
  host.innerHTML = _SIMPLE_AUGS.map(a => {
    // prob + frac are shown as % (0–100) but still sent to YOLO as 0–1.
    const isPct = a.unit === 'prob' || a.unit === 'frac';
    const dispDef  = isPct ? +(a.def * 100).toFixed(1) : a.def;
    const dispMax  = isPct ? 100 : a.max;
    const dispStep = isPct ? (a.unit === 'frac' ? 1 : 5) : a.step;
    const dispUnit = isPct ? '%' : a.unit;
    return `
    <label style="display:flex;align-items:center;gap:6px;font-size:12px">
      <input type="checkbox" id="saug-${a.k}-on" ${a.def > 0 ? 'checked' : ''} onchange="_onAugChange()">
      <span style="flex:1">${a.label}</span>
      <input class="form-input" type="number" id="saug-${a.k}-val" value="${dispDef}"
             min="0" max="${dispMax}" step="${dispStep}" style="width:66px;padding:3px 6px" oninput="_onAugChange()">
      <span style="color:var(--text-muted);font-size:10px;width:40px">${dispUnit}</span>
    </label>`;
  }).join('');
}

/** {key: enabled ? value : 0} for every simple-mode aug — always in YOLO units (prob 0–1),
 *  converting the %-displayed fields back. Source of truth for the preview and the config. */
function getSimpleAugParams() {
  const out = {};
  for (const a of _SIMPLE_AUGS) {
    const isPct = a.unit === 'prob' || a.unit === 'frac';
    const on = document.getElementById(`saug-${a.k}-on`)?.checked;
    if (!on) { out[a.k] = 0; continue; }
    const raw = parseFloat(document.getElementById(`saug-${a.k}-val`)?.value);
    const v = isNaN(raw) ? (isPct ? a.def * 100 : a.def) : raw;
    out[a.k] = isPct ? v / 100 : v;
  }
  return out;
}

let _augSeed = Math.floor(Math.random() * 1e6);
let _augTimer = null;
let _augShuffleTimer = null;

/** Auto-shuffle the preview sample every 3s while Simple mode is showing. Self-stops when the
 *  page/mode goes away. */
function _startAugShuffle() {
  if (_augShuffleTimer) clearInterval(_augShuffleTimer);
  _augShuffleTimer = setInterval(() => {
    if (trainUiMode() !== 'simple' || !document.getElementById('aug-preview-img')) {
      clearInterval(_augShuffleTimer); _augShuffleTimer = null; return;
    }
    refreshAugPreview(true);
  }, 3000);
}
function _stopAugShuffle() {
  if (_augShuffleTimer) { clearInterval(_augShuffleTimer); _augShuffleTimer = null; }
}

function _onAugChange() {
  clearTimeout(_augTimer);
  _augTimer = setTimeout(() => refreshAugPreview(false), 300);
}

function refreshAugPreview(shuffle) {
  const img = document.getElementById('aug-preview-img');
  const note = document.getElementById('aug-preview-note');
  if (!img) return;
  if (!State.activeProjectId) { if (note) note.textContent = 'Select a project'; return; }
  if (shuffle) _augSeed = Math.floor(Math.random() * 1e6);
  const p = getSimpleAugParams();
  const imgsz = document.getElementById('simple-imgsz')?.value || 640;
  const q = new URLSearchParams({ ...Object.fromEntries(Object.entries(p).map(([k, v]) => [k, v])), imgsz, seed: _augSeed });
  img.onerror = () => { if (note) note.textContent = 'No preview (add images to this project first)'; };
  img.onload  = () => { if (note) note.textContent = `Random sample at ${imgsz}×${imgsz} (training resolution) with the ticked augmentations`; };
  img.src = `/api/training/aug-preview/${State.activeProjectId}?${q.toString()}`;
}

const _SIMPLE_MODELS = [
  { group: 'YOLO26 (newest)', items: [['yolo26n', 'YOLO26n — fastest'], ['yolo26s', 'YOLO26s — small'], ['yolo26m', 'YOLO26m — medium'], ['yolo26l', 'YOLO26l — large'], ['yolo26x', 'YOLO26x — largest']] },
  { group: 'YOLO11', items: [['yolo11n', 'YOLO11n — nano'], ['yolo11s', 'YOLO11s — small'], ['yolo11m', 'YOLO11m — medium'], ['yolo11l', 'YOLO11l — large'], ['yolo11x', 'YOLO11x — largest']] },
  { group: 'YOLOv8', items: [['yolov8n', 'YOLOv8n — nano'], ['yolov8s', 'YOLOv8s — small'], ['yolov8m', 'YOLOv8m — medium'], ['yolov8l', 'YOLOv8l — large'], ['yolov8x', 'YOLOv8x — largest']] },
];

/** (Re)build the Simple-mode model dropdown for the current task — like Advanced mode's
 *  setTrainMode, segmentation shows the -seg variants. Preserves the chosen size across a
 *  detect↔segment switch. */
function renderSimpleModelOptions() {
  const sel = document.getElementById('simple-model');
  if (!sel) return;
  const seg = (document.getElementById('cfg-task-mode')?.value) === 'segment';
  const curVal = sel.value || 'yolo26n';
  const special = curVal.startsWith('__');          // __custom__ or __run_N__
  const curBase = curVal.replace('-seg', '');
  let html = _SIMPLE_MODELS.map(g =>
    `<optgroup label="${g.group}${seg ? ' — segmentation' : ''}">`
    + g.items.map(([base, label]) => {
        const val = seg ? base + '-seg' : base;
        return `<option value="${val}"${(!special && base === curBase) ? ' selected' : ''}>${label}${seg ? ' (seg)' : ''}</option>`;
      }).join('')
    + `</optgroup>`).join('');
  // Continue training from a finished run of the SAME task (warm-start).
  const runs = (window._projectRuns || []).filter(r =>
    r.status === 'done' && (/-seg/i.test(r.model_variant || '') === seg));
  if (runs.length) {
    html += `<optgroup label="Continue from a previous run (${seg ? 'segmentation' : 'detection'})">`
      + runs.map(r => `<option value="__run_${r.id}__"${curVal === `__run_${r.id}__` ? ' selected' : ''}>Run #${r.id} — ${r.model_variant} (mAP ${(r.best_map || 0).toFixed(3)})</option>`).join('')
      + `</optgroup>`;
  }
  html += `<optgroup label="External"><option value="__custom__"${curVal === '__custom__' ? ' selected' : ''}>Upload model (.pt)…</option></optgroup>`;
  sel.innerHTML = html;
}

/** Simple-mode model choice (the dropdown value already carries -seg when segmenting). */
function getSimpleModel() {
  return document.getElementById('simple-model')?.value || 'yolo26n';
}

function trainUiMode() {
  return localStorage.getItem('vf_train_ui_mode') || 'simple';
}

function setTrainUiMode(mode) {
  localStorage.setItem('vf_train_ui_mode', mode);
  const simple = mode === 'simple';
  document.querySelectorAll('.adv-only').forEach(el => { el.style.display = simple ? 'none' : ''; });
  const sf = document.getElementById('simple-fields');
  if (sf) sf.style.display = simple ? '' : 'none';
  // Collapse the advanced accordion when hiding it, so re-entering Advanced starts tidy.
  if (simple) {
    const ap = document.getElementById('adv-params');
    if (ap) ap.style.display = 'none';
    const arrow = document.getElementById('adv-arrow');
    if (arrow) { arrow.textContent = 'EXPAND'; arrow.style.transform = ''; }
  }
  // Active-button styling.
  const sb = document.getElementById('ui-simple-btn'), ab = document.getElementById('ui-advanced-btn');
  if (sb && ab) {
    sb.className = 'btn btn-sm' + (simple ? '' : ' btn-secondary');
    ab.className = 'btn btn-sm' + (simple ? ' btn-secondary' : '');
  }
  if (simple) { refreshAugPreview(false); _startAugShuffle(); } else { _stopAugShuffle(); }
  refreshTrainEstimate();
}

/** Show the V<n> this run would get, so the folder name is visible before starting.
 *  Left empty the backend picks the same value, so an untouched field stays correct. */
async function prefillRunName() {
  const input = document.getElementById('cfg-run-name');
  if (!input || !State.activeProjectId || input.value.trim()) return;
  try {
    const r = await API.get(`/api/training/next-run-name/${State.activeProjectId}`);
    if (r && r.run_name && !input.value.trim()) input.value = r.run_name;
  } catch (e) { /* leave blank — the backend still auto-names it */ }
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
  // Validate central server selection
  const trainMethod = localStorage.getItem('vf_train_method') || 'local';
  if (trainMethod === 'central') {
    const centralUrl = (document.getElementById('cfg-central-url')?.value || '').trim();
    if (!centralUrl) {
      return alert('Central GPU Server selected but Server URL is empty.\nFill in the URL (e.g. http://10.147.17.42:8001) before starting.');
    }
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

function setTrainMethod(method) {
  localStorage.setItem('vf_train_method', method);
  const isLocal = method === 'local';
  document.getElementById('central-server-cfg').style.display = isLocal ? 'none' : '';
  const lb = document.getElementById('method-local-btn');
  const cb = document.getElementById('method-central-btn');
  if (lb) {
    lb.style.border = isLocal ? '2px solid var(--accent)' : '2px solid rgba(255,255,255,0.12)';
    lb.style.background = isLocal ? 'rgba(56,189,248,0.18)' : 'rgba(255,255,255,0.04)';
    lb.style.color = isLocal ? '#7dd3fc' : 'rgba(255,255,255,0.6)';
  }
  if (cb) {
    cb.style.border = !isLocal ? '2px solid #4ade80' : '2px solid rgba(255,255,255,0.12)';
    cb.style.background = !isLocal ? 'rgba(34,197,94,0.15)' : 'rgba(255,255,255,0.04)';
    cb.style.color = !isLocal ? '#86efac' : 'rgba(255,255,255,0.6)';
  }
}

async function testCentralServer() {
  const url   = (document.getElementById('cfg-central-url')?.value || '').trim();
  const token = (document.getElementById('cfg-central-token')?.value || '').trim();
  const res   = document.getElementById('central-test-result');
  const btn   = document.getElementById('central-test-btn');
  if (!url) { alert('Enter server URL first'); return; }
  res.style.display = '';
  res.innerHTML = '<span style="color:rgba(255,255,255,0.5)">Testing...</span>';
  btn.disabled = true;
  try {
    const params = new URLSearchParams({ url });
    if (token) params.set('token', token);
    const data = await API.get(`/api/training/test-central-server?${params}`);
    const probeHtml = data.probes
      ? `<div style="margin-top:4px;color:rgba(255,255,255,0.35);font-size:10px;line-height:1.5">${data.probes.map(p=>`• ${p}`).join('<br>')}</div>`
      : '';
    if (data.ok) {
      res.innerHTML = `<span style="color:#4ade80">${data.detail}</span>${probeHtml}`;
    } else {
      res.innerHTML = `<span style="color:#f87171">${data.detail}</span>${probeHtml}`;
    }
  } catch(e) {
    res.innerHTML = `<span style="color:#f87171">${e.message}</span>`;
  } finally {
    btn.disabled = false;
  }
}

async function stopTraining(runId) {
  if (!confirm('Stop training? Training will abort at the next batch boundary.')) return;

  // Give immediate visual feedback — disable button and show stopping state
  const btn = document.querySelector(`button[onclick="stopTraining(${runId})"]`);
  if (btn) { btn.disabled = true; btn.textContent = 'Stopping...'; }
  const statusEl = document.getElementById('run-status');
  if (statusEl) { statusEl.textContent = 'STOPPING'; statusEl.className = 'tag muted'; }

  try {
    await API.post(`/api/training/stop/${runId}`);
  } catch (e) {
    alert('Failed to send stop signal: ' + e.message);
    if (btn) { btn.disabled = false; btn.textContent = 'Stop'; }
    return;
  }

  // Keep the poller running — it will detect status="stopped" when the
  // training thread actually exits and _run_and_finalise updates the DB.
  // Update poller to also watch for "stopping" state.
  setStatus('STOPPING', 'training');
}

// "MLflow ↗" on each YOLO run that was tracked. One request for the whole table;
// rows MLflow never saw (tracking off, run predates it) simply get no button.
async function fillMlflowLinks(projectId) {
  let res;
  try { res = await API.get(`/api/training/mlflow-links/${projectId}`); }
  catch (e) { res = { enabled: false, reason: 'MLflow status unavailable: ' + e.message }; }
  // The page may have moved to another project while the request was out.
  if (projectId !== State.activeProjectId) return;
  _showMlflowStatus(res || {});
  if (!res || !res.enabled) return;
  const links = res.links || {};
  document.querySelectorAll('.mlflow-link[data-run]').forEach(el => {
    const url = links[el.dataset.run];
    el.innerHTML = url
      ? `<a class="btn btn-secondary btn-sm" style="margin-right:6px" href="${escapeHtml(url)}"
            target="_blank" rel="noopener" title="Open this run in MLflow">MLflow ↗</a>`
      : '';
  });
}

// The header always says where MLflow stands. Buttons only appear on runs MLflow
// has seen, so with tracking off — or before the first tracked run — the page
// would otherwise show nothing, which reads as "there is no MLflow here".
function _showMlflowStatus(res) {
  const el = document.getElementById('mlflow-status');
  if (!el) return;
  const reason = escapeHtml(res.reason || '');
  if (!res.enabled) {
    el.innerHTML = `<span class="text-muted" title="${reason || 'Set MLFLOW_TRACKING_URI to track training runs'}">MLflow: off</span>`;
    return;
  }
  const url = res.experiment_url || res.home_url;
  const link = url
    ? `<a class="btn btn-secondary btn-sm" href="${escapeHtml(url)}" target="_blank" rel="noopener"
          title="${res.experiment_url ? "Open this project's runs in MLflow" : 'Open MLflow'}">MLflow ↗</a>`
    : '';
  el.innerHTML = res.reason
    ? `<span style="color:#f59e0b;margin-right:6px" title="${reason}">MLflow not reachable</span>${link}`
    : link;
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

let _trainChartRunId = null;

function connectTrainingWS(runId) {
  // Reset the live chart only when the run changes — re-opening the same run keeps its
  // accumulated curve (history lives in JS; the DOM canvas is repainted from it).
  if (runId !== _trainChartRunId) { _trainChartRunId = runId; resetTrainChart(); }

  // ── 1. REST polling (primary – always reliable) ──────────────────────────
  if (_trainingPoller) clearInterval(_trainingPoller);
  _trainingPoller = setInterval(async () => {
    try {
      const data = await API.get(`/api/training/status/${runId}`);
      // data = { id, status, current_epoch, total_epochs, best_map, metrics }
      renderUploadProgress(data.metrics);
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
      if (['done', 'failed', 'stopped', 'succeeded', 'cancelled'].includes(data.status)) {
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
    const wsUrl = `ws://${window.location.host}/api/training/ws/${runId}`;
    _trainingWS = new WebSocket(wsUrl);
    _trainingWS.onmessage = (e) => {
      const data = JSON.parse(e.data);
      if (data.log_lines) updateLog(data.log_lines);
      renderUploadProgress(data.metrics);
      // Also update metrics from WS if richer than REST
      if (data.metrics && typeof data.metrics.epoch === 'number') {
        updateMetrics(data.metrics);
      }
    };
    _trainingWS.onerror = () => { _trainingWS = null; }; // polling will carry on
  } catch (e) { /* WS not critical */ }
}


function renderUploadProgress(m) {
  const container = document.getElementById('metrics-container');
  if (!container) return;
  let box = document.getElementById('upload-progress-box');

  const uploading = m && m.phase === 'uploading' && typeof m.upload_pct === 'number';
  if (!uploading) {
    // Remove the bar once upload finishes / not in upload phase
    if (box) box.remove();
    return;
  }

  if (!box) {
    box = document.createElement('div');
    box.id = 'upload-progress-box';
    box.className = 'metric-bar';
    box.style.cssText = 'margin-bottom:14px;padding-bottom:12px;border-bottom:1px solid rgba(255,255,255,0.06)';
    box.innerHTML = `
      <div class="metric-bar-header">
        <span class="metric-bar-label">↑ Uploading dataset → Central GPU</span>
        <span class="metric-bar-value good" id="upload-pct-val">0%</span>
      </div>
      <div class="progress-track"><div class="progress-fill purple" id="bar-upload" style="width:0%;transition:width .2s"></div></div>
      <div id="upload-bytes" style="font-size:10px;color:var(--text-muted);margin-top:4px"></div>`;
    container.prepend(box);
  }
  const pct = Math.min(100, m.upload_pct);
  const val = document.getElementById('upload-pct-val');
  const bar = document.getElementById('bar-upload');
  const bytes = document.getElementById('upload-bytes');
  if (val) val.textContent = m.waiting_server ? '100% ' : pct + '%';
  if (bar) bar.style.width = pct + '%';
  if (bytes) {
    bytes.textContent = m.waiting_server
      ? `${m.upload_total_mb ?? 0} MB sent — waiting for server to queue job...`
      : `${m.upload_mb ?? 0} / ${m.upload_total_mb ?? 0} MB`;
  }
}

// Per-run history of the four accuracy curves, appended as each epoch streams in.
let _trainHistory = [];   // [{epoch, map50, map5095, precision, recall}]
let _trainTotalEpochs = 0;

// mAP@0.5, mAP@0.5:0.95, precision, recall — dark categorical slots 1-4 (CVD-validated).
const _TRAIN_SERIES = [
  { key: 'map50',     label: 'mAP@0.5',      color: '#3987e5' },
  { key: 'map5095',   label: 'mAP@0.5:0.95', color: '#d95926' },
  { key: 'precision', label: 'Precision',    color: '#199e70' },
  { key: 'recall',    label: 'Recall',       color: '#c98500' },
];

function resetTrainChart() {
  _trainHistory = [];
  _trainTotalEpochs = 0;
  _drawTrainChart();
}

function updateMetrics(m) {
  // Guard: need an epoch value (number), even if map50=0 at start
  if (!m || typeof m.epoch !== 'number') return;
  const fmt = (v) => (v ?? 0).toFixed(3);

  // Append (or replace, if the same epoch is re-sent) this epoch's point.
  _trainTotalEpochs = m.epochs || _trainTotalEpochs;
  const point = {
    epoch: m.epoch,
    map50: m.map50 ?? 0,
    map5095: m.map50_95 ?? 0,
    precision: m.precision ?? 0,
    recall: m.recall ?? 0,
  };
  const last = _trainHistory[_trainHistory.length - 1];
  if (last && last.epoch === m.epoch) _trainHistory[_trainHistory.length - 1] = point;
  else _trainHistory.push(point);

  // Legend live values
  const put = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
  put('metric-map50', fmt(point.map50));
  put('metric-map5095', fmt(point.map5095));
  put('metric-precision', fmt(point.precision));
  put('metric-recall', fmt(point.recall));

  const epochEl = document.getElementById('metric-epoch');
  const epochBar = document.getElementById('bar-epoch');
  if (epochEl) epochEl.textContent = `${m.epoch} / ${m.epochs}`;
  if (epochBar) epochBar.style.width = Math.round(m.epoch / m.epochs * 100) + '%';

  const etaEl = document.getElementById('metric-eta');
  const elapsedEl = document.getElementById('metric-elapsed');
  if (etaEl) etaEl.textContent = m.eta || '—';
  if (elapsedEl) elapsedEl.textContent = m.elapsed || '—';

  _drawTrainChart();
}

let _trainHover = null;   // hovered epoch index, for the crosshair/tooltip

/** Draw the live training curves onto #train-chart. Pure canvas 2D — no chart lib.
 *  Dark surface; recessive grid; 2px lines; end-dot per series; crosshair tooltip. */
function _drawTrainChart() {
  const cv = document.getElementById('train-chart');
  if (!cv) return;
  const ctx = cv.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const cssW = cv.clientWidth || 480, cssH = cv.clientHeight || 250;
  if (cv.width !== Math.round(cssW * dpr)) { cv.width = Math.round(cssW * dpr); cv.height = Math.round(cssH * dpr); }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const padL = 34, padR = 12, padT = 10, padB = 22;
  const plotW = cssW - padL - padR, plotH = cssH - padT - padB;
  const GRID = '#1f4068', AXIS = '#334155', MUTED = '#94a3b8';
  const xMax = Math.max(_trainTotalEpochs || 1, ..._trainHistory.map(p => p.epoch), 1);
  const xOf = (e) => padL + (xMax <= 1 ? 0 : (e - 1) / (xMax - 1)) * plotW;
  const yOf = (v) => padT + (1 - Math.max(0, Math.min(1, v))) * plotH;

  ctx.font = '10px system-ui, -apple-system, "Segoe UI", sans-serif';
  ctx.textBaseline = 'middle';
  // Horizontal gridlines + y labels (0, .25, .5, .75, 1)
  ctx.strokeStyle = GRID; ctx.fillStyle = MUTED; ctx.lineWidth = 1; ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const v = i / 4, y = yOf(v);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y); ctx.stroke();
    ctx.fillText(v.toFixed(2), padL - 6, y);
  }
  // Baseline + a few x ticks
  ctx.strokeStyle = AXIS;
  ctx.beginPath(); ctx.moveTo(padL, padT + plotH); ctx.lineTo(padL + plotW, padT + plotH); ctx.stroke();
  ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillStyle = MUTED;
  const xTicks = Math.min(6, xMax);
  for (let i = 0; i <= xTicks; i++) {
    const e = Math.round(1 + (xMax - 1) * (i / xTicks));
    ctx.fillText(String(e), xOf(e), padT + plotH + 5);
  }

  if (_trainHistory.length === 0) {
    ctx.fillStyle = MUTED; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText('waiting for first epoch…', padL + plotW / 2, padT + plotH / 2);
    return;
  }

  // Series lines
  ctx.textBaseline = 'middle';
  for (const s of _TRAIN_SERIES) {
    ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.lineJoin = 'round';
    ctx.beginPath();
    _trainHistory.forEach((p, i) => {
      const x = xOf(p.epoch), y = yOf(p[s.key]);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke();
    // end dot
    const lp = _trainHistory[_trainHistory.length - 1];
    ctx.fillStyle = s.color;
    ctx.beginPath(); ctx.arc(xOf(lp.epoch), yOf(lp[s.key]), 3, 0, Math.PI * 2); ctx.fill();
  }

  // Crosshair + tooltip
  if (_trainHover != null && _trainHistory[_trainHover]) {
    const p = _trainHistory[_trainHover], x = xOf(p.epoch);
    ctx.strokeStyle = 'rgba(255,255,255,0.25)'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
    const rows = _TRAIN_SERIES.map(s => `${s.label} ${p[s.key].toFixed(3)}`);
    const tw = 128, th = 14 + rows.length * 14;
    let tx = x + 8; if (tx + tw > padL + plotW) tx = x - tw - 8;
    const ty = padT + 4;
    ctx.fillStyle = 'rgba(18,18,30,0.95)'; ctx.strokeStyle = 'rgba(255,255,255,0.15)';
    ctx.beginPath(); ctx.rect(tx, ty, tw, th); ctx.fill(); ctx.stroke();
    ctx.textAlign = 'left'; ctx.fillStyle = '#fff';
    ctx.fillText(`Epoch ${p.epoch}`, tx + 8, ty + 10);
    rows.forEach((r, i) => {
      ctx.fillStyle = _TRAIN_SERIES[i].color;
      ctx.fillRect(tx + 8, ty + 20 + i * 14 - 1, 10, 3);
      ctx.fillStyle = '#ddd';
      ctx.fillText(r, tx + 22, ty + 20 + i * 14 + 1);
    });
  }
}

function _trainChartHover(e) {
  const cv = document.getElementById('train-chart');
  if (!cv || !_trainHistory.length) return;
  const r = cv.getBoundingClientRect();
  const padL = 34, padR = 12;
  const plotW = cv.clientWidth - padL - padR;
  const xMax = Math.max(_trainTotalEpochs || 1, _trainHistory[_trainHistory.length - 1].epoch, 1);
  const ex = 1 + ((e.clientX - r.left - padL) / plotW) * (xMax - 1);
  // nearest recorded epoch
  let best = 0, bd = Infinity;
  _trainHistory.forEach((p, i) => { const d = Math.abs(p.epoch - ex); if (d < bd) { bd = d; best = i; } });
  _trainHover = best; _drawTrainChart();
}
function _trainChartLeave() { _trainHover = null; _drawTrainChart(); }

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
  const labels = { running: 'RUNNING', stopping: 'STOPPING...', done: 'DONE', failed: 'FAILED', stopped: 'STOPPED' };
  el.textContent = labels[status] || status.toUpperCase();
}

/** Run's display name (V1, V2, …) — stored inside config_json, not a top-level column. */
function runNameOf(r) {
  try { return (JSON.parse(r.config_json || '{}').run_name) || ''; }
  catch (e) { return ''; }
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
  applyRunConfig(cfg);
}

/** "Load config from run" dropdown: copy a past run's settings WITHOUT warm-starting from
 *  its weights. The model becomes the run's pretrained base (e.g. yolo26n-seg); a run that
 *  was itself warm-started (model_variant is a .pt path) leaves the model choice alone. */
function loadConfigFromRun(val) {
  const run = (window._projectRuns || []).find(r => r.id === parseInt(val));
  const sel = document.getElementById('cfg-load-run');
  if (sel) sel.value = '';                  // action, not state — ready to pick again
  if (!run || !run.config_json) return;
  let cfg;
  try { cfg = JSON.parse(run.config_json); } catch (e) { return; }

  const taskSel = document.getElementById('cfg-task-mode');
  if (cfg.task && taskSel && taskSel.value !== cfg.task) {
    taskSel.value = cfg.task;
    setTrainMode(cfg.task);
  }
  const base = baseModelOf(run);
  if (base) {
    for (const id of ['cfg-model', 'simple-model']) {
      const m = document.getElementById(id);
      if (m && [...m.options].some(o => o.value === base)) m.value = base;
    }
    onModelSelectChange(base);              // hides the custom-upload box, clears __run__
  }
  applyRunConfig(cfg);

  const note = document.getElementById('cfg-load-run-note');
  if (note) note.textContent = `Loaded config of ${runNameOf(run) || 'run #' + run.id}`
    + (base ? ` — model ${base} (pretrained, not continuing its weights).`
            : ' — could not tell its base model; pick the model yourself.');
}

/** A warm-started run stores a .pt path (…/train/V2/weights/best.pt). Follow V3 → V2 → V1
 *  back to the pretrained variant it all started from; null if the chain leaves the project. */
function baseModelOf(run, seen = new Set()) {
  const mv = String(run.model_variant || '');
  if (mv && !mv.includes('/') && !mv.startsWith('__')) return mv;
  const m = mv.match(/\/train\/([^/]+)\/weights\/[^/]+\.pt$/);
  if (!m || seen.has(run.id)) return null;
  seen.add(run.id);
  const parent = (window._projectRuns || []).find(r => runNameOf(r) === m[1]);
  return parent ? baseModelOf(parent, seen) : null;
}

/** Short label for a run's model: "yolo26n-seg" or "↳ continued from V2". */
function modelLabelOf(r) {
  const m = String(r.model_variant || '').match(/\/train\/([^/]+)\/weights\//);
  return m ? `↳ continued from ${m[1]}` : (r.model_variant || '');
}

/** Options for the "Load config from run" dropdown, newest first. */
function runConfigOptions() {
  const runs = (window._projectRuns || []).filter(r => r.config_json)
    .slice().sort((a, b) => b.id - a.id);
  return `<option value="">— choose a run —</option>` + runs.map(r => {
    let task = '';
    try { task = JSON.parse(r.config_json).task || ''; } catch (e) { }
    return `<option value="${r.id}">${_esc(runNameOf(r) || 'Run #' + r.id)} — ${_esc(modelLabelOf(r))}`
      + ` · ${task} · ${r.status}${r.best_map ? ` · mAP ${r.best_map.toFixed(3)}` : ''}</option>`;
  }).join('');
}

function applyRunConfig(cfg) {
  // Restore EVERY field saved in config_json (basics + all advanced params).
  // setVal guards selects so an unknown stored option doesn't blank the control.
  const setVal = (id, v) => {
    const el = document.getElementById(id);
    if (!el || v == null) return;
    if (el.tagName === 'SELECT') {
      const want = String(v);
      if ([...el.options].some(o => o.value === want)) el.value = want;
    } else {
      el.value = v;
    }
  };
  const setCheck = (id, v) => {
    const el = document.getElementById(id);
    if (el && typeof v === 'boolean') el.checked = v;
  };

  // Basics
  setVal('cfg-epochs',   cfg.epochs);
  if (cfg.batch_size != null) {             // -1 = auto batch → tick the Auto box instead
    const auto = cfg.batch_size < 0;
    setCheck('cfg-batch-auto', auto);
    if (!auto) setVal('cfg-batch', cfg.batch_size);
    _toggleAutoBatch();
  }
  setVal('cfg-imgsz',    cfg.imgsz);
  setVal('cfg-device',   cfg.device);
  setVal('cfg-lr0',      cfg.lr0);
  setVal('cfg-patience', cfg.patience);

  // Advanced — optimization
  setVal('cfg-optimizer',     cfg.optimizer);
  setVal('cfg-momentum',      cfg.momentum);
  setVal('cfg-weight-decay',  cfg.weight_decay);
  setVal('cfg-lrf',           cfg.lrf);
  setVal('cfg-warmup-epochs', cfg.warmup_epochs);
  setVal('cfg-close-mosaic',  cfg.close_mosaic);
  setCheck('cfg-cos-lr',       cfg.cos_lr);
  setCheck('cfg-retina-masks', cfg.retina_masks);
  setCheck('cfg-overlap-mask', cfg.overlap_mask);
  setVal('cfg-mask-ratio',      cfg.mask_ratio);
  setVal('cfg-iou',             cfg.iou);
  setVal('cfg-conf',            cfg.conf ?? '');
  setVal('cfg-max-det',         cfg.max_det);
  setVal('cfg-label-smoothing', cfg.label_smoothing);
  setVal('cfg-dropout',         cfg.dropout);

  // Advanced — loss weights
  setVal('cfg-box', cfg.box);
  setVal('cfg-cls', cfg.cls);
  setVal('cfg-dfl', cfg.dfl);
  setVal('cfg-class-weights', cfg.class_weights ?? '');

  // Advanced — augmentation
  setVal('cfg-augment',    cfg.augment == null ? null : String(cfg.augment));
  setVal('cfg-mosaic',     cfg.mosaic);
  setVal('cfg-mixup',      cfg.mixup);
  setVal('cfg-copy-paste', cfg.copy_paste);
  setVal('cfg-copy-paste-mode', cfg.copy_paste_mode);
  setVal('cfg-fliplr',     cfg.fliplr);
  setVal('cfg-flipud',     cfg.flipud);
  setVal('cfg-degrees',    cfg.degrees);
  setVal('cfg-translate',  cfg.translate);
  setVal('cfg-scale',      cfg.scale);
  setVal('cfg-shear',      cfg.shear);
  setVal('cfg-perspective', cfg.perspective);
  setCheck('cfg-multi-scale', cfg.multi_scale);
  setVal('cfg-auto-augment', cfg.auto_augment ?? 'none');
  setVal('cfg-hsv-h',      cfg.hsv_h);
  setVal('cfg-hsv-s',      cfg.hsv_s);
  setVal('cfg-hsv-v',      cfg.hsv_v);
  setVal('cfg-erasing',    cfg.erasing);
  setVal('cfg-blur',       cfg.blur);

  // Advanced — data
  setVal('cfg-cache', cfg.cache == null ? null : String(cfg.cache));
  setVal('cfg-workers', cfg.workers);

  // Advanced — pre-tiling (sliders need their % labels refreshed too)
  setCheck('cfg-tile-enabled', cfg.tile_enabled);
  setVal('cfg-tile-size', cfg.tile_size);
  if (cfg.tile_overlap != null) {
    setVal('cfg-tile-overlap', cfg.tile_overlap);
    const ol = document.getElementById('cfg-tile-overlap-label');
    if (ol) ol.textContent = Math.round(cfg.tile_overlap * 100) + '%';
  }
  if (cfg.tile_min_visibility != null) {
    setVal('cfg-tile-minvis', cfg.tile_min_visibility);
    const mv = document.getElementById('cfg-tile-minvis-label');
    if (mv) mv.textContent = Math.round(cfg.tile_min_visibility * 100) + '%';
  }
  if (typeof toggleTilingControls === 'function')
    toggleTilingControls(!!cfg.tile_enabled);

  if (trainUiMode() === 'simple') {
    // Mirror the run's config into the Simple controls (imgsz + augmentation).
    applySimpleRunConfig(cfg);
  } else {
    // Expand the advanced panel so the restored values are visible.
    const advPanel = document.getElementById('adv-params');
    if (advPanel && advPanel.style.display === 'none'
        && typeof toggleAdvancedParams === 'function') toggleAdvancedParams();
  }
}

/** Load a past run's config_json into the Simple-mode controls (image size + augmentation),
 *  converting prob/frac fields back to the %-displayed values. */
function applySimpleRunConfig(cfg) {
  const iz = document.getElementById('simple-imgsz');
  if (iz && cfg.imgsz != null && [...iz.options].some(o => o.value === String(cfg.imgsz))) {
    iz.value = String(cfg.imgsz);
  }
  for (const a of _SIMPLE_AUGS) {
    const v = cfg[a.k];
    if (v == null) continue;
    const on  = document.getElementById(`saug-${a.k}-on`);
    const val = document.getElementById(`saug-${a.k}-val`);
    if (on) on.checked = v > 0;
    if (val) {
      const isPct = a.unit === 'prob' || a.unit === 'frac';
      val.value = isPct ? +(v * 100).toFixed(1) : v;
    }
  }
  refreshAugPreview(false);
  refreshTrainEstimate();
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
    if (status) status.innerHTML = `<span style="color:#22c55e">${data.filename} (${data.size_mb} MB) — ready</span>`;
  } catch (e) {
    window._customModelPath = null;
    if (drop) drop.style.borderColor = 'rgba(239,68,68,0.6)';
    if (status) status.innerHTML = `<span style="color:var(--error)">Upload failed: ${e.message}</span>`;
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
      badge.innerHTML = `<span style="color:#22c55e">CUDA ${info.cuda_version} &mdash; ${names}</span>`;
    } else if (info.mps_available) {
      badge.innerHTML = `<span style="color:#22c55e">Apple MPS available</span>`;
      const sel = document.getElementById('cfg-device');
      if (sel) { const opt = new Option('Apple MPS', 'mps'); sel.add(opt); sel.value = 'mps'; }
    } else {
      badge.innerHTML = `<span style="color:#f59e0b">No GPU detected (CPU only) &mdash; PyTorch ${info.torch_version}</span>`;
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
  if (arrow) arrow.textContent = open ? 'EXPAND' : 'COLLAPSE';
}

function resetAdvancedParams() {
  const defaults = {
    'cfg-optimizer': 'AdamW',
    'cfg-momentum': '0.937',
    'cfg-weight-decay': '0.0005',
    'cfg-lrf': '0.01',
    'cfg-warmup-epochs': '3',
    'cfg-close-mosaic': '10',
    'cfg-class-weights': '',
    'cfg-iou': '0.7',
    'cfg-conf': '',
    'cfg-max-det': '300',
    'cfg-workers': '8',
    'cfg-mask-ratio': '4',
    'cfg-label-smoothing': '0.0',
    'cfg-dropout': '0.1',
    'cfg-box': '7.5',
    'cfg-cls': '0.5',
    'cfg-dfl': '1.5',
    'cfg-augment': 'true',
    'cfg-mosaic': '1.0',
    'cfg-mixup': '0.0',
    'cfg-copy-paste': '0.0',
    'cfg-copy-paste-mode': 'flip',
    'cfg-fliplr': '0.0',
    'cfg-flipud': '0.0',
    'cfg-degrees': '0.0',
    'cfg-translate': '0.0',
    'cfg-scale': '0.5',
    'cfg-shear': '0.0',
    'cfg-perspective': '0.0',
    'cfg-auto-augment': 'randaugment',
    'cfg-hsv-h': '0.015',
    'cfg-hsv-s': '0.7',
    'cfg-hsv-v': '0.4',
    'cfg-erasing': '0.4',
    'cfg-blur': '0.5',
    'cfg-cache': 'false',
    'cfg-tile-size': '640',
    'cfg-tile-overlap': '0.2',
    'cfg-tile-minvis': '0.1',
  };
  for (const [id, val] of Object.entries(defaults)) {
    const el = document.getElementById(id);
    if (el) el.value = val;
  }
  const cosLrCb = document.getElementById('cfg-cos-lr');
  if (cosLrCb) cosLrCb.checked = false;
  const retinaCb = document.getElementById('cfg-retina-masks');
  if (retinaCb) retinaCb.checked = false;
  const overlapCb = document.getElementById('cfg-overlap-mask');
  if (overlapCb) overlapCb.checked = true;
  const msCb = document.getElementById('cfg-multi-scale');
  if (msCb) msCb.checked = false;
  const tileCb = document.getElementById('cfg-tile-enabled');
  if (tileCb) { tileCb.checked = false; toggleTilingControls(false); }
  const ovLabel = document.getElementById('cfg-tile-overlap-label');
  if (ovLabel) ovLabel.textContent = '20%';
  const vsLabel = document.getElementById('cfg-tile-minvis-label');
  if (vsLabel) vsLabel.textContent = '10%';
}

// ── Results Page ───────────────────────────────────────────────────────────
async function renderResults(el) {
  if (!State.activeProjectId) {
    el.innerHTML = '<div class="empty-state"><div class="empty-icon">RES</div><p>Select a project first</p></div>';
    return;
  }
  const [runs, anomalyRuns] = await Promise.all([
    API.get(`/api/training/runs/${State.activeProjectId}`).catch(() => []),
    API.get(`/api/anomaly/runs/${State.activeProjectId}`).catch(() => []),
  ]);
  const doneYolo    = runs.filter(r => r.status === 'done');
  const doneAnomaly = anomalyRuns.filter(r => r.status === 'done');

  if (doneYolo.length + doneAnomaly.length === 0) {
    el.innerHTML = `
      <div class="empty-state">
        <div class="empty-icon">RES</div>
        <p>No completed training runs yet</p>
        <p class="text-muted" style="font-size:12px">Finish a training run to see results here</p>
      </div>`;
    return;
  }

  el.innerHTML = `
    <div class="card section-gap" style="padding:16px 20px">
      <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap">
        <span class="text-muted" style="font-size:13px">Run:</span>
        <select class="form-select" id="result-run-sel" style="width:280px" onchange="loadRunResults(this.value)">
          ${doneYolo.length ? `<optgroup label="YOLO Supervised">
            ${doneYolo.map(r => { const n = runNameOf(r); return `<option value="yolo:${r.id}">#${r.id}${n ? ` — ${escapeHtml(n)}` : ''} — ${r.model_variant} — mAP ${r.best_map.toFixed(3)}</option>`; }).join('')}
          </optgroup>` : ''}
          ${doneAnomaly.length ? `<optgroup label="Anomaly Unsupervised">
            ${doneAnomaly.map(r => { const n = runNameOf(r); return `<option value="anomaly:${r.id}">#${r.id}${n ? ` — ${escapeHtml(n)}` : ''} — ${r.backbone} — loss ${r.best_loss < 999 ? r.best_loss.toFixed(5) : '—'}</option>`; }).join('')}
          </optgroup>` : ''}
        </select>
      </div>
    </div>
    <div id="results-body" class="section-gap"></div>`;

  // Default: show most recent completed run (anomaly runs are already desc). Keep the
  // <select> pointing at whatever is on screen, or the dropdown reads as run #1 while
  // the page shows the newest one.
  const lastAnomaly = doneAnomaly[0];
  const lastYolo    = doneYolo[doneYolo.length - 1];
  let initial = null;
  if (lastAnomaly && (!lastYolo || lastAnomaly.id > lastYolo.id)) initial = `anomaly:${lastAnomaly.id}`;
  else if (lastYolo) initial = `yolo:${lastYolo.id}`;
  if (initial) {
    const sel = document.getElementById('result-run-sel');
    if (sel) sel.value = initial;
    loadRunResults(initial);
  }
}

async function loadRunResults(runId) {
  const key = String(runId);
  if (key.startsWith('anomaly:')) return loadAnomalyResults(parseInt(key.split(':')[1]));
  const actualId = key.startsWith('yolo:') ? parseInt(key.split(':')[1]) : parseInt(key);
  return _loadYoloResults(actualId);
}

async function _loadYoloResults(runId) {
  const container = document.getElementById('results-body');
  if (!container) return;
  container.innerHTML = '<div class="text-muted" style="padding:24px">Loading results...</div>';

  let data;
  try { data = await API.get(`/api/training/results/${runId}`); }
  catch (e) {
    container.innerHTML = `<div class="empty-state"><div class="empty-icon">WARN</div><p>${e.message}</p></div>`;
    return;
  }

  const csv = data.csv_summary || {};
  const fmt = (k) => parseFloat(csv[k] || 0).toFixed(4);
  const charts = data.available_charts || [];

  // Chart label map for display
  const chartMeta = {
    'results.png': { label: 'Training Overview', desc: 'Loss & metrics across all epochs' },
    'confusion_matrix.png': { label: 'Confusion Matrix', desc: 'Raw counts per class' },
    'confusion_matrix_normalized.png': { label: 'Confusion Matrix (norm)', desc: 'Normalized per class' },
    'BoxF1_curve.png': { label: 'Box F1 Curve', desc: 'Box F1 vs confidence threshold' },
    'BoxPR_curve.png': { label: 'Box PR Curve', desc: 'Box Precision-Recall tradeoff' },
    'BoxP_curve.png': { label: 'Box Precision Curve', desc: 'Box precision vs confidence' },
    'BoxR_curve.png': { label: 'Box Recall Curve', desc: 'Box recall vs confidence' },
    'MaskF1_curve.png': { label: 'Mask F1 Curve', desc: 'Mask F1 vs confidence threshold' },
    'MaskPR_curve.png': { label: 'Mask PR Curve', desc: 'Mask Precision-Recall tradeoff' },
    'MaskP_curve.png': { label: 'Mask Precision Curve', desc: 'Mask precision vs confidence' },
    'MaskR_curve.png': { label: 'Mask Recall Curve', desc: 'Mask recall vs confidence' },
    'labels.jpg': { label: 'Label Distribution', desc: 'Class and bbox distribution' },
    'val_batch0_labels.jpg': { label: 'Val Batch — Labels', desc: 'Ground truth labels on validation batch' },
    'val_batch0_pred.jpg': { label: 'Val Batch — Predictions', desc: 'Model predictions on validation batch' },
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
    <div class="card section-gap">
      <div class="card-header"><div class="card-title">Training Charts</div></div>
      <div class="card-body" style="columns:2 400px;column-gap:16px">${chartCards || '<p class="text-muted">No chart images found</p>'}</div>
    </div>

    <!-- Error analysis — wrong predictions on the val set -->
    <div class="card">
      <div class="card-header">
        <div class="card-title">Wrong Predictions (val set)</div>
        <div style="display:flex;align-items:center;gap:8px">
          <span style="font-size:11px;color:var(--text-muted)">conf</span>
          <input id="err-conf" type="number" value="0.25" step="0.05" min="0.05" max="0.95"
                 style="width:60px;background:#0f3460;border:1px solid rgba(255,255,255,0.15);color:#fff;padding:4px 6px;border-radius:4px;font-size:12px;text-align:center">
          <button class="btn btn-primary btn-sm" id="err-run-btn" onclick="analyzeErrors(${runId})">Analyze</button>
        </div>
      </div>
      <div class="card-body" id="err-analysis-body">
        <p class="text-muted" style="font-size:13px">Run the model on the validation images and list the ones it got wrong (false positives, missed boxes, misclassifications). Ground truth = <span style="color:#38bdf8">green</span>, false positive = <span style="color:#f87171">red</span>, misclassified = <span style="color:#fbbf24">orange</span>.</p>
      </div>
    </div>`;
}

// ── Error-analysis viewer ────────────────────────────────────────────────────
let _errImages = [];
let _errView = 0;
let _errProjectId = null;

async function analyzeErrors(runId) {
  const btn = document.getElementById('err-run-btn');
  const body = document.getElementById('err-analysis-body');
  const conf = parseFloat(document.getElementById('err-conf')?.value || '0.25');
  btn.disabled = true; btn.textContent = 'Running...';
  body.innerHTML = '<div style="display:flex;align-items:center;gap:10px;padding:16px"><div style="width:16px;height:16px;border:2px solid var(--accent);border-top-color:transparent;border-radius:50%;animation:spin 0.8s linear infinite"></div><span class="text-muted">Running inference on val images — this can take a minute...</span></div>';
  try {
    const data = await API.get(`/api/training/error-analysis/${runId}?conf=${conf}&iou=0.5&limit=300`);
    _errImages = data.images || [];
    _errProjectId = data.project_id;
    _errView = 0;
    if (_errImages.length === 0) {
      body.innerHTML = `<div class="tag green">No wrong predictions</div><p class="text-muted" style="margin-top:8px">Checked ${data.checked}/${data.total_val} val images at conf=${conf}. All matched ground truth.</p>`;
      return;
    }
    body.innerHTML = `
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;flex-wrap:wrap">
        <span class="tag" style="background:#f87171;color:#000">${data.error_count} wrong</span>
        <span class="text-muted" style="font-size:12px">of ${data.checked}/${data.total_val} val images checked</span>
        <div style="flex:1"></div>
        <span id="err-cur-name" style="font-size:12px;color:var(--text,#e2e8f0);max-width:240px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"></span>
        <span id="err-counter" style="font-size:12px;color:var(--muted,#94a3b8);font-family:var(--font-mono)"></span>
        <button class="btn btn-secondary btn-sm" onclick="errNav(-1)">← Prev</button>
        <button class="btn btn-secondary btn-sm" onclick="errNav(1)">Next →</button>
      </div>
      <div style="display:flex;height:70vh">
        <div id="err-thumbs" style="width:132px;flex-shrink:0;overflow-y:auto;border-right:1px solid rgba(255,255,255,0.07);padding:6px;background:#11131a">
          ${_errImages.map((im, i) => `
            <div onclick="errShow(${i})" title="${im.filename}" style="cursor:pointer;margin-bottom:6px;border:2px solid transparent;border-radius:6px;overflow:hidden;position:relative" id="err-thumb-${i}">
              <img src="/api/training/dataset-image/${_errProjectId}/val/${encodeURIComponent(im.filename)}" loading="lazy" style="width:100%;display:block">
              <div style="position:absolute;top:3px;right:3px;background:#f87171;color:#000;font-size:10px;font-weight:700;border-radius:3px;padding:1px 5px">${im.n_errors}</div>
            </div>`).join('')}
        </div>
        <div id="err-stage" style="flex:1;position:relative;overflow:auto;display:flex;align-items:center;justify-content:center;background:#11131a;padding:12px"></div>
        <div id="err-detail" style="width:200px;flex-shrink:0;overflow-y:auto;border-left:1px solid rgba(255,255,255,0.07);padding:10px;background:#11131a;font-size:12px"></div>
      </div>`;
    errShow(0);
  } catch (e) {
    body.innerHTML = `<div style="color:var(--error);padding:12px">${e.message}</div>`;
  } finally {
    btn.disabled = false; btn.textContent = 'Analyze';
  }
}

function errBoxesSVG(item) {
  const W = item.width, H = item.height;
  const sw = Math.max(2, 0.0025 * Math.max(W, H));
  const fs = Math.max(11, 0.02 * Math.max(W, H));
  const rect = (b, col, dash) =>
    `<rect x="${b[0]}" y="${b[1]}" width="${b[2] - b[0]}" height="${b[3] - b[1]}"
       fill="none" stroke="${col}" stroke-width="${sw}" ${dash ? `stroke-dasharray="${sw * 3},${sw * 2}"` : ''}/>`;
  // Label with a filled background so it stays readable over busy images.
  const txt = (b, s, col, below) => {
    const tw = s.length * fs * 0.62, th = fs * 1.3;
    const ty = below ? b[3] + th : b[1];           // above box, or below if at top edge
    const y0 = ty - th < 0 ? b[3] : ty;
    return `<rect x="${b[0]}" y="${y0 - th}" width="${tw}" height="${th}" fill="${col}" opacity="0.85"/>
      <text x="${b[0] + sw}" y="${y0 - th * 0.25}" font-size="${fs}" fill="#000" font-family="monospace" font-weight="700">${s}</text>`;
  };
  let svg = '';
  // Ground truth — matched=green, MISSED (FN)=red so errors stand out.
  for (const g of item.gt) {
    const missed = g.matched === false;
    const col = missed ? '#f87171' : '#38bdf8';
    svg += rect(g.box, col, true);
    svg += txt(g.box, missed ? `MISSED ${g.label}` : g.label, col, true);
  }
  // Predictions — colored by status, label above the box
  for (const p of item.pred) {
    const col = p.status === 'fp' ? '#f87171' : p.status === 'misclass' ? '#fbbf24' : '#38bdf8';
    if (p.status === 'ok') continue; // hide correct preds to reduce clutter
    svg += rect(p.box, col, false);
    svg += txt(p.box, `${p.label} ${p.conf}`, col, false);
  }
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"
     style="position:absolute;top:0;left:0;width:100%;height:100%;pointer-events:none">${svg}</svg>`;
}

function errShow(i) {
  if (i < 0 || i >= _errImages.length) return;
  _errView = i;
  const im = _errImages[i];
  const stage = document.getElementById('err-stage');
  if (stage) {
    stage.innerHTML = `
      <div style="position:relative;max-width:100%;max-height:100%">
        <img src="/api/training/dataset-image/${_errProjectId}/val/${encodeURIComponent(im.filename)}"
             style="display:block;max-width:100%;max-height:66vh">
        ${errBoxesSVG(im)}
      </div>`;
  }
  const name = document.getElementById('err-cur-name');
  if (name) name.textContent = im.filename;
  const cnt = document.getElementById('err-counter');
  if (cnt) cnt.textContent = `${i + 1} / ${_errImages.length}`;
  const detail = document.getElementById('err-detail');
  if (detail) {
    detail.innerHTML = `
      <div style="font-weight:700;color:var(--text-muted);text-transform:uppercase;font-size:10px;letter-spacing:.05em;margin-bottom:8px">${im.n_errors} error(s)</div>
      ${im.errors.map(e => {
        const col = e.startsWith('FP') ? '#f87171' : e.startsWith('MISCLASS') ? '#fbbf24' : '#7dd3fc';
        return `<div style="padding:4px 8px;margin-bottom:4px;border-radius:5px;background:rgba(255,255,255,0.04);border-left:3px solid ${col};color:var(--text,#e2e8f0)">${e}</div>`;
      }).join('')}`;
  }
  document.querySelectorAll('[id^="err-thumb-"]').forEach(el => el.style.borderColor = 'transparent');
  const th = document.getElementById(`err-thumb-${i}`);
  if (th) { th.style.borderColor = 'var(--accent)'; th.scrollIntoView({ block: 'nearest' }); }
}

function errNav(d) { errShow(Math.max(0, Math.min(_errImages.length - 1, _errView + d))); }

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
let _inferMode = 'yolo'; // 'yolo' | 'anomaly'

function setInferMode(mode) {
  _inferMode = mode;
  const isYolo = mode === 'yolo';
  document.getElementById('infer-mode-yolo')   ?.classList.toggle('btn-primary',   isYolo);
  document.getElementById('infer-mode-yolo')   ?.classList.toggle('btn-secondary', !isYolo);
  document.getElementById('infer-mode-anomaly')?.classList.toggle('btn-primary',   !isYolo);
  document.getElementById('infer-mode-anomaly')?.classList.toggle('btn-secondary', isYolo);
  document.getElementById('infer-section-yolo')   ?.style.setProperty('display', isYolo   ? 'contents' : 'none');
  document.getElementById('infer-section-anomaly')?.style.setProperty('display', isYolo   ? 'none' : 'contents');
}

async function renderInference(el) {
  if (!State.activeProjectId) {
    el.innerHTML = '<div class="empty-state"><div class="empty-icon">INF</div><p>Select a project first</p></div>';
    return;
  }

  const [runs, anomalyRuns] = await Promise.all([
    API.get(`/api/training/runs/${State.activeProjectId}`).catch(() => []),
    API.get(`/api/anomaly/runs/${State.activeProjectId}`).catch(() => []),
  ]);
  const done       = runs.filter(r => r.status === 'done');
  // Include 'done' + 'interrupted' runs that have a threshold (usable model)
  const anomDone   = anomalyRuns.filter(r =>
    r.status === 'done' || (r.anomaly_threshold != null && r.status !== 'running')
  );

  el.innerHTML = `
    <div style="display:flex;flex-direction:column;gap:14px">

      <!-- Mode toggle -->
      <div style="display:flex;gap:8px">
        <button id="infer-mode-yolo"    class="btn btn-primary"   onclick="setInferMode('yolo')"   style="flex:none">Supervised (YOLO)</button>
        <button id="infer-mode-anomaly" class="btn btn-secondary" onclick="setInferMode('anomaly')" style="flex:none">Unsupervised (Anomaly)</button>
      </div>

      <!-- ── YOLO SECTION ── -->
      <div id="infer-section-yolo" style="display:contents">
        <div class="card">
          <div class="card-body" style="display:flex;flex-wrap:wrap;gap:16px;align-items:flex-end;padding:14px 18px">
            <div class="form-group" style="margin:0;min-width:260px;flex:1">
              <label class="form-label">Run / Model</label>
              <select class="form-select" id="infer-run">
                ${done.map(r => { const n = runNameOf(r); return `<option value="run:${r.id}">#${r.id}${n ? ` — ${escapeHtml(n)}` : ''} — ${r.model_variant} — mAP ${r.best_map.toFixed(3)}</option>`; }).join('')}
                ${done.length === 0 ? '<option value="" disabled selected>No completed runs — upload a model below</option>' : ''}
              </select>
            </div>
            <div class="form-group" style="margin:0;width:190px">
              <label class="form-label">Upload .pt / .onnx / OpenVINO .zip</label>
              <input type="file" id="infer-upload-file" accept=".pt,.onnx,.zip" style="display:none" onchange="onInferUploadModel(this)">
              <button class="btn btn-secondary" type="button" onclick="document.getElementById('infer-upload-file').click()" style="width:100%;white-space:nowrap">
                ↑ Upload Model
              </button>
              <div id="infer-upload-status" style="margin-top:4px;font-size:11px;color:var(--text-muted)"></div>
            </div>
            <div class="form-group" style="margin:0;width:130px">
              <label class="form-label">Confidence</label>
              <input class="form-input" id="infer-conf" type="number" value="0.5" step="0.05" min="0.01" max="1">
            </div>
            <div class="form-group" style="margin:0;width:130px">
              <label class="form-label">Device</label>
              <select class="form-select" id="infer-device">
                <option value="auto" selected>Auto</option>
                <option value="cpu">CPU</option>
                <option value="0">GPU</option>
              </select>
            </div>
            <div style="display:flex;flex-direction:column;gap:6px">
              <label style="display:flex;align-items:center;gap:8px;cursor:pointer;font-size:13px;font-weight:600;margin:0">
                <input type="checkbox" id="infer-sahi-enabled" onchange="toggleSahiPanel(this.checked)"
                  style="width:14px;height:14px;accent-color:var(--accent)">
                SAHI
              </label>
            </div>
            <button class="btn btn-primary" id="infer-run-btn" onclick="runInference()" ${done.length === 0 ? 'disabled' : ''} style="white-space:nowrap">
              Run Inference
            </button>
          </div>
          <div id="sahi-panel" style="display:none;padding:12px 18px 14px;border-top:1px solid rgba(255,255,255,0.07)">
            <div style="display:flex;flex-wrap:wrap;gap:12px;align-items:flex-end">
              <div class="form-group" style="margin:0;width:120px">
                <label class="form-label">Slice W</label>
                <input class="form-input" id="infer-slice-w" type="number" value="512" min="64" step="32">
              </div>
              <div class="form-group" style="margin:0;width:120px">
                <label class="form-label">Slice H</label>
                <input class="form-input" id="infer-slice-h" type="number" value="512" min="64" step="32">
              </div>
              <div class="form-group" style="margin:0;width:120px">
                <label class="form-label">Overlap W</label>
                <input class="form-input" id="infer-overlap-w" type="number" value="0.2" step="0.05" min="0" max="0.9">
              </div>
              <div class="form-group" style="margin:0;width:120px">
                <label class="form-label">Overlap H</label>
                <input class="form-input" id="infer-overlap-h" type="number" value="0.2" step="0.05" min="0" max="0.9">
              </div>
              <div class="form-group" style="margin:0;width:160px">
                <label class="form-label">NMS IOU</label>
                <input class="form-input" id="infer-sahi-iou" type="number" value="0.5" step="0.05" min="0.01" max="1">
              </div>
            </div>
          </div>
        </div>

        <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;align-items:start">
          <div class="card">
            <div class="card-header"><div class="card-title">Input Image</div></div>
            <div class="card-body" style="padding:12px">
              <div id="infer-drop"
                style="border:2px dashed rgba(255,255,255,0.15);border-radius:8px;padding:40px 20px;text-align:center;cursor:pointer;transition:border-color .2s"
                onclick="document.getElementById('infer-file').click()"
                ondragover="event.preventDefault();this.style.borderColor='var(--accent)'"
                ondragleave="this.style.borderColor='rgba(255,255,255,0.15)'"
                ondrop="handleInferDrop(event)">
                <div style="font-size:12px;font-weight:700;color:#38bdf8;font-family:var(--font-mono);margin-bottom:8px">[IMAGE]</div>
                <div style="color:var(--text-muted);font-size:13px">Click or drag image here</div>
                <div id="infer-filename" style="margin-top:8px;font-size:12px;color:var(--accent)"></div>
              </div>
              <input type="file" id="infer-file" accept="image/*" style="display:none" onchange="onInferFileChange(this)">
              <div id="infer-preview-wrap" style="display:none;margin-top:10px;border-radius:8px;overflow:hidden">
                <img id="infer-preview" style="width:100%;display:block;cursor:zoom-in;border-radius:8px" onclick="openImgModal(this.src)">
              </div>
            </div>
          </div>
          <div class="card">
            <div class="card-header"><div class="card-title">Result</div></div>
            <div class="card-body" id="infer-result" style="display:flex;flex-direction:column;gap:14px;align-items:center;justify-content:center;min-height:300px;padding:12px">
              <div class="text-muted">Run inference to see predictions here</div>
            </div>
          </div>
        </div>
      </div>

      <!-- ── ANOMALY SECTION ── -->
      <div id="infer-section-anomaly" style="display:none">
        <div class="card">
          <div class="card-body" style="display:flex;flex-wrap:wrap;gap:16px;align-items:flex-end;padding:14px 18px">
            <div class="form-group" style="margin:0;min-width:260px;flex:1">
              <label class="form-label">Anomaly Run / Model</label>
              <select class="form-select" id="infer-anomaly-run" onchange="onAnomalyRunChange(this)">
                ${anomDone.map(r => {
                  const thr  = r.anomaly_threshold != null ? ` · thr ${r.anomaly_threshold.toFixed(4)}` : '';
                  const flag = r.status !== 'done' ? ` [${r.status}]` : '';
                  return `<option value="${r.id}" data-thr="${r.anomaly_threshold ?? ''}">#${r.id} — ${r.backbone} — loss ${r.best_loss.toFixed(4)}${thr}${flag}</option>`;
                }).join('')}
                ${anomDone.length === 0 ? '<option value="" disabled selected>No completed anomaly runs</option>' : ''}
              </select>
            </div>
            <div class="form-group" style="margin:0;width:180px">
              <label class="form-label" style="display:flex;align-items:center;gap:6px">
                Threshold
                <span style="font-size:10px;color:var(--text-muted)">(override)</span>
                <label style="display:flex;align-items:center;gap:4px;font-weight:400;cursor:pointer;margin-left:auto">
                  <input type="checkbox" id="infer-anomaly-thr-auto" checked onchange="toggleAnomalyThrInput(this.checked)"
                    style="width:12px;height:12px;accent-color:#f59e0b">
                  <span style="font-size:10px;color:#f59e0b">auto</span>
                </label>
              </label>
              <input class="form-input" id="infer-anomaly-thr" type="number" step="0.0001" min="0"
                placeholder="from run" disabled
                style="opacity:0.45;transition:opacity .2s">
            </div>
            <button class="btn btn-primary" id="infer-anomaly-btn" onclick="runAnomalyInference()" ${anomDone.length === 0 ? 'disabled' : ''}
              style="white-space:nowrap;background:rgba(245,158,11,0.85)">
              Run Anomaly Inference
            </button>
          </div>
        </div>

        <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;align-items:start">
          <div class="card">
            <div class="card-header"><div class="card-title">Input Image</div></div>
            <div class="card-body" style="padding:12px">
              <div id="infer-anomaly-drop"
                style="border:2px dashed rgba(245,158,11,0.3);border-radius:8px;padding:40px 20px;text-align:center;cursor:pointer;transition:border-color .2s"
                onclick="document.getElementById('infer-anomaly-file').click()"
                ondragover="event.preventDefault();this.style.borderColor='#f59e0b'"
                ondragleave="this.style.borderColor='rgba(245,158,11,0.3)'"
                ondrop="handleAnomalyInferDrop(event)">
                <div style="font-size:12px;font-weight:700;color:#38bdf8;font-family:var(--font-mono);margin-bottom:8px">[IMAGE]</div>
                <div style="color:var(--text-muted);font-size:13px">Click or drag image here</div>
                <div id="infer-anomaly-filename" style="margin-top:8px;font-size:12px;color:#f59e0b"></div>
              </div>
              <input type="file" id="infer-anomaly-file" accept="image/*" style="display:none" onchange="onAnomalyInferFileChange(this)">
              <div id="infer-anomaly-preview-wrap" style="display:none;margin-top:10px;border-radius:8px;overflow:hidden">
                <img id="infer-anomaly-preview" style="width:100%;display:block;cursor:zoom-in;border-radius:8px" onclick="openImgModal(this.src)">
              </div>
            </div>
          </div>
          <div class="card">
            <div class="card-header"><div class="card-title">Anomaly Result</div></div>
            <div class="card-body" id="infer-anomaly-result" style="display:flex;flex-direction:column;gap:14px;align-items:center;justify-content:center;min-height:300px;padding:12px">
              <div class="text-muted">Run inference to see heatmap here</div>
            </div>
          </div>
        </div>
      </div>

    </div>`;

  setInferMode(_inferMode);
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

function toggleSahiPanel(enabled) {
  const panel = document.getElementById('sahi-panel');
  if (panel) panel.style.display = enabled ? 'block' : 'none';
}

async function onInferUploadModel(input) {
  const file = input.files?.[0];
  if (!file) return;
  const status = document.getElementById('infer-upload-status');
  status.textContent = `Uploading ${file.name}…`;
  status.style.color = 'var(--text-muted)';
  const form = new FormData();
  form.append('file', file);
  try {
    const data = await API.postForm('/api/inference/upload-model', form);
    const sel = document.getElementById('infer-run');
    const opt = document.createElement('option');
    opt.value = `path:${data.model_path}`;
    opt.textContent = `Uploaded: ${data.filename}`;
    sel.insertBefore(opt, sel.firstChild);
    sel.value = opt.value;
    document.getElementById('infer-run-btn').disabled = false;
    status.textContent = `${data.filename} (${(data.size / 1024 / 1024).toFixed(1)} MB)`;
    status.style.color = 'var(--accent)';
  } catch (e) {
    status.textContent = `Error: ${e.message}`;
    status.style.color = 'var(--error)';
  } finally {
    input.value = '';
  }
}

async function runInference() {
  if (!window._inferFile) return alert('Please select an image first.');
  const selVal = document.getElementById('infer-run')?.value;
  if (!selVal) return alert('No model selected.');
  const conf = parseFloat(document.getElementById('infer-conf').value) || 0.5;
  const useSahi = document.getElementById('infer-sahi-enabled')?.checked || false;

  const result = document.getElementById('infer-result');
  result.innerHTML = `<div class="text-muted" style="text-align:center">
    <div style="font-size:12px;font-weight:700;color:#38bdf8;font-family:var(--font-mono);margin-bottom:8px">PROCESSING...</div>
    ${useSahi ? 'Running SAHI sliced inference…' : 'Running inference…'}
  </div>`;

  const form = new FormData();
  if (selVal.startsWith('path:')) {
    form.append('model_path', selVal.slice(5));
  } else if (selVal.startsWith('run:')) {
    form.append('run_id', selVal.slice(4));
  } else {
    form.append('run_id', selVal);
  }
  form.append('conf', conf);
  form.append('device', document.getElementById('infer-device')?.value || 'auto');
  form.append('file', window._inferFile);

  let endpoint = '/api/inference/predict';

  if (useSahi) {
    endpoint = '/api/inference/predict-sahi';
    form.append('iou',                parseFloat(document.getElementById('infer-sahi-iou')?.value  || '0.5'));
    form.append('slice_width',        parseInt(document.getElementById('infer-slice-w')?.value      || '512'));
    form.append('slice_height',       parseInt(document.getElementById('infer-slice-h')?.value      || '512'));
    form.append('overlap_width_ratio',  parseFloat(document.getElementById('infer-overlap-w')?.value || '0.2'));
    form.append('overlap_height_ratio', parseFloat(document.getElementById('infer-overlap-h')?.value || '0.2'));
  }

  try {
    const data = await API.postForm(endpoint, form);
    const modeTag = data.mode === 'sahi'
      ? `<span class="tag purple" style="font-size:11px">SAHI · ${data.slices} tiles</span>`
      : '';

    const imgSrc = `data:image/jpeg;base64,${data.image_b64}`;
    result.innerHTML = `
      <img src="${imgSrc}"
        style="width:100%;border-radius:8px;display:block;cursor:zoom-in"
        onclick="openImgModal(this.src)">
      <div style="width:100%">
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px">
          <span style="font-weight:600">${data.count} detection(s)</span>
          ${modeTag}
          <span style="font-size:11px;color:var(--text-muted);margin-left:auto">Click image to zoom</span>
        </div>
        ${data.detections.length === 0
          ? '<div class="text-muted" style="font-size:13px">No objects detected above confidence threshold.</div>'
          : `<div style="display:flex;flex-direction:column;gap:6px;max-height:240px;overflow-y:auto">
              ${data.detections.map(d => `
                <div style="display:flex;justify-content:space-between;align-items:center;background:rgba(255,255,255,0.05);padding:6px 10px;border-radius:6px;font-size:13px">
                  <span style="font-weight:600">${d.label}</span>
                  <div style="display:flex;gap:6px;align-items:center">
                    <span style="color:var(--text-muted);font-size:11px">[${d.bbox.map(v=>Math.round(v)).join(', ')}]</span>
                    <span class="tag green">${(d.confidence * 100).toFixed(1)}%</span>
                  </div>
                </div>`).join('')}
            </div>`}
      </div>`;
  } catch (e) {
    result.innerHTML = `<div style="color:var(--error)">Error: ${e.message}</div>`;
  }
}

// ── Anomaly Inference ──────────────────────────────────────────────────────

function onAnomalyRunChange(sel) {
  const opt = sel.options[sel.selectedIndex];
  const thr = opt?.dataset?.thr;
  const input = document.getElementById('infer-anomaly-thr');
  const isAuto = document.getElementById('infer-anomaly-thr-auto')?.checked;
  if (input && !isAuto && thr) input.placeholder = thr;
  if (input && thr) input.placeholder = thr ? `auto: ${parseFloat(thr).toFixed(6)}` : 'from run';
}

function toggleAnomalyThrInput(isAuto) {
  const input = document.getElementById('infer-anomaly-thr');
  if (!input) return;
  input.disabled = isAuto;
  input.style.opacity = isAuto ? '0.45' : '1';
  if (isAuto) input.value = '';
}

function handleAnomalyInferDrop(e) {
  e.preventDefault();
  document.getElementById('infer-anomaly-drop').style.borderColor = 'rgba(245,158,11,0.3)';
  const file = e.dataTransfer?.files?.[0];
  if (file) setAnomalyInferFile(file);
}

function onAnomalyInferFileChange(input) {
  if (input.files?.[0]) setAnomalyInferFile(input.files[0]);
}

function setAnomalyInferFile(file) {
  window._anomalyInferFile = file;
  document.getElementById('infer-anomaly-filename').textContent = file.name;
  const preview = document.getElementById('infer-anomaly-preview');
  const wrap    = document.getElementById('infer-anomaly-preview-wrap');
  preview.src   = URL.createObjectURL(file);
  wrap.style.display = 'block';
}

async function runAnomalyInference() {
  if (!window._anomalyInferFile) return alert('Please select an image first.');
  const runId = document.getElementById('infer-anomaly-run')?.value;
  if (!runId) return alert('No anomaly run selected.');

  const result = document.getElementById('infer-anomaly-result');
  result.innerHTML = `<div class="text-muted" style="text-align:center">
    <div style="font-size:12px;font-weight:700;color:#38bdf8;font-family:var(--font-mono);margin-bottom:8px">PROCESSING...</div>Running anomaly inference…
  </div>`;

  const isAuto    = document.getElementById('infer-anomaly-thr-auto')?.checked !== false;
  const thrInput  = document.getElementById('infer-anomaly-thr')?.value;
  const thrOverride = (!isAuto && thrInput) ? parseFloat(thrInput) : null;

  let url = `/api/anomaly/predict/${runId}`;
  if (thrOverride !== null && !isNaN(thrOverride)) url += `?threshold_override=${thrOverride}`;

  const form = new FormData();
  form.append('file', window._anomalyInferFile);
  try {
    const data = await API.postForm(url, form);
    const isAnomaly = data.verdict === 'ANOMALY';
    const verdictColor = isAnomaly ? '#ef4444' : '#22c55e';
    const verdictBg    = isAnomaly ? 'rgba(239,68,68,0.15)' : 'rgba(34,197,94,0.15)';
    result.innerHTML = `
      <img src="data:image/jpeg;base64,${data.heatmap_b64}"
        style="width:100%;border-radius:8px;display:block;cursor:zoom-in"
        onclick="openImgModal(this.src)">
      <div style="width:100%;display:flex;flex-direction:column;gap:8px">
        <div style="display:flex;align-items:center;justify-content:space-between;padding:10px 14px;border-radius:8px;border:1px solid ${verdictColor};background:${verdictBg}">
          <span style="font-size:16px;font-weight:700;color:${verdictColor}">${isAnomaly ? 'ANOMALY' : 'NORMAL'}</span>
          <span style="font-size:12px;color:rgba(255,255,255,0.5)">Click image to zoom</span>
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
          <div style="padding:10px 14px;background:rgba(255,255,255,0.05);border-radius:8px">
            <div style="font-size:10px;color:var(--text-muted);margin-bottom:3px">ANOMALY SCORE</div>
            <div style="font-size:18px;font-weight:700;color:${verdictColor}">${data.score.toFixed(6)}</div>
          </div>
          <div style="padding:10px 14px;background:rgba(255,255,255,0.05);border-radius:8px;border:1px solid ${thrOverride !== null ? 'rgba(245,158,11,0.4)' : 'transparent'}">
            <div style="font-size:10px;color:var(--text-muted);margin-bottom:3px;display:flex;align-items:center;gap:5px">
              THRESHOLD
              ${thrOverride !== null ? `<span style="font-size:9px;background:rgba(245,158,11,0.2);color:#f59e0b;padding:1px 5px;border-radius:3px">OVERRIDE</span>` : ''}
            </div>
            <div style="font-size:18px;font-weight:700;color:${thrOverride !== null ? '#f59e0b' : 'rgba(255,255,255,0.7)'}">${data.threshold.toFixed(6)}</div>
          </div>
        </div>
        <div style="background:rgba(255,255,255,0.04);border-radius:6px;padding:6px 10px;font-size:11px;color:var(--text-muted)">
          Score ${data.score > data.threshold ? '>' : '≤'} threshold → ${data.verdict}
        </div>
      </div>`;
  } catch (e) {
    result.innerHTML = `<div style="color:var(--error)">Error: ${e.message}</div>`;
  }
}

// ── Top-level pipeline mode toggle ────────────────────────────────────────
function setTopMode(mode) {
  window._pipelineMode = mode;
  const yoloCfg   = document.getElementById('yolo-cfg-section');
  const anomalyCfg = document.getElementById('anomaly-cfg-section');
  if (yoloCfg)    yoloCfg.style.display    = mode === 'anomaly' ? 'none' : '';
  if (anomalyCfg) anomalyCfg.style.display = mode === 'yolo'    ? 'none' : '';

  const yoloBtn   = document.getElementById('mode-yolo-btn');
  const anomalyBtn = document.getElementById('mode-anomaly-btn');
  if (yoloBtn) {
    yoloBtn.style.borderColor = mode === 'yolo' ? 'var(--accent)' : 'rgba(255,255,255,0.12)';
    yoloBtn.style.background  = mode === 'yolo' ? 'rgba(56,189,248,0.18)' : 'rgba(255,255,255,0.04)';
    yoloBtn.style.color       = mode === 'yolo' ? '#7dd3fc' : 'rgba(255,255,255,0.6)';
  }
  if (anomalyBtn) {
    anomalyBtn.style.borderColor = mode === 'anomaly' ? '#f59e0b' : 'rgba(255,255,255,0.12)';
    anomalyBtn.style.background  = mode === 'anomaly' ? 'rgba(245,158,11,0.15)' : 'rgba(255,255,255,0.04)';
    anomalyBtn.style.color       = mode === 'anomaly' ? '#fcd34d' : 'rgba(255,255,255,0.6)';
  }

  // Update start button
  const startBtn = document.getElementById('start-btn');
  if (startBtn) {
    if (mode === 'anomaly') {
      startBtn.innerHTML = 'Start Anomaly Training';
      startBtn.setAttribute('onclick', 'startAnomalyTraining()');
    } else {
      startBtn.innerHTML = 'Start Training';
      startBtn.setAttribute('onclick', 'startTraining()');
    }
  }

  // Relabel metrics panel for anomaly mode (reuse same DOM elements)
  const m50Row  = document.getElementById('metric-map50')?.closest('.metric-bar');
  const precRow = document.getElementById('metric-precision')?.closest('.metric-bar');
  const recRow  = document.getElementById('metric-recall')?.closest('.metric-bar');
  if (mode === 'anomaly') {
    if (m50Row)  m50Row.querySelector('.metric-bar-label').textContent  = 'MSE Loss';
    if (precRow) precRow.querySelector('.metric-bar-label').textContent = 'Best Loss';
    if (recRow)  recRow.style.display = 'none';
    setAnomalySubMode(window._anomalySubMode || 'ref');
  } else {
    if (m50Row)  m50Row.querySelector('.metric-bar-label').textContent  = 'mAP@0.5';
    if (precRow) precRow.querySelector('.metric-bar-label').textContent = 'Precision';
    if (recRow)  recRow.style.display = '';
    const startRow = document.getElementById('train-start-row');
    if (startRow) startRow.style.display = '';
  }
}

// ── Pi-Sight Anomaly Reference (.npz) controls ────────────────────────────
function setAnomalySubMode(sub) {
  window._anomalySubMode = sub;
  const refSub = document.getElementById('anomaly-ref-sub');
  const aeSub  = document.getElementById('anomaly-ae-sub');
  const startRow = document.getElementById('train-start-row');
  if (refSub) refSub.style.display = sub === 'ref' ? '' : 'none';
  if (aeSub)  aeSub.style.display  = sub === 'ae'  ? '' : 'none';
  if (startRow && window._pipelineMode === 'anomaly') {
    startRow.style.display = sub === 'ae' ? '' : 'none';
  }
  const refBtn = document.getElementById('anom-sub-ref-btn');
  const aeBtn  = document.getElementById('anom-sub-ae-btn');
  if (refBtn) {
    refBtn.style.borderColor = sub === 'ref' ? '#38bdf8' : '#1f4068';
    refBtn.style.background  = sub === 'ref' ? 'rgba(56,189,248,0.14)' : '#11131a';
    refBtn.style.color       = sub === 'ref' ? '#38bdf8' : '#94a3b8';
  }
  if (aeBtn) {
    aeBtn.style.borderColor = sub === 'ae' ? '#38bdf8' : '#1f4068';
    aeBtn.style.background  = sub === 'ae' ? 'rgba(56,189,248,0.14)' : '#11131a';
    aeBtn.style.color       = sub === 'ae' ? '#38bdf8' : '#94a3b8';
  }
  if (sub === 'ref') loadPiSightRefs();
}

function toggleRefCropFields() {
  const on = document.getElementById('ref-crop-enabled')?.checked;
  const box = document.getElementById('ref-crop-fields');
  if (box) box.style.display = on ? 'grid' : 'none';
}

async function loadPiSightRefs() {
  const listEl = document.getElementById('pisight-ref-list');
  const selEl  = document.getElementById('ref-test-model');
  if (!listEl || !State.activeProjectId) return;
  try {
    const items = await API.get(`/api/anomaly/ref/list/${State.activeProjectId}`);
    if (selEl) {
      const prev = selEl.value;
      selEl.innerHTML = '<option value="">-- Select a .npz model --</option>' +
        items.map(it => `<option value="${it.filename}">${it.filename} (${it.backbone}, thr ${it.threshold})</option>`).join('');
      if (prev && items.some(it => it.filename === prev)) selEl.value = prev;
      else if (items.length) selEl.value = items[0].filename;
    }
    if (!items.length) {
      listEl.innerHTML = '<div class="text-muted">No .npz reference files built for this project yet.</div>';
      return;
    }
    listEl.innerHTML = items.map(it => {
      const cropTxt = it.crop ? `Crop (${it.crop.x},${it.crop.y} ${it.crop.w}x${it.crop.h})` : 'Full frame';
      const rangeTxt = (it.train_min != null && it.train_max != null)
        ? `OK ${it.train_min.toFixed(2)}–${it.train_max.toFixed(2)}`
        : '';
      const enc = encodeURIComponent(it.filename);
      const esc = it.filename.replace(/'/g, "\\'");
      return `
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:8px 10px;margin-bottom:6px;
                    background:#11131a;border:1px solid #1f4068;border-radius:6px">
          <div style="flex:1;min-width:170px">
            <div style="font-weight:700;color:#fff;font-family:var(--font-mono);font-size:12px">${it.filename}</div>
            <div style="font-size:10px;color:#94a3b8;margin-top:2px">
              ${it.backbone} (${it.input_size}px) · ${it.n_samples ?? '?'} imgs · ${rangeTxt} · ${cropTxt} · ${it.size_kb} KB
            </div>
          </div>
          <div style="display:flex;align-items:center;gap:4px">
            <span style="font-size:10px;color:#94a3b8">Thr:</span>
            <input type="number" step="0.1" value="${it.threshold}" id="ref-thr-${enc}"
                   class="form-input" style="width:72px;padding:4px 6px;font-size:11px;text-align:center">
            <button type="button" class="btn btn-secondary btn-sm"
                    onclick="updatePiSightRefThreshold('${esc}', document.getElementById('ref-thr-${enc}').value)">
              Save
            </button>
          </div>
          <a class="btn btn-primary btn-sm" style="text-decoration:none"
             href="/api/anomaly/ref/download/${State.activeProjectId}/${enc}" download="${it.filename}">
            Download .npz
          </a>
          <button type="button" class="btn btn-danger btn-sm" onclick="deletePiSightRef('${esc}')">
            Delete
          </button>
        </div>`;
    }).join('');
  } catch (e) {
    listEl.innerHTML = `<div style="color:var(--error)">Error: ${e.message}</div>`;
  }
}

async function buildPiSightRef() {
  if (!State.activeProjectId) return;
  const btn = document.getElementById('ref-build-btn');
  const out = document.getElementById('pisight-ref-build-result');
  const backbone = document.getElementById('ref-backbone')?.value || 'efficientnet_b0';
  const source   = document.getElementById('ref-source')?.value || 'all';
  const filename = document.getElementById('ref-filename')?.value.trim() || 'anomaly_reference.npz';
  const thrRaw   = document.getElementById('ref-threshold')?.value.trim();
  const cropOn   = !!document.getElementById('ref-crop-enabled')?.checked;
  const payload = {
    project_id: State.activeProjectId,
    backbone,
    source,
    filename,
    threshold: thrRaw ? parseFloat(thrRaw) : null,
    crop_enabled: cropOn,
    crop_x: parseInt(document.getElementById('ref-crop-x')?.value || '0', 10) || 0,
    crop_y: parseInt(document.getElementById('ref-crop-y')?.value || '0', 10) || 0,
    crop_w: parseInt(document.getElementById('ref-crop-w')?.value || '0', 10) || 0,
    crop_h: parseInt(document.getElementById('ref-crop-h')?.value || '0', 10) || 0,
  };
  if (btn) { btn.disabled = true; btn.textContent = 'Building .npz...'; }
  if (out) out.innerHTML = '<div class="text-muted">Extracting features and fitting Mahalanobis reference...</div>';
  try {
    const r = await API.post('/api/anomaly/ref/build', payload);
    const reportRows = (r.test_report || []).map(tr => `
      <tr>
        <td style="font-family:var(--font-mono);font-size:11px">${tr.filename}</td>
        <td><span class="tag muted">${tr.group}</span></td>
        <td style="font-family:var(--font-mono);font-weight:700">${tr.score.toFixed(2)}</td>
        <td><span class="tag ${tr.is_anomaly ? 'orange' : 'green'}">${tr.is_anomaly ? 'NG' : 'OK'}</span></td>
      </tr>`).join('');
    if (out) {
      out.innerHTML = `
        <div style="padding:10px 12px;background:rgba(74,222,128,0.08);border:1px solid rgba(74,222,128,0.3);border-radius:6px;font-size:12px">
          <div style="font-weight:700;color:#4ade80;margin-bottom:4px">Built ${r.filename} (${r.size_kb} KB in ${r.elapsed_sec}s on ${r.device})</div>
          <div style="color:#cbd5e1;font-size:11px">
            Samples: <b>${r.n_samples}</b> · Train OK scores: <b>${r.train_min.toFixed(2)} – ${r.train_max.toFixed(2)}</b> · Recorded Threshold: <b>${r.threshold}</b>
          </div>
          ${reportRows ? `
            <table class="table" style="margin-top:8px">
              <thead><tr><th>Split Test Image</th><th>Group</th><th>Score</th><th>Pred</th></tr></thead>
              <tbody>${reportRows}</tbody>
            </table>` : ''}
        </div>`;
    }
    await loadPiSightRefs();
  } catch (e) {
    if (out) out.innerHTML = `<div style="color:var(--error);font-size:12px">Build failed: ${e.message}</div>`;
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = 'Build Reference (.npz)'; }
  }
}

async function updatePiSightRefThreshold(filename, val) {
  const thr = parseFloat(val);
  if (!Number.isFinite(thr) || thr <= 0) { alert('Enter a valid positive threshold.'); return; }
  try {
    await API.post('/api/anomaly/ref/threshold', {
      project_id: State.activeProjectId,
      filename,
      threshold: thr,
    });
    await loadPiSightRefs();
  } catch (e) {
    alert('Update threshold failed: ' + e.message);
  }
}

async function deletePiSightRef(filename) {
  if (!confirm(`Delete ${filename}?`)) return;
  try {
    await API.delete(`/api/anomaly/ref/${State.activeProjectId}/${encodeURIComponent(filename)}`);
    await loadPiSightRefs();
  } catch (e) {
    alert('Delete failed: ' + e.message);
  }
}

async function testPiSightRefImages() {
  const fn = document.getElementById('ref-test-model')?.value;
  const files = document.getElementById('ref-test-files')?.files;
  const out = document.getElementById('pisight-ref-test-result');
  const btn = document.getElementById('ref-test-btn');
  if (!fn) { alert('Select a .npz model first.'); return; }
  if (!files || !files.length) { alert('Choose one or more test images first.'); return; }

  const fd = new FormData();
  fd.append('project_id', String(State.activeProjectId));
  fd.append('filename', fn);
  const thrRaw = document.getElementById('ref-test-thr')?.value.trim();
  if (thrRaw) fd.append('threshold', thrRaw);
  fd.append('use_saved_crop', document.getElementById('ref-test-apply-crop')?.checked ? 'true' : 'false');
  for (const f of files) fd.append('files', f);

  if (btn) { btn.disabled = true; btn.textContent = 'Scoring...'; }
  if (out) out.innerHTML = '<div class="text-muted">Scoring test images...</div>';
  try {
    const r = await API.postForm('/api/anomaly/ref/predict', fd);
    const rows = (r.results || []).map(x => `
      <tr>
        <td style="font-family:var(--font-mono);font-size:11px">${x.filename}</td>
        <td style="font-size:11px;color:#94a3b8">${x.width}×${x.height}</td>
        <td style="font-family:var(--font-mono);font-weight:700;color:${x.is_anomaly ? '#f87171' : '#4ade80'}">${x.score.toFixed(2)}</td>
        <td style="font-family:var(--font-mono);font-size:11px">${x.threshold}</td>
        <td><span class="tag ${x.is_anomaly ? 'orange' : 'green'}">${x.is_anomaly ? 'NG' : 'OK'}</span></td>
      </tr>`).join('');
    const cropNote = r.crop_applied
      ? `Crop applied (${r.crop_applied.x}, ${r.crop_applied.y}, ${r.crop_applied.w}×${r.crop_applied.h})`
      : 'No crop';
    if (out) {
      out.innerHTML = `
        <div style="font-size:11px;color:#94a3b8;margin-bottom:6px">${r.filename} · ${r.backbone} · ${cropNote}</div>
        <table class="table">
          <thead><tr><th>Image</th><th>Dim</th><th>Score</th><th>Threshold</th><th>Result</th></tr></thead>
          <tbody>${rows || '<tr><td colspan="5" class="text-muted">No readable images.</td></tr>'}</tbody>
        </table>`;
    }
  } catch (e) {
    if (out) out.innerHTML = `<div style="color:var(--error);font-size:12px">Scoring failed: ${e.message}</div>`;
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = 'Score Images'; }
  }
}

// ── Anomaly training controls ─────────────────────────────────────────────
function toggleAnomalyAug() {
  const enabled = document.getElementById('cfg-anomaly-aug-enabled')?.checked;
  const fields  = document.getElementById('anomaly-aug-fields');
  if (fields) fields.style.display = enabled ? 'grid' : 'none';
}

async function startAnomalyTraining() {
  if (!State.activeProjectId) return alert('Select a project first');
  try {
    setStatus('TRAINING', 'training');
    const config = {
      project_id:           State.activeProjectId,
      run_name:             document.getElementById('cfg-anomaly-run-name')?.value || 'anomaly',
      backbone:             document.getElementById('cfg-anomaly-backbone')?.value || 'mobilenet_v3_small',
      imgsz:                parseInt(document.getElementById('cfg-anomaly-imgsz')?.value    || '256'),
      patches_per_image:    parseInt(document.getElementById('cfg-anomaly-patches')?.value  || '6'),
      patch_stride_ratio:   0.5,
      use_amp:              document.getElementById('cfg-anomaly-amp')?.checked ?? true,
      epochs:               parseInt(document.getElementById('cfg-anomaly-epochs')?.value || '100'),
      batch_size:           parseInt(document.getElementById('cfg-anomaly-batch')?.value  || '16'),
      lr:                   parseFloat(document.getElementById('cfg-anomaly-lr')?.value   || '0.001'),
      device:               document.getElementById('cfg-anomaly-device')?.value || 'auto',
      freeze_encoder:       document.getElementById('cfg-anomaly-freeze')?.checked ?? true,
      threshold_percentile: parseFloat(document.getElementById('cfg-anomaly-pct')?.value  || '95'),
      aug_enabled:    document.getElementById('cfg-anomaly-aug-enabled')?.checked ?? true,
      aug_hflip:      parseFloat(document.getElementById('cfg-anomaly-aug-hflip')?.value      || '0.5'),
      aug_vflip:      parseFloat(document.getElementById('cfg-anomaly-aug-vflip')?.value      || '0.0'),
      aug_rotation:   parseFloat(document.getElementById('cfg-anomaly-aug-rotation')?.value   || '10'),
      aug_brightness: parseFloat(document.getElementById('cfg-anomaly-aug-brightness')?.value || '0.2'),
      aug_contrast:   parseFloat(document.getElementById('cfg-anomaly-aug-contrast')?.value   || '0.2'),
      aug_saturation: parseFloat(document.getElementById('cfg-anomaly-aug-saturation')?.value || '0.2'),
    };
    const run = await API.post('/api/anomaly/start', config);
    _currentRunId = run.id;
    alert(`Anomaly training started! Run ID: ${run.id}`);
    renderPage('train');
  } catch (e) {
    setStatus('READY', 'ready');
    alert('Error starting anomaly training: ' + e.message);
  }
}

async function stopAnomalyTraining(runId) {
  if (!confirm('Stop anomaly training?')) return;
  const btn = document.querySelector(`button[onclick="stopAnomalyTraining(${runId})"]`);
  if (btn) { btn.disabled = true; btn.textContent = 'Stopping...'; }
  try {
    await API.post(`/api/anomaly/stop/${runId}`);
  } catch (e) {
    alert('Failed to stop: ' + e.message);
    if (btn) { btn.disabled = false; btn.textContent = 'Stop'; }
    return;
  }
  setStatus('STOPPING', 'training');
}

async function deleteAnomalyRun(runId) {
  if (!confirm(`Delete anomaly run #${runId}?`)) return;
  try {
    await API.delete(`/api/anomaly/runs/${runId}`);
    renderPage('train');
  } catch (e) {
    alert('Error deleting run: ' + e.message);
  }
}

function connectAnomalyWS(runId) {
  if (_trainingPoller) clearInterval(_trainingPoller);
  _trainingPoller = setInterval(async () => {
    try {
      const data = await API.get(`/api/anomaly/status/${runId}`);
      if (data.metrics && Object.keys(data.metrics).length > 0) updateAnomalyMetrics(data.metrics);
      updateRunStatus(data.status);
      if (['done', 'failed', 'stopped'].includes(data.status)) {
        clearInterval(_trainingPoller);
        _trainingPoller = null;
        setStatus('READY', 'ready');
        renderPage('train');
      }
    } catch (e) {}
  }, 2000);

  if (_trainingWS) _trainingWS.close();
  try {
    const wsUrl = `ws://${window.location.host}/api/anomaly/ws/${runId}`;
    _trainingWS = new WebSocket(wsUrl);
    _trainingWS.onmessage = (e) => {
      const data = JSON.parse(e.data);
      if (data.log_lines) updateLog(data.log_lines);
      if (data.metrics && typeof data.metrics.epoch === 'number') updateAnomalyMetrics(data.metrics);
    };
    _trainingWS.onerror = () => { _trainingWS = null; };
  } catch (e) {}
}

function updateAnomalyMetrics(m) {
  if (!m || typeof m.epoch !== 'number') return;
  // Reuse existing YOLO metric DOM elements (relabeled by setTopMode)
  const lossEl  = document.getElementById('metric-map50');
  const barLoss = document.getElementById('bar-map50');
  const bestEl  = document.getElementById('metric-precision');
  const barBest = document.getElementById('bar-precision');
  if (lossEl)  lossEl.textContent  = m.loss      != null ? m.loss.toFixed(6)      : '—';
  if (bestEl)  bestEl.textContent  = m.best_loss  != null ? m.best_loss.toFixed(6) : '—';
  // Inverted fill: lower loss = more progress
  if (barLoss) barLoss.style.width = Math.min(95, Math.max(3, (1 - (m.loss || 0.05) / 0.05) * 100)) + '%';
  if (barBest) barBest.style.width = '80%';
  const epochEl  = document.getElementById('metric-epoch');
  const epochBar = document.getElementById('bar-epoch');
  if (epochEl)  epochEl.textContent = `${m.epoch} / ${m.epochs}`;
  if (epochBar) epochBar.style.width = Math.round(m.epoch / m.epochs * 100) + '%';
  const etaEl     = document.getElementById('metric-eta');
  const elapsedEl = document.getElementById('metric-elapsed');
  if (etaEl)     etaEl.textContent     = m.eta     || '—';
  if (elapsedEl) elapsedEl.textContent = m.elapsed || '—';
}

// ── Anomaly results ───────────────────────────────────────────────────────
async function exportAnomaly(runId) {
  const box = document.getElementById(`anomaly-export-${runId}`);
  box.innerHTML = '<span class="text-muted" style="font-size:12px">Exporting to ONNX…</span>';
  try {
    const r = await API.post(`/api/anomaly/export/${runId}`, {});
    const zip = r.bundle;
    box.innerHTML = `
      <span class="tag green">Exported (${r.size_mb} MB)</span>
      <a class="btn btn-secondary btn-sm" style="margin-left:8px"
         href="/api/export/download?path=${encodeURIComponent(zip)}" download>↓ Download bundle (.zip)</a>
      <div class="text-muted" style="font-size:11px;margin-top:8px">
        Bundle = ONNX + sidecar (patch ${r.patch_size}px, threshold ${r.threshold.toFixed(5)}) + threshold.json.
      </div>`;
  } catch (e) {
    box.innerHTML = `<span style="color:var(--error);font-size:12px">${e.message}</span>`;
  }
}

async function loadAnomalyResults(runId) {
  const container = document.getElementById('results-body');
  if (!container) return;
  container.innerHTML = '<div class="text-muted" style="padding:24px">Loading anomaly results...</div>';

  let data;
  try { data = await API.get(`/api/anomaly/results/${runId}`); }
  catch (e) {
    container.innerHTML = `<div class="empty-state"><div class="empty-icon">WARN</div><p>${e.message}</p></div>`;
    return;
  }

  const thr       = data.anomaly_threshold != null ? data.anomaly_threshold.toFixed(6) : '—';
  const pct       = data.threshold_data?.percentile || 95;
  const lossStr   = data.best_loss < 999 ? data.best_loss.toFixed(6) : '—';

  container.innerHTML = `
    <div class="card section-gap">
      <div class="card-header"><div class="card-title">Anomaly Model — Run #${runId} (${data.backbone})</div></div>
      <div class="card-body">
        <div style="display:flex;gap:12px;flex-wrap:wrap">
          ${[
            ['Best Loss (MSE)',           lossStr,      '#f59e0b'],
            [`Threshold (${pct}th pct)`,  thr,          '#ef4444'],
            ['Backbone',                  data.backbone,'var(--accent)'],
            ['Epochs',                    data.epochs,  'var(--text-primary)'],
          ].map(([label, val, color]) => `
            <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);border-radius:10px;padding:12px 18px;min-width:130px;text-align:center">
              <div style="font-size:11px;color:var(--text-muted);margin-bottom:4px">${label}</div>
              <div style="font-size:20px;font-weight:700;font-family:monospace;color:${color}">${val}</div>
            </div>`).join('')}
        </div>
      </div>
    </div>

    <div class="card section-gap">
      <div class="card-header"><div class="card-title">Export Model</div></div>
      <div class="card-body">
        <div class="text-muted" style="font-size:12px;margin-bottom:12px">
          Exports the autoencoder to ONNX and bundles it with the decision threshold.
          The threshold is inside the bundle — without it the model has no notion of
          "anomalous".
        </div>
        <div id="anomaly-export-${runId}">
          ${data.exported
            ? `<span class="tag green">Exported</span>
               <a class="btn btn-secondary btn-sm" style="margin-left:8px"
                  href="/api/export/download?path=${encodeURIComponent((data.onnx_path||'').replace(/\.onnx$/,'_bundle.zip'))}"
                  download>↓ Download bundle (.zip)</a>
               <button class="btn btn-secondary btn-sm" style="margin-left:6px"
                       onclick="exportAnomaly(${runId})">↻ Re-export</button>`
            : `<button class="btn btn-primary" onclick="exportAnomaly(${runId})">Export to ONNX</button>`}
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-header"><div class="card-title">Charts & Sample Heatmaps</div></div>
      <div class="card-body" style="columns:2 400px;column-gap:16px">
        ${data.available_charts.map(f => `
          <div style="break-inside:avoid;background:var(--card-bg);border:1px solid rgba(255,255,255,0.07);border-radius:12px;overflow:hidden;margin-bottom:16px">
            <div style="padding:10px 14px;border-bottom:1px solid rgba(255,255,255,0.06)"><span style="font-size:13px;font-weight:600">Training Loss Curve</span></div>
            <div style="padding:10px;text-align:center">
              <img src="/api/anomaly/image/${runId}/${f}" style="max-width:100%;border-radius:6px;cursor:zoom-in" onclick="openImgModal(this.src)" loading="lazy">
            </div>
          </div>`).join('')}
        ${data.sample_heatmaps.map(f => `
          <div style="break-inside:avoid;background:var(--card-bg);border:1px solid rgba(255,255,255,0.07);border-radius:12px;overflow:hidden;margin-bottom:16px">
            <div style="padding:10px 14px;border-bottom:1px solid rgba(255,255,255,0.06)"><span style="font-size:13px;font-weight:600">Sample Heatmap</span></div>
            <div style="padding:10px;text-align:center">
              <img src="/api/anomaly/image/${runId}/${f}" style="max-width:100%;border-radius:6px;cursor:zoom-in" onclick="openImgModal(this.src)" loading="lazy">
            </div>
          </div>`).join('')}
        ${!data.available_charts.length && !data.sample_heatmaps.length
          ? '<p class="text-muted">No charts yet — training may still be computing</p>' : ''}
      </div>
    </div>

    <div class="card section-gap">
      <div class="card-header"><div class="card-title">Test Anomaly Detection</div></div>
      <div class="card-body">
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px">
          <div>
            <div id="anomaly-drop-${runId}"
              style="border:2px dashed rgba(255,255,255,0.15);border-radius:8px;padding:30px 20px;text-align:center;cursor:pointer;transition:border-color .2s"
              onclick="document.getElementById('anomaly-file-${runId}').click()"
              ondragover="event.preventDefault();this.style.borderColor='var(--accent)'"
              ondragleave="this.style.borderColor='rgba(255,255,255,0.15)'"
              ondrop="handleAnomalyDrop(event,${runId})">
              <div style="font-size:12px;font-weight:700;color:#38bdf8;font-family:var(--font-mono);margin-bottom:8px">[IMAGE]</div>
              <div style="color:var(--text-muted);font-size:13px">Drop or click to upload test image</div>
              <div id="anomaly-fname-${runId}" style="margin-top:6px;font-size:12px;color:var(--accent)"></div>
            </div>
            <input type="file" id="anomaly-file-${runId}" accept="image/*" style="display:none"
              onchange="runAnomalyPredict(${runId}, this.files[0])">
          </div>
          <div id="anomaly-result-${runId}" style="display:flex;align-items:center;justify-content:center;min-height:180px">
            <div class="text-muted" style="font-size:12px">Result appears here</div>
          </div>
        </div>
      </div>
    </div>

    <div class="card section-gap">
      <div class="card-header">
        <div class="card-title">Evaluate Accuracy (Batch)</div>
        <span class="tag muted">test_ok + test_ng folders</span>
      </div>
      <div class="card-body">
        <p class="text-muted" style="font-size:12px;margin-bottom:12px">
          Requires images in <b>Test OK</b> and <b>Test NG</b> folders (set them up in the Split page).
          Runs sliding-window inference on every image and computes precision / recall / F1 / AUC-ROC.
        </p>
        <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap">
          <div class="form-group" style="margin:0;display:flex;align-items:center;gap:8px">
            <label class="form-label" style="margin:0;white-space:nowrap">Threshold override</label>
            <input id="eval-thr-${runId}" class="form-input" type="number" step="0.00001" placeholder="auto"
              style="width:110px">
          </div>
          <button class="btn btn-primary" onclick="evaluateAnomaly(${runId})"
            style="background:rgba(56,189,248,0.8);white-space:nowrap">
            Run Evaluation
          </button>
        </div>
        <div id="eval-result-${runId}" style="margin-top:16px"></div>
      </div>
    </div>`;
}

function handleAnomalyDrop(e, runId) {
  e.preventDefault();
  const drop = document.getElementById(`anomaly-drop-${runId}`);
  if (drop) drop.style.borderColor = 'rgba(255,255,255,0.15)';
  const file = e.dataTransfer?.files?.[0];
  if (file) runAnomalyPredict(runId, file);
}

async function runAnomalyPredict(runId, file) {
  if (!file) return;
  const fnameEl = document.getElementById(`anomaly-fname-${runId}`);
  if (fnameEl) fnameEl.textContent = file.name;
  const result = document.getElementById(`anomaly-result-${runId}`);
  if (result) result.innerHTML = '<div class="text-muted" style="text-align:center">Running inference...</div>';

  const form = new FormData();
  form.append('file', file);
  try {
    const data = await API.postForm(`/api/anomaly/predict/${runId}`, form);
    const color  = data.verdict === 'ANOMALY' ? '#ef4444' : '#22c55e';
    const imgSrc = `data:image/jpeg;base64,${data.heatmap_b64}`;
    if (result) result.innerHTML = `
      <div style="width:100%">
        <img src="${imgSrc}" style="width:100%;border-radius:8px;cursor:zoom-in" onclick="openImgModal(this.src)">
        <div style="margin-top:8px;display:flex;align-items:center;gap:12px;flex-wrap:wrap">
          <span style="font-size:18px;font-weight:700;color:${color}">${data.verdict}</span>
          <span style="font-family:monospace;font-size:12px;color:var(--text-muted)">score: ${data.score.toFixed(6)}</span>
          <span style="font-family:monospace;font-size:12px;color:var(--text-muted)">threshold: ${data.threshold.toFixed(6)}</span>
        </div>
      </div>`;
  } catch (e) {
    if (result) result.innerHTML = `<div style="color:var(--error)">Error: ${e.message}</div>`;
  }
}

async function evaluateAnomaly(runId) {
  const resultEl = document.getElementById(`eval-result-${runId}`);
  if (!resultEl) return;
  resultEl.innerHTML = '<div class="text-muted" style="text-align:center">Running batch evaluation — this may take a few minutes…</div>';

  const thrInput = document.getElementById(`eval-thr-${runId}`);
  const thrVal   = thrInput?.value ? parseFloat(thrInput.value) : null;
  const qs       = thrVal !== null ? `?threshold_override=${thrVal}` : '';

  try {
    const d = await API.post(`/api/anomaly/evaluate/${runId}${qs}`, {});

    const pct  = v => (v * 100).toFixed(1) + '%';
    const f4   = v => (v == null ? '—' : v.toFixed(6));

    // Confusion matrix cells
    const cm = [
      ['',             'Pred NORMAL',        'Pred ANOMALY'],
      ['Actual OK',    `<b style="color:#22c55e">${d.tn}</b>`, `<b style="color:#ef4444">${d.fp}</b>`],
      ['Actual NG',    `<b style="color:#ef4444">${d.fn}</b>`, `<b style="color:#22c55e">${d.tp}</b>`],
    ];
    const cmHTML = cm.map((row, ri) => `<tr>${row.map((cell, ci) => {
      const bg = ri === 0 || ci === 0 ? 'background:rgba(255,255,255,0.05)' : '';
      return `<td style="padding:8px 14px;border:1px solid rgba(255,255,255,0.1);${bg};font-size:13px;text-align:center">${cell}</td>`;
    }).join('')}</tr>`).join('');

    // Simple ROC curve via SVG
    const roc = d.roc_curve;
    const W = 200, H = 160, pad = 24;
    const px = f => pad + f * (W - pad * 2);
    const py = f => H - pad - f * (H - pad * 2);
    const pts = roc.fpr.map((x, i) => `${px(x).toFixed(1)},${py(roc.tpr[i]).toFixed(1)}`).join(' ');
    const rocSvg = `<svg width="${W}" height="${H}" style="display:block">
      <line x1="${pad}" y1="${pad}" x2="${W-pad}" y2="${H-pad}" stroke="rgba(255,255,255,0.15)" stroke-dasharray="4"/>
      <polyline points="${pts}" fill="none" stroke="#38bdf8" stroke-width="1.5"/>
      <text x="${pad}" y="${H-4}" fill="rgba(255,255,255,0.4)" font-size="10">FPR</text>
      <text x="4" y="${pad+8}" fill="rgba(255,255,255,0.4)" font-size="10">TPR</text>
      <text x="${W/2-18}" y="${pad-4}" fill="#38bdf8" font-size="11">AUC=${d.auc_roc.toFixed(3)}</text>
    </svg>`;

    resultEl.innerHTML = `
      <div style="display:grid;grid-template-columns:auto auto 1fr;gap:20px;align-items:start">
        <div>
          <div style="font-size:11px;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:.07em">Metrics</div>
          <table style="border-collapse:collapse;font-size:13px">
            ${[
              ['Accuracy',  pct(d.accuracy), '#fff'],
              ['Precision', pct(d.precision), d.precision >= 0.8 ? '#22c55e' : '#f59e0b'],
              ['Recall',    pct(d.recall),    d.recall    >= 0.8 ? '#22c55e' : '#f59e0b'],
              ['F1 Score',  d.f1.toFixed(4),  d.f1        >= 0.8 ? '#22c55e' : '#f59e0b'],
              ['AUC-ROC',   d.auc_roc.toFixed(4), d.auc_roc >= 0.8 ? '#22c55e' : '#f59e0b'],
            ].map(([k,v,c]) => `<tr>
              <td style="padding:5px 12px 5px 0;color:var(--text-muted)">${k}</td>
              <td style="padding:5px 0;font-weight:700;color:${c};font-family:monospace">${v}</td>
            </tr>`).join('')}
          </table>
          <div style="margin-top:8px;font-size:11px;color:var(--text-muted)">
            Test OK: ${d.n_ok} · Test NG: ${d.n_ng}<br>
            Threshold: ${d.threshold.toFixed(6)}
          </div>
        </div>
        <div>
          <div style="font-size:11px;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:.07em">Confusion Matrix</div>
          <table style="border-collapse:collapse">${cmHTML}</table>
        </div>
        <div>
          <div style="font-size:11px;color:var(--text-muted);margin-bottom:8px;text-transform:uppercase;letter-spacing:.07em">ROC Curve</div>
          ${rocSvg}
        </div>
      </div>
      ${d.score_stats ? `<div style="margin-top:12px;font-size:11px;color:var(--text-muted);display:flex;gap:20px;flex-wrap:wrap">
        <span>OK mean: <b>${f4(d.score_stats.ok_mean)}</b> max: <b>${f4(d.score_stats.ok_max)}</b></span>
        <span>NG mean: <b>${f4(d.score_stats.ng_mean)}</b> min: <b>${f4(d.score_stats.ng_min)}</b></span>
      </div>` : ''}`;
  } catch (e) {
    resultEl.innerHTML = `<div style="color:var(--error);font-size:12px">Error: ${e.message}</div>`;
  }
}
