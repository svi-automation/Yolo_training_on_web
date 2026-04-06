/**
 * Annotations + Export page JS
 */

// ── Export Page ────────────────────────────────────────────────────────────
async function renderExport(el) {
  let runs = [];
  if (State.activeProjectId) {
    try { runs = await API.get(`/api/training/runs/${State.activeProjectId}`); } catch(e) {}
  }
  // Show all runs that may have weights saved (done, stopped, interrupted — exclude pending/failed with no weights)
  const exportableRuns = runs.filter(r => ['done', 'running', 'stopped', 'interrupted'].includes(r.status));

  // Check which runs actually have best.pt by trying the results endpoint
  // We'll show all and let the server give clear error if weights missing

  el.innerHTML = `
    <div class="card section-gap">
      <div class="card-header"><div class="card-title">Select Training Run</div></div>
      <div class="card-body">
        <div class="form-group">
          <label class="form-label">Training Run</label>
          <select class="form-select" id="export-run-id">
            <option value="">— Select run —</option>
            ${exportableRuns.length === 0
              ? '<option disabled>No runs with saved weights yet</option>'
              : exportableRuns.map(r => `
              <option value="${r.id}">Run #${r.id} — ${r.model_variant} — ${r.status} — mAP: ${r.best_map.toFixed(3)}</option>
            `).join('')}
          </select>
        </div>
        <div class="config-grid">
          <div class="form-group">
            <label class="form-label">Image Size</label>
            <input class="form-input" id="export-imgsz" type="number" value="640" min="32" step="32" placeholder="e.g. 640">
          </div>
        </div>
      </div>
    </div>

    <div class="card section-gap">
      <div class="card-header"><div class="card-title">Export Format</div></div>
      <div class="card-body">
        <div class="export-options">
          <div class="export-card" onclick="doExport('pt')">
            <div class="export-icon">🔥</div>
            <div class="export-name">PyTorch (.pt)</div>
            <div class="export-desc">Native weights for inference</div>
          </div>
          <div class="export-card" onclick="doExport('onnx')">
            <div class="export-icon">🧠</div>
            <div class="export-name">ONNX</div>
            <div class="export-desc">Cross-platform deployment</div>
          </div>
          <div class="export-card" onclick="doExport('torchscript')">
            <div class="export-icon">📜</div>
            <div class="export-name">TorchScript</div>
            <div class="export-desc">Optimized PyTorch</div>
          </div>
          <div class="export-card" onclick="doExport('tflite')">
            <div class="export-icon">📱</div>
            <div class="export-name">TFLite</div>
            <div class="export-desc">Mobile & embedded</div>
          </div>
          <div class="export-card" onclick="doExport('coreml')">
            <div class="export-icon">🍎</div>
            <div class="export-name">CoreML</div>
            <div class="export-desc">Apple iOS / macOS</div>
          </div>
          <div class="export-card" onclick="doExport('engine')">
            <div class="export-icon">⚡</div>
            <div class="export-name">TensorRT</div>
            <div class="export-desc">Max NVIDIA GPU speed</div>
          </div>
        </div>
        <div id="export-result" class="mt-16"></div>
      </div>
    </div>`;
}

async function doExport(format) {
  const runId = document.getElementById('export-run-id')?.value;
  if (!runId) return alert('Select a training run first');
  const result = document.getElementById('export-result');

  // Disable all export cards during export
  document.querySelectorAll('.export-card').forEach(c => {
    c.style.pointerEvents = 'none'; c.style.opacity = '0.5';
  });
  result.innerHTML = `
    <div style="display:flex;align-items:center;gap:10px;padding:14px;background:rgba(255,255,255,0.04);border-radius:8px;border:1px solid rgba(255,255,255,0.08)">
      <div style="width:16px;height:16px;border:2px solid var(--accent);border-top-color:transparent;border-radius:50%;animation:spin 0.8s linear infinite;flex-shrink:0"></div>
      <span class="text-muted">Exporting as <strong>${format.toUpperCase()}</strong>... This may take several minutes for large models.</span>
    </div>`;

  try {
    const r = await API.post('/api/export/', {
      run_id: parseInt(runId),
      format,
      imgsz: parseInt(document.getElementById('export-imgsz')?.value || '640'),
      half:  false,
    });
    result.innerHTML = `
      <div class="tag green mb-12">✓ Export complete</div>
      <div class="card" style="margin-top:12px">
        <div class="card-body">
          <div class="flex-between">
            <div>
              <div style="font-weight:600;margin-bottom:4px">${r.format.toUpperCase()} &mdash; ${r.file_size_mb} MB</div>
              <div class="text-muted" style="font-size:11px;word-break:break-all">${r.output_path}</div>
            </div>
            <a class="btn btn-primary btn-sm" href="/api/export/download?path=${encodeURIComponent(r.output_path)}" download>⬇ Download</a>
          </div>
        </div>
      </div>`;
  } catch(e) {
    result.innerHTML = `<div style="color:var(--error);padding:12px;background:rgba(239,68,68,0.08);border-radius:8px;border:1px solid rgba(239,68,68,0.2)">❌ Export failed: ${e.message}</div>`;
  } finally {
    document.querySelectorAll('.export-card').forEach(c => {
      c.style.pointerEvents = ''; c.style.opacity = '';
    });
  }
}
