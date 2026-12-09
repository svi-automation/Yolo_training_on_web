// auth.js — sign-in, the signed-in user, the GPU job queue, and user admin.

let Me = null;              // {id, username, role} once signed in
let _jobsPoller = null;

// ── Sign in / out ───────────────────────────────────────────────────────────

const REMEMBER_KEY = 'vf_remember_user';   // the USERNAME only — never the password
let _authMode = 'signin';                  // 'signin' | 'signup' | 'reset'

const _AUTH_BTN = { signin: 'Sign in', signup: 'Create account', reset: 'Reset password' };

/** Swap the single login form between signing in, registering and resetting. */
function setAuthMode(mode) {
  _authMode = mode;
  const signup = mode === 'signup', reset = mode === 'reset', signin = mode === 'signin';

  document.getElementById('tab-signin').classList.toggle('active', signin);
  document.getElementById('tab-signup').classList.toggle('active', signup);
  document.getElementById('login-sub').textContent =
    signup ? 'Create an account' : reset ? 'Reset your password with your recovery code'
                                         : 'Sign in to continue';
  document.getElementById('login-btn').textContent = _AUTH_BTN[mode];
  document.getElementById('pass-label').textContent =
    signup ? 'Choose a password' : reset ? 'New password' : 'Password';
  document.getElementById('login-pass').setAttribute(
    'autocomplete', signin ? 'current-password' : 'new-password');

  // "Remember me" is about an existing session; sign-up and reset log you straight in.
  document.getElementById('signup-extra').classList.toggle('hidden', signin);
  document.getElementById('signup-note').classList.toggle('hidden', !signup);
  document.getElementById('reset-extra').classList.toggle('hidden', !reset);
  document.getElementById('reset-note').classList.toggle('hidden', !reset);
  document.getElementById('remember-row').classList.toggle('hidden', !signin);
  document.getElementById('remember-note').classList.toggle('hidden', !signin);
  document.getElementById('forgot-note').classList.toggle('hidden', !signin);

  document.getElementById('login-error').style.display = 'none';
  document.getElementById('login-pass').value = '';
  document.getElementById('login-pass2').value = '';
  document.getElementById('login-code').value = '';
}

async function doResetPassword() {
  const btn = document.getElementById('login-btn');
  const err = document.getElementById('login-error');
  const username = document.getElementById('login-user').value.trim();
  const recovery_code = document.getElementById('login-code').value.trim();
  const new_password = document.getElementById('login-pass').value;
  const fail = (msg) => { err.textContent = msg; err.style.display = 'block'; return false; };

  err.style.display = 'none';
  if (!username || !recovery_code) return fail('Enter your username and recovery code');
  if (new_password !== document.getElementById('login-pass2').value)
    return fail('The two passwords do not match');
  if (new_password.length < 8) return fail('Password must be at least 8 characters');

  btn.disabled = true;
  btn.textContent = 'Resetting…';
  try {
    const r = await API.post('/api/auth/reset-password', { username, recovery_code, new_password });
    Me = { id: r.id, username: r.username, role: r.role };
    setAuthMode('signin');
    hideLogin();
    await startApp();
    showRecoveryCode(r.recovery_code, 'Password reset. Your old recovery code is used up — here is the new one.');
  } catch (e) {
    fail(e.message || 'Reset failed');
  } finally {
    btn.disabled = false;
    btn.textContent = _AUTH_BTN[_authMode];
  }
  return false;
}

// ── Recovery code — shown once, the only way to reset without an admin ─────

function showRecoveryCode(code, lead) {
  openModal('Your recovery code', `
    <div class="text-muted" style="font-size:12px;margin-bottom:10px">${_esc(lead)}</div>
    <div style="font-family:'Space Mono',monospace;font-size:22px;text-align:center;
                letter-spacing:2px;padding:14px;border:1px dashed var(--border);border-radius:8px;
                user-select:all">${_esc(code)}</div>
    <div class="text-muted" style="font-size:11px;margin:10px 0 14px">
      Write it down or save it somewhere safe. It is shown <strong>only now</strong>.
      Forgot your password? Login page → <em>Forgot password? Reset</em> → username + this code.
      Each code works once; you get a new one after using it.
    </div>
    <div class="flex gap-8" style="justify-content:flex-end">
      <button class="btn btn-secondary" onclick="navigator.clipboard?.writeText('${_esc(code)}')">Copy</button>
      <button class="btn btn-primary" onclick="closeModal()">I saved it</button>
    </div>`);
}

async function newRecoveryCode() {
  if (!confirm('Create a new recovery code? Your old code will stop working.')) return;
  try {
    const { recovery_code } = await API.post('/api/auth/recovery-code', {});
    showRecoveryCode(recovery_code, 'New recovery code created. The old one no longer works.');
  } catch (e) { alert(e.message); }
}

/** Existing accounts predate recovery codes — offer one once after sign-in. */
async function _offerRecoveryCode() {
  try {
    const { exists } = await API.get('/api/auth/recovery-code');
    if (exists) return;
    const { recovery_code } = await API.post('/api/auth/recovery-code', {});
    showRecoveryCode(recovery_code,
      'Your account has no recovery code yet. With it you can reset a forgotten password yourself.');
  } catch (e) { /* not fatal */ }
}

/** Hide the Sign-up tab entirely when the admin has turned self-registration off. */
async function refreshSignupTab() {
  try {
    const { allowed } = await API.get('/api/auth/signup-allowed');
    document.getElementById('login-tabs').style.display = allowed ? 'flex' : 'none';
    if (!allowed && _authMode === 'signup') setAuthMode('signin');
  } catch (e) {
    document.getElementById('login-tabs').style.display = 'none';
  }
}

async function doLogin(ev) {
  ev.preventDefault();
  if (_authMode === 'signup') return doSignup();
  if (_authMode === 'reset') return doResetPassword();

  const btn = document.getElementById('login-btn');
  const err = document.getElementById('login-error');
  const username = document.getElementById('login-user').value.trim();
  const remember = document.getElementById('login-remember').checked;

  err.style.display = 'none';
  btn.disabled = true;
  btn.textContent = 'Signing in…';
  try {
    Me = await API.post('/api/auth/login', {
      username,
      password: document.getElementById('login-pass').value,
      // Server-side this decides whether the session cookie is persistent (14 days) or
      // dies with the browser. The password is never kept anywhere.
      remember,
    });
    if (remember) localStorage.setItem(REMEMBER_KEY, username);
    else localStorage.removeItem(REMEMBER_KEY);

    document.getElementById('login-pass').value = '';
    hideLogin();
    await startApp();
    _offerRecoveryCode();
  } catch (e) {
    err.textContent = e.message || 'Sign-in failed';
    err.style.display = 'block';
  } finally {
    btn.disabled = false;
    btn.textContent = 'Sign in';
  }
  return false;
}

async function doSignup() {
  const btn = document.getElementById('login-btn');
  const err = document.getElementById('login-error');
  const username = document.getElementById('login-user').value.trim();
  const password = document.getElementById('login-pass').value;
  const confirm = document.getElementById('login-pass2').value;

  const fail = (msg) => {
    err.textContent = msg;
    err.style.display = 'block';
    btn.disabled = false;
    btn.textContent = 'Create account';
    return false;
  };

  err.style.display = 'none';
  btn.disabled = true;
  btn.textContent = 'Creating…';

  // Caught here so a typo does not cost a round trip — the server checks again anyway.
  if (password !== confirm) return fail('The two passwords do not match');
  if (password.length < 8) return fail('Password must be at least 8 characters');

  try {
    const r = await API.post('/api/auth/signup', { username, password });
    Me = { id: r.id, username: r.username, role: r.role };
    document.getElementById('login-pass').value = '';
    document.getElementById('login-pass2').value = '';
    hideLogin();
    await startApp();          // signup signs you in — no second trip through the form
    if (r.recovery_code) showRecoveryCode(r.recovery_code,
      'Account created. Keep this code — it lets you reset a forgotten password yourself.');
  } catch (e) {
    return fail(e.message || 'Could not create the account');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Create account';
  }
  return false;
}

async function doLogout() {
  try { await API.post('/api/auth/logout', {}); } catch (e) {}
  Me = null;
  if (_jobsPoller) { clearInterval(_jobsPoller); _jobsPoller = null; }
  location.reload();          // clearest possible reset — no stale project state
}

function showLogin() {
  document.getElementById('login-overlay').style.display = 'flex';
  setAuthMode('signin');
  refreshSignupTab();

  // Prefill the remembered username and jump straight to the password, so "remember me"
  // still saves a step even once the session cookie has expired.
  const saved = localStorage.getItem(REMEMBER_KEY);
  const userEl = document.getElementById('login-user');
  const passEl = document.getElementById('login-pass');
  const rememberEl = document.getElementById('login-remember');
  if (saved) {
    userEl.value = saved;
    rememberEl.checked = true;
    setTimeout(() => passEl?.focus(), 0);
  } else {
    setTimeout(() => userEl?.focus(), 0);
  }
}

/** Login page "Forgot password?" — files a request the admin sees on the Users page. */
async function requestPwReset(ev) {
  ev.preventDefault();
  const username = (document.getElementById('login-user').value.trim()
    || prompt('Username to reset:') || '').trim();
  if (!username) return;
  try {
    await API.post('/api/auth/reset-request', { username });
    alert(`Reset request sent for "${username}".\nAn admin will set a new password for you — ask them for it.`);
  } catch (e) {
    alert(e.message);
  }
}

function hideLogin() {
  document.getElementById('login-overlay').style.display = 'none';
}

// ── Forgot password — set a new one for yourself ────────────────────────────
// Only the new password is asked for. Being signed in is the authorisation. The
// show-password toggle is there because there is no confirm field: a typo here would
// otherwise lock you out until an admin reset it.

function openChangePasswordModal() {
  openModal('Forgot password', `
    <div class="form-group">
      <label class="form-label">New password</label>
      <input class="form-input" id="cp-new" type="password" autocomplete="new-password" autofocus>
      <label style="display:flex;align-items:center;gap:6px;font-size:11px;cursor:pointer;
                    margin-top:6px;color:var(--text-muted)">
        <input type="checkbox" id="cp-show" onchange="_toggleNewPw(this.checked)">
        Show password
      </label>
      <div class="text-muted" style="font-size:11px;margin-top:6px">
        At least 8 characters. Signed in as <strong>${_esc(Me.username)}</strong> —
        this replaces your password immediately.
      </div>
    </div>
    <div id="cp-err" style="display:none;color:var(--error);font-size:12px;margin-bottom:8px"></div>
    <div class="flex gap-8" style="justify-content:flex-end">
      <button class="btn btn-secondary" style="margin-right:auto" onclick="newRecoveryCode()"
              title="For resetting a forgotten password from the login page">New recovery code</button>
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-primary" onclick="submitChangePassword()">Set new password</button>
    </div>`);

  document.getElementById('cp-new').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); submitChangePassword(); }
  });
}

function _toggleNewPw(show) {
  document.getElementById('cp-new').type = show ? 'text' : 'password';
}

async function submitChangePassword() {
  const err = document.getElementById('cp-err');
  const nw = document.getElementById('cp-new').value;
  const show = (m) => { err.textContent = m; err.style.display = 'block'; };
  err.style.display = 'none';

  if (nw.length < 8) return show('Password must be at least 8 characters');

  try {
    await API.post('/api/auth/change-password', { new_password: nw });
    closeModal();
    // Remember the username so the next sign-in only needs the new password.
    localStorage.setItem(REMEMBER_KEY, Me.username);
    alert('Password updated. Use it the next time you sign in.');
  } catch (e) {
    show(e.message);
  }
}

/** Reflect the signed-in user in the sidebar and reveal admin-only nav. */
function applyIdentity() {
  document.getElementById('me-name').textContent = Me.username;
  document.getElementById('me-role').textContent =
    Me.role === 'admin' ? 'admin — sees all projects' : 'user';
  document.getElementById('nav-users').classList.toggle('hidden', Me.role !== 'admin');
}

// ── GPU job queue ───────────────────────────────────────────────────────────

function startJobsPoller() {
  if (_jobsPoller) clearInterval(_jobsPoller);
  let _jobsInFlight = false;
  const tick = async () => {
    if (document.hidden || _jobsInFlight) return;
    _jobsInFlight = true;
    try {
      const j = await API.get('/api/jobs/');
      window._jobs = j;
      const badge = document.getElementById('jobs-badge');
      const runCount = (j.running && j.running.length) || 0;
      const n = runCount + j.queue_length;
      if (badge) {
        badge.style.display = n ? '' : 'none';
        badge.textContent = n;
        badge.style.background = j.busy ? 'var(--warn,#f59e0b)' : '';
      }
      // Repaint the queue page only when it changed; always tick the elapsed timers.
      if (State.currentPage === 'jobs') { _paintJobs(j); _tickJobTimers(); }
    } catch (e) { /* 401 is handled centrally by API.get */ }
    finally { _jobsInFlight = false; }
  };
  tick();
  _jobsPoller = setInterval(tick, 3000);
}

async function renderJobs(el) {
  el.innerHTML = `<div id="jobs-body"></div>`;
  _jobsSig = null;      // fresh DOM — force a paint
  _paintJobs(window._jobs || await API.get('/api/jobs/'), true);
}

let _jobsSig = null;

function _paintJobs(j, force) {
  const body = document.getElementById('jobs-body');
  if (!body || !j) return;

  // The poller fires every 3s. Rewriting innerHTML each time restarts the cards' fade-in
  // animation, so the panel visibly flickers even when nothing has changed. Only repaint
  // when the queue actually differs.
  const running = Array.isArray(j.running) ? j.running : (j.running ? [j.running] : []);
  const vramTxt = j.vram_total_gb ? `${j.vram_reserved_gb || 0}/${j.vram_total_gb} GB VRAM in use` : '';
  const sig = JSON.stringify([running.map(x => x.job_id), j.queued.map(q => q.job_id), j.vram_reserved_gb]);
  if (!force && sig === _jobsSig && body.innerHTML) return;
  _jobsSig = sig;

  const KIND = { yolo: 'YOLO', anomaly: 'Anomaly', ocr: 'OCR', 'ocr-export': 'OCR export' };
  const slotCopy = `runs admitted by free VRAM${vramTxt ? ' · ' + vramTxt : ''}`;
  const runCard = r => `
          <div class="flex-between" style="padding:6px 0">
            <div>
              <div style="font-size:15px;font-weight:600">
                ${KIND[r.kind] || r.kind} — ${_esc(r.project_name)}
              </div>
              <div class="text-muted" style="font-size:11px;margin-top:3px">
                run ${r.run_id} · started by <strong>${_esc(r.user)}</strong> ·
                running <span class="job-since" data-t="${r.started_at}"></span>
              </div>
            </div>
            <span class="tag orange">running</span>
          </div>`;
  body.innerHTML = `
    <div class="card">
      <div class="card-header">
        <span class="card-title">${running.length ? `Running now (${running.length})` : 'GPU idle'}</span>
        <span class="text-muted" style="font-size:11px">${slotCopy}</span>
      </div>
      <div class="card-body">
        ${running.length ? running.map(runCard).join('<hr style="border:none;border-top:1px solid var(--border,#2a2a2a);margin:0">')
          : `<div class="empty-state">Nothing is training. The GPU is free.</div>`}
      </div>
    </div>

    <div class="section-gap"></div>

    <div class="card">
      <div class="card-header">
        <span class="card-title">Waiting (${j.queue_length})</span>
      </div>
      <div class="card-body" style="padding:${j.queue_length ? '0' : '16px'}">
        ${j.queue_length ? `
          <table class="table">
            <thead><tr><th>#</th><th>Job</th><th>Project</th><th>Started by</th><th>Waiting</th><th></th></tr></thead>
            <tbody>
              ${j.queued.map(q => `
                <tr>
                  <td>${q.position}</td>
                  <td>${KIND[q.kind] || q.kind}</td>
                  <td>${_esc(q.project_name)} <span class="text-muted" style="font-size:10px">run ${q.run_id}</span></td>
                  <td>${_esc(q.user)}</td>
                  <td class="text-muted"><span class="job-since" data-t="${q.queued_at}"></span></td>
                  <td>${(Me.role === 'admin' || q.user === Me.username)
                        ? `<button class="btn btn-danger btn-sm" onclick="cancelJob(${q.job_id})">Cancel</button>`
                        : ''}</td>
                </tr>`).join('')}
            </tbody>
          </table>`
          : `<div class="empty-state">Queue is empty.</div>`}
      </div>
    </div>`;

  _tickJobTimers();
}

/** Refresh the "running 4m 12s" texts without touching innerHTML — a full repaint would
 *  restart the cards' fade-in animation and make the panel flicker every few seconds. */
function _tickJobTimers() {
  document.querySelectorAll('.job-since').forEach(el => {
    const iso = el.dataset.t;
    if (!iso) return;
    // The API sends naive UTC; append Z so the browser does not read it as local time.
    const s = Math.max(0, Math.round((Date.now() - new Date(iso + 'Z').getTime()) / 1000));
    el.textContent = s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${s % 60}s`;
  });
}

async function cancelJob(id) {
  if (!confirm('Remove this job from the queue?')) return;
  try {
    await API.delete(`/api/jobs/${id}`);
    _paintJobs(await API.get('/api/jobs/'));
  } catch (e) {
    alert(e.message);
  }
}

// ── Users (admin only) ──────────────────────────────────────────────────────

async function renderUsers(el) {
  if (Me.role !== 'admin') {
    el.innerHTML = `<div class="card"><div class="card-body">
      <div class="empty-state">Admins only.</div></div></div>`;
    return;
  }
  const users = await API.get('/api/auth/users');
  let signup = { allowed: true };
  try { signup = await API.get('/api/auth/signup-allowed'); } catch (e) {}

  el.innerHTML = `
    <div class="card mb-16">
      <div class="card-body" style="display:flex;align-items:center;gap:10px">
        <label style="display:flex;align-items:center;gap:8px;font-size:13px;cursor:pointer">
          <input type="checkbox" id="signup-toggle" ${signup.allowed ? 'checked' : ''}
                 onchange="setSignupAllowed(this.checked)">
          Allow self sign-up
        </label>
        <div class="text-muted" style="font-size:11px">
          ${signup.allowed
            ? 'Anyone who can reach this server can create an account (as a plain user).'
            : 'Only an admin can create accounts.'}
        </div>
      </div>
    </div>

    <div class="flex-between mb-16">
      <div class="text-muted">${users.length} user(s)</div>
      <button class="btn btn-primary btn-sm" onclick="openNewUserModal()">+ New User</button>
    </div>
    <div class="card">
      <table class="table">
        <thead><tr><th>User</th><th>Role</th><th>Projects</th><th>Status</th><th></th></tr></thead>
        <tbody>
          ${users.map(u => `
            <tr>
              <td style="font-weight:600">${_esc(u.username)}${u.id === Me.id ? ' <span class="text-muted">(you)</span>' : ''}</td>
              <td><span class="tag ${u.role === 'admin' ? 'purple' : 'muted'}">${u.role}</span></td>
              <td>${u.project_count}</td>
              <td>${u.active ? '<span class="tag green">active</span>' : '<span class="tag muted">disabled</span>'}
                  ${u.reset_requested ? `<span class="tag orange" title="requested ${u.reset_requested} UTC">reset requested</span>` : ''}</td>
              <td style="display:flex;gap:6px;flex-wrap:wrap">
                <button class="btn btn-secondary btn-sm" onclick="openResetPwModal(${u.id}, '${_esc(u.username)}')">Reset password</button>
                <button class="btn btn-secondary btn-sm" onclick="openAssignProjectModal(${u.id}, '${_esc(u.username)}')">Assign project</button>
                ${u.id === Me.id ? '' : `
                  <button class="btn btn-secondary btn-sm"
                          onclick="setUserRole(${u.id}, '${u.role === 'admin' ? 'user' : 'admin'}')">
                    ${u.role === 'admin' ? 'Make user' : 'Make admin'}
                  </button>
                  <button class="btn btn-danger btn-sm"
                          onclick="deleteUser(${u.id}, '${_esc(u.username)}')">Delete</button>`}
              </td>
            </tr>`).join('')}
        </tbody>
      </table>
    </div>
    <div class="text-muted" style="font-size:11px;margin-top:10px">
      Deleting a user does not delete their projects — those are handed to you.
    </div>`;
}

async function setSignupAllowed(allowed) {
  try {
    await API.put('/api/auth/signup-allowed', { allowed });
    renderPage('users');
  } catch (e) {
    alert(e.message);
    renderPage('users');
  }
}

async function openAssignProjectModal(userId, username) {
  let projects = [];
  try { projects = await API.get('/api/projects'); } catch (e) {}
  const opts = projects
    .map(p => `<option value="${p.id}">${_esc(p.name)} — owner: ${_esc(p.owner || '—')}</option>`)
    .join('');
  openModal(`Assign a project to ${username}`, `
    <div class="form-group">
      <label class="form-label">Project</label>
      <select class="form-select" id="ap-proj">${opts || '<option value="">No projects yet</option>'}</select>
    </div>
    <div class="text-muted" style="font-size:11px;margin-bottom:12px">
      Reassigns ownership. <strong>${_esc(username)}</strong> will see and edit it; the previous
      owner (if a plain user) loses access. You (admin) keep visibility.
    </div>
    <div class="flex gap-8" style="justify-content:flex-end">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-primary" onclick="assignProject(${userId})">Assign</button>
    </div>`);
}

async function assignProject(userId) {
  const pid = document.getElementById('ap-proj').value;
  if (!pid) return closeModal();
  try {
    await API.patch(`/api/projects/${pid}/owner`, { owner_id: userId });
    closeModal();
    renderPage('users');
  } catch (e) {
    alert(e.message);
  }
}

function openNewUserModal() {
  openModal('New User', `
    <div class="form-group">
      <label class="form-label">Username</label>
      <input class="form-input" id="nu-name" autofocus>
    </div>
    <div class="form-group">
      <label class="form-label">Password</label>
      <input class="form-input" id="nu-pass" type="password">
    </div>
    <div class="form-group">
      <label class="form-label">Role</label>
      <select class="form-select" id="nu-role">
        <option value="user">user — only sees their own projects</option>
        <option value="admin">admin — sees every project</option>
      </select>
    </div>
    <div class="flex gap-8" style="justify-content:flex-end">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-primary" onclick="createUser()">Create</button>
    </div>`);
}

async function createUser() {
  try {
    await API.post('/api/auth/users', {
      username: document.getElementById('nu-name').value.trim(),
      password: document.getElementById('nu-pass').value,
      role: document.getElementById('nu-role').value,
    });
    closeModal();
    renderPage('users');
  } catch (e) { alert(e.message); }
}

function openResetPwModal(id, name) {
  openModal(`Reset password — ${name}`, `
    <div class="form-group">
      <label class="form-label">New password</label>
      <input class="form-input" id="rp-pass" type="password" autofocus>
    </div>
    <div class="flex gap-8" style="justify-content:flex-end">
      <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
      <button class="btn btn-primary" onclick="resetPw(${id})">Set password</button>
    </div>`);
}

async function resetPw(id) {
  try {
    await API.patch(`/api/auth/users/${id}`, { password: document.getElementById('rp-pass').value });
    closeModal();
    alert('Password updated.');
    renderPage('users');     // drop the "reset requested" tag
  } catch (e) { alert(e.message); }
}

async function setUserRole(id, role) {
  if (!confirm(`Change this user's role to "${role}"?`)) return;
  try { await API.patch(`/api/auth/users/${id}`, { role }); renderPage('users'); }
  catch (e) { alert(e.message); }
}

async function deleteUser(id, name) {
  if (!confirm(`Delete user "${name}"?\n\nTheir projects are NOT deleted — they become yours.`)) return;
  try { await API.delete(`/api/auth/users/${id}`); renderPage('users'); }
  catch (e) { alert(e.message); }
}
