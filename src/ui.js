// Browser-side scene-editor panel + model lifecycle. Inlined VERBATIM into
// dist/recommender.js inside an IIFE that also defines CONFIG, recommend(),
// buildArtifacts(), pullLibrary(), fingerprint(), sameFingerprint() and the
// IndexedDB helpers kvGet/kvSet, so those are referenced as bare identifiers.
// Defensive throughout: a failure must never break Stash.
//
// Self-contained: the plugin pulls the library through the same-origin
// /graphql endpoint (queries only) and builds its model in a Web Worker
// running this same script, keeps it in IndexedDB, and rebuilds when the
// cadence (plugin setting) has elapsed and the library fingerprint changed.
// Clicking a suggestion stages the tag into the unsaved edit form exactly as
// typing it and picking it from the dropdown would. No mutation is ever
// issued.

const TAGREC_PANEL_ID = 'tagrec-panel';
const TAGREC_TOGGLE_ID = 'tagrec-toggle';
const TAGREC_SETTINGS_BTN_ID = 'tagrec-rebuild-btn';
const SCRIPT_URL = (document.currentScript && document.currentScript.src) || null;
const SCENE_QUERY_FIELDS = 'id title details date director studio{id name} tags{id name} '
  + 'performers{id name gender birthdate hair_color ethnicity tags{id}}';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// --- model state -------------------------------------------------------------
let MODEL = null;
let MODEL_META = null;
let tagIdByName = {};
let perfIdByName = {};
let studioIdByName = {};
let building = null; // { label, done, total } while a build runs
let buildError = '';
let lastStaleCheck = 0;
let lastKey = '';

function setModel(model, meta) {
  MODEL = model;
  MODEL_META = meta || null;
  tagIdByName = {};
  perfIdByName = {};
  studioIdByName = {};
  model.names.forEach((nm, i) => { tagIdByName[String(nm).toLowerCase()] = model.tags[i]; });
  for (const [id, nm] of Object.entries(model.perfNames || {})) perfIdByName[String(nm).toLowerCase()] = id;
  for (const [id, nm] of Object.entries(model.studioNames || {})) studioIdByName[String(nm).toLowerCase()] = id;
  lastKey = '';
}

async function gqlQuery(gql) {
  const res = await fetch('/graphql', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, credentials: 'include',
    body: JSON.stringify({ query: gql }),
  });
  if (!res.ok) throw new Error('HTTP ' + res.status);
  const json = await res.json();
  if (json.errors && json.errors.length) throw new Error(json.errors.map((x) => x.message).join('; '));
  return json.data;
}

// Plugin settings are edited in Settings > Plugins and read here with a query.
async function cadenceHours() {
  try {
    const d = await gqlQuery('{ configuration { plugins } }');
    const s = (d.configuration.plugins || {})['tag-recommender'] || {};
    if (s.rebuildCadenceHours == null || s.rebuildCadenceHours === '') return CONFIG.cadenceHoursDefault;
    return Number(s.rebuildCadenceHours);
  } catch { return CONFIG.cadenceHoursDefault; }
}

function modelAgeText() {
  if (!MODEL_META || !MODEL_META.builtAt) return 'no model yet';
  const h = (Date.now() - Date.parse(MODEL_META.builtAt)) / 3600000;
  const s = MODEL_META.summary || {};
  const when = h < 1 ? `${Math.max(1, Math.round(h * 60))} min ago`
    : h < 48 ? `${h.toFixed(h < 10 ? 1 : 0)} h ago`
      : `${Math.round(h / 24)} days ago`;
  return `model built ${when} from ${(s.scenesTagged || 0).toLocaleString()} tagged scenes`;
}

// --- building ------------------------------------------------------------------
// Build in a Worker running this same script; fall back to the main thread.
// Stash's CSP allows workers only from blob: URLs, so the script's own source
// is fetched (same origin) and wrapped in a Blob.
let workerBlobUrl = null;
async function workerUrl() {
  if (workerBlobUrl) return workerBlobUrl;
  const res = await fetch(SCRIPT_URL, { credentials: 'same-origin' });
  if (!res.ok) throw new Error('cannot fetch plugin script for the worker');
  workerBlobUrl = URL.createObjectURL(new Blob([await res.text()], { type: 'text/javascript' }));
  return workerBlobUrl;
}
const buildConfig = () => ({
  scoring: CONFIG.scoring, build: CONFIG.build, perPage: CONFIG.perPage, pageDelayMs: CONFIG.pageDelayMs,
  version: CONFIG.version,
});
async function buildInWorker(onProgress) {
  const url = await workerUrl();
  return new Promise((resolve, reject) => {
    let w;
    try { w = new Worker(url); } catch (e) { return reject(e); }
    w.onmessage = (e) => {
      const m = e.data || {};
      if (m.type === 'progress') onProgress(m.label, m.done, m.total);
      else if (m.type === 'done') { w.terminate(); resolve({ model: m.model, meta: m.meta }); }
      else if (m.type === 'error') { w.terminate(); reject(new Error(m.message)); }
    };
    w.onerror = (e) => { w.terminate(); reject(new Error(e.message || 'worker error')); };
    w.postMessage({ cmd: 'build', config: buildConfig() });
  });
}
async function buildInPage(onProgress) {
  const fp = await fingerprint(gqlQuery);
  const opts = { perPage: CONFIG.perPage, pageDelayMs: CONFIG.pageDelayMs, text: !!(CONFIG.build && CONFIG.build.text) };
  const raw = await pullLibrary(gqlQuery, opts, onProgress);
  onProgress('building model', 0, 1);
  await sleep(20); // let the status paint before the synchronous build
  const { model, summary } = buildArtifacts(raw, { scoring: CONFIG.scoring, build: CONFIG.build });
  const meta = { builtAt: new Date().toISOString(), pulledAt: raw.pulledAt, fingerprint: fp, summary, pluginVersion: CONFIG.version };
  return { model, meta };
}

async function rebuildModel(reason) {
  if (building) return false;
  building = { label: 'starting', done: 0, total: 1 };
  buildError = '';
  refreshBuildUi();
  const onProgress = (label, done, total) => { building = { label, done, total }; refreshBuildUi(); };
  try {
    let result;
    try {
      result = SCRIPT_URL ? await buildInWorker(onProgress) : await buildInPage(onProgress);
    } catch (e) {
      console.warn('[tagrec] worker build failed, building in page:', e && e.message);
      result = await buildInPage(onProgress);
    }
    setModel(result.model, result.meta);
    await kvSet('model', result.model);
    await kvSet('meta', result.meta);
    console.info('[tagrec] model rebuilt (' + reason + '): ' + modelAgeText());
    return true;
  } catch (e) {
    buildError = 'Model build failed: ' + ((e && e.message) || e);
    console.warn('[tagrec] ' + buildError);
    return false;
  } finally {
    building = null;
    lastKey = '';
    refreshBuildUi();
    tick();
  }
}

// Rebuild when the cadence has elapsed AND the library changed (4 small queries).
async function maybeRebuild() {
  if (building || Date.now() - lastStaleCheck < 3600000) return;
  lastStaleCheck = Date.now();
  if (!MODEL) { rebuildModel('no model'); return; }
  const hours = await cadenceHours();
  if (!(hours > 0)) return;
  const ageH = (Date.now() - Date.parse((MODEL_META && MODEL_META.builtAt) || 0)) / 3600000;
  if (ageH < hours) return;
  try {
    const fp = await fingerprint(gqlQuery);
    if (sameFingerprint(MODEL_META && MODEL_META.fingerprint, fp)) return; // nothing changed: check again next hour
  } catch { return; }
  rebuildModel('cadence');
}

async function loadModel() {
  try {
    const model = await kvGet('model');
    const meta = await kvGet('meta');
    if (model && model.v === 3 && Array.isArray(model.tags)) setModel(model, meta);
  } catch { /* no persisted model */ }
  // A model built by an older plugin version may lack tables the scorer now
  // uses: rebuild once on version change.
  if (MODEL && (!MODEL_META || MODEL_META.pluginVersion !== CONFIG.version)) { rebuildModel('plugin updated'); return; }
  maybeRebuild();
}

// --- scene page: context ---------------------------------------------------------
function sceneIdFromRoute() {
  const p = window.location.pathname || '';
  let m = p.match(/\/scenes\/edit\/(\d+)/) || p.match(/\/scenes\/(\d+)\/edit/);
  if (m) return m[1];
  m = p.match(/\/scenes\/(\d+)(?:[/?#]|$)/);
  if (m) return m[1];
  const q = new URLSearchParams(window.location.search).get('scene_id');
  if (q && /^\d+$/.test(q)) return q;
  return null;
}

let fetchInFlight = false;
async function fetchSceneContext(sceneId) {
  if (fetchInFlight) return null;
  fetchInFlight = true;
  try {
    const json = await gqlQuery(`{ findScene(id:${Number(sceneId)}){ ${SCENE_QUERY_FIELDS} } }`);
    const sc = json && json.findScene;
    if (!sc) return null;
    const performerInfo = {};
    for (const p of sc.performers || []) {
      performerInfo[String(p.id)] = {
        name: p.name, gender: p.gender || null, birthdate: p.birthdate || null,
        hair_color: p.hair_color || null, ethnicity: p.ethnicity || null,
        tags: (p.tags || []).map((t) => String(t.id)),
      };
    }
    return {
      tags: (sc.tags || []).map((t) => String(t.id)),
      performers: (sc.performers || []).map((p) => String(p.id)),
      studio: sc.studio && sc.studio.id != null ? String(sc.studio.id) : null,
      title: sc.title || '', details: sc.details || '', date: sc.date || null, director: sc.director || null,
      performerInfo,
    };
  } catch { return null; } finally { fetchInFlight = false; }
}

// Locate a labeled multi-select of the edit form: from the label leaf, the
// nearest ancestor containing EXACTLY ONE React Select input (the form row).
function findSelectField(label) {
  const leaves = document.querySelectorAll('label, div, span');
  for (const lf of leaves) {
    if (lf.children.length !== 0 || (lf.textContent || '').trim() !== label) continue;
    let node = lf.parentElement;
    for (let depth = 0; node && depth < 6; depth++, node = node.parentElement) {
      const inputs = node.querySelectorAll('input[id^="react-select"]');
      if (inputs.length === 1) return { block: node, input: inputs[0] };
      if (inputs.length > 1) break;
    }
  }
  return null;
}
const findTagsField = () => findSelectField('Tags');

function readSceneDate() {
  const inp = document.querySelector('input[placeholder="YYYY-MM-DD"]');
  return inp && inp.value ? String(inp.value).trim() : null;
}
// Text field of the edit form by its row label ("Director", "Title", "Details").
function readFormField(label) {
  for (const lf of document.querySelectorAll('label')) {
    if ((lf.textContent || '').trim() !== label) continue;
    let node = lf.parentElement;
    for (let d = 0; node && d < 4; d++, node = node.parentElement) {
      const inp = node.querySelector('textarea, input[type="text"], input:not([type])');
      if (inp) return inp.value != null ? String(inp.value).trim() : null;
    }
  }
  return null;
}
// Chip texts currently shown in a selector block (form state, which may be
// ahead of the saved scene).
function chipNamesIn(block) {
  const out = [];
  for (const ch of block.querySelectorAll('.react-select__multi-value')) {
    const t = ch.querySelector('.react-select__multi-value__text');
    const txt = ((t ? t.textContent : ch.textContent) || '').trim();
    if (txt) out.push(txt);
  }
  return out;
}

// The context to score: the saved scene, overridden by what the edit form
// currently shows (date, director, title, details, tag chips, studio,
// performer chips), so suggestions follow the form as it is edited.
function formContext(ctx, sceneId, field) {
  const formDate = readSceneDate();
  if (formDate) ctx.date = formDate;
  const formDirector = readFormField('Director');
  if (formDirector != null) ctx.director = formDirector || null;
  const formTitle = readFormField('Title');
  if (formTitle != null) ctx.title = formTitle;
  const formDetails = readFormField('Details');
  if (formDetails != null) ctx.details = formDetails;

  const present = new Set();
  const chipNames = field ? chipNamesIn(field.block) : null;
  if (chipNames) {
    for (const nm of chipNames) { const id = tagIdByName[nm.toLowerCase()]; if (id) present.add(id); }
    const staged = stagedByScene.get(sceneId);
    if (staged) {
      for (const nm of staged) {
        const id = tagIdByName[nm.toLowerCase()];
        if (chipNames.some((c) => c.toLowerCase() === nm.toLowerCase())) { if (id) present.add(id); }
        else staged.delete(nm); // the user removed it again: suggestible once more
      }
    }
  } else {
    for (const id of ctx.tags) present.add(id);
  }
  ctx.tags = [...present];

  const sf = findSelectField('Studio');
  if (sf) {
    const sv = sf.block.querySelector('.react-select__single-value');
    const nm = sv ? (sv.textContent || '').trim().toLowerCase() : '';
    if (!nm) ctx.studio = null;
    else if (studioIdByName[nm]) ctx.studio = studioIdByName[nm];
  }
  const pf = findSelectField('Performers');
  if (pf) {
    const names = chipNamesIn(pf.block);
    const byLiveName = (nm) => (Object.entries(ctx.performerInfo)
      .find(([, v]) => String(v.name).toLowerCase() === nm.toLowerCase()) || [])[0];
    const ids = names.map((nm) => perfIdByName[nm.toLowerCase()] || byLiveName(nm));
    if (names.length && ids.every(Boolean)) ctx.performers = ids;
  }
  return ctx;
}

// --- staging ----------------------------------------------------------------------
// Stage a tag into the Tags selector as if typed and picked from the dropdown.
async function stageTag(name) {
  const field = findTagsField();
  if (!field) return false;
  const inp = field.input;
  try {
    inp.focus();
    const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
    setter.call(inp, name);
    inp.dispatchEvent(new Event('input', { bubbles: true }));
    const lbId = (inp.id || '').replace(/-input$/, '-listbox');
    const lower = name.toLowerCase();
    const deadline = Date.now() + 2000;
    let opt = null;
    while (!opt && Date.now() < deadline) {
      const lb = lbId ? document.getElementById(lbId) : null;
      if (lb) {
        const opts = [...lb.querySelectorAll('[role="option"]')];
        opt = opts.find((o) => (o.textContent || '').trim() === name)
          || opts.find((o) => (o.textContent || '').trim().toLowerCase() === lower)
          || null;
      }
      if (!opt) await sleep(100);
    }
    // Click BEFORE clearing (clearing re-renders the menu and React may reuse
    // the option node for a different option), then close the dropdown.
    if (opt) opt.click();
    await sleep(50);
    if (inp.value) { setter.call(inp, ''); inp.dispatchEvent(new Event('input', { bubbles: true })); }
    inp.blur();
    if (!opt) return false;
    setTimeout(() => {
      const chips = [...field.block.querySelectorAll('.react-select__multi-value')];
      const text = (c) => ((c.querySelector('.react-select__multi-value__text') || c).textContent || '').trim();
      const ch = chips.find((c) => text(c).toLowerCase() === lower);
      if (ch) { ch.classList.add('tagrec-flash'); setTimeout(() => ch.classList.remove('tagrec-flash'), 1200); }
    }, 60);
    return true;
  } catch { return false; }
}

function copyText(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).catch(() => fallbackCopy(text));
  } else fallbackCopy(text);
}
function fallbackCopy(text) {
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    ta.remove();
  } catch { /* ignore */ }
}

// --- panel ------------------------------------------------------------------------
// NOTE: the panel lives INSIDE Stash's edit <form>; a <button> defaults to
// type="submit" there and would save the scene on click, so every button is
// type="button" and its handler stops the event.
function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  if (tag === 'button') node.setAttribute('type', 'button');
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null) continue;
    if (k === 'class') node.className = v;
    else if (k === 'text') node.textContent = v;
    else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children) {
    if (c == null) continue;
    node.appendChild(typeof c === 'string' ? document.createTextNode(c) : c);
  }
  return node;
}
// A click handler that never reaches the form.
const onClick = (fn) => (e) => { e.preventDefault(); e.stopPropagation(); fn(e); };
function flash(node, msg) {
  const prev = node.textContent;
  node.textContent = msg;
  setTimeout(() => { node.textContent = prev; }, 900);
}

function tierClass(p) {
  const c = CONFIG.scoring.confidence || {};
  const high = c.high != null ? c.high : 0.4;
  const med = c.medium != null ? c.medium : 0.15;
  return p >= high ? 'tagrec-high' : p >= med ? 'tagrec-med' : 'tagrec-low';
}

let statusTimer = null;
function setStatus(msg, sticky) {
  const p = document.getElementById(TAGREC_PANEL_ID);
  if (!p) return;
  let s = p.querySelector('.tagrec-status');
  if (!s) { s = el('div', { class: 'tagrec-status' }); p.insertBefore(s, p.querySelector('.tagrec-list')); }
  s.textContent = msg || '';
  clearTimeout(statusTimer);
  if (msg && !sticky) statusTimer = setTimeout(() => { s.textContent = ''; }, 3500);
}
function buildStatusText() {
  if (building) {
    const b = building;
    const pct = b.total ? Math.round((b.done / b.total) * 100) : 0;
    if (b.label === 'building model') return 'Building tag model - computing tables...';
    return `Building tag model - ${b.label} ${b.done.toLocaleString()}/${b.total.toLocaleString()} (${pct}%)`;
  }
  return buildError || '';
}
function refreshBuildUi() {
  const p = document.getElementById(TAGREC_PANEL_ID);
  if (p) {
    const rb = p.querySelector('.tagrec-rebuild');
    if (rb) {
      rb.disabled = !!building;
      rb.title = building ? 'Building...' : modelAgeText() + ' - click to rebuild now';
    }
    if (building || buildError) setStatus(buildStatusText(), true);
    else if (!MODEL) setStatus('No model yet.', true);
    else {
      const s = p.querySelector('.tagrec-status');
      if (s && /^(Building|Model build failed|No model)/.test(s.textContent)) s.textContent = '';
    }
  }
  const btn = document.getElementById(TAGREC_SETTINGS_BTN_ID);
  if (btn) {
    btn.disabled = !!building;
    btn.textContent = building ? buildStatusText() : 'Rebuild tag model now';
    const note = btn.nextElementSibling;
    if (note) note.textContent = buildError || modelAgeText();
  }
}

const dismissed = new Set(); // scene ids the user closed the panel for (this session)
const stagedByScene = new Map(); // sceneId -> Set(tag names staged via click)
// Re-ranking is held while the user works in the panel (pointer inside it, or
// within HOLD_MS of a click) so accepting several suggestions in a row does
// not reshuffle the list; the refreshed ranking appears when the pointer leaves.
const HOLD_MS = 6000;
let panelHover = false;
let holdUntil = 0;
const holdActive = () => panelHover || Date.now() < holdUntil;

function createPanel(sceneId) {
  const panel = el('div', { id: TAGREC_PANEL_ID, class: 'tagrec-panel' });
  const rebuildBtn = el('button', {
    class: 'tagrec-rebuild', title: modelAgeText() + ' - click to rebuild now', text: '↻',
    onclick: onClick(() => rebuildModel('manual')),
  });
  const closeBtn = el('button', {
    class: 'tagrec-close', title: 'Hide suggestions for this scene', text: '×',
    onclick: onClick(() => { dismissed.add(sceneId); removePanel(); updateToggle(sceneId, false); }),
  });
  panel.appendChild(el('div', { class: 'tagrec-header' },
    el('span', { class: 'tagrec-title', text: 'Suggested tags' }),
    el('span', { class: 'tagrec-header-btns' }, rebuildBtn, closeBtn)));
  panel.appendChild(el('div', { class: 'tagrec-list' }));
  panel.addEventListener('mouseenter', () => { panelHover = true; });
  panel.addEventListener('mouseleave', () => { panelHover = false; holdUntil = 0; tick(); });
  return panel;
}

function suggestionRow(sceneId, r) {
  const row = el('div', { class: 'tagrec-row' });
  const chip = el('button', { class: 'tagrec-chip ' + tierClass(r.p), title: 'Click to add "' + r.name + '" to this scene' }, r.name);
  chip.addEventListener('click', onClick(async () => {
    holdUntil = Date.now() + HOLD_MS;
    const ok = await stageTag(r.name);
    if (ok) {
      let staged = stagedByScene.get(sceneId);
      if (!staged) { staged = new Set(); stagedByScene.set(sceneId, staged); }
      staged.add(r.name);
      row.remove(); // staged: never re-suggested; the next tick re-scores without it
    } else setStatus('Could not stage "' + r.name + '" - tag not found in the list.');
  }));
  const copy = el('button', { class: 'tagrec-copy', title: 'Copy tag name', text: '⧉' });
  copy.addEventListener('click', onClick(() => { copyText(r.name); flash(copy, '✓'); }));
  row.appendChild(chip);
  row.appendChild(copy);
  row.appendChild(el('span', { class: 'tagrec-p', text: Math.round(r.p * 100) + '%' }));
  if (r.reasons && r.reasons.length) row.appendChild(el('div', { class: 'tagrec-reasons', text: r.reasons.join(' · ') }));
  return row;
}

// Keep the panel directly under the Tags field (React re-renders, e.g. after
// Save, can evict the injected node).
function attachPanel(panel, mode) {
  if (mode === 'flow') {
    const field = findTagsField();
    if (field && (panel.parentNode !== field.block.parentNode || panel.previousElementSibling !== field.block)) {
      field.block.insertAdjacentElement('afterend', panel);
    } else if (!panel.isConnected) document.body.appendChild(panel);
  } else if (!panel.isConnected) document.body.appendChild(panel);
}

// mode: 'flow' = under the Tags field; 'fixed' = top-right fallback.
function renderPanel(sceneId, results, mode) {
  let panel = document.getElementById(TAGREC_PANEL_ID);
  if (!panel) panel = createPanel(sceneId);
  panel.classList.toggle('tagrec-panel--fixed', mode === 'fixed');
  const tb = document.getElementById(TAGREC_TOGGLE_ID);
  if (tb) tb.remove();

  const list = panel.querySelector('.tagrec-list');
  if (!list) return;
  list.textContent = '';
  if (!results.length && MODEL) {
    list.appendChild(el('div', { class: 'tagrec-empty', text: 'No suggestions yet - add tags, performers or a studio to this scene.' }));
  }
  for (const r of results) list.appendChild(suggestionRow(sceneId, r));
  attachPanel(panel, mode);
  refreshBuildUi();
}

function removePanel() {
  const p = document.getElementById(TAGREC_PANEL_ID);
  if (p) p.remove();
}
function openEditTab() {
  for (const b of document.querySelectorAll('[role="tab"], button')) {
    if (((b.textContent || '').trim()) === 'Edit') { b.click(); return true; }
  }
  return false;
}
// Floating button shown on a scene page while the panel is hidden: re-shows
// it or opens the Edit tab.
function updateToggle(sceneId, fieldFound) {
  let btn = document.getElementById(TAGREC_TOGGLE_ID);
  const show = !!sceneId && !document.getElementById(TAGREC_PANEL_ID);
  if (!show) { if (btn) btn.remove(); return; }
  if (!btn) {
    btn = el('button', { id: TAGREC_TOGGLE_ID, class: 'tagrec-toggle', text: '🏷' });
    document.body.appendChild(btn);
  }
  btn.title = fieldFound ? 'Show tag suggestions' : 'Open the Edit tab for tag suggestions';
  btn.onclick = onClick(() => {
    if (sceneId && dismissed.has(sceneId)) { dismissed.delete(sceneId); lastKey = ''; tick(); return; }
    openEditTab();
  });
}

// --- Settings > Plugins: a Rebuild button on this plugin's card --------------
function settingsPageTick() {
  const onSettings = /^\/settings/.test(window.location.pathname || '');
  const existing = document.getElementById(TAGREC_SETTINGS_BTN_ID);
  if (!onSettings) { if (existing) existing.parentElement.remove(); return; }
  if (existing && existing.isConnected) { refreshBuildUi(); return; }
  // The plugin card heading reads "tag-recommender (x.y.z)"; the button goes
  // right after the heading's row.
  let anchor = null;
  for (const lf of document.querySelectorAll('h3, h4, h5, h6')) {
    if (lf.children.length === 0 && /^tag-recommender(\s*\(.*\))?$/i.test((lf.textContent || '').trim())) { anchor = lf; break; }
  }
  if (!anchor) return;
  const wrap = el('div', { class: 'tagrec-settings' },
    el('button', {
      id: TAGREC_SETTINGS_BTN_ID, class: 'btn btn-secondary btn-sm', text: 'Rebuild tag model now',
      onclick: onClick(() => rebuildModel('manual')),
    }),
    el('span', { class: 'tagrec-settings-note', text: modelAgeText() }));
  (anchor.parentElement || anchor).insertAdjacentElement('afterend', wrap);
  refreshBuildUi();
}

// --- main loop -------------------------------------------------------------------
let fieldMissingTicks = 0;
async function tick() {
  try {
    settingsPageTick();
    const sceneId = sceneIdFromRoute();
    if (!sceneId) { removePanel(); updateToggle(null, false); lastKey = ''; return; }

    // The edit form stays MOUNTED (hidden in a tab pane) while other tabs are
    // active, so "in the edit view" means: Tags field found AND visible.
    const field = findTagsField();
    const inEditView = !!(field && field.block.offsetParent !== null);
    let editTabActive = false;
    for (const t of document.querySelectorAll('[role="tab"]')) {
      if (((t.textContent || '').trim()) === 'Edit') { editTabActive = t.getAttribute('aria-selected') === 'true'; break; }
    }
    if (!inEditView && !editTabActive) { removePanel(); updateToggle(sceneId, false); return; }
    if (dismissed.has(sceneId)) { removePanel(); updateToggle(sceneId, !!field); return; }
    updateToggle(sceneId, !!field);
    // Edit tab active but no visible Tags field: a re-render in progress
    // (after Save, typically) or a real layout change. Only the latter
    // warrants the fixed fallback, so wait a few ticks before using it.
    fieldMissingTicks = inEditView ? 0 : fieldMissingTicks + 1;
    if (!inEditView && fieldMissingTicks < 3) return;
    const mode = inEditView ? 'flow' : 'fixed';

    if (!MODEL) { renderPanel(sceneId, [], mode); maybeRebuild(); return; }

    const saved = await fetchSceneContext(sceneId);
    if (!saved) return; // in-flight or transient: keep whatever is on screen
    const ctx = formContext(saved, sceneId, field);
    const key = [
      sceneId, ctx.tags.join(','), ctx.performers.join(','), ctx.studio || '', ctx.title, (ctx.details || '').length,
      ctx.date || '', ctx.director || '',
    ].join('|');
    const panel = document.getElementById(TAGREC_PANEL_ID);
    if (panel && (key === lastKey || holdActive())) {
      // Unchanged, or the user is working in the panel: keep the current list
      // attached under the field and out of the fixed fallback.
      if (inEditView) {
        attachPanel(panel, 'flow');
        panel.classList.remove('tagrec-panel--fixed');
      }
      return;
    }
    const results = recommend(ctx, MODEL, CONFIG.scoring);
    lastKey = key;
    renderPanel(sceneId, results, mode);
    maybeRebuild();
  } catch (e) {
    console.warn('[tagrec]', e && e.message);
  }
}

loadModel();
setInterval(tick, 2500);
window.addEventListener('popstate', tick);
window.addEventListener('hashchange', tick);
tick();

// Debug handle (DevTools on the Stash page).
window.__TAGREC__ = {
  recommend, buildArtifacts, rebuildModel, setModel,
  get model() { return MODEL; },
  get meta() { return MODEL_META; },
  get building() { return building; },
  config: CONFIG, getContext: fetchSceneContext, stageTag, findTagsField, findSelectField,
};
