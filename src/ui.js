// Browser-side scene-editor panel. Inlined VERBATIM into dist/recommender.js
// inside an IIFE that also defines CONFIG, MODEL and recommend(), so those are
// referenced as bare identifiers. Defensive throughout: a failure must never
// break Stash.
//
// UI-only. The one GraphQL request it makes is a findScene query. Clicking a
// suggestion stages the tag into the unsaved edit form exactly as typing it and
// picking it from the dropdown would; nothing persists until the user saves.
// No mutation is ever issued.

const TAGREC_PANEL_ID = 'tagrec-panel';
const TAGREC_TOGGLE_ID = 'tagrec-toggle';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// name -> id reverse maps for reading form chips.
const tagIdByName = {};
MODEL.names.forEach((nm, i) => { tagIdByName[String(nm).toLowerCase()] = MODEL.tags[i]; });
const perfIdByName = {};
for (const [id, nm] of Object.entries(MODEL.perfNames || {})) perfIdByName[String(nm).toLowerCase()] = id;
const studioIdByName = {};
for (const [id, nm] of Object.entries(MODEL.studioNames || {})) studioIdByName[String(nm).toLowerCase()] = id;

// The edit view is an in-page tab on /scenes/{id} (no URL change); older
// URL-based editor routes and ?scene_id= are kept for robustness.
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
    const res = await fetch('/graphql', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'include',
      body: JSON.stringify({
        query: `{ findScene(id:${Number(sceneId)}){ id title details date studio{id name} tags{id name} performers{id name gender birthdate hair_color ethnicity tags{id}} } }`,
      }),
    });
    if (!res.ok) return null;
    const json = await res.json();
    const sc = json && json.data && json.data.findScene;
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
      title: sc.title || '',
      details: sc.details || '',
      date: sc.date || null,
      performerInfo,
    };
  } catch {
    return null;
  } finally {
    fetchInFlight = false;
  }
}

// Locate a labeled multi-select of the edit form. Start from the label leaf
// (e.g. "Tags") and take its nearest ancestor that contains EXACTLY ONE React
// Select input: that is the form row. (Walking up from an input instead can
// reach a container that also holds the label of a different field.)
function findSelectField(label) {
  const leaves = document.querySelectorAll('label, div, span');
  for (const lf of leaves) {
    if (lf.children.length !== 0 || (lf.textContent || '').trim() !== label) continue;
    let node = lf.parentElement;
    for (let depth = 0; node && depth < 6; depth++, node = node.parentElement) {
      const inputs = node.querySelectorAll('input[id^="react-select"]');
      if (inputs.length === 1) return { block: node, input: inputs[0] };
      if (inputs.length > 1) break; // grew past the row into a container with other fields
    }
  }
  return null;
}
const findTagsField = () => findSelectField('Tags');

// Date typed into the edit form's Date field (placeholder YYYY-MM-DD).
function readSceneDate() {
  const inp = document.querySelector('input[placeholder="YYYY-MM-DD"]');
  return inp && inp.value ? String(inp.value).trim() : null;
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

// Stage a tag into the Tags selector as if the user typed it and picked it from
// the dropdown: native value setter + input event on the React-controlled search
// box, then click the matching option in its listbox. Returns true on success.
async function stageTag(name) {
  const field = findTagsField();
  if (!field) return false;
  const inp = field.input;
  try {
    inp.focus();
    const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
    setter.call(inp, name);
    inp.dispatchEvent(new Event('input', { bubbles: true }));

    // Stash runs a read-only tag search per keystroke; the listbox id is the
    // input id with "-input" replaced by "-listbox". Poll for the option.
    const lbId = (inp.id || '').replace(/-input$/, '-listbox');
    const lower = name.toLowerCase();
    const deadline = Date.now() + 2000;
    let opt = null;
    while (!opt && Date.now() < deadline) {
      const lb = lbId ? document.getElementById(lbId) : null;
      if (lb) {
        const opts = lb.querySelectorAll('[role="option"]');
        for (const o of opts) if (((o.textContent || '').trim()) === name) { opt = o; break; }
        if (!opt) for (const o of opts) if (((o.textContent || '').trim().toLowerCase()) === lower) { opt = o; break; }
      }
      if (!opt) await sleep(100);
    }

    // Click BEFORE clearing the search box: clearing re-renders the menu and
    // React may reuse the option's DOM node for a different option.
    if (opt) opt.click();
    await sleep(50);
    if (inp.value) { setter.call(inp, ''); inp.dispatchEvent(new Event('input', { bubbles: true })); }
    // Close the dropdown (it stays open after a multi-select pick and would
    // cover the panel, which sits directly under the field).
    inp.blur();
    if (!opt) return false;

    setTimeout(() => {
      const ch = [...field.block.querySelectorAll('.react-select__multi-value')].find(
        (c) => (((c.querySelector('.react-select__multi-value__text') || c).textContent || '').trim().toLowerCase() === lower),
      );
      if (ch) {
        ch.classList.add('tagrec-flash');
        setTimeout(() => ch.classList.remove('tagrec-flash'), 1200);
      }
    }, 60);
    return true;
  } catch {
    return false;
  }
}

function copyText(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).catch(() => fallbackCopy(text));
  else fallbackCopy(text);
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

function flash(node, msg) {
  const prev = node.textContent;
  node.textContent = msg;
  setTimeout(() => { node.textContent = prev; }, 900);
}

// Confidence tier from the posterior probability (thresholds in CONFIG.confidence).
function tierClass(p) {
  const c = CONFIG.confidence || {};
  const high = c.high != null ? c.high : 0.5;
  const med = c.medium != null ? c.medium : 0.2;
  if (p >= high) return 'tagrec-high';
  if (p >= med) return 'tagrec-med';
  return 'tagrec-low';
}

let statusTimer = null;
function setStatus(msg) {
  const p = document.getElementById(TAGREC_PANEL_ID);
  if (!p) return;
  let s = p.querySelector('.tagrec-status');
  if (!s) {
    s = el('div', { class: 'tagrec-status' });
    p.insertBefore(s, p.querySelector('.tagrec-list'));
  }
  s.textContent = msg || '';
  clearTimeout(statusTimer);
  if (msg) statusTimer = setTimeout(() => { s.textContent = ''; }, 3500);
}

const dismissed = new Set(); // scene ids the user closed the panel for (this session)
const stagedByScene = new Map(); // sceneId -> Set(tag names staged via click)

// Re-ranking is held while the user works in the panel (pointer inside it, or
// within HOLD_MS of a click) so accepting several suggestions in a row does
// not reshuffle the list under the cursor. Accepted rows still disappear at
// once; the refreshed ranking appears when the pointer leaves the panel.
const HOLD_MS = 6000;
let panelHover = false;
let holdUntil = 0;
const holdActive = () => panelHover || Date.now() < holdUntil;

function renderPanel(sceneId, results, mode) {
  let panel = document.getElementById(TAGREC_PANEL_ID);
  if (!panel) {
    panel = el('div', { id: TAGREC_PANEL_ID, class: 'tagrec-panel' });
    panel.appendChild(el(
      'div',
      { class: 'tagrec-header' },
      el('span', { class: 'tagrec-title', text: 'Suggested tags' }),
      el('button', {
        class: 'tagrec-close',
        title: 'Hide suggestions for this scene',
        text: '×',
        onclick: (e) => { e.preventDefault(); e.stopPropagation(); dismissed.add(sceneId); removePanel(); updateToggle(sceneId, false); },
      }),
    ));
    panel.appendChild(el('div', { class: 'tagrec-list' }));
    panel.addEventListener('mouseenter', () => { panelHover = true; });
    panel.addEventListener('mouseleave', () => { panelHover = false; holdUntil = 0; tick(); });
  }
  panel.classList.toggle('tagrec-panel--fixed', mode === 'fixed');
  const tb = document.getElementById(TAGREC_TOGGLE_ID);
  if (tb) tb.remove();

  const list = panel.querySelector('.tagrec-list');
  if (!list) return;
  list.textContent = '';
  if (!results.length) {
    list.appendChild(el('div', { class: 'tagrec-empty', text: 'No suggestions yet - add tags, performers or a studio to this scene.' }));
  }
  for (const r of results) {
    const row = el('div', { class: 'tagrec-row' });
    const chip = el('button', { class: 'tagrec-chip ' + tierClass(r.p), title: 'Click to add "' + r.name + '" to this scene' }, r.name);
    chip.addEventListener('click', async (e) => {
      e.preventDefault();
      e.stopPropagation();
      holdUntil = Date.now() + HOLD_MS;
      const ok = await stageTag(r.name);
      if (ok) {
        let staged = stagedByScene.get(sceneId);
        if (!staged) { staged = new Set(); stagedByScene.set(sceneId, staged); }
        staged.add(r.name);
        row.remove(); // staged: never re-suggested; the next tick re-scores without it
      } else {
        setStatus('Could not stage "' + r.name + '" - tag not found in the list.');
      }
    });
    const copy = el('button', { class: 'tagrec-copy', title: 'Copy tag name', text: '⧉' });
    copy.addEventListener('click', (e) => { e.preventDefault(); e.stopPropagation(); copyText(r.name); flash(copy, '✓'); });
    row.appendChild(chip);
    row.appendChild(copy);
    row.appendChild(el('span', { class: 'tagrec-p', text: Math.round(r.p * 100) + '%' }));
    if (r.reasons && r.reasons.length) row.appendChild(el('div', { class: 'tagrec-reasons', text: r.reasons.join(' · ') }));
    list.appendChild(row);
  }

  // Attach/move the panel: directly under the Tags field block, or fixed.
  if (mode === 'flow') {
    const field = findTagsField();
    if (field && (panel.parentNode !== field.block.parentNode || panel.previousElementSibling !== field.block)) {
      field.block.insertAdjacentElement('afterend', panel);
    } else if (!panel.isConnected) document.body.appendChild(panel);
  } else if (!panel.isConnected) document.body.appendChild(panel);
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

// Floating button shown on a scene page while the panel is hidden: re-shows it
// or opens the Edit tab.
function updateToggle(sceneId, fieldFound) {
  let btn = document.getElementById(TAGREC_TOGGLE_ID);
  const show = !!sceneId && !document.getElementById(TAGREC_PANEL_ID);
  if (!show) { if (btn) btn.remove(); return; }
  if (!btn) {
    btn = el('button', { id: TAGREC_TOGGLE_ID, class: 'tagrec-toggle', text: '🏷' });
    document.body.appendChild(btn);
  }
  btn.title = fieldFound ? 'Show tag suggestions' : 'Open the Edit tab for tag suggestions';
  btn.onclick = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (sceneId && dismissed.has(sceneId)) { dismissed.delete(sceneId); lastKey = ''; tick(); return; }
    openEditTab();
  };
}

let lastKey = '';
let fieldMissingTicks = 0;
async function tick() {
  try {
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

    // Edit tab active but no visible Tags field: a re-render in progress (after
    // Save, typically) or a real layout change. Only the latter warrants the
    // fixed fallback, so wait a few ticks before using it.
    fieldMissingTicks = inEditView ? 0 : fieldMissingTicks + 1;
    if (!inEditView && fieldMissingTicks < 3) return;

    const ctx = await fetchSceneContext(sceneId);
    if (!ctx) return; // in-flight or transient: keep whatever is on screen

    // Form state wins over the saved scene: date from the Date field; tags =
    // saved + chips in the selector (covers manual additions and staged tags);
    // performers = chips in the Performers selector when every chip is known.
    const formDate = readSceneDate();
    if (formDate) ctx.date = formDate;
    // Chips in the selector are the form's tag state (saved tags the user has
    // removed are gone from it; staged and manually added ones are in it).
    const present = new Set();
    const chipNames = field ? chipNamesIn(field.block) : null;
    if (chipNames) {
      for (const nm of chipNames) { const id = tagIdByName[nm.toLowerCase()]; if (id) present.add(id); }
      const staged = stagedByScene.get(sceneId);
      if (staged) for (const nm of staged) {
        const id = tagIdByName[nm.toLowerCase()];
        if (chipNames.some((c) => c.toLowerCase() === nm.toLowerCase())) { if (id) present.add(id); }
        else staged.delete(nm); // user removed it again: suggestible once more
      }
    } else for (const id of ctx.tags) present.add(id);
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
      const ids = names.map((nm) => perfIdByName[nm.toLowerCase()] || (Object.entries(ctx.performerInfo).find(([, v]) => String(v.name).toLowerCase() === nm.toLowerCase()) || [])[0]);
      if (names.length && ids.every(Boolean)) ctx.performers = ids;
    }

    const key = [sceneId, ctx.tags.join(','), ctx.performers.join(','), ctx.studio || '', ctx.title, ctx.date || ''].join('|');
    const panel = document.getElementById(TAGREC_PANEL_ID);
    if (panel && (key === lastKey || holdActive())) {
      // Unchanged, or the user is working in the panel: keep the current list
      // (React re-renders - e.g. after Save - can evict the injected node, so
      // keep it attached under the field and out of the fixed fallback).
      if (inEditView) {
        if (panel.parentNode !== field.block.parentNode || panel.previousElementSibling !== field.block) field.block.insertAdjacentElement('afterend', panel);
        panel.classList.remove('tagrec-panel--fixed');
      }
      return;
    }
    const results = recommend(ctx, MODEL, CONFIG);
    lastKey = key;
    renderPanel(sceneId, results, inEditView ? 'flow' : 'fixed');
  } catch {
    // Never break Stash.
  }
}

setInterval(tick, 2500);
window.addEventListener('popstate', tick);
window.addEventListener('hashchange', tick);
tick();

// Debug handle (DevTools on the Stash page).
window.__TAGREC__ = { recommend, model: MODEL, config: CONFIG, getContext: fetchSceneContext, stageTag, findTagsField, findSelectField };
