// Pure, dependency-free scoring core. Shared by Node (eval, check, server) and
// the browser bundle (inlined verbatim with the `export` keywords stripped).
//
// recommend(ctx, model, config) -> [{ tagId, name, p, logit, score, reasons[] }]
//   ctx = { tags:[id], performers:[id], studio:id|null, date?, director?,
//           title?, details?, textTokens?,
//           performerInfo?: { [id]: { name, gender, birthdate, hair_color,
//                                     ethnicity, tags:[id] } } }
//         performerInfo is optional live data (from findScene); when absent the
//         attributes stored in the model at build time are used.
//   model = count tables from src/indexer.mjs (see there for the layout)
//   config = the `scoring` block of config.json (or the whole config)
//
// METHOD - naive Bayes in log-odds space with hierarchical shrinkage.
//
//   logit P(c | scene) ~= logit P(c) + sum_e  w_e * D_e(c)
//
//   D_e(c) = logit P^(c | e) - logit P(c)   the log-odds shift evidence e gives tag c
//   P^(c | e) = (count(c,e) + m * p0) / (n(e) + m)
//            Beta-posterior mean of the conditional: count(c,e) scenes with
//            both out of n(e) scenes with e, shrunk toward p0 with m
//            pseudo-scenes. Sparse evidence collapses to p0 instead of exploding.
//
// Evidence and what each shrinks toward (p0):
//   tag co-occurrence   P^(c | t)             -> global prior
//   studio              P^(c | s)             -> parent network's estimate for a
//                                               small sub-studio, else the prior
//   director            P^(c | director)      -> global prior (or the studio, by config)
//   cast composition    P^(c | genders)       -> global prior   e.g. "F,F", "F,TF"
//   year                P^(c | year)          -> global prior
//   performer attribute P^(c | hair=red ...)  -> global prior   per performer
//   performer           P^(c | p)             -> the attribute prediction for p
//   performer @ date    P^(c | p, ~year)      -> the performer's all-time estimate
//   performer combos    P^(c | p1..pk), k<=5  -> members + smaller sub-combinations
//   performer x studio  P^(c | p, s)          -> what p and s already predict
//   tag x cast/studio/tag P^(c | t, ...)      -> the raw single-tag shift(s)
//   text                P^(c | token)         -> global prior (off by default)
// Joint tables are corrections on top of their parents, measured against the
// RAW naive-Bayes estimate (unweighted, uncapped), so nothing is double-counted
// and a joint table only contributes what the joint data adds.
//
// Weights w_e (config.weights), the m's and the caps are tuned by eval.mjs
// against held-out tags. Output p is Platt-calibrated when config.calibration
// is present - a measured probability that the tag belongs on the scene.

export const GENDER_CODE = {
  FEMALE: 'F', MALE: 'M', TRANSGENDER_FEMALE: 'TF', TRANSGENDER_MALE: 'TM', INTERSEX: 'I', NON_BINARY: 'NB',
};
const CODE_WORD = {
  F: 'female', M: 'male', TF: 'trans', TM: 'trans male', I: 'intersex', NB: 'non-binary', '?': 'unknown-gender',
};
const TIMES = '×';

export function logit(p) { return Math.log(p / (1 - p)); }
export function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
export function clampP(p) { return Math.min(1 - 1e-6, Math.max(1e-6, p)); }
export function shrunk(count, n, p0, m) { return (count + m * p0) / (n + m); }
export function comboKey(ids) { return ids.map(String).sort((a, b) => Number(a) - Number(b)).join('|'); }
const round3 = (x) => Math.round(x * 1000) / 1000;
const fmtLift = (x) => (x >= 10 ? String(Math.round(x)) : (Math.round(x * 10) / 10).toFixed(1));
const hasOwn = (o, k) => Object.prototype.hasOwnProperty.call(o, k);

// ---------------------------------------------------------------------------
// Keys shared by the indexer (build time) and the scorer (live context).

// Performer age at the scene date, bucketed. null when either date is missing.
export function ageBand(birthdate, date) {
  if (!birthdate || !date) return null;
  const b = new Date(String(birthdate).slice(0, 10));
  const d = new Date(String(date).slice(0, 10));
  if (Number.isNaN(b.getTime()) || Number.isNaN(d.getTime())) return null;
  let age = d.getUTCFullYear() - b.getUTCFullYear();
  const md = d.getUTCMonth() - b.getUTCMonth();
  if (md < 0 || (md === 0 && d.getUTCDate() < b.getUTCDate())) age--;
  if (age < 18 || age > 80) return null;
  if (age <= 21) return '18-21';
  if (age <= 25) return '22-25';
  if (age <= 29) return '26-29';
  if (age <= 34) return '30-34';
  if (age <= 39) return '35-39';
  if (age <= 49) return '40-49';
  return '50+';
}

const normAttr = (s) => { const v = s == null ? '' : String(s).trim().toLowerCase(); return v || null; };

// Static attribute evidence keys of a performer (age is per scene, added by the caller).
export function performerAttrKeys(info, tagIndex) {
  const keys = [];
  if (info.gender && GENDER_CODE[info.gender]) keys.push('g:' + GENDER_CODE[info.gender]);
  const h = normAttr(info.hair_color);
  if (h) keys.push('hair:' + h);
  const e = normAttr(info.ethnicity);
  if (e) keys.push('eth:' + e);
  for (const t of info.tags || []) {
    const ci = tagIndex.get(String(typeof t === 'object' ? t.id : t));
    if (ci != null) keys.push('ptag:' + ci);
  }
  return keys;
}

// Text tokens of a scene's title + details. textWords: the lower-cased
// alphabetic words of 3+ chars in reading order, stop-words removed, capped.
// textTokens: the unique n-grams (space-joined) of orders 1..order over that
// word sequence. Used at build time (tables) and at scoring time (the form's
// text), so both sides tokenise identically.
const STOPWORDS = new Set([
  'a', 'about', 'above', 'after', 'again', 'against', 'all', 'also', 'am', 'an', 'and', 'any', 'are', 'as', 'at',
  'be', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 'but', 'by', 'can', 'could', 'did',
  'do', 'does', 'doing', 'down', 'during', 'each', 'few', 'for', 'from', 'further', 'had', 'has', 'have',
  'having', 'he', 'her', 'here', 'hers', 'herself', 'him', 'himself', 'his', 'how', 'i', 'if', 'in', 'into',
  'is', 'it', 'its', 'itself', 'just', 'let', 'me', 'more', 'most', 'my', 'myself', 'no', 'nor', 'not', 'now',
  'of', 'off', 'on', 'once', 'only', 'or', 'other', 'our', 'ours', 'ourselves', 'out', 'over', 'own', 'same',
  'she', 'should', 'so', 'some', 'such', 'than', 'that', 'the', 'their', 'theirs', 'them', 'themselves', 'then',
  'there', 'these', 'they', 'this', 'those', 'through', 'to', 'too', 'under', 'until', 'up', 'very', 'was',
  'we', 'were', 'what', 'when', 'where', 'which', 'while', 'who', 'whom', 'why', 'will', 'with', 'would', 'you',
  'your', 'yours', 'yourself', 'yourselves',
  'scene', 'video', 'watch', 'watching', 'get', 'gets', 'getting', 'one', 'two', 'like', 'really', 'big',
  'new', 'full', 'see',
]);
export function textWords(s, cap = 400) {
  const out = [];
  if (!s) return out;
  for (const w of String(s).toLowerCase().match(/[a-z][a-z']{2,}/g) || []) {
    const t = w.replace(/'/g, '');
    if (t.length < 3 || STOPWORDS.has(t)) continue;
    out.push(t);
    if (out.length >= cap) break;
  }
  return out;
}
export function textTokens(s, order = 1, cap = 400) {
  const words = Array.isArray(s) ? s : textWords(s, cap);
  const out = new Set();
  for (let i = 0; i < words.length; i++) {
    let g = words[i];
    out.add(g);
    for (let k = 1; k < order && i + k < words.length; k++) { g += ' ' + words[i + k]; out.add(g); }
  }
  return [...out];
}

// Director key: the free-text director field, normalised (case, spacing).
export function directorKey(s) {
  const v = s == null ? '' : String(s).trim().toLowerCase().replace(/\s+/g, ' ');
  return v || null;
}

// Cast composition key from gender codes, e.g. "F,F" or "F,TF"; null with no cast.
export function compositionKey(codes) {
  if (!codes.length) return null;
  if (codes.length > 6) return 'many';
  return codes.map((c) => c || '?').sort().join(',');
}

// Performers considered for combination tables: at most `max`, preferring the
// ones with the most library history (ties keep scene order). Same rule at
// build time (sceneCount = pre-pass counts) and at scoring time (model.perf[p].n).
export function comboPerformers(ids, sceneCount, max) {
  if (ids.length <= max) return ids.slice();
  return ids
    .map((id, i) => [id, sceneCount(id) || 0, i])
    .sort((a, b) => b[1] - a[1] || a[2] - b[2])
    .slice(0, max)
    .map((x) => x[0]);
}

// stash tag id -> dense index (cached on the model object).
export function tagIndexOf(model) {
  if (!model._idx) {
    const m = new Map();
    model.tags.forEach((id, i) => m.set(String(id), i));
    model._idx = m;
  }
  return model._idx;
}

// ---------------------------------------------------------------------------
// Small helpers over the model's flat tables ([c0, count0, c1, count1, ...];
// year bins are [nYear, c0, count0, ...]) and reason labels.

function flatGet(flat, ci, start) {
  for (let i = start; i < flat.length; i += 2) if (flat[i] === ci) return flat[i + 1];
  return 0;
}
function flatHas(flat, ci) {
  for (let i = 0; i < flat.length; i += 2) if (flat[i] === ci) return true;
  return false;
}
function popcount(m) { let c = 0; while (m) { c += m & 1; m >>= 1; } return c; }

function attrLabel(key, model) {
  const i = key.indexOf(':');
  const k = key.slice(0, i), v = key.slice(i + 1);
  if (k === 'g') return CODE_WORD[v] ? CODE_WORD[v] + ' performer' : key;
  if (k === 'hair') return v + ' hair';
  if (k === 'eth') return v;
  if (k === 'age') return 'age ' + v;
  if (k === 'ptag') return 'performer tag "' + (model.names[Number(v)] || v) + '"';
  return key;
}
function compLabel(key) {
  if (key === 'many') return 'large cast';
  const counts = {};
  for (const c of key.split(',')) counts[c] = (counts[c] || 0) + 1;
  return 'cast: ' + Object.entries(counts).map(([c, n]) => `${n} ${CODE_WORD[c] || c}`).join(' + ');
}
function studioName(model, id) { return (model.studioNames && model.studioNames[id]) || id; }

// ---------------------------------------------------------------------------
// Scoring state: everything the evidence functions share. Built once per call.

function evState(ctx, model, config) {
  const S = config.scoring || config;
  const W = S.weights || {};
  const idx = tagIndexOf(model);
  const base = model.base;
  const N = model.N;
  const prior = (c) => clampP(base[c] / N);
  const lp = (c) => logit(prior(c));

  const existing = new Set();
  for (const t of ctx.tags || []) {
    const ci = idx.get(String(t));
    if (ci != null) existing.add(ci);
  }
  const date = ctx.date ? String(ctx.date) : null;

  const cand = new Map(); // ci -> { d: sum of weighted shifts, r: [[shift, label], ...] }
  const R = {
    ctx, model, S, idx, base, N, prior, lp, existing, cand,
    w: (k) => (W[k] == null ? 1 : W[k]),
    // shift of a plain count table entry against the global prior
    deltaOf: (count, n, c, m) => logit(clampP(shrunk(count, n, prior(c), m))) - lp(c),
    performers: (ctx.performers || []).map(String),
    studio: ctx.studio != null && ctx.studio !== '' ? String(ctx.studio) : null,
    date,
    year: date && /^\d{4}/.test(date) ? Number(date.slice(0, 4)) : null,
    negCap: S.negCap || 4, // cap on a single negative shift
    capNeg: S.negCapComp || 6, // cap on a single negative correction
    add: (c, delta, label) => {
      if (!delta || existing.has(c)) return;
      let x = cand.get(c);
      if (!x) { x = { d: 0, r: [] }; cand.set(c, x); }
      x.d += delta;
      if (label) x.r.push([delta, label]);
    },
  };
  return R;
}

// ---------------------------------------------------------------------------
// Evidence groups. Each adds weighted shifts to R.cand; some also leave state
// on R that later corrections are measured against.

// Tag co-occurrence: P^(c | t) for each existing tag, positive shifts only.
function evTag(R) {
  const { model, base, S, existing, deltaOf, add } = R;
  const wTag = R.w('tag');
  if (!wTag) return;
  for (const t of existing) {
    const flat = model.cooc[t];
    if (!flat) continue;
    const n = base[t];
    const tName = model.names[t];
    for (let i = 0; i < flat.length; i += 2) {
      const c = flat[i];
      if (existing.has(c)) continue;
      const d = deltaOf(flat[i + 1], n, c, S.mTag);
      if (d > 0) add(c, wTag * d, `with "${tName}"`);
    }
  }
}

// Negative evidence: tags an existing tag strongly suppresses (a group-scene
// tag vs a tag that never co-occurs with it). Capped so one table cannot veto
// outright.
function evTagNeg(R) {
  const { model, base, S, existing, deltaOf, add, negCap } = R;
  const wTagNeg = R.w('tagNeg');
  if (!wTagNeg || !model.coocNeg) return;
  for (const t of existing) {
    const flat = model.coocNeg[t];
    if (!flat) continue;
    const n = base[t];
    for (let i = 0; i < flat.length; i += 2) {
      const c = flat[i];
      if (existing.has(c)) continue;
      const d = deltaOf(flat[i + 1], n, c, S.mTag);
      if (d < 0) add(c, wTagNeg * Math.max(d, -negCap), `rarely with "${model.names[t]}"`);
    }
  }
}

// Studio, hierarchical. A sub-studio's conditional shrinks toward its parent
// network's (which shrinks toward the global prior), so a 3-scene sub-studio
// inherits the network profile and a large one is governed by its own counts.
// Leaves on R: network, studioDelta (unweighted, negatives capped; used by the
// performer x studio correction) and rawStudioShift (uncapped; used by the
// studio x tag and director corrections).
function evStudio(R) {
  const { model, S, studio, existing, prior, lp, add, negCap } = R;
  const wStudio = R.w('studio');
  const wStudioNeg = R.w('studioNeg');
  const studioK = model.studioK || 40;
  const sTb = studio ? model.studio[studio] : null;
  // The network only fills in for a sub-studio whose own positive list is
  // complete (a small studio): a large sub-studio's unknown (truncated) counts
  // must not be overridden by the network's, negatives included.
  const parentId = studio && S.studioParent !== false && model.studioParent
    ? model.studioParent[studio] || null : null;
  const network = parentId && (!sTb || sTb.t.length / 2 < studioK) ? parentId : null;
  const nTb = network ? model.studio[network] : null;

  // Count of c in a table from its positive or negative list; 0 when the
  // positive list is complete (not truncated); otherwise unknown (null).
  const tableCount = (tb, c) => {
    let k = -1;
    for (let i = 0; i < tb.t.length; i += 2) if (tb.t[i] === c) { k = tb.t[i + 1]; break; }
    if (k < 0 && tb.neg) for (let i = 0; i < tb.neg.length; i += 2) if (tb.neg[i] === c) { k = tb.neg[i + 1]; break; }
    if (k >= 0) return k;
    return tb.t.length / 2 < studioK ? 0 : null;
  };
  const studioEstimate = (c) => { // P^(c | studio) through the hierarchy
    let p0 = prior(c);
    if (nTb) { const k = tableCount(nTb, c); if (k != null) p0 = clampP(shrunk(k, nTb.n, p0, S.mStudio)); }
    if (sTb) { const k = tableCount(sTb, c); if (k != null) p0 = clampP(shrunk(k, sTb.n, p0, S.mStudio)); }
    return p0;
  };

  R.network = network;
  R.studioDelta = new Map();
  R.rawStudioShift = (c) => (sTb || nTb ? logit(studioEstimate(c)) - lp(c) : 0);
  if (!studio || !(wStudio || wStudioNeg) || !(sTb || nTb)) return;

  const sName = studioName(model, studio);
  const nName = network ? studioName(model, network) : '';
  const cands = new Set();
  for (const tb of [sTb, nTb]) {
    if (!tb) continue;
    for (let i = 0; i < tb.t.length; i += 2) cands.add(tb.t[i]);
    if (tb.neg) for (let i = 0; i < tb.neg.length; i += 2) cands.add(tb.neg[i]);
  }
  for (const c of cands) {
    if (existing.has(c)) continue;
    const d = R.rawStudioShift(c);
    const own = sTb && tableCount(sTb, c) > 0;
    if (d > 0 && wStudio) {
      R.studioDelta.set(c, d);
      add(c, wStudio * d, own ? `studio "${sName}"` : `network "${nName}"`);
    } else if (d < 0 && wStudioNeg) {
      const dc = Math.max(d, -negCap);
      R.studioDelta.set(c, dc);
      add(c, wStudioNeg * dc, own || !nTb ? `rare at studio "${sName}"` : `rare at network "${nName}"`);
    }
  }
}

// Director (free-text scene field). S.directorBase: 'prior' treats it as
// independent evidence; 'studio' measures it against the studio estimate.
function evDirector(R) {
  const { ctx, model, S, existing, lp, add, negCap } = R;
  const wDirector = R.w('director');
  const key = directorKey(ctx.director);
  if (!wDirector || !key || !model.director || !hasOwn(model.director, key)) return;
  const tb = model.director[key];
  if (!tb.t) return;
  const cands = [];
  for (let i = 0; i < tb.t.length; i += 2) cands.push([tb.t[i], tb.t[i + 1]]);
  if (tb.neg) for (let i = 0; i < tb.neg.length; i += 2) cands.push([tb.neg[i], tb.neg[i + 1]]);
  const againstPrior = S.directorBase === 'prior';
  for (const [c, count] of cands) {
    if (existing.has(c)) continue;
    const basep = lp(c) + (againstPrior ? 0 : R.rawStudioShift(c));
    let d = logit(clampP(shrunk(count, tb.n, sigmoid(basep), S.mDirector))) - basep;
    if (d < 0) d = Math.max(d, -negCap);
    add(c, wDirector * d, `${d > 0 ? 'director' : 'rare for director'} "${ctx.director}"`);
  }
}

// Resolved performer info: live attributes from the context when present,
// else the attributes stored in the model at build time.
function evPerformerInfo(R, p) {
  const { ctx, model, idx } = R;
  const live = ctx.performerInfo && ctx.performerInfo[p];
  const mp = model.perf[p];
  const info = {
    name: (live && live.name) || (model.perfNames && model.perfNames[p]) || p,
    keys: [], gcode: null, birthdate: null,
  };
  if (live) {
    info.keys = performerAttrKeys(live, idx);
    info.gcode = (live.gender && GENDER_CODE[live.gender]) || null;
    info.birthdate = live.birthdate || null;
  } else if (mp) {
    info.keys = mp.a || [];
    const g = info.keys.find((k) => k.startsWith('g:'));
    info.gcode = g ? g.slice(2) : null;
    info.birthdate = mp.b || null;
  }
  return info;
}

// Attribute shifts of one performer, aggregated per candidate. A performer's
// attributes describe one person, not independent evidence (S.attrAgg:
// sum | mean | max). Returns { sum: Map c -> shift, best: Map c -> [shift, label] }.
function evAttrShifts(R, keys) {
  const { model, S, existing, deltaOf } = R;
  const acc = new Map(); // c -> { s, n, mx, label }
  for (const k of keys) {
    const tb = model.attr[k];
    if (!tb) continue;
    for (let i = 0; i < tb.t.length; i += 2) {
      const c = tb.t[i];
      if (existing.has(c)) continue;
      const d = deltaOf(tb.t[i + 1], tb.n, c, S.mAttr);
      if (d <= 0) continue;
      let x = acc.get(c);
      if (!x) { x = { s: 0, n: 0, mx: 0, label: '' }; acc.set(c, x); }
      x.s += d;
      x.n++;
      if (d > x.mx) { x.mx = d; x.label = attrLabel(k, model); }
    }
  }
  const agg = S.attrAgg || 'sum';
  const sum = new Map(), best = new Map();
  for (const [c, x] of acc) {
    sum.set(c, agg === 'max' ? x.mx : agg === 'mean' ? x.s / x.n : x.s);
    best.set(c, [x.mx, x.label]);
  }
  return { sum, best };
}

// Year-kernel weights around the scene year: [[weight, bin], ...] or null.
function evYearKernel(R, mp) {
  const { S, year } = R;
  if (!year || !mp.y || !(S.halfLifeYears > 0)) return null;
  const lookback = S.maxLookbackYears || 12;
  const kern = [];
  for (const [y, bin] of Object.entries(mp.y)) {
    const dy = Math.abs(year - Number(y));
    if (dy > lookback) continue;
    kern.push([Math.pow(2, -dy / S.halfLifeYears), bin]);
  }
  return kern.length ? kern : null;
}

// Performers: attribute shifts first, then each performer's own history as a
// correction on top of them (date-kernel-weighted when the scene has a date).
// Leaves on R: infos and perfContrib (per performer, Map c -> weighted
// contribution), used by the combination and performer x studio corrections.
function evPerformers(R) {
  const { model, S, performers, date, year, existing, lp, add } = R;
  const wAttr = R.w('attr');
  const wPerf = R.w('performer');
  const binK = model.perfYearK || 8;
  R.infos = performers.map((p) => evPerformerInfo(R, p));
  R.perfContrib = [];
  for (let pi = 0; pi < performers.length; pi++) {
    const p = performers[pi];
    const info = R.infos[pi];
    const keys = info.keys.slice();
    const ab = ageBand(info.birthdate, date);
    if (ab) keys.push('age:' + ab);
    const attrs = wAttr ? evAttrShifts(R, keys) : { sum: new Map(), best: new Map() };
    const contrib = new Map();
    const done = new Set();
    const mp = model.perf[p];
    if (mp && mp.t && wPerf) {
      const kern = evYearKernel(R, mp);
      const flat = mp.t;
      for (let i = 0; i < flat.length; i += 2) {
        const c = flat[i];
        if (existing.has(c)) continue;
        const a = attrs.sum.get(c) || 0;
        const basep = lp(c) + wAttr * a; // what the attributes already say
        let pe = shrunk(flat[i + 1], mp.n, sigmoid(basep), S.mPerf);
        let usedYear = false;
        if (kern) {
          // Year bins are truncated top-K lists: a missing tag is only "count 0"
          // when the candidate appears in some window bin or no bin was truncated.
          let wc = 0, wn = 0, seen = false, complete = true;
          for (const [kw, bin] of kern) {
            wn += kw * bin[0];
            const cnt = flatGet(bin, c, 1);
            if (cnt) seen = true;
            wc += kw * cnt;
            if ((bin.length - 1) / 2 >= binK) complete = false;
          }
          if (wn > 0 && (seen || complete)) { pe = shrunk(wc, wn, pe, S.mYear); usedYear = true; }
        }
        const d = logit(clampP(pe)) - basep; // correction beyond the attributes
        contrib.set(c, wAttr * a + wPerf * d);
        done.add(c);
        add(c, wPerf * d, `performer "${info.name}"` + (usedYear ? ` ~${year}` : ''));
        if (a) add(c, wAttr * a, attrs.best.get(c)[1]);
      }
    }
    for (const [c, a] of attrs.sum) {
      if (done.has(c)) continue;
      contrib.set(c, wAttr * a);
      add(c, wAttr * a, attrs.best.get(c)[1]);
    }
    R.perfContrib.push(contrib);
  }
}

// Cast composition (gender mix). Leaves R.compKey for the conditioned tables.
function evComposition(R) {
  const { model, S, performers, existing, deltaOf, add } = R;
  const known = performers.length && R.infos.every((i) => i.gcode);
  R.compKey = known ? compositionKey(R.infos.map((i) => i.gcode)) : null;
  const wComp = R.w('comp');
  const tb = R.compKey && model.comp ? model.comp[R.compKey] : null;
  if (!wComp || !tb) return;
  for (let i = 0; i < tb.t.length; i += 2) {
    const c = tb.t[i];
    if (existing.has(c)) continue;
    const d = deltaOf(tb.t[i + 1], tb.n, c, S.mComp);
    if (d > 0) add(c, wComp * d, compLabel(R.compKey));
  }
}

// The RAW naive-Bayes shift of tag t for c (positive from cooc, negative from
// coocNeg; unweighted, uncapped). The conditioned tables measure their
// corrections against the raw estimate: weights and caps are ranking policy,
// not probability, and a correction against a weighted base turns a strong
// negative into a spurious uplift.
function evRawTagShift(R, t, c) {
  const { model, base, S, deltaOf } = R;
  const pos = model.cooc[t];
  if (pos) {
    const k = flatGet(pos, c, 0);
    if (k) { const d = deltaOf(k, base[t], c, S.mTag); if (d > 0) return d; }
  }
  const neg = model.coocNeg && model.coocNeg[t];
  if (neg) {
    for (let i = 0; i < neg.length; i += 2) {
      if (neg[i] !== c) continue;
      const d = deltaOf(neg[i + 1], base[t], c, S.mTag);
      return d < 0 ? d : 0;
    }
  }
  return 0;
}

// A conditioned correction: logit P^(c | joint) - base, shrunk toward the base
// with m pseudo-scenes and capped on the negative side.
function evCorrection(R, count, n, basep, m) {
  const d = logit(clampP(shrunk(count, n, sigmoid(basep), m))) - basep;
  return Math.max(d, -R.capNeg);
}

// Studio x tag: how an existing tag's co-occurrence with c changes AT this
// studio, beyond studio + tag separately (e.g. a studio whose usual tag is
// never applied on scenes carrying some other tag). The sub-studio's own table
// when it exists, else the network's.
function evStudioTag(R) {
  const { model, S, studio, network, existing, lp, add } = R;
  const wStudioTag = R.w('studioTag');
  if (!studio || !wStudioTag || !model.st) return;
  if (!(model.st[studio] || (network && model.st[network]))) return;
  for (const t of existing) {
    const own = model.st[studio] && model.st[studio][t];
    const tb = own || (network && model.st[network] && model.st[network][t]);
    if (!tb) continue;
    const sName = studioName(model, own ? studio : network);
    for (let i = 0; i < tb.t.length; i += 2) {
      const c = tb.t[i];
      if (existing.has(c)) continue;
      const basep = lp(c) + evRawTagShift(R, t, c) + R.rawStudioShift(c);
      const d = evCorrection(R, tb.t[i + 1], tb.n, basep, S.mStudioTag);
      add(c, wStudioTag * d, `${d > 0 ? 'with' : 'rarely with'} "${model.names[t]}" at "${sName}"`);
    }
  }
}

// Tag pairs: what two existing tags say TOGETHER beyond their separate shifts.
// Pair corrections overlap (pairs sharing a tag re-explain the same
// interaction), so per candidate either sum them (S.tagPairAgg = 'sum') or
// keep only the strongest one ('max', default).
function evTagPair(R) {
  const { model, S, existing, lp, add } = R;
  const wTagPair = R.w('tagPair');
  if (!wTagPair || !model.tp || existing.size < 2) return;
  const ex = [...existing].sort((a, b) => a - b);
  const best = new Map(); // c -> [d, label] with the largest |d|
  const sumAgg = S.tagPairAgg === 'sum';
  for (let i = 0; i < ex.length; i++) {
    for (let j = i + 1; j < ex.length; j++) {
      const tb = model.tp[ex[i] + '|' + ex[j]];
      if (!tb) continue;
      for (let k = 0; k < tb.t.length; k += 2) {
        const c = tb.t[k];
        if (existing.has(c)) continue;
        const basep = lp(c) + evRawTagShift(R, ex[i], c) + evRawTagShift(R, ex[j], c);
        const d = evCorrection(R, tb.t[k + 1], tb.n, basep, S.mTagPair);
        const label = `${d > 0 ? 'with' : 'rarely with'} "${model.names[ex[i]]}" + "${model.names[ex[j]]}"`;
        if (sumAgg) add(c, wTagPair * d, label);
        else { const b = best.get(c); if (!b || Math.abs(d) > Math.abs(b[0])) best.set(c, [d, label]); }
      }
    }
  }
  if (!sumAgg) for (const [c, [d, label]] of best) add(c, wTagPair * d, label);
}

// The stored pair correction for c (uncapped), as applied by evTagPair.
function evRawPairCorr(R, a, b, c) {
  const { model, S, lp } = R;
  const tb = model.tp && model.tp[a + '|' + b];
  if (!tb) return 0;
  for (let i = 0; i < tb.t.length; i += 2) {
    if (tb.t[i] !== c) continue;
    const basep = lp(c) + evRawTagShift(R, a, c) + evRawTagShift(R, b, c);
    return logit(clampP(shrunk(tb.t[i + 1], tb.n, sigmoid(basep), S.mTagPair))) - basep;
  }
  return 0;
}

// Tag triples: what three existing tags say together beyond the three single
// shifts and the three pair corrections; strongest triple per candidate.
function evTagTriple(R) {
  const { model, S, existing, lp, add } = R;
  const wTagTriple = R.w('tagTriple');
  if (!wTagTriple || !model.tt || existing.size < 3) return;
  const ex = [...existing].sort((a, b) => a - b);
  const best = new Map();
  for (let i = 0; i < ex.length; i++) {
    for (let j = i + 1; j < ex.length; j++) {
      for (let k = j + 1; k < ex.length; k++) {
        const a = ex[i], b = ex[j], c3 = ex[k];
        const tb = model.tt[a + '|' + b + '|' + c3];
        if (!tb) continue;
        for (let q = 0; q < tb.t.length; q += 2) {
          const c = tb.t[q];
          if (existing.has(c)) continue;
          const basep = lp(c)
            + evRawTagShift(R, a, c) + evRawTagShift(R, b, c) + evRawTagShift(R, c3, c)
            + evRawPairCorr(R, a, b, c) + evRawPairCorr(R, a, c3, c) + evRawPairCorr(R, b, c3, c);
          const d = evCorrection(R, tb.t[q + 1], tb.n, basep, S.mTagTriple);
          const bst = best.get(c);
          if (!bst || Math.abs(d) > Math.abs(bst[0])) {
            const names = `"${model.names[a]}" + "${model.names[b]}" + "${model.names[c3]}"`;
            best.set(c, [d, `${d > 0 ? 'with' : 'rarely with'} ${names}`]);
          }
        }
      }
    }
  }
  for (const [c, [d, label]] of best) add(c, wTagTriple * d, label);
}

// Composition-conditioned co-occurrence: how an existing tag's co-occurrence
// with c changes GIVEN the cast, as a correction on top of the plain shift.
// With one female performer, "Brown Hair (Female)" all but rules out a second
// hair colour (they only co-occur in two-female scenes). Learned from counts.
function evTagComp(R) {
  const { model, S, compKey, existing, lp, add } = R;
  const wTagComp = R.w('tagComp');
  if (!compKey || !wTagComp || !model.cc || !model.cc[compKey]) return;
  for (const t of existing) {
    const tb = model.cc[compKey][t];
    if (!tb) continue;
    for (let i = 0; i < tb.t.length; i += 2) {
      const c = tb.t[i];
      if (existing.has(c)) continue;
      const basep = lp(c) + evRawTagShift(R, t, c);
      const d = evCorrection(R, tb.t[i + 1], tb.n, basep, S.mTagComp);
      add(c, wTagComp * d, `${d > 0 ? 'with' : 'rarely with'} "${model.names[t]}" given ${compLabel(compKey)}`);
    }
  }
}

// Year (library / taxonomy drift).
function evYear(R) {
  const { model, S, year, existing, deltaOf, add } = R;
  const wYear = R.w('year');
  const tb = year && model.year ? model.year[String(year)] : null;
  if (!wYear || !tb) return;
  for (let i = 0; i < tb.t.length; i += 2) {
    const c = tb.t[i];
    if (existing.has(c)) continue;
    const d = deltaOf(tb.t[i + 1], tb.n, c, S.mYearBase);
    if (d > 0) add(c, wYear * d, `year ${year}`);
  }
}

// Performer combinations (orders 2..k): each a correction beyond its members
// and all of its smaller sub-combinations, applied smallest first.
function evCombos(R) {
  const { model, S, performers, infos, perfContrib, existing, lp, add } = R;
  const wCombo = R.w('combo');
  if (performers.length < 2 || !model.combo || !wCombo) return;
  const maxOrder = model.comboMaxOrder || 5;
  const chosen = comboPerformers(performers, (id) => (model.perf[id] ? model.perf[id].n : 0), maxOrder);
  const ci = chosen.map((id) => performers.indexOf(id));
  const n = chosen.length;
  const corr = new Map(); // mask -> Map c -> weighted correction
  const masks = [];
  for (let m = 1; m < 1 << n; m++) if (popcount(m) >= 2) masks.push(m);
  masks.sort((a, b) => popcount(a) - popcount(b));
  for (const m of masks) {
    const members = [];
    for (let b = 0; b < n; b++) if (m & (1 << b)) members.push(b);
    const tb = model.combo[comboKey(members.map((b) => chosen[b]))];
    if (!tb) continue;
    const mine = new Map();
    const label = members.map((b) => infos[ci[b]].name).join(' + ') + ' together';
    for (let k = 0; k < tb.t.length; k += 2) {
      const c = tb.t[k];
      if (existing.has(c)) continue;
      let basep = lp(c);
      for (const b of members) basep += perfContrib[ci[b]].get(c) || 0;
      for (let s = (m - 1) & m; s > 0; s = (s - 1) & m) { // proper sub-masks
        const sc = corr.get(s);
        if (sc) basep += sc.get(c) || 0;
      }
      const d = wCombo * (logit(clampP(shrunk(tb.t[k + 1], tb.n, sigmoid(basep), S.mCombo))) - basep);
      mine.set(c, d);
      add(c, d, label);
    }
    corr.set(m, mine);
  }
}

// Performer x studio: correction beyond performer + studio (the network's
// table when the sub-studio has none).
function evPerfStudio(R) {
  const { model, S, studio, network, performers, infos, perfContrib, studioDelta, existing, lp, add } = R;
  const wPerfStudio = R.w('perfStudio');
  const wStudio = R.w('studio');
  if (!studio || !performers.length || !model.ps || !wPerfStudio) return;
  for (let i = 0; i < performers.length; i++) {
    const own = model.ps[performers[i] + '|' + studio];
    const tb = own || (network && model.ps[performers[i] + '|' + network]);
    if (!tb) continue;
    const sName = studioName(model, own ? studio : network);
    for (let k = 0; k < tb.t.length; k += 2) {
      const c = tb.t[k];
      if (existing.has(c)) continue;
      const basep = lp(c) + (perfContrib[i].get(c) || 0) + wStudio * (studioDelta.get(c) || 0);
      const d = logit(clampP(shrunk(tb.t[k + 1], tb.n, sigmoid(basep), S.mPerfStudio))) - basep;
      add(c, wPerfStudio * d, `${infos[i].name} @ "${sName}"`);
    }
  }
}

// Tag hierarchy: parents of existing tags (fixed bonus, not statistical).
function evHierarchy(R) {
  const { model, S, existing, add } = R;
  const wHier = R.w('hierarchy');
  if (!model.hier || !wHier || !S.hierarchyBonus) return;
  for (const t of existing) {
    const h = model.hier[t];
    if (!h || !h.p) continue;
    for (const c of h.p) add(c, wHier * S.hierarchyBonus, `parent of "${model.names[t]}"`);
  }
}

// Text: naive-Bayes evidence from the scene's title + details, tokenised into
// the n-gram orders the model was built with. Grams in one description are
// correlated (and a longer gram contains its shorter ones), so per candidate
// the shifts are aggregated by S.textAgg: 'sum' | 'max' | 'top3' (default).
function evText(R) {
  const { ctx, model, S, existing, deltaOf, add } = R;
  const wText = R.w('text');
  if (!wText || !model.text) return;
  const tokens = textTokens(`${ctx.title || ''} ${ctx.details || ''}`, model.textOrder || 1);
  const per = new Map(); // c -> [[d, token], ...]
  for (const tk of tokens) {
    const tb = hasOwn(model.text, tk) ? model.text[tk] : null;
    if (!tb || !tb.t) continue;
    for (let i = 0; i < tb.t.length; i += 2) {
      const c = tb.t[i];
      if (existing.has(c)) continue;
      const d = deltaOf(tb.t[i + 1], tb.n, c, S.mText);
      if (d <= 0) continue;
      let arr = per.get(c);
      if (!arr) { arr = []; per.set(c, arr); }
      arr.push([d, tk]);
    }
  }
  const agg = S.textAgg || 'top3';
  for (const [c, arr] of per) {
    arr.sort((a, b) => b[0] - a[0]);
    const used = agg === 'sum' ? arr : agg === 'max' ? arr.slice(0, 1) : arr.slice(0, 3);
    const d = used.reduce((s, x) => s + x[0], 0);
    add(c, wText * d, `text "${used.map((x) => x[1]).join('", "')}"`);
  }
}

// ---------------------------------------------------------------------------
// Combine: posterior, calibration, reasons, display floor.

function evCombine(R) {
  const { model, S, cand, lp } = R;
  const byEvidence = S.rankBy === 'evidence';
  const cal = S.calibration; // Platt {a, b} fitted by eval.mjs; `logit` stays raw
  const out = [];
  for (const [c, x] of cand) {
    if (x.d <= 0) continue; // net evidence against (or none): never show
    const lg = lp(c) + x.d;
    x.r.sort((a, b) => b[0] - a[0]);
    const pos = x.r.filter((r) => r[0] > 0).slice(0, 3);
    const neg = x.r.filter((r) => r[0] < 0).slice(-1); // strongest counter-evidence, if any
    const row = {
      tagId: String(model.tags[c]),
      name: model.names[c],
      p: round3(sigmoid(cal ? cal.a * lg + cal.b : lg)),
      logit: round3(lg),
      score: round3(x.d),
      reasons: [...pos, ...neg].map(([d, label]) => `${label} ${TIMES}${fmtLift(Math.exp(d))}`),
      _k: byEvidence ? x.d : lg,
    };
    if (S.explain) row.contrib = x.r.map(([d, label]) => [round3(d), label]);
    out.push(row);
  }
  out.sort((a, b) => b._k - a._k || a.name.localeCompare(b.name));
  let top = out.slice(0, S.topN || 15);
  // Display floor: calibrated rows below minP are noise (in this library the
  // hidden-tag hit rate under p = 0.10 is ~2%), but always keep a few rows.
  if (S.minP) {
    const kept = top.filter((r) => r.p >= S.minP);
    const floor = S.minRows == null ? 5 : S.minRows;
    top = kept.length >= floor ? kept : top.slice(0, floor);
  }
  return top.map(({ _k, ...r }) => r);
}

// The evidence order matters only for floating-point summation and reason
// ordering; it is fixed here so results are reproducible.
export function recommend(ctx, model, config) {
  const R = evState(ctx, model, config);
  evTag(R);
  evTagNeg(R);
  evStudio(R);
  evDirector(R);
  evPerformers(R);
  evComposition(R);
  evStudioTag(R);
  evTagPair(R);
  evTagTriple(R);
  evTagComp(R);
  evYear(R);
  evCombos(R);
  evPerfStudio(R);
  evHierarchy(R);
  evText(R);
  return evCombine(R);
}
