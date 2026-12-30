(function () {
'use strict';
const CONFIG = {"scoring":{"mTag":30,"mPerf":100,"mYear":2,"mStudio":5,"mAttr":20,"mComp":1000,"mYearBase":1000,"mCombo":50,"mPerfStudio":5,"attrAgg":"mean","halfLifeYears":2,"maxLookbackYears":12,"hierarchyBonus":1,"rankBy":"posterior","topN":15,"weights":{"tag":0.5,"performer":1,"attr":0.25,"studio":1,"comp":0.25,"year":0,"combo":0.5,"perfStudio":1,"hierarchy":1,"text":0.25,"tagNeg":2,"studioNeg":1.5,"tagComp":0.5,"studioTag":0.5,"tagPair":1,"tagTriple":0,"director":0.5},"confidence":{"high":0.4,"medium":0.15},"negCap":8,"mTagComp":3,"negCapComp":10,"mStudioTag":3,"minP":0.08,"minRows":5,"mTagPair":3,"tagPairAgg":"max","calibration":{"a":0.2407,"b":-2.0615},"mTagTriple":3,"mDirector":10,"directorBase":"prior","mText":3,"textAgg":"max"},"build":{"requireTags":true,"minCount":2,"mSelect":10,"perfMinScenes":1,"perfYearMinScenes":2,"comboMaxOrder":5,"comboMinScenes":3,"comboCaps":{"2":8000,"3":3000,"4":1000,"5":500},"perfStudioMinScenes":3,"maxPerfStudios":10000,"topK":{"cooc":40,"perf":20,"perfYear":12,"studio":40,"attr":60,"comp":60,"year":60,"combo":8,"perfStudio":8,"coocNeg":20,"studioNeg":20,"tagComp":16,"studioTag":12,"tagPair":10,"tagTriple":10,"director":30,"directorNeg":15,"text":20},"minExpectedNeg":5,"minCompN":500,"minTagCompN":20,"minStudioTagStudioN":100,"minStudioTagN":20,"maxStudioTagTables":20000,"minTagPairN":10,"maxTagPairTables":24000,"tagComboMaxOrder":2,"minTagTripleN":30,"maxTagTripleTables":6000,"directorMinScenes":5,"text":true,"textNgramOrder":2,"minTextDf":10,"maxTextTokens":24000,"textSubRatio":1,"textAliasSeed":0},"perPage":1000,"pageDelayMs":0,"cadenceHoursDefault":24,"version":"3.4.0"};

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

const GENDER_CODE = {
  FEMALE: 'F', MALE: 'M', TRANSGENDER_FEMALE: 'TF', TRANSGENDER_MALE: 'TM', INTERSEX: 'I', NON_BINARY: 'NB',
};
const CODE_WORD = {
  F: 'female', M: 'male', TF: 'trans', TM: 'trans male', I: 'intersex', NB: 'non-binary', '?': 'unknown-gender',
};
const TIMES = '×';

function logit(p) { return Math.log(p / (1 - p)); }
function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
function clampP(p) { return Math.min(1 - 1e-6, Math.max(1e-6, p)); }
function shrunk(count, n, p0, m) { return (count + m * p0) / (n + m); }
function comboKey(ids) { return ids.map(String).sort((a, b) => Number(a) - Number(b)).join('|'); }
const round3 = (x) => Math.round(x * 1000) / 1000;
const fmtLift = (x) => (x >= 10 ? String(Math.round(x)) : (Math.round(x * 10) / 10).toFixed(1));
const hasOwn = (o, k) => Object.prototype.hasOwnProperty.call(o, k);

// ---------------------------------------------------------------------------
// Keys shared by the indexer (build time) and the scorer (live context).

// Performer age at the scene date, bucketed. null when either date is missing.
function ageBand(birthdate, date) {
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
function performerAttrKeys(info, tagIndex) {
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
function textWords(s, cap = 400) {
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
function textTokens(s, order = 1, cap = 400) {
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
function directorKey(s) {
  const v = s == null ? '' : String(s).trim().toLowerCase().replace(/\s+/g, ' ');
  return v || null;
}

// Cast composition key from gender codes, e.g. "F,F" or "F,TF"; null with no cast.
function compositionKey(codes) {
  if (!codes.length) return null;
  if (codes.length > 6) return 'many';
  return codes.map((c) => c || '?').sort().join(',');
}

// Performers considered for combination tables: at most `max`, preferring the
// ones with the most library history (ties keep scene order). Same rule at
// build time (sceneCount = pre-pass counts) and at scoring time (model.perf[p].n).
function comboPerformers(ids, sceneCount, max) {
  if (ids.length <= max) return ids.slice();
  return ids
    .map((id, i) => [id, sceneCount(id) || 0, i])
    .sort((a, b) => b[1] - a[1] || a[2] - b[2])
    .slice(0, max)
    .map((x) => x[0]);
}

// stash tag id -> dense index (cached on the model object).
function tagIndexOf(model) {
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
function recommend(ctx, model, config) {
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

// Builds the model (count tables) from the cached raw pull. Pure and synchronous
// so eval.mjs can rebuild it on a training fold and the browser can build it in
// a worker. Everything stored is a count: for each evidence key, n = #scenes
// carrying it and, for its most informative tags, count = #those scenes that
// also carry the tag. All estimation happens at scoring time
// (src/recommend.mjs), so hyper-parameters tune without a rebuild.
//
// Model layout (tag ids are DENSE indices into `tags`; flat tables are
// [c0, count0, c1, count1, ...]):
//   { v, N, tags:[stashId], names:[..], base:[count],
//     cooc:   { [ci]: flat }                      n = base[ci]
//     coocNeg:{ [ci]: flat }                      tags ci suppresses (count may be 0)
//     studio: { [sid]: { n, t, neg? } }           parent networks included, aggregated over children
//     studioParent: { [sid]: parentSid }          sub-studio -> network (the scorer shrinks toward it)
//     director: { [name]: { n, t, neg? } }        normalised director name (>= directorMinScenes)
//     text:   { [gram]: { n, t } }                title/details n-gram (orders 1..textOrder) -> tags (off by default)
//     perf:   { [pid]: { n, t?, y?: { [year]: [nYear, ...flat] }, a?: [attrKey], b?: birthdate } }
//     attr:   { [key]: { n, t } }                 g:F | hair:red | eth:asian | age:22-25 | ptag:<ci>
//     comp:   { [key]: { n, t } }                 "F,F" | "F,TF" | ...
//     cc:     { [compKey]: { [ci]: { n, t } } }   co-occurrence of ci given the cast (corrections)
//     st:     { [sid]: { [ci]: { n, t } } }       co-occurrence of ci given the studio (corrections)
//     tp:     { "a|b": { n, t } }                 co-occurrence given BOTH tags a and b (corrections)
//     tt:     { "a|b|c": { n, t } }               given three tags (corrections beyond the pairs; off)
//     year:   { [year]: { n, t } }
//     combo:  { "p1|p2[|p3..]": { n, t } }        orders 2..comboMaxOrder, bounded per order
//     ps:     { "p|s": { n, t } }                 bounded by perfStudioMinScenes / maxPerfStudios
//     hier:   { [ci]: { p: [ci], c: [ci] } }
//     comboMaxOrder, textOrder, perfYearK, studioK, perfNames, studioNames }
//
// Population: only scenes carrying at least one tag (config.build.requireTags).
// An untagged scene says nothing about which tags apply, so priors and
// conditionals are estimated over the tagged library.



class Tbl {
  constructor() { this.n = 0; this.c = new Map(); }
  bump(tids) { this.n++; for (const t of tids) this.c.set(t, (this.c.get(t) || 0) + 1); }
}
const tbl = (map, key) => {
  let t = map.get(key);
  if (!t) { t = new Tbl(); map.set(key, t); }
  return t;
};

const DEFAULT_TOPK = {
  cooc: 40, coocNeg: 20, tagComp: 16, studioTag: 12, tagPair: 10, tagTriple: 10, perf: 20, perfYear: 12,
  studio: 40, studioNeg: 20, director: 30, directorNeg: 15, text: 20, attr: 60, comp: 60, year: 60,
  combo: 8, perfStudio: 8,
};
const DEFAULT_COMBO_CAPS = { 2: 8000, 3: 3000, 4: 1000, 5: 500 };
const MIN_CORR = 0.3; // conditioned corrections smaller than this are not stored

// ---------------------------------------------------------------------------
// Pass 1: accumulate every count table in one sweep over the scenes.

// A scene row's tag ids as unique dense indices, sorted.
function sceneTids(row, idx) {
  const seen = new Set();
  const tids = [];
  for (const t of row[4] || []) {
    const ci = idx.get(String(t));
    if (ci != null && !seen.has(ci)) { seen.add(ci); tids.push(ci); }
  }
  tids.sort((a, b) => a - b);
  return tids;
}

function accumulate(raw, B, X) {
  const { idx, T, base, staticKeys, gcode, perfById, parentOf, requireTags } = X;
  const maxOrder = B.comboMaxOrder ?? 5;

  // Pre-pass: tagged-scene count per performer (used to pick combo members on big casts).
  const perfSceneCount = new Map();
  for (const row of raw.scenes) {
    if (requireTags && !(row[4] || []).some((t) => idx.has(String(t)))) continue;
    for (const p of row[3] || []) perfSceneCount.set(String(p), (perfSceneCount.get(String(p)) || 0) + 1);
  }

  const A = {
    N: 0,
    cooc: new Map(), // a*T+b -> count (a<b)
    studio: new Map(), perf: new Map(), attr: new Map(), comp: new Map(), year: new Map(),
    combo: new Map(), ps: new Map(),
    director: new Map(), // normalised director name -> Tbl
    perfYear: new Map(), // pid -> Map(year -> Tbl)
    ccAcc: new Map(), // "comp|tagIdx" -> Tbl (co-occurrence given the cast composition)
    stAcc: new Map(), // "studio|tagIdx" -> Tbl (co-occurrence given the studio)
  };

  for (const row of raw.scenes) {
    const [, date, sid, pidsRaw] = row;
    const tids = sceneTids(row, idx);
    if (!tids.length && requireTags) continue;
    A.N++;
    for (const c of tids) base[c]++;
    for (let i = 0; i < tids.length; i++) {
      for (let j = i + 1; j < tids.length; j++) {
        const key = tids[i] * T + tids[j];
        A.cooc.set(key, (A.cooc.get(key) || 0) + 1);
      }
    }
    const y = date && /^\d{4}/.test(String(date)) ? String(date).slice(0, 4) : null;
    const s = sid != null ? String(sid) : null;
    const net = s ? parentOf.get(s) || null : null; // the studio's parent network
    if (s) {
      tbl(A.studio, s).bump(tids);
      for (const ti of tids) tbl(A.stAcc, s + '|' + ti).bump(tids);
    }
    if (net) {
      tbl(A.studio, net).bump(tids);
      for (const ti of tids) tbl(A.stAcc, net + '|' + ti).bump(tids);
    }
    const dk = directorKey(row[5]);
    if (dk) tbl(A.director, dk).bump(tids);
    if (y) tbl(A.year, y).bump(tids);

    const P = [];
    const pseen = new Set();
    for (const p of pidsRaw || []) { const id = String(p); if (!pseen.has(id)) { pseen.add(id); P.push(id); } }
    for (const p of P) {
      tbl(A.perf, p).bump(tids);
      if (y) {
        let by = A.perfYear.get(p);
        if (!by) { by = new Map(); A.perfYear.set(p, by); }
        tbl(by, y).bump(tids);
      }
      for (const k of staticKeys.get(p) || []) tbl(A.attr, k).bump(tids);
      const pr = perfById.get(p);
      const ab = ageBand(pr && pr.birthdate, date);
      if (ab) tbl(A.attr, 'age:' + ab).bump(tids);
      if (s) tbl(A.ps, p + '|' + s).bump(tids);
      if (net) tbl(A.ps, p + '|' + net).bump(tids);
    }
    if (P.length) {
      const codes = P.map((p) => gcode.get(p) || null);
      const ck = compositionKey(codes);
      if (ck) tbl(A.comp, ck).bump(tids);
      if (ck && codes.every(Boolean)) for (const ti of tids) tbl(A.ccAcc, ck + '|' + ti).bump(tids);
    }
    if (P.length >= 2) {
      const chosen = comboPerformers(P, (id) => perfSceneCount.get(id), maxOrder);
      const n = chosen.length;
      for (let m = 1; m < 1 << n; m++) {
        const members = [];
        for (let b = 0; b < n; b++) if (m & (1 << b)) members.push(chosen[b]);
        if (members.length >= 2) tbl(A.combo, comboKey(members)).bump(tids);
      }
    }
  }
  return A;
}

// ---------------------------------------------------------------------------
// Pass 2: selection. Each table keeps its top-K tags by shrunk log-odds shift
// (a fixed build-time m; the scoring-time m is tuned separately).

function makeSelectors(B, X, A) {
  const { T, base } = X;
  const K = X.K;
  const minCount = B.minCount ?? 2;
  const mSel = B.mSelect ?? 10;
  const minExpected = B.minExpectedNeg ?? 5;
  const capSel = B.negCapSelect ?? 4;
  const prior = (c) => clampP(base[c] / A.N);
  const delta = (count, n, c) => logit(clampP(shrunk(count, n, prior(c), mSel))) - logit(prior(c));

  // Positive shifts, count >= minCount, top-k.
  function select(t, k) {
    const scored = [];
    for (const [c, count] of t.c) {
      if (count < minCount) continue;
      const d = delta(count, t.n, c);
      if (d > 0) scored.push([c, count, d]);
    }
    scored.sort((a, b) => b[2] - a[2] || a[0] - b[0]);
    const top = scored.slice(0, k);
    const flat = [];
    for (const [c, count] of top) flat.push(c, count);
    return { flat, best: top.length ? top[0][2] : 0 };
  }

  // Negative evidence: the tags an evidence key most strongly SUPPRESSES. Only
  // where the expected co-occurrence n * P(c) is large enough that a low count
  // is significant (minExpectedNeg), so absence is information, not sparsity.
  // Ranked by expected impact prior(c) * capped |shift|: a suppression only
  // matters for tags that would otherwise be suggested.
  function selectNeg(t, k, self = -1) {
    const scored = [];
    for (let c = 0; c < T; c++) {
      if (c === self || t.n * prior(c) < minExpected) continue;
      const count = t.c.get(c) || 0;
      const d = delta(count, t.n, c);
      if (d < 0) scored.push([c, count, prior(c) * Math.min(-d, capSel)]);
    }
    scored.sort((a, b) => b[2] - a[2] || a[0] - b[0]);
    const flat = [];
    for (const [c, count] of scored.slice(0, k)) flat.push(c, count);
    return flat;
  }

  // Year bins never generate candidates; they only re-estimate a performer's
  // all-time entries, so keep the counts that matter most (largest first).
  function selectByCount(t, k) {
    const top = [...t.c].sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, k);
    const flat = [];
    for (const [c, count] of top) flat.push(c, count);
    return flat;
  }

  const selectMap = (map, k, minN = 1) => {
    const out = {};
    for (const [key, t] of map) {
      if (t.n < minN) continue;
      const s = select(t, k);
      if (s.flat.length) out[key] = { n: t.n, t: s.flat };
    }
    return out;
  };

  // Keyed tables bounded per key order ("a|b" = order 2), ranked by best shift.
  const selectBounded = (map, k, minN, capOf) => {
    const groups = new Map(); // order -> entries
    for (const [key, t] of map) {
      if (t.n < minN) continue;
      const s = select(t, k);
      if (!s.flat.length) continue;
      const order = key.split('|').length;
      if (!groups.has(order)) groups.set(order, []);
      groups.get(order).push([key, t.n, s.flat, s.best]);
    }
    const out = {};
    const perOrder = {};
    for (const [order, entries] of groups) {
      entries.sort((a, b) => b[3] - a[3]);
      const kept = entries.slice(0, capOf(order));
      for (const [key, n, flat] of kept) out[key] = { n, t: flat };
      perOrder[order] = kept.length;
    }
    return { out, perOrder };
  };

  // Conditioned tables keep separate quotas of positive and negative
  // corrections (top-k each by impact) so a strong negative is never crowded
  // out by other negatives.
  function topSplit(scored, k) {
    scored.sort((a, b) => b[2] - a[2] || a[0] - b[0]);
    const flat = [];
    let pos = 0, neg = 0;
    for (const [c, count, , isNeg] of scored) {
      if (isNeg ? neg >= k : pos >= k) continue;
      if (isNeg) neg++; else pos++;
      flat.push(c, count);
    }
    return flat;
  }

  // Whether a (count, n) observation of c is worth scoring for a conditioned
  // table: a zero count only where enough co-occurrence was expected.
  const informative = (count, n, c) => !(count === 0 && n * prior(c) < minExpected) && !(count > 0 && count < minCount);
  // A candidate row for a conditioned table: [c, count, impact, isNegative].
  const corrRow = (c, count, n, pBase) => {
    const corr = logit(clampP(shrunk(count, n, pBase, mSel))) - logit(pBase);
    if (Math.abs(corr) < MIN_CORR) return null;
    return [c, count, prior(c) * Math.min(Math.abs(corr), capSel), corr < 0];
  };
  const sig = (x) => clampP(1 / (1 + Math.exp(-x)));

  return {
    K, minCount, mSel, prior, delta, select, selectNeg, selectByCount, selectMap, selectBounded, topSplit,
    informative, corrRow, sig,
  };
}

// ---------------------------------------------------------------------------
// Table builders.

// Co-occurrence: per tag, positive list (top-K by shift) and negative list.
function buildCooc(A, X, Sel) {
  const { T, base } = X;
  const adj = new Map(); // a -> Tbl (n = base[a])
  for (const [key, count] of A.cooc) {
    const a = Math.floor(key / T), b = key % T;
    tbl(adj, a).c.set(b, count);
    tbl(adj, b).c.set(a, count);
  }
  const cooc = {};
  const coocNeg = {};
  for (const [a, t] of adj) {
    t.n = base[a];
    const s = Sel.select(t, Sel.K.cooc);
    if (s.flat.length) cooc[a] = s.flat;
    const ng = Sel.selectNeg(t, Sel.K.coocNeg, a);
    if (ng.length) coocNeg[a] = ng;
  }
  return { cooc, coocNeg, adj };
}

function buildStudio(A, Sel) {
  const out = Sel.selectMap(A.studio, Sel.K.studio);
  for (const [s, t] of A.studio) {
    if (!out[s]) continue;
    const ng = Sel.selectNeg(t, Sel.K.studioNeg);
    if (ng.length) out[s].neg = ng;
  }
  return out;
}

function buildDirector(A, B, Sel) {
  const out = Sel.selectMap(A.director, Sel.K.director, B.directorMinScenes ?? 5);
  for (const [d, t] of A.director) {
    if (!out[d]) continue;
    const ng = Sel.selectNeg(t, Sel.K.directorNeg);
    if (ng.length) out[d].neg = ng;
  }
  return out;
}

// Text: n-grams of each scene's title + details (orders 1..textNgramOrder),
// mined Apriori-style one order at a time: an order-k gram is only counted
// where both of its (k-1)-gram halves were kept, and is kept when it occurs in
// >= minTextDf scenes and (k >= 2) in at most textSubRatio x the scenes of its
// rarer half - a gram present in the same scenes as a shorter one carries the
// same evidence. Tables are then seeded with each tag's own name and aliases
// (textAliasSeed pseudo-counts) and bounded by impact. Off unless build.text.
function buildText(raw, B, X, Sel) {
  const out = {};
  if (B.text !== true) return out;
  const order = Math.max(1, B.textNgramOrder ?? 1);
  const minDf = B.minTextDf ?? 20;
  const subRatio = B.textSubRatio ?? 1;
  const seed = B.textAliasSeed ?? 0;

  // Word sequences as small-int ids (a gram key is ids joined by ','), with each
  // scene's tag indices; only tagged scenes with text take part.
  const wordId = new Map();
  const words = [];
  const docs = []; // [Int32Array wordIds, tids]
  for (const row of raw.scenes) {
    if (typeof row[6] !== 'string' || !row[6]) continue;
    const tids = sceneTids(row, X.idx);
    if (!tids.length && X.requireTags) continue;
    const ws = textWords(row[6]);
    if (!ws.length) continue;
    const ids = new Int32Array(ws.length);
    for (let i = 0; i < ws.length; i++) {
      let id = wordId.get(ws[i]);
      if (id == null) { id = words.length; words.push(ws[i]); wordId.set(ws[i], id); }
      ids[i] = id;
    }
    docs.push([ids, tids]);
  }
  if (!docs.length) return out;

  const kept = new Map(); // gram key -> Tbl, every kept order
  // prevKeys[d][i]: key of the kept (k-1)-gram starting at word i of doc d, or null.
  let prevKeys = docs.map(([ids]) => new Array(ids.length).fill(null));
  for (let k = 1; k <= order; k++) {
    const candidate = (ids, pk, i) => (k === 1 ? String(ids[i]) : pk[i] && pk[i + 1] ? pk[i] + ',' + ids[i + k - 1] : null);
    // Pass A: document frequency of every candidate gram.
    const df = new Map();
    for (let d = 0; d < docs.length; d++) {
      const [ids] = docs[d], pk = prevKeys[d];
      const inDoc = new Set();
      for (let i = 0; i + k <= ids.length; i++) { const key = candidate(ids, pk, i); if (key) inDoc.add(key); }
      for (const key of inDoc) df.set(key, (df.get(key) || 0) + 1);
    }
    // Pass B: tables for the grams that pass the floor and the redundancy test.
    const nextKeys = [];
    let any = false;
    for (let d = 0; d < docs.length; d++) {
      const [ids, tids] = docs[d], pk = prevKeys[d];
      const nk = new Array(ids.length).fill(null);
      const inDoc = new Set();
      for (let i = 0; i + k <= ids.length; i++) {
        const key = candidate(ids, pk, i);
        if (!key) continue;
        const n = df.get(key);
        if (n < minDf) continue;
        if (k > 1 && n > subRatio * Math.min(kept.get(pk[i]).n, kept.get(pk[i + 1]).n)) continue;
        nk[i] = key;
        inDoc.add(key);
      }
      for (const key of inDoc) tbl(kept, key).bump(tids);
      if (inDoc.size) any = true;
      nextKeys.push(nk);
    }
    prevKeys = nextKeys;
    if (!any) break;
  }

  // Word-keyed tables, alias seeds, impact-bounded selection.
  const byGram = new Map();
  for (const [key, t] of kept) byGram.set(key.split(',').map((id) => words[id]).join(' '), t);
  const seeded = new Set();
  if (seed > 0) {
    for (const t of X.tagRows) {
      const ci = X.idx.get(String(t.id));
      for (const g of textTokens([t.name, ...(t.aliases || [])].join(' '), order)) {
        const tb = tbl(byGram, g);
        tb.n += seed;
        tb.c.set(ci, (tb.c.get(ci) || 0) + seed);
        seeded.add(g);
      }
    }
  }
  const entries = [];
  for (const [g, t] of byGram) {
    if (t.n < minDf && !seeded.has(g)) continue;
    const s = Sel.select(t, Sel.K.text);
    if (s.flat.length) entries.push([g, t.n, s.flat, s.best]);
  }
  entries.sort((a, b) => b[3] - a[3]);
  for (const [g, n, flat] of entries.slice(0, B.maxTextTokens ?? 6000)) out[g] = { n, t: flat };
  return out;
}

// Performers: all-time list, year bins (by count), static attribute keys, birthdate.
function buildPerformers(A, B, X, Sel) {
  const perf = {};
  const perfNames = {};
  for (const [p, t] of A.perf) {
    if (t.n < (B.perfMinScenes ?? 1)) continue;
    const entry = { n: t.n };
    const s = Sel.select(t, Sel.K.perf);
    if (s.flat.length) entry.t = s.flat;
    const by = A.perfYear.get(p);
    if (by) {
      const yo = {};
      for (const [y, yt] of by) {
        if (yt.n < (B.perfYearMinScenes ?? 2)) continue;
        const ys = Sel.selectByCount(yt, Sel.K.perfYear);
        if (ys.length) yo[y] = [yt.n, ...ys];
      }
      if (Object.keys(yo).length) entry.y = yo;
    }
    const a = X.staticKeys.get(p) || [];
    if (a.length) entry.a = a;
    const pr = X.perfById.get(p);
    if (pr && pr.birthdate) entry.b = String(pr.birthdate).slice(0, 10);
    perf[p] = entry;
    perfNames[p] = (pr && pr.name) || p;
  }
  return { perf, perfNames };
}

// Composition-conditioned co-occurrence: for (cast composition K, tag t) the
// tags whose rate given (t, K) differs most from their rate given t alone.
// Stored as counts; the scorer recomputes the correction against the plain shift.
function buildCondComp(A, B, X, Sel, adj) {
  const { T, base } = X;
  const minCompN = B.minCompN ?? 500;
  const minPairN = B.minTagCompN ?? 20;
  const cc = {};
  const perComp = {};
  for (const [key, t] of A.ccAcc) {
    const [ck, tiS] = key.split('|');
    const ti = Number(tiS);
    const compT = A.comp.get(ck);
    if (!compT || compT.n < minCompN || t.n < minPairN) continue;
    const plain = adj.get(ti);
    if (!plain) continue;
    const scored = [];
    for (let c = 0; c < T; c++) {
      if (c === ti) continue;
      const countK = t.c.get(c) || 0;
      if (!Sel.informative(countK, t.n, c)) continue;
      const pPlain = clampP(shrunk(plain.c.get(c) || 0, base[ti], Sel.prior(c), Sel.mSel));
      const row = Sel.corrRow(c, countK, t.n, pPlain);
      if (row) scored.push(row);
    }
    if (!scored.length) continue;
    if (!cc[ck]) cc[ck] = {};
    cc[ck][ti] = { n: t.n, t: Sel.topSplit(scored, Sel.K.tagComp) };
    perComp[ck] = (perComp[ck] || 0) + 1;
  }
  return { cc, perComp };
}

// Tag pairs: for well-supported pairs (a, b) on a scene, the tags whose rate
// given both differs from what the two single-tag shifts predict. A second
// pass over scenes restricted to qualifying pairs keeps memory sane.
function buildTagPairs(raw, A, B, X, Sel, shiftOf) {
  const { T, idx } = X;
  const minPairN = B.minTagPairN ?? 30;
  const qualifying = new Set();
  for (const [key, count] of A.cooc) if (count >= minPairN) qualifying.add(key);
  const acc = new Map(); // a*T+b -> Tbl
  if (qualifying.size) {
    for (const row of raw.scenes) {
      const tids = sceneTids(row, idx);
      if (tids.length < 2) continue;
      for (let i = 0; i < tids.length; i++) {
        for (let j = i + 1; j < tids.length; j++) {
          const key = tids[i] * T + tids[j];
          if (qualifying.has(key)) tbl(acc, key).bump(tids);
        }
      }
    }
  }
  const entries = [];
  for (const [key, t] of acc) {
    const a = Math.floor(key / T), b = key % T;
    const scored = [];
    for (let c = 0; c < T; c++) {
      if (c === a || c === b) continue;
      const countP = t.c.get(c) || 0;
      if (!Sel.informative(countP, t.n, c)) continue;
      const pNb = Sel.sig(logit(Sel.prior(c)) + shiftOf(a, c) + shiftOf(b, c));
      const row = Sel.corrRow(c, countP, t.n, pNb);
      if (row) scored.push(row);
    }
    if (!scored.length) continue;
    entries.push([a + '|' + b, t.n, Sel.topSplit(scored, Sel.K.tagPair), Math.max(...scored.map((x) => x[2]))]);
  }
  entries.sort((x, y) => y[3] - x[3]);
  const tp = {};
  let count = 0;
  for (const [key, n, flat] of entries.slice(0, B.maxTagPairTables ?? 20000)) { tp[key] = { n, t: flat }; count++; }
  return { tp, count };
}

// Tag triples (order 3): corrections on top of the three single-tag shifts AND
// the three stored pair corrections. Pruned to triples whose three pairs all
// qualify (a supported triple implies that). Off unless tagComboMaxOrder >= 3.
function buildTagTriples(raw, A, B, X, Sel, shiftOf, tp) {
  const tt = {};
  if ((B.tagComboMaxOrder ?? 3) < 3) return { tt, count: 0 };
  const { T, idx } = X;
  const minN = B.minTagTripleN ?? 30;
  const qual = new Set();
  for (const [key, count] of A.cooc) if (count >= (B.minTagPairN ?? 30)) qual.add(key);
  const tkey = (a, b, c) => (a * T + b) * T + c; // a<b<c, < 2^53 for T < 200k
  const scenesTids = [];
  const tcount = new Map();
  for (const row of raw.scenes) {
    const tids = sceneTids(row, idx);
    if (tids.length < 3) continue;
    scenesTids.push(tids);
    for (let i = 0; i < tids.length; i++) {
      for (let j = i + 1; j < tids.length; j++) {
        if (!qual.has(tids[i] * T + tids[j])) continue;
        for (let k = j + 1; k < tids.length; k++) {
          if (!qual.has(tids[i] * T + tids[k]) || !qual.has(tids[j] * T + tids[k])) continue;
          const key = tkey(tids[i], tids[j], tids[k]);
          tcount.set(key, (tcount.get(key) || 0) + 1);
        }
      }
    }
  }
  const qualT = new Set();
  for (const [k, n] of tcount) if (n >= minN) qualT.add(k);
  const acc = new Map();
  if (qualT.size) {
    for (const tids of scenesTids) {
      for (let i = 0; i < tids.length; i++) {
        for (let j = i + 1; j < tids.length; j++) {
          for (let k = j + 1; k < tids.length; k++) {
            const key = tkey(tids[i], tids[j], tids[k]);
            if (qualT.has(key)) tbl(acc, key).bump(tids);
          }
        }
      }
    }
  }
  // Stored pair correction for c (what the scorer will apply), raw and uncapped.
  const pairCorr = (a, b, c) => {
    const tb = tp[a + '|' + b];
    if (!tb) return 0;
    for (let i = 0; i < tb.t.length; i += 2) {
      if (tb.t[i] !== c) continue;
      const pNb = Sel.sig(logit(Sel.prior(c)) + shiftOf(a, c) + shiftOf(b, c));
      return logit(clampP(shrunk(tb.t[i + 1], tb.n, pNb, Sel.mSel))) - logit(pNb);
    }
    return 0;
  };
  const entries = [];
  for (const [key, t] of acc) {
    const c3 = key % T, rest = (key - c3) / T, b3 = rest % T, a3 = (rest - b3) / T;
    const scored = [];
    for (let c = 0; c < T; c++) {
      if (c === a3 || c === b3 || c === c3) continue;
      const countT = t.c.get(c) || 0;
      if (!Sel.informative(countT, t.n, c)) continue;
      const baseLogit = logit(Sel.prior(c)) + shiftOf(a3, c) + shiftOf(b3, c) + shiftOf(c3, c)
        + pairCorr(a3, b3, c) + pairCorr(a3, c3, c) + pairCorr(b3, c3, c);
      const row = Sel.corrRow(c, countT, t.n, Sel.sig(baseLogit));
      if (row) scored.push(row);
    }
    if (!scored.length) continue;
    const best = Math.max(...scored.map((x) => x[2]));
    entries.push([a3 + '|' + b3 + '|' + c3, t.n, Sel.topSplit(scored, Sel.K.tagTriple), best]);
  }
  entries.sort((x, y) => y[3] - x[3]);
  let count = 0;
  for (const [key, n, flat] of entries.slice(0, B.maxTagTripleTables ?? 6000)) { tt[key] = { n, t: flat }; count++; }
  return { tt, count };
}

// Studio x tag: same construction as the cast-conditioned table, conditioning
// on the studio; the correction is measured against studio shift + tag shift.
function buildStudioTag(A, B, X, Sel, adj) {
  const { T, base } = X;
  const minStudioN = B.minStudioTagStudioN ?? 100;
  const minPairN = B.minStudioTagN ?? 20;
  const entries = [];
  for (const [key, t] of A.stAcc) {
    const [s, tiS] = key.split('|');
    const ti = Number(tiS);
    const sT = A.studio.get(s);
    if (!sT || sT.n < minStudioN || t.n < minPairN) continue;
    const plain = adj.get(ti);
    if (!plain) continue;
    const scored = [];
    for (let c = 0; c < T; c++) {
      if (c === ti) continue;
      const countST = t.c.get(c) || 0;
      if (!Sel.informative(countST, t.n, c)) continue;
      const lpc = logit(Sel.prior(c));
      const dS = logit(clampP(shrunk(sT.c.get(c) || 0, sT.n, Sel.prior(c), Sel.mSel))) - lpc;
      const dT = logit(clampP(shrunk(plain.c.get(c) || 0, base[ti], Sel.prior(c), Sel.mSel))) - lpc;
      const row = Sel.corrRow(c, countST, t.n, Sel.sig(lpc + dS + dT));
      if (row) scored.push(row);
    }
    if (!scored.length) continue;
    entries.push([s, ti, t.n, Sel.topSplit(scored, Sel.K.studioTag), Math.max(...scored.map((x) => x[2]))]);
  }
  entries.sort((a, b) => b[4] - a[4]);
  const st = {};
  let count = 0;
  for (const [s, ti, n, flat] of entries.slice(0, B.maxStudioTagTables ?? 20000)) {
    if (!st[s]) st[s] = {};
    st[s][ti] = { n, t: flat };
    count++;
  }
  return { st, count };
}

function buildHierarchy(X) {
  const hier = {};
  const dense = (x) => X.idx.get(String(typeof x === 'object' ? x.id : x));
  for (const t of X.tagRows) {
    const ci = X.idx.get(String(t.id));
    const p = (t.parents || []).map(dense).filter((x) => x != null);
    const c = (t.children || []).map(dense).filter((x) => x != null);
    if (p.length || c.length) hier[ci] = { p, c };
  }
  return hier;
}

// ---------------------------------------------------------------------------

function buildArtifacts(raw, config) {
  const B = config.build || {};
  const K = Object.assign({}, DEFAULT_TOPK, B.topK || {});
  const comboCaps = Object.assign({}, DEFAULT_COMBO_CAPS, B.comboCaps || {});

  // Build context: dense tag index, performer metadata, studio hierarchy.
  const tagRows = [...raw.tags].sort((a, b) => Number(a.id) - Number(b.id));
  const idx = new Map();
  tagRows.forEach((t, i) => idx.set(String(t.id), i));
  const X = {
    K, tagRows, idx, T: tagRows.length, base: new Array(tagRows.length).fill(0),
    perfById: new Map(), staticKeys: new Map(), gcode: new Map(), parentOf: new Map(),
    requireTags: B.requireTags !== false,
  };
  for (const p of raw.performers) {
    const id = String(p.id);
    X.perfById.set(id, p);
    X.staticKeys.set(id, performerAttrKeys(p, idx)); // static attributes; age is per scene
    X.gcode.set(id, GENDER_CODE[p.gender] || null);
  }
  // A sub-studio's scenes also count toward its parent network, so the network
  // gets its own tables and the scorer can shrink a small sub-studio toward it.
  for (const s of raw.studios || []) {
    if (s.parent && String(s.parent) !== String(s.id)) X.parentOf.set(String(s.id), String(s.parent));
  }

  const A = accumulate(raw, B, X);
  const Sel = makeSelectors(B, X, A);

  const { cooc, coocNeg, adj } = buildCooc(A, X, Sel);
  const studio = buildStudio(A, Sel);
  const text = buildText(raw, B, X, Sel);
  const director = buildDirector(A, B, Sel);
  const { perf, perfNames } = buildPerformers(A, B, X, Sel);
  const { cc, perComp } = buildCondComp(A, B, X, Sel, adj);
  // Raw single-tag shift used as the base of the pair / triple corrections.
  const shiftOf = (t, c) => {
    const count = (adj.get(t) || { c: new Map() }).c.get(c) || 0;
    return logit(clampP(shrunk(count, X.base[t], Sel.prior(c), Sel.mSel))) - logit(Sel.prior(c));
  };
  const pairs = buildTagPairs(raw, A, B, X, Sel, shiftOf);
  const triples = buildTagTriples(raw, A, B, X, Sel, shiftOf, pairs.tp);
  const studioTag = buildStudioTag(A, B, X, Sel, adj);
  const hier = buildHierarchy(X);
  const combos = Sel.selectBounded(A.combo, K.combo, B.comboMinScenes ?? 3, (order) => comboCaps[order] ?? 500);
  const pss = Sel.selectBounded(A.ps, K.perfStudio, B.perfStudioMinScenes ?? 3, () => B.maxPerfStudios ?? 10000);

  const model = {
    v: 3,
    N: A.N,
    tags: tagRows.map((t) => String(t.id)),
    names: tagRows.map((t) => t.name),
    base: X.base,
    cooc,
    coocNeg,
    studio,
    director,
    text,
    perf,
    attr: Sel.selectMap(A.attr, K.attr),
    comp: Sel.selectMap(A.comp, K.comp),
    year: Sel.selectMap(A.year, K.year),
    combo: combos.out,
    comboMaxOrder: B.comboMaxOrder ?? 5,
    textOrder: B.text === true ? Math.max(1, B.textNgramOrder ?? 1) : 0,
    perfYearK: K.perfYear,
    ps: pss.out,
    hier,
    cc,
    st: studioTag.st,
    tp: pairs.tp,
    tt: triples.tt,
    studioK: K.studio,
    studioParent: Object.fromEntries([...X.parentOf].filter(([s]) => A.studio.has(s))),
    perfNames,
    studioNames: raw.studioNames || {},
  };
  const summary = {
    scenesTagged: A.N,
    scenesTotal: raw.scenes.length,
    tags: X.T,
    performers: Object.keys(perf).length,
    studios: Object.keys(model.studio).length,
    subStudios: Object.keys(model.studioParent).length,
    directors: Object.keys(director).length,
    textTokens: Object.keys(text).length,
    textOrder: model.textOrder,
    attrKeys: Object.keys(model.attr).length,
    compositions: Object.keys(model.comp).length,
    years: Object.keys(model.year).length,
    combosByOrder: combos.perOrder,
    perfStudios: Object.keys(model.ps).length,
    compCoocTables: perComp,
    studioTagTables: studioTag.count,
    tagPairTables: pairs.count,
    tagTripleTables: triples.count,
  };
  return { model, summary };
}

// Library pull, shared by Node (build/index.mjs) and the browser (the plugin
// builds its own model in a Web Worker). Pure: takes a `query(gql)` function
// that returns the GraphQL `data` object, and issues QUERIES ONLY.
//
// pullLibrary(query, { perPage, pageDelayMs, text }, onProgress) -> raw
//   raw = { pulledAt, tags:[{id,name,aliases,parents,children}],
//           performers:[{id,name,gender,birthdate,hair_color,ethnicity,tags}],
//           studios:[{id,name,parent}], studioNames:{sid:name},
//           scenes:[[id, date, studioId, [performerIds], [tagIds], director|null, text]] }
//   text = "title details" when opts.text is set (the indexer tokenises it), else ''.
// fingerprint(query) -> { sceneCount, tagCount, performerCount, latestUpdatedAt }

const pullSleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Sorted by id so pagination is stable across pages (page is 1-based). Scene
// text (title, details) is only requested when text evidence is enabled: it is
// ~20 MB of description for an 88k-scene library.
const filter = (page, perPage) => `filter:{page:${page}, per_page:${perPage}, sort:"id", direction:DESC}`;
const SCENE_QUERY = (page, perPage, withText = false) =>
  `{ findScenes(${filter(page, perPage)}){ count scenes { id date director${withText ? ' title details' : ''}`
  + ' studio{id name} tags{id} performers{id} } } }';
const PERFORMER_QUERY = (page, perPage) =>
  `{ findPerformers(${filter(page, perPage)}){ count performers { id name gender birthdate hair_color ethnicity tags{id} } } }`;
const TAG_QUERY = (page, perPage) =>
  `{ findTags(${filter(page, perPage)}){ count tags { id name aliases parents{id} children{id} } } }`;
const STUDIO_QUERY = (page, perPage) =>
  `{ findStudios(${filter(page, perPage)}){ count studios { id name parent_studio { id } } } }`;

async function* paginate(query, buildQuery, pick, perPage, onProgress, delayMs = 0) {
  let page = 1;
  let total = null;
  for (;;) {
    const data = await query(buildQuery(page, perPage));
    const { count, rows } = pick(data);
    if (total === null) total = count ?? rows.length;
    if (rows.length === 0) break;
    yield rows;
    if (onProgress) onProgress(Math.min(page * perPage, total), total);
    if (rows.length < perPage || page * perPage >= total) break;
    page++;
    if (delayMs > 0) await pullSleep(delayMs);
  }
}

// Cheap change detector: 4 small queries.
async function fingerprint(query) {
  const sceneCount = (await query('{ findScenes(filter:{page:1, per_page:1}){ count } }')).findScenes.count;
  const tagCount = (await query('{ findTags(filter:{page:1, per_page:1}){ count } }')).findTags.count;
  const performerCount = (await query('{ findPerformers(filter:{page:1, per_page:1}){ count } }')).findPerformers.count;
  let latestUpdatedAt = null;
  try {
    const d = await query('{ findScenes(filter:{page:1, per_page:1, sort:"updated_at", direction:DESC}){ scenes { updated_at } } }');
    const sc = d.findScenes.scenes && d.findScenes.scenes[0];
    if (sc) latestUpdatedAt = sc.updated_at;
  } catch { /* older schema: counts only */ }
  return { sceneCount, tagCount, performerCount, latestUpdatedAt };
}
const sameFingerprint = (a, b) => !!a && !!b
  && a.sceneCount === b.sceneCount && a.tagCount === b.tagCount && a.performerCount === b.performerCount
  && (!b.latestUpdatedAt || a.latestUpdatedAt === b.latestUpdatedAt);

const str = (x) => String(x.id);

async function pullLibrary(query, opts, onProgress) {
  const perPage = (opts && opts.perPage) || 1000;
  const delay = (opts && opts.pageDelayMs) || 0;
  const withText = !!(opts && opts.text);
  const prog = (label) => (done, total) => { if (onProgress) onProgress(label, done, total); };
  const pages = (buildQuery, pick, label) => paginate(query, buildQuery, pick, perPage, prog(label), delay);

  const tags = [];
  for await (const rows of pages(TAG_QUERY, (d) => ({ count: d.findTags.count, rows: d.findTags.tags }), 'tags')) {
    for (const t of rows) {
      tags.push({
        id: str(t), name: t.name, aliases: t.aliases || [],
        parents: (t.parents || []).map(str), children: (t.children || []).map(str),
      });
    }
  }
  const studios = []; // { id, name, parent } - parent = the network a sub-studio belongs to
  for await (const rows of pages(STUDIO_QUERY, (d) => ({ count: d.findStudios.count, rows: d.findStudios.studios }), 'studios')) {
    for (const s of rows) studios.push({ id: str(s), name: s.name, parent: s.parent_studio && s.parent_studio.id != null ? str(s.parent_studio) : null });
  }
  const performers = [];
  for await (const rows of pages(PERFORMER_QUERY, (d) => ({ count: d.findPerformers.count, rows: d.findPerformers.performers }), 'performers')) {
    for (const p of rows) {
      performers.push({
        id: str(p), name: p.name, gender: p.gender || null, birthdate: p.birthdate || null,
        hair_color: p.hair_color || null, ethnicity: p.ethnicity || null, tags: (p.tags || []).map(str),
      });
    }
  }

  const scenes = [];
  const studioNames = {};
  const seen = new Set();
  const sceneText = (sc) => `${sc.title || ''} ${sc.details || ''}`.trim();
  const sceneQuery = (p, n) => SCENE_QUERY(p, n, withText);
  for await (const rows of pages(sceneQuery, (d) => ({ count: d.findScenes.count, rows: d.findScenes.scenes }), 'scenes')) {
    for (const sc of rows) {
      if (seen.has(sc.id)) continue; // defensive: pagination repeats
      seen.add(sc.id);
      const sid = sc.studio && sc.studio.id != null ? str(sc.studio) : null;
      if (sid) studioNames[sid] = sc.studio.name;
      scenes.push([
        str(sc), sc.date || null, sid, (sc.performers || []).map(str), (sc.tags || []).map(str),
        sc.director ? String(sc.director) : null, withText ? sceneText(sc) : '',
      ]);
    }
  }
  for (const s of studios) if (!studioNames[s.id]) studioNames[s.id] = s.name; // networks with no scenes of their own
  return { pulledAt: new Date().toISOString(), tags, performers, studios, studioNames, scenes };
}


if (typeof window === 'undefined' && typeof self !== 'undefined') {
// Web Worker branch of the bundle: the plugin script is loaded a second time
// as a Worker (from a blob: URL of its own source, which is what Stash's CSP
// allows), and this code runs the read-only pull + model build off the main
// thread. Inlined into the bundle after recommend/indexer/pull, so
// buildArtifacts, pullLibrary and fingerprint are in scope. Messages:
//   in : { cmd: 'build', config }
//   out: { type: 'progress', label, done, total }
//        { type: 'done', model, meta } | { type: 'error', message }

self.onmessage = async (e) => {
  const msg = e.data || {};
  if (msg.cmd !== 'build') return;
  const origin = self.location && self.location.origin ? self.location.origin : '';
  const endpoint = origin + '/graphql';
  const query = async (gql) => {
    const res = await fetch(endpoint, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, credentials: 'same-origin',
      body: JSON.stringify({ query: gql }),
    });
    if (!res.ok) throw new Error('HTTP ' + res.status + ' from ' + endpoint);
    const json = await res.json();
    if (json.errors && json.errors.length) throw new Error(json.errors.map((x) => x.message).join('; '));
    return json.data;
  };
  try {
    const cfg = msg.config;
    const fp = await fingerprint(query);
    const opts = { perPage: cfg.perPage || 1000, pageDelayMs: cfg.pageDelayMs || 0, text: !!(cfg.build && cfg.build.text) };
    const progress = (label, done, total) => self.postMessage({ type: 'progress', label, done, total });
    const raw = await pullLibrary(query, opts, progress);
    self.postMessage({ type: 'progress', label: 'building model', done: 0, total: 1 });
    const { model, summary } = buildArtifacts(raw, cfg);
    const meta = { builtAt: new Date().toISOString(), pulledAt: raw.pulledAt, fingerprint: fp, summary, pluginVersion: cfg.version || '' };
    self.postMessage({ type: 'done', model, meta });
  } catch (err) {
    self.postMessage({ type: 'error', message: String((err && err.message) || err) });
  }
};

  return;
}
if (window.__TAGREC_LOADED__) return;
window.__TAGREC_LOADED__ = true;

// Browser-side persistence for the built model: a tiny IndexedDB key-value
// store (per browser profile). Inlined into the bundle. Every call tolerates
// a missing or blocked IndexedDB (private windows): reads return undefined,
// writes are no-ops, and the plugin then simply rebuilds on each load.

const TAGREC_DB = 'tagrec';
const TAGREC_STORE = 'kv';

function tagrecOpenDb() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') return resolve(null);
    try {
      const req = indexedDB.open(TAGREC_DB, 1);
      req.onupgradeneeded = () => { req.result.createObjectStore(TAGREC_STORE); };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
      req.onblocked = () => resolve(null);
    } catch (e) { reject(e); }
  });
}

async function kvGet(key) {
  try {
    const db = await tagrecOpenDb();
    if (!db) return undefined;
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(TAGREC_STORE, 'readonly');
      const req = tx.objectStore(TAGREC_STORE).get(key);
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
      tx.oncomplete = () => db.close();
    });
  } catch { return undefined; }
}

async function kvSet(key, value) {
  try {
    const db = await tagrecOpenDb();
    if (!db) return false;
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(TAGREC_STORE, 'readwrite');
      tx.objectStore(TAGREC_STORE).put(value, key);
      tx.oncomplete = () => { db.close(); resolve(true); };
      tx.onerror = () => reject(tx.error);
    });
  } catch { return false; }
}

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
// The floating toggle button was removed; this only cleans up any stale node
// (e.g. from a page loaded before the update) so call sites can stay as-is.
function updateToggle(sceneId, fieldFound) {
  const btn = document.getElementById(TAGREC_TOGGLE_ID);
  if (btn) btn.remove();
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

})();
