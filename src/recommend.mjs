// Pure, dependency-free scoring core. Shared by Node (eval, check, server) and
// the browser bundle (inlined verbatim with the `export` keywords stripped).
//
// recommend(ctx, model, config) -> [{ tagId, name, p, score, reasons[] }]
//   ctx = { tags:[id], performers:[id], studio:id|null, date?, title?, details?,
//           performerInfo?: { [id]: { name, gender, birthdate, hair_color, ethnicity, tags:[id] } } }
//         performerInfo is optional live data (from findScene); when absent the
//         attributes stored in the model at build time are used.
//   model = count tables from src/indexer.mjs (see there for the layout)
//   config = the `scoring` block of config.json (or the whole config)
//
// METHOD - naive Bayes in log-odds space with hierarchical shrinkage.
//
//   logit P(c | scene) ~= logit P(c) + sum_e  w_e * D_e(c)
//
//   D_e(c) = logit P^(c | e) - logit P(c)     the log-odds shift evidence e gives tag c
//   P^(c | e) = (count(c,e) + m * p0) / (n(e) + m)
//            Beta-posterior mean of the conditional: count(c,e) scenes with both
//            out of n(e) scenes with e, shrunk toward p0 with m pseudo-scenes.
//            Sparse evidence (n small) collapses to p0 instead of exploding.
//
// Evidence and what each shrinks toward (p0):
//   tag co-occurrence   P^(c | t)             -> global prior
//   studio              P^(c | s)             -> global prior
//   cast composition    P^(c | genders)       -> global prior   e.g. "F,F", "F,TF"
//   year                P^(c | year)          -> global prior   taxonomy / library drift
//   performer attribute P^(c | hair=red ...)  -> global prior   per performer on the scene
//   performer           P^(c | p)             -> the attribute prediction for p
//   performer @ date    P^(c | p, ~year)      -> the performer's all-time estimate
//                       (kernel-weighted year bins, w(y) = 2^(-|Y-y|/halfLife))
//   performer combos    P^(c | p1..pk), k=2..5 -> what the members and every
//                       smaller sub-combination already predict
//   performer x studio  P^(c | p,s)           -> what p and s already predict
// The last four are corrections on top of their parents, so evidence is not
// double-counted and a joint table only contributes what the joint data adds.
//
// Weights w_e (config.weights) dampen the independence assumption; they are
// tuned by eval.mjs against held-out tags, not set by hand. Output p is
// sigmoid(logit) - an (over-confident but monotone) probability that the tag
// belongs on the scene, which is what the UI's confidence tiers are cut on.

export const GENDER_CODE = { FEMALE: 'F', MALE: 'M', TRANSGENDER_FEMALE: 'TF', TRANSGENDER_MALE: 'TM', INTERSEX: 'I', NON_BINARY: 'NB' };
const CODE_WORD = { F: 'female', M: 'male', TF: 'trans', TM: 'trans male', I: 'intersex', NB: 'non-binary', '?': 'unknown-gender' };
const TIMES = '×';

export function logit(p) { return Math.log(p / (1 - p)); }
export function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
export function clampP(p) { return Math.min(1 - 1e-6, Math.max(1e-6, p)); }
export function shrunk(count, n, p0, m) { return (count + m * p0) / (n + m); }
export function comboKey(ids) { return ids.map(String).sort((a, b) => Number(a) - Number(b)).join('|'); }
const round3 = (x) => Math.round(x * 1000) / 1000;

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
  const h = normAttr(info.hair_color); if (h) keys.push('hair:' + h);
  const e = normAttr(info.ethnicity); if (e) keys.push('eth:' + e);
  for (const t of info.tags || []) {
    const ci = tagIndex.get(String(typeof t === 'object' ? t.id : t));
    if (ci != null) keys.push('ptag:' + ci);
  }
  return keys;
}

// Text tokens of a scene's title + details: lower-cased alphabetic unigrams of
// 3+ chars, stop-words removed, unique, capped. Used at pull time (tables) and
// at scoring time (the form's text), so both sides tokenise identically.
const STOPWORDS = new Set(('a about above after again against all also am an and any are as at be because been before being below between both but by can could did do does doing down during each few for from further had has have having he her here hers herself him himself his how i if in into is it its itself just let me more most my myself no nor not now of off on once only or other our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they this those through to too under until up very was we were what when where which while who whom why will with would you your yours yourself yourselves ' +
  'scene video watch watching get gets getting one two like really get big new full see').split(' '));
export function textTokens(s, cap = 400) {
  const out = new Set();
  if (!s) return [];
  for (const w of String(s).toLowerCase().match(/[a-z][a-z']{2,}/g) || []) {
    const t = w.replace(/'/g, '');
    if (t.length < 3 || STOPWORDS.has(t)) continue;
    out.add(t);
    if (out.size >= cap) break;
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
const fmtLift = (x) => (x >= 10 ? String(Math.round(x)) : (Math.round(x * 10) / 10).toFixed(1));

// stash tag id -> dense index (cached on the model object).
export function tagIndexOf(model) {
  if (!model._idx) {
    const m = new Map();
    model.tags.forEach((id, i) => m.set(String(id), i));
    model._idx = m;
  }
  return model._idx;
}
// Flat tables are [c0, n0, c1, n1, ...]; year bins are [nYear, c0, n0, ...].
function flatGet(flat, ci, start) {
  for (let i = start; i < flat.length; i += 2) if (flat[i] === ci) return flat[i + 1];
  return 0;
}
function popcount(m) { let c = 0; while (m) { c += m & 1; m >>= 1; } return c; }

export function recommend(ctx, model, config) {
  const S = config.scoring || config;
  const W = S.weights || {};
  const w = (k) => (W[k] == null ? 1 : W[k]);
  const idx = tagIndexOf(model);
  const N = model.N;
  const base = model.base;
  const prior = (c) => clampP(base[c] / N);
  const lp = (c) => logit(prior(c));
  const deltaOf = (count, n, c, m) => logit(clampP(shrunk(count, n, prior(c), m))) - lp(c);

  const existing = new Set();
  for (const t of ctx.tags || []) { const ci = idx.get(String(t)); if (ci != null) existing.add(ci); }
  const performers = (ctx.performers || []).map(String);
  const studio = ctx.studio != null && ctx.studio !== '' ? String(ctx.studio) : null;
  const date = ctx.date ? String(ctx.date) : null;
  const year = date && /^\d{4}/.test(date) ? Number(date.slice(0, 4)) : null;

  const cand = new Map(); // ci -> { d: sum of weighted deltas, r: [[delta, label], ...] }
  const add = (c, delta, label) => {
    if (!delta || existing.has(c)) return;
    let x = cand.get(c);
    if (!x) { x = { d: 0, r: [] }; cand.set(c, x); }
    x.d += delta;
    if (label) x.r.push([delta, label]);
  };

  // --- tag co-occurrence ---------------------------------------------------
  const wTag = w('tag');
  if (wTag) for (const t of existing) {
    const flat = model.cooc[t]; if (!flat) continue;
    const n = base[t]; const tName = model.names[t];
    for (let i = 0; i < flat.length; i += 2) {
      const c = flat[i]; if (existing.has(c)) continue;
      const d = deltaOf(flat[i + 1], n, c, S.mTag);
      if (d > 0) add(c, wTag * d, `with "${tName}"`);
    }
  }

  // Negative evidence: tags an existing tag strongly suppresses (e.g. a
  // threesome tag vs a lesbian tag). Capped so one table cannot veto outright.
  const negCap = S.negCap || 4;
  const wTagNeg = w('tagNeg');
  if (wTagNeg && model.coocNeg) for (const t of existing) {
    const flat = model.coocNeg[t]; if (!flat) continue;
    const n = base[t];
    for (let i = 0; i < flat.length; i += 2) {
      const c = flat[i]; if (existing.has(c)) continue;
      const d = deltaOf(flat[i + 1], n, c, S.mTag);
      if (d < 0) add(c, wTagNeg * Math.max(d, -negCap), `rarely with "${model.names[t]}"`);
    }
  }

  // --- studio, hierarchical -------------------------------------------------
  // A sub-studio's conditional shrinks toward its parent network's conditional
  // (which shrinks toward the global prior), so a 3-scene sub-studio inherits
  // the network profile and a large one is governed by its own counts.
  const studioDelta = new Map(); // unweighted (negatives capped), reused by the performer x studio correction
  const wStudio = w('studio');
  const wStudioNeg = w('studioNeg');
  const studioK = model.studioK || 40;
  const sTb = studio ? model.studio[studio] : null;
  // The network only fills in for a sub-studio whose own positive list is
  // complete (small studio): a large sub-studio's unknown (truncated) counts
  // must not be overridden by the network's, negatives included.
  const parentId = studio && S.studioParent !== false && model.studioParent ? model.studioParent[studio] || null : null;
  const network = parentId && (!sTb || sTb.t.length / 2 < studioK) ? parentId : null;
  const nTb = network ? model.studio[network] : null;
  // count of c in a table: from its positive or negative list; 0 when the positive
  // list is complete (not truncated); otherwise unknown (null).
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
  const rawStudioShift = (c) => (sTb || nTb ? logit(studioEstimate(c)) - lp(c) : 0);
  if (studio && (wStudio || wStudioNeg) && (sTb || nTb)) {
    const sName = (model.studioNames && model.studioNames[studio]) || studio;
    const nName = network ? (model.studioNames && model.studioNames[network]) || network : '';
    const cands = new Set();
    for (const tb of [sTb, nTb]) if (tb) { for (let i = 0; i < tb.t.length; i += 2) cands.add(tb.t[i]); if (tb.neg) for (let i = 0; i < tb.neg.length; i += 2) cands.add(tb.neg[i]); }
    for (const c of cands) {
      if (existing.has(c)) continue;
      const d = rawStudioShift(c);
      const own = sTb && tableCount(sTb, c) > 0;
      if (d > 0 && wStudio) { studioDelta.set(c, d); add(c, wStudio * d, own ? `studio "${sName}"` : `network "${nName}"`); }
      else if (d < 0 && wStudioNeg) { const dc = Math.max(d, -negCap); studioDelta.set(c, dc); add(c, wStudioNeg * dc, own || !nTb ? `rare at studio "${sName}"` : `rare at network "${nName}"`); }
    }
  }

  // --- director: a level under the studio. P^(c | director) shrinks toward the
  // studio estimate (directors mostly work within one studio), applied as a
  // correction beyond the studio shift so the two are not double-counted.
  const wDirector = w('director');
  const dirKey = directorKey(ctx.director);
  if (wDirector && dirKey && model.director && Object.prototype.hasOwnProperty.call(model.director, dirKey) && model.director[dirKey].t) {
    const tb = model.director[dirKey];
    const cands = [];
    for (let i = 0; i < tb.t.length; i += 2) cands.push([tb.t[i], tb.t[i + 1]]);
    if (tb.neg) for (let i = 0; i < tb.neg.length; i += 2) cands.push([tb.neg[i], tb.neg[i + 1]]);
    // S.directorBase: 'studio' (default) measures the director against the
    // scene's studio estimate; 'prior' treats the director as independent
    // evidence against the global prior.
    const againstPrior = S.directorBase === 'prior';
    for (const [c, count] of cands) {
      if (existing.has(c)) continue;
      const basep = lp(c) + (againstPrior ? 0 : rawStudioShift(c));
      let d = logit(clampP(shrunk(count, tb.n, sigmoid(basep), S.mDirector))) - basep;
      if (d < 0) d = Math.max(d, -negCap);
      add(c, wDirector * d, `${d > 0 ? 'director' : 'rare for director'} "${ctx.director}"`);
    }
  }

  // --- performers: attributes first, then the performer's own history as a correction
  const perfInfo = (p) => {
    const live = ctx.performerInfo && ctx.performerInfo[p];
    const mp = model.perf[p];
    const info = { name: (live && live.name) || (model.perfNames && model.perfNames[p]) || p, keys: [], gcode: null, birthdate: null };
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
  };
  const infos = performers.map(perfInfo);
  const perfContrib = []; // per performer: Map c -> weighted contribution (attributes + correction)
  const wAttr = w('attr'); const wPerf = w('performer');
  const lookback = S.maxLookbackYears || 12;
  const binK = model.perfYearK || 8;
  for (let pi = 0; pi < performers.length; pi++) {
    const p = performers[pi]; const info = infos[pi];
    const keys = info.keys.slice();
    const ab = ageBand(info.birthdate, date); if (ab) keys.push('age:' + ab);
    // A performer's attributes describe one person, not independent evidence:
    // aggregate their shifts per candidate (S.attrAgg: sum | mean | max).
    const attrAcc = new Map(); // c -> { s, n, mx, label }
    if (wAttr) for (const k of keys) {
      const tb = model.attr[k]; if (!tb) continue;
      for (let i = 0; i < tb.t.length; i += 2) {
        const c = tb.t[i]; if (existing.has(c)) continue;
        const d = deltaOf(tb.t[i + 1], tb.n, c, S.mAttr);
        if (d <= 0) continue;
        let x = attrAcc.get(c);
        if (!x) { x = { s: 0, n: 0, mx: 0, label: '' }; attrAcc.set(c, x); }
        x.s += d; x.n++;
        if (d > x.mx) { x.mx = d; x.label = attrLabel(k, model); }
      }
    }
    const attrAgg = S.attrAgg || 'sum';
    const attrSum = new Map(); const attrBest = new Map();
    for (const [c, x] of attrAcc) {
      attrSum.set(c, attrAgg === 'max' ? x.mx : attrAgg === 'mean' ? x.s / x.n : x.s);
      attrBest.set(c, [x.mx, x.label]);
    }
    const contrib = new Map(); const done = new Set();
    const mp = model.perf[p];
    if (mp && mp.t && wPerf) {
      let kern = null; // [[weight, bin], ...] around the scene year
      if (year && mp.y && S.halfLifeYears > 0) {
        kern = [];
        for (const [y, bin] of Object.entries(mp.y)) {
          const dy = Math.abs(year - Number(y)); if (dy > lookback) continue;
          kern.push([Math.pow(2, -dy / S.halfLifeYears), bin]);
        }
        if (!kern.length) kern = null;
      }
      const flat = mp.t;
      for (let i = 0; i < flat.length; i += 2) {
        const c = flat[i]; if (existing.has(c)) continue;
        const a = attrSum.get(c) || 0;
        const basep = lp(c) + wAttr * a; // what the attributes already say
        let pe = shrunk(flat[i + 1], mp.n, sigmoid(basep), S.mPerf);
        let usedYear = false;
        if (kern) {
          // Year bins are truncated top-K lists: a missing tag is only "count 0"
          // when the candidate appears in some window bin or no bin was truncated.
          let wc = 0, wn = 0, seen = false, complete = true;
          for (const [kw, bin] of kern) {
            wn += kw * bin[0];
            const cnt = flatGet(bin, c, 1); if (cnt) seen = true; wc += kw * cnt;
            if ((bin.length - 1) / 2 >= binK) complete = false;
          }
          if (wn > 0 && (seen || complete)) { pe = shrunk(wc, wn, pe, S.mYear); usedYear = true; }
        }
        const d = logit(clampP(pe)) - basep; // correction beyond the attributes
        contrib.set(c, wAttr * a + wPerf * d); done.add(c);
        add(c, wPerf * d, `performer "${info.name}"` + (usedYear ? ` ~${year}` : ''));
        if (a) add(c, wAttr * a, attrBest.get(c)[1]);
      }
    }
    for (const [c, a] of attrSum) { if (done.has(c)) continue; contrib.set(c, wAttr * a); add(c, wAttr * a, attrBest.get(c)[1]); }
    perfContrib.push(contrib);
  }

  // --- cast composition -------------------------------------------------------
  const compKey = performers.length && infos.every((i) => i.gcode) ? compositionKey(infos.map((i) => i.gcode)) : null;
  if (compKey && model.comp && w('comp')) {
    const tb = model.comp[compKey];
    if (tb) for (let i = 0; i < tb.t.length; i += 2) {
      const c = tb.t[i]; if (existing.has(c)) continue;
      const d = deltaOf(tb.t[i + 1], tb.n, c, S.mComp);
      if (d > 0) add(c, w('comp') * d, compLabel(compKey));
    }
  }

  // --- composition-conditioned co-occurrence -------------------------------
  // How an existing tag's co-occurrence with c changes GIVEN the cast, as a
  // correction on top of the plain co-occurrence shift already applied. With
  // one female performer, "Brown Hair (Female)" all but rules out "Blonde"
  // (they only co-occur in two-female scenes); a tag that marks an untracked
  // extra performer shows the opposite and pushes back. Learned from counts.
  // The RAW naive-Bayes shift of tag t for c (positive from cooc, negative from
  // coocNeg; unweighted, uncapped). The conditioned tables below measure their
  // corrections against the raw NB estimate: weights and caps are ranking
  // policy, not probability, and a correction computed against a weighted
  // base turns a strong negative into a spurious uplift.
  const rawTagShift = (t, c) => {
    const pos = model.cooc[t]; if (pos) { const k = flatGet(pos, c, 0); if (k) { const d = deltaOf(k, base[t], c, S.mTag); if (d > 0) return d; } }
    const neg = model.coocNeg && model.coocNeg[t]; if (neg) for (let i = 0; i < neg.length; i += 2) if (neg[i] === c) { const d = deltaOf(neg[i + 1], base[t], c, S.mTag); return d < 0 ? d : 0; }
    return 0;
  };
  const capNeg = S.negCapComp || 6;

  // --- studio x tag: how an existing tag's co-occurrence with c changes AT
  // this studio, beyond studio + tag separately. E.g. a studio that mostly
  // shoots twosomes, but never tags one on its threesome scenes.
  const wStudioTag = w('studioTag');
  if (studio && wStudioTag && model.st && (model.st[studio] || (network && model.st[network]))) {
    for (const t of existing) {
      // The sub-studio's own table when it exists, else the network's.
      const own = model.st[studio] && model.st[studio][t];
      const tb = own || (network && model.st[network] && model.st[network][t]); if (!tb) continue;
      const sName = own ? (model.studioNames && model.studioNames[studio]) || studio : (model.studioNames && model.studioNames[network]) || network;
      for (let i = 0; i < tb.t.length; i += 2) {
        const c = tb.t[i]; if (existing.has(c)) continue;
        const basep = lp(c) + rawTagShift(t, c) + rawStudioShift(c);
        let d = logit(clampP(shrunk(tb.t[i + 1], tb.n, sigmoid(basep), S.mStudioTag))) - basep;
        d = Math.max(d, -capNeg);
        add(c, wStudioTag * d, `${d > 0 ? 'with' : 'rarely with'} "${model.names[t]}" at "${sName}"`);
      }
    }
  }

  // --- tag pairs: what two existing tags say TOGETHER beyond their separate
  // shifts (uplift or suppression). E.g. tags that are individually mild but
  // decisive jointly, or a tag that re-admits something another tag rules out.
  // Pair corrections overlap (pairs sharing a tag re-explain the same
  // interaction), so per candidate either sum them (S.tagPairAgg = 'sum') or
  // keep only the strongest one ('max', default).
  const wTagPair = w('tagPair');
  if (wTagPair && model.tp && existing.size >= 2) {
    const ex = [...existing].sort((a, b) => a - b);
    const best = new Map(); // c -> [d, label] with the largest |d|
    const sumAgg = S.tagPairAgg === 'sum';
    for (let i = 0; i < ex.length; i++) for (let j = i + 1; j < ex.length; j++) {
      const tb = model.tp[ex[i] + '|' + ex[j]]; if (!tb) continue;
      for (let k = 0; k < tb.t.length; k += 2) {
        const c = tb.t[k]; if (existing.has(c)) continue;
        const basep = lp(c) + rawTagShift(ex[i], c) + rawTagShift(ex[j], c);
        let d = logit(clampP(shrunk(tb.t[k + 1], tb.n, sigmoid(basep), S.mTagPair))) - basep;
        d = Math.max(d, -capNeg);
        const label = `${d > 0 ? 'with' : 'rarely with'} "${model.names[ex[i]]}" + "${model.names[ex[j]]}"`;
        if (sumAgg) add(c, wTagPair * d, label);
        else { const b = best.get(c); if (!b || Math.abs(d) > Math.abs(b[0])) best.set(c, [d, label]); }
      }
    }
    if (!sumAgg) for (const [c, [d, label]] of best) add(c, wTagPair * d, label);
  }

  // --- tag triples: what three existing tags say together beyond the three
  // single shifts and the three pair corrections; strongest triple per candidate.
  const wTagTriple = w('tagTriple');
  if (wTagTriple && model.tt && existing.size >= 3) {
    const ex = [...existing].sort((a, b) => a - b);
    const rawPairCorr = (a, b, c) => {
      const tb = model.tp && model.tp[a + '|' + b]; if (!tb) return 0;
      for (let i = 0; i < tb.t.length; i += 2) if (tb.t[i] === c) {
        const basep = lp(c) + rawTagShift(a, c) + rawTagShift(b, c);
        return logit(clampP(shrunk(tb.t[i + 1], tb.n, sigmoid(basep), S.mTagPair))) - basep;
      }
      return 0;
    };
    const best = new Map();
    for (let i = 0; i < ex.length; i++) for (let j = i + 1; j < ex.length; j++) for (let k = j + 1; k < ex.length; k++) {
      const a = ex[i], b = ex[j], c3 = ex[k];
      const tb = model.tt[a + '|' + b + '|' + c3]; if (!tb) continue;
      for (let q = 0; q < tb.t.length; q += 2) {
        const c = tb.t[q]; if (existing.has(c)) continue;
        const basep = lp(c) + rawTagShift(a, c) + rawTagShift(b, c) + rawTagShift(c3, c) + rawPairCorr(a, b, c) + rawPairCorr(a, c3, c) + rawPairCorr(b, c3, c);
        let d = logit(clampP(shrunk(tb.t[q + 1], tb.n, sigmoid(basep), S.mTagTriple))) - basep;
        d = Math.max(d, -capNeg);
        const bst = best.get(c);
        if (!bst || Math.abs(d) > Math.abs(bst[0])) best.set(c, [d, `${d > 0 ? 'with' : 'rarely with'} "${model.names[a]}" + "${model.names[b]}" + "${model.names[c3]}"`]);
      }
    }
    for (const [c, [d, label]] of best) add(c, wTagTriple * d, label);
  }

  const wTagComp = w('tagComp');
  if (compKey && wTagComp && model.cc && model.cc[compKey]) {
    for (const t of existing) {
      const tb = model.cc[compKey][t]; if (!tb) continue;
      for (let i = 0; i < tb.t.length; i += 2) {
        const c = tb.t[i]; if (existing.has(c)) continue;
        const basep = lp(c) + rawTagShift(t, c);
        let d = logit(clampP(shrunk(tb.t[i + 1], tb.n, sigmoid(basep), S.mTagComp))) - basep;
        d = Math.max(d, -capNeg);
        add(c, wTagComp * d, `${d > 0 ? 'with' : 'rarely with'} "${model.names[t]}" given ${compLabel(compKey)}`);
      }
    }
  }

  // --- year (library / taxonomy drift) -------------------------------------
  if (year && model.year && model.year[String(year)] && w('year')) {
    const tb = model.year[String(year)];
    for (let i = 0; i < tb.t.length; i += 2) {
      const c = tb.t[i]; if (existing.has(c)) continue;
      const d = deltaOf(tb.t[i + 1], tb.n, c, S.mYearBase);
      if (d > 0) add(c, w('year') * d, `year ${year}`);
    }
  }

  // --- performer combinations (orders 2..k): each a correction beyond its
  // members and all of its smaller sub-combinations, applied smallest first.
  if (performers.length >= 2 && model.combo && w('combo')) {
    const maxOrder = model.comboMaxOrder || 5;
    const chosen = comboPerformers(performers, (id) => (model.perf[id] ? model.perf[id].n : 0), maxOrder);
    const ci = chosen.map((id) => performers.indexOf(id));
    const n = chosen.length;
    const corr = new Map(); // mask -> Map c -> weighted correction
    const masks = [];
    for (let m = 1; m < 1 << n; m++) if (popcount(m) >= 2) masks.push(m);
    masks.sort((a, b) => popcount(a) - popcount(b));
    for (const m of masks) {
      const members = []; for (let b = 0; b < n; b++) if (m & (1 << b)) members.push(b);
      const tb = model.combo[comboKey(members.map((b) => chosen[b]))]; if (!tb) continue;
      const mine = new Map();
      const label = members.map((b) => infos[ci[b]].name).join(' + ') + ' together';
      for (let k = 0; k < tb.t.length; k += 2) {
        const c = tb.t[k]; if (existing.has(c)) continue;
        let basep = lp(c);
        for (const b of members) basep += perfContrib[ci[b]].get(c) || 0;
        for (let s = (m - 1) & m; s > 0; s = (s - 1) & m) { // proper sub-masks
          const sc = corr.get(s); if (sc) basep += sc.get(c) || 0;
        }
        const d = w('combo') * (logit(clampP(shrunk(tb.t[k + 1], tb.n, sigmoid(basep), S.mCombo))) - basep);
        mine.set(c, d);
        add(c, d, label);
      }
      corr.set(m, mine);
    }
  }

  // --- performer x studio: correction beyond performer + studio -------------
  if (studio && performers.length && model.ps && w('perfStudio')) {
    for (let i = 0; i < performers.length; i++) {
      const own = model.ps[performers[i] + '|' + studio];
      const tb = own || (network && model.ps[performers[i] + '|' + network]); if (!tb) continue;
      const sName = own ? (model.studioNames && model.studioNames[studio]) || studio : (model.studioNames && model.studioNames[network]) || network;
      for (let k = 0; k < tb.t.length; k += 2) {
        const c = tb.t[k]; if (existing.has(c)) continue;
        const basep = lp(c) + (perfContrib[i].get(c) || 0) + wStudio * (studioDelta.get(c) || 0);
        const d = logit(clampP(shrunk(tb.t[k + 1], tb.n, sigmoid(basep), S.mPerfStudio))) - basep;
        add(c, w('perfStudio') * d, `${infos[i].name} @ "${sName}"`);
      }
    }
  }

  // --- tag hierarchy: parents of existing tags (fixed bonus, not statistical)
  if (model.hier && w('hierarchy') && S.hierarchyBonus) {
    for (const t of existing) {
      const h = model.hier[t]; if (!h || !h.p) continue;
      for (const c of h.p) add(c, w('hierarchy') * S.hierarchyBonus, `parent of "${model.names[t]}"`);
    }
  }

  // --- text: naive-Bayes evidence from the scene's title + details --------
  // Each token has a learned table P^(c | token) (seeded by the tag's own name
  // and aliases). Tokens in one description are correlated, so per candidate
  // the shifts are aggregated by S.textAgg: 'sum' | 'max' | 'top3' (default).
  const wText = w('text');
  if (wText && model.text) {
    const tokens = Array.isArray(ctx.textTokens) ? ctx.textTokens : textTokens(`${ctx.title || ''} ${ctx.details || ''}`);
    const per = new Map(); // c -> [[d, token], ...]
    for (const tk of tokens) {
      // own-property check: a token such as "constructor" would otherwise hit Object.prototype
      const tb = Object.prototype.hasOwnProperty.call(model.text, tk) ? model.text[tk] : null; if (!tb || !tb.t) continue;
      for (let i = 0; i < tb.t.length; i += 2) {
        const c = tb.t[i]; if (existing.has(c)) continue;
        const d = deltaOf(tb.t[i + 1], tb.n, c, S.mText);
        if (d <= 0) continue;
        let arr = per.get(c); if (!arr) { arr = []; per.set(c, arr); }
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

  // --- combine -------------------------------------------------------------
  // p is Platt-calibrated when S.calibration = {a, b} is present (fitted by
  // eval.mjs against held-out tags); `logit` is always the raw naive-Bayes value.
  const byEvidence = S.rankBy === 'evidence';
  const cal = S.calibration;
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
  // hidden-tag hit rate under p = 0.10 is ~2%), so drop them, but always keep
  // a few rows so sparse contexts still show something.
  if (S.minP) {
    const kept = top.filter((r) => r.p >= S.minP);
    const floor = S.minRows == null ? 5 : S.minRows;
    top = kept.length >= floor ? kept : top.slice(0, floor);
  }
  return top.map(({ _k, ...r }) => r);
}
