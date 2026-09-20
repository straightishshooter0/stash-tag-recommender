// Builds the model (count tables) from the cached raw pull. Pure and synchronous
// so eval.mjs can rebuild it on a training fold. Everything stored is a count:
// for each evidence key, n = #scenes carrying it and, for its most informative
// tags, count = #those scenes that also carry the tag. All estimation happens at
// scoring time (src/recommend.mjs), so hyper-parameters tune without a rebuild.
//
// Model layout (tag ids are DENSE indices into `tags`; flat tables are
// [c0, count0, c1, count1, ...]):
//   { v, N, tags:[stashId], names:[..], base:[count],
//     cooc:  { [ci]: flat }                       n = base[ci]
//     coocNeg:{ [ci]: flat }                      tags ci suppresses (count may be 0)
//     studio:{ [sid]: { n, t: flat, neg?: flat } }  (parent networks included, aggregated over children)
//     studioParent: { [sid]: parentSid }            sub-studio -> network (scorer shrinks toward it)
//     director: { [name]: { n, t, neg? } }          normalised director name (>= directorMinScenes)
//     text:  { [token]: { n, t } }                  title/details token -> tags (alias-seeded)
//     perf:  { [pid]: { n, t?: flat, y?: { [year]: [nYear, ...flat] }, a?: [attrKey], b?: birthdate } }
//     attr:  { [key]: { n, t } }                  g:F | hair:red | eth:asian | age:22-25 | ptag:<ci>
//     comp:  { [key]: { n, t } }                  "F,F" | "F,TF" | ...
//     cc:    { [compKey]: { [ci]: { n, t } } }    co-occurrence of ci given the cast (corrections)
//     st:    { [sid]: { [ci]: { n, t } } }        co-occurrence of ci given the studio (corrections)
//     tp:    { "a|b": { n, t } }                  co-occurrence given BOTH tags a and b (corrections)
//     tt:    { "a|b|c": { n, t } }                co-occurrence given three tags (corrections beyond the pairs)
//     year:  { [year]: { n, t } }
//     combo: { "p1|p2[|p3..]": { n, t } }         orders 2..comboMaxOrder, bounded per order
//     ps:    { "p|s": { n, t } }                  bounded by perfStudioMinScenes / maxPerfStudios
//     hier:  { [ci]: { p: [ci], c: [ci] } }
//     comboMaxOrder, perfNames, studioNames }
//
// Population: only scenes carrying at least one tag (config.build.requireTags).
// An untagged scene says nothing about which tags apply, so priors and
// conditionals are estimated over the tagged library.

import { GENDER_CODE, ageBand, performerAttrKeys, compositionKey, comboKey, comboPerformers, directorKey, textTokens, shrunk, logit, clampP } from './recommend.mjs';

class Tbl {
  constructor() { this.n = 0; this.c = new Map(); }
  bump(tids) { this.n++; for (const t of tids) this.c.set(t, (this.c.get(t) || 0) + 1); }
}
const tbl = (map, key) => { let t = map.get(key); if (!t) { t = new Tbl(); map.set(key, t); } return t; };

const DEFAULT_TOPK = { cooc: 40, coocNeg: 20, tagComp: 16, studioTag: 12, tagPair: 10, tagTriple: 10, perf: 20, perfYear: 12, studio: 40, studioNeg: 20, director: 30, directorNeg: 15, text: 20, attr: 60, comp: 60, year: 60, combo: 8, perfStudio: 8 };
const DEFAULT_COMBO_CAPS = { 2: 8000, 3: 3000, 4: 1000, 5: 500 };

export function buildArtifacts(raw, config) {
  const B = config.build || {};
  const K = Object.assign({}, DEFAULT_TOPK, B.topK || {});
  const minCount = B.minCount ?? 2;
  const mSel = B.mSelect ?? 10;
  const maxOrder = B.comboMaxOrder ?? 5;
  const comboCaps = Object.assign({}, DEFAULT_COMBO_CAPS, B.comboCaps || {});

  // Dense tag index.
  const tagRows = [...raw.tags].sort((a, b) => Number(a.id) - Number(b.id));
  const idx = new Map();
  tagRows.forEach((t, i) => idx.set(String(t.id), i));
  const T = tagRows.length;
  const names = tagRows.map((t) => t.name);
  const base = new Array(T).fill(0);

  // Performer attributes (static per performer; age is per scene).
  const perfById = new Map();
  const staticKeys = new Map();
  const gcode = new Map();
  for (const p of raw.performers) {
    const id = String(p.id);
    perfById.set(id, p);
    staticKeys.set(id, performerAttrKeys(p, idx));
    gcode.set(id, GENDER_CODE[p.gender] || null);
  }

  // Studio hierarchy: a sub-studio's scenes also count toward its parent
  // network, so the network gets its own tables and the scorer can shrink a
  // small sub-studio toward its network instead of the global prior.
  const parentOf = new Map();
  for (const s of raw.studios || []) if (s.parent && String(s.parent) !== String(s.id)) parentOf.set(String(s.id), String(s.parent));

  // Pre-pass: tagged-scene count per performer (used to pick combo members on big casts).
  const requireTags = B.requireTags !== false;
  const perfSceneCount = new Map();
  for (const row of raw.scenes) {
    if (requireTags && !(row[4] || []).some((t) => idx.has(String(t)))) continue;
    for (const p of row[3] || []) perfSceneCount.set(String(p), (perfSceneCount.get(String(p)) || 0) + 1);
  }

  const cooc = new Map(); // a*T+b -> count (a<b)
  const studio = new Map(), perf = new Map(), attr = new Map(), comp = new Map(), year = new Map(), combo = new Map(), ps = new Map();
  const director = new Map(); // normalised director name -> Tbl
  const text = new Map(); // token -> Tbl (scenes whose title/details contain the token)
  const vocab = raw.vocab || [];
  const perfYear = new Map(); // pid -> Map(year -> Tbl)
  const ccAcc = new Map(); // "comp|tagIdx" -> Tbl (co-occurrence given the cast composition)
  const stAcc = new Map(); // "studio|tagIdx" -> Tbl (co-occurrence given the studio)
  let N = 0;

  for (const row of raw.scenes) {
    const [, date, sid, pidsRaw, tidsRaw] = row;
    const seen = new Set(); const tids = [];
    for (const t of tidsRaw || []) { const ci = idx.get(String(t)); if (ci != null && !seen.has(ci)) { seen.add(ci); tids.push(ci); } }
    if (!tids.length && requireTags) continue;
    N++;
    tids.sort((a, b) => a - b);
    for (const c of tids) base[c]++;
    for (let i = 0; i < tids.length; i++) for (let j = i + 1; j < tids.length; j++) {
      const key = tids[i] * T + tids[j];
      cooc.set(key, (cooc.get(key) || 0) + 1);
    }
    const y = date && /^\d{4}/.test(String(date)) ? String(date).slice(0, 4) : null;
    const s = sid != null ? String(sid) : null;
    const net = s ? parentOf.get(s) || null : null;
    if (s) { tbl(studio, s).bump(tids); for (const ti of tids) tbl(stAcc, s + '|' + ti).bump(tids); }
    if (net) { tbl(studio, net).bump(tids); for (const ti of tids) tbl(stAcc, net + '|' + ti).bump(tids); }
    const dk = directorKey(row[5]);
    if (dk) tbl(director, dk).bump(tids);
    for (const vi of row[6] || []) { const tk = vocab[vi]; if (tk) tbl(text, tk).bump(tids); }
    if (y) tbl(year, y).bump(tids);
    const P = []; const pseen = new Set();
    for (const p of pidsRaw || []) { const id = String(p); if (!pseen.has(id)) { pseen.add(id); P.push(id); } }
    for (const p of P) {
      tbl(perf, p).bump(tids);
      if (y) { let by = perfYear.get(p); if (!by) { by = new Map(); perfYear.set(p, by); } tbl(by, y).bump(tids); }
      for (const k of staticKeys.get(p) || []) tbl(attr, k).bump(tids);
      const pr = perfById.get(p);
      const ab = ageBand(pr && pr.birthdate, date); if (ab) tbl(attr, 'age:' + ab).bump(tids);
      if (s) tbl(ps, p + '|' + s).bump(tids);
      if (net) tbl(ps, p + '|' + net).bump(tids);
    }
    if (P.length) {
      const codes = P.map((p) => gcode.get(p) || null);
      const ck = compositionKey(codes);
      if (ck) tbl(comp, ck).bump(tids);
      if (ck && codes.every(Boolean)) for (const ti of tids) tbl(ccAcc, ck + '|' + ti).bump(tids);
    }
    if (P.length >= 2) {
      const chosen = comboPerformers(P, (id) => perfSceneCount.get(id), maxOrder);
      const n = chosen.length;
      for (let m = 1; m < 1 << n; m++) {
        const members = []; for (let b = 0; b < n; b++) if (m & (1 << b)) members.push(chosen[b]);
        if (members.length >= 2) tbl(combo, comboKey(members)).bump(tids);
      }
    }
  }

  // Selection: keep each table's top-K tags by shrunk log-odds shift (a fixed
  // build-time m; the scoring-time m is tuned separately), count >= minCount.
  const prior = (c) => clampP(base[c] / N);
  const delta = (count, n, c) => logit(clampP(shrunk(count, n, prior(c), mSel))) - logit(prior(c));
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
  // matters for tags that would otherwise be suggested, so a moderate shift on
  // a common tag beats an extreme shift on a rare one.
  const minExpected = B.minExpectedNeg ?? 5;
  const negCapSel = B.negCapSelect ?? 4;
  function selectNeg(t, k, self = -1) {
    const scored = [];
    for (let c = 0; c < T; c++) {
      if (c === self || t.n * prior(c) < minExpected) continue;
      const count = t.c.get(c) || 0;
      const d = delta(count, t.n, c);
      if (d < 0) scored.push([c, count, prior(c) * Math.min(-d, negCapSel)]);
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
    for (const [key, t] of map) { if (t.n < minN) continue; const s = select(t, k); if (s.flat.length) out[key] = { n: t.n, t: s.flat }; }
    return out;
  };
  const selectBounded = (map, k, minN, capOf) => {
    const groups = new Map(); // order -> entries
    for (const [key, t] of map) {
      if (t.n < minN) continue;
      const s = select(t, k); if (!s.flat.length) continue;
      const order = key.split('|').length;
      if (!groups.has(order)) groups.set(order, []);
      groups.get(order).push([key, t.n, s.flat, s.best]);
    }
    const out = {}; const perOrder = {};
    for (const [order, entries] of groups) {
      entries.sort((a, b) => b[3] - a[3]);
      const kept = entries.slice(0, capOf(order));
      for (const [key, n, flat] of kept) out[key] = { n, t: flat };
      perOrder[order] = kept.length;
    }
    return { out, perOrder };
  };

  const coocAdj = new Map(); // a -> Tbl (n = base[a])
  for (const [key, count] of cooc) {
    const a = Math.floor(key / T), b = key % T;
    tbl(coocAdj, a).c.set(b, count);
    tbl(coocAdj, b).c.set(a, count);
  }
  const coocOut = {};
  const coocNeg = {};
  for (const [a, t] of coocAdj) {
    t.n = base[a];
    const s = select(t, K.cooc); if (s.flat.length) coocOut[a] = s.flat;
    const ng = selectNeg(t, K.coocNeg, a); if (ng.length) coocNeg[a] = ng;
  }
  const studioOut = selectMap(studio, K.studio);
  for (const [s, t] of studio) { if (!studioOut[s]) continue; const ng = selectNeg(t, K.studioNeg); if (ng.length) studioOut[s].neg = ng; }
  // Text: tokens seen in >= minTextDf scenes, plus a pseudo-count seed from
  // each tag's own name and aliases (so a rare tag is pulled by its own
  // vocabulary until real counts take over). Bounded by impact.
  const textOut = {};
  if (B.text !== false && text.size) {
    const minDf = B.minTextDf ?? 20;
    const seed = B.textAliasSeed ?? 3;
    const seeded = new Set();
    if (seed > 0) for (const t of tagRows) {
      const ci = idx.get(String(t.id));
      const toks = new Set(textTokens([t.name, ...(t.aliases || [])].join(' ')));
      for (const tk of toks) { const tb = tbl(text, tk); tb.n += seed; tb.c.set(ci, (tb.c.get(ci) || 0) + seed); seeded.add(tk); }
    }
    const entries = [];
    for (const [tk, t] of text) {
      if (t.n < minDf && !seeded.has(tk)) continue;
      const s = select(t, K.text);
      if (s.flat.length) entries.push([tk, t.n, s.flat, s.best]);
    }
    entries.sort((a, b) => b[3] - a[3]);
    for (const [tk, n, flat] of entries.slice(0, B.maxTextTokens ?? 6000)) textOut[tk] = { n, t: flat };
  }
  const directorOut = selectMap(director, K.director, B.directorMinScenes ?? 5);
  for (const [d, t] of director) { if (!directorOut[d]) continue; const ng = selectNeg(t, K.directorNeg); if (ng.length) directorOut[d].neg = ng; }

  const perfOut = {};
  const perfNames = {};
  for (const [p, t] of perf) {
    if (t.n < (B.perfMinScenes ?? 1)) continue;
    const entry = { n: t.n };
    const s = select(t, K.perf); if (s.flat.length) entry.t = s.flat;
    const by = perfYear.get(p);
    if (by) {
      const yo = {};
      for (const [y, yt] of by) { if (yt.n < (B.perfYearMinScenes ?? 2)) continue; const ys = selectByCount(yt, K.perfYear); if (ys.length) yo[y] = [yt.n, ...ys]; }
      if (Object.keys(yo).length) entry.y = yo;
    }
    const a = staticKeys.get(p) || []; if (a.length) entry.a = a;
    const pr = perfById.get(p); if (pr && pr.birthdate) entry.b = String(pr.birthdate).slice(0, 10);
    perfOut[p] = entry;
    perfNames[p] = (pr && pr.name) || p;
  }

  // Conditioned tables keep separate quotas of positive and negative
  // corrections (top-k each by impact) so a strong negative is never crowded
  // out by other negatives - a suppressed tag only needs to be found when it
  // would otherwise be suggested, so every well-supported one should be there.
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

  // Composition-conditioned co-occurrence: for (cast composition K, tag t) the
  // tags whose rate given (t, K) differs most from their rate given t alone.
  // Ranked by expected impact prior(c) * min(|correction|, cap); stored as
  // counts, the scorer recomputes the correction against the plain shift.
  const cc = {};
  const capSel = B.negCapSelect ?? 4;
  {
    const minCompN = B.minCompN ?? 500;
    const minPairN = B.minTagCompN ?? 20;
    const perOrder = {};
    for (const [key, t] of ccAcc) {
      const [ck, tiS] = key.split('|'); const ti = Number(tiS);
      const compT = comp.get(ck);
      if (!compT || compT.n < minCompN || t.n < minPairN) continue;
      const plain = coocAdj.get(ti); if (!plain) continue;
      const scored = [];
      for (let c = 0; c < T; c++) {
        if (c === ti) continue;
        const countK = t.c.get(c) || 0;
        const countAll = plain.c.get(c) || 0;
        if (countK === 0 && t.n * prior(c) < (B.minExpectedNeg ?? 5)) continue; // absence not informative
        if (countK > 0 && countK < minCount) continue;
        const pPlain = clampP(shrunk(countAll, base[ti], prior(c), mSel));
        const corr = logit(clampP(shrunk(countK, t.n, pPlain, mSel))) - logit(pPlain);
        if (Math.abs(corr) < 0.3) continue;
        scored.push([c, countK, prior(c) * Math.min(Math.abs(corr), capSel), corr < 0]);
      }
      if (!scored.length) continue;
      const flat = topSplit(scored, K.tagComp);
      if (!cc[ck]) cc[ck] = {};
      cc[ck][ti] = { n: t.n, t: flat };
      perOrder[ck] = (perOrder[ck] || 0) + 1;
    }
    cc._summary = perOrder;
  }
  const ccSummary = cc._summary; delete cc._summary;

  // Tag pair: for well-supported pairs (a, b) on a scene, the tags whose rate
  // given both differs from what the two single-tag shifts predict. This is
  // the tag-combination interaction (uplift or suppression beyond the sum).
  // Second pass over scenes restricted to qualifying pairs keeps memory sane.
  const tp = {};
  let tpCount = 0;
  const shiftOf = (t, c) => logit(clampP(shrunk((coocAdj.get(t) || { c: new Map() }).c.get(c) || 0, base[t], prior(c), mSel))) - logit(prior(c));
  {
    const minPairN = B.minTagPairN ?? 30;
    const qualifying = new Set();
    for (const [key, count] of cooc) if (count >= minPairN) qualifying.add(key);
    const tpAcc = new Map(); // a*T+b -> Tbl
    if (qualifying.size) for (const row of raw.scenes) {
      const seen = new Set(); const tids = [];
      for (const t of row[4] || []) { const ci = idx.get(String(t)); if (ci != null && !seen.has(ci)) { seen.add(ci); tids.push(ci); } }
      if (tids.length < 2) continue;
      tids.sort((a, b) => a - b);
      for (let i = 0; i < tids.length; i++) for (let j = i + 1; j < tids.length; j++) {
        const key = tids[i] * T + tids[j];
        if (qualifying.has(key)) tbl(tpAcc, key).bump(tids);
      }
    }
    const entries = [];
    for (const [key, t] of tpAcc) {
      const a = Math.floor(key / T), b = key % T;
      const scored = [];
      for (let c = 0; c < T; c++) {
        if (c === a || c === b) continue;
        const countP = t.c.get(c) || 0;
        if (countP === 0 && t.n * prior(c) < (B.minExpectedNeg ?? 5)) continue;
        if (countP > 0 && countP < minCount) continue;
        const pNb = clampP(1 / (1 + Math.exp(-(logit(prior(c)) + shiftOf(a, c) + shiftOf(b, c)))));
        const corr = logit(clampP(shrunk(countP, t.n, pNb, mSel))) - logit(pNb);
        if (Math.abs(corr) < 0.3) continue;
        scored.push([c, countP, prior(c) * Math.min(Math.abs(corr), capSel), corr < 0]);
      }
      if (!scored.length) continue;
      const flat = topSplit(scored, K.tagPair);
      entries.push([a + '|' + b, t.n, flat, Math.max(...scored.map((x) => x[2]))]);
    }
    entries.sort((x, y) => y[3] - x[3]);
    for (const [key, n, flat] of entries.slice(0, B.maxTagPairTables ?? 20000)) { tp[key] = { n, t: flat }; tpCount++; }
  }

  // Tag triples (order 3): corrections on top of the three single-tag shifts
  // AND the three stored pair corrections, so a triple only contributes what
  // the three tags say together beyond every smaller combination. Pruned to
  // triples whose three pairs all qualify (a supported triple implies that).
  const tt = {};
  let ttCount = 0;
  if ((B.tagComboMaxOrder ?? 3) >= 3) {
    const minN = B.minTagTripleN ?? 30;
    const qual = new Set();
    for (const [key, count] of cooc) if (count >= (B.minTagPairN ?? 30)) qual.add(key);
    const tkey = (a, b, c) => (a * T + b) * T + c; // a<b<c, < 2^53 for T < 200k
    const scenesTids = [];
    const tcount = new Map();
    for (const row of raw.scenes) {
      const seen = new Set(); const tids = [];
      for (const t of row[4] || []) { const ci = idx.get(String(t)); if (ci != null && !seen.has(ci)) { seen.add(ci); tids.push(ci); } }
      if (tids.length < 3) continue;
      tids.sort((a, b) => a - b);
      scenesTids.push(tids);
      for (let i = 0; i < tids.length; i++) for (let j = i + 1; j < tids.length; j++) {
        if (!qual.has(tids[i] * T + tids[j])) continue;
        for (let k = j + 1; k < tids.length; k++) {
          if (!qual.has(tids[i] * T + tids[k]) || !qual.has(tids[j] * T + tids[k])) continue;
          const key = tkey(tids[i], tids[j], tids[k]);
          tcount.set(key, (tcount.get(key) || 0) + 1);
        }
      }
    }
    const qualT = new Set();
    for (const [k, n] of tcount) if (n >= minN) qualT.add(k);
    const acc = new Map();
    if (qualT.size) for (const tids of scenesTids) {
      for (let i = 0; i < tids.length; i++) for (let j = i + 1; j < tids.length; j++) for (let k = j + 1; k < tids.length; k++) {
        const key = tkey(tids[i], tids[j], tids[k]);
        if (qualT.has(key)) tbl(acc, key).bump(tids);
      }
    }
    // Stored pair correction for c (what the scorer will apply), raw and uncapped.
    const pairCorr = (a, b, c) => {
      const tb = tp[a + '|' + b]; if (!tb) return 0;
      for (let i = 0; i < tb.t.length; i += 2) if (tb.t[i] === c) {
        const pNb = clampP(1 / (1 + Math.exp(-(logit(prior(c)) + shiftOf(a, c) + shiftOf(b, c)))));
        return logit(clampP(shrunk(tb.t[i + 1], tb.n, pNb, mSel))) - logit(pNb);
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
        if (countT === 0 && t.n * prior(c) < (B.minExpectedNeg ?? 5)) continue;
        if (countT > 0 && countT < minCount) continue;
        const baseLogit = logit(prior(c)) + shiftOf(a3, c) + shiftOf(b3, c) + shiftOf(c3, c) + pairCorr(a3, b3, c) + pairCorr(a3, c3, c) + pairCorr(b3, c3, c);
        const pBase = clampP(1 / (1 + Math.exp(-baseLogit)));
        const corr = logit(clampP(shrunk(countT, t.n, pBase, mSel))) - logit(pBase);
        if (Math.abs(corr) < 0.3) continue;
        scored.push([c, countT, prior(c) * Math.min(Math.abs(corr), capSel), corr < 0]);
      }
      if (!scored.length) continue;
      const flat = topSplit(scored, K.tagTriple);
      entries.push([a3 + '|' + b3 + '|' + c3, t.n, flat, Math.max(...scored.map((x) => x[2]))]);
    }
    entries.sort((x, y) => y[3] - x[3]);
    for (const [key, n, flat] of entries.slice(0, B.maxTagTripleTables ?? 6000)) { tt[key] = { n, t: flat }; ttCount++; }
  }

  // Studio x tag: same construction as cc, conditioning on the studio; the
  // correction is measured against studio-shift + tag-shift (the NB parts).
  const st = {};
  let stCount = 0;
  {
    const minStudioN = B.minStudioTagStudioN ?? 100;
    const minPairN = B.minStudioTagN ?? 20;
    const entries = [];
    for (const [key, t] of stAcc) {
      const [s, tiS] = key.split('|'); const ti = Number(tiS);
      const sT = studio.get(s);
      if (!sT || sT.n < minStudioN || t.n < minPairN) continue;
      const plain = coocAdj.get(ti); if (!plain) continue;
      const scored = [];
      for (let c = 0; c < T; c++) {
        if (c === ti) continue;
        const countST = t.c.get(c) || 0;
        if (countST === 0 && t.n * prior(c) < (B.minExpectedNeg ?? 5)) continue;
        if (countST > 0 && countST < minCount) continue;
        // NB prediction: prior + studio shift + tag shift (each shrunk with mSel)
        const dS = logit(clampP(shrunk(sT.c.get(c) || 0, sT.n, prior(c), mSel))) - logit(prior(c));
        const dT = logit(clampP(shrunk(plain.c.get(c) || 0, base[ti], prior(c), mSel))) - logit(prior(c));
        const pNb = clampP(1 / (1 + Math.exp(-(logit(prior(c)) + dS + dT))));
        const corr = logit(clampP(shrunk(countST, t.n, pNb, mSel))) - logit(pNb);
        if (Math.abs(corr) < 0.3) continue;
        scored.push([c, countST, prior(c) * Math.min(Math.abs(corr), capSel), corr < 0]);
      }
      if (!scored.length) continue;
      const flat = topSplit(scored, K.studioTag);
      entries.push([s, ti, t.n, flat, Math.max(...scored.map((x) => x[2]))]);
    }
    entries.sort((a, b) => b[4] - a[4]);
    for (const [s, ti, n, flat] of entries.slice(0, B.maxStudioTagTables ?? 20000)) {
      if (!st[s]) st[s] = {};
      st[s][ti] = { n, t: flat };
      stCount++;
    }
  }

  const hier = {};
  for (const t of tagRows) {
    const ci = idx.get(String(t.id));
    const p = (t.parents || []).map((x) => idx.get(String(typeof x === 'object' ? x.id : x))).filter((x) => x != null);
    const c = (t.children || []).map((x) => idx.get(String(typeof x === 'object' ? x.id : x))).filter((x) => x != null);
    if (p.length || c.length) hier[ci] = { p, c };
  }

  const combos = selectBounded(combo, K.combo, B.comboMinScenes ?? 3, (order) => comboCaps[order] ?? 500);
  const pss = selectBounded(ps, K.perfStudio, B.perfStudioMinScenes ?? 3, () => B.maxPerfStudios ?? 10000);

  const model = {
    v: 3,
    N,
    tags: tagRows.map((t) => String(t.id)),
    names,
    base,
    cooc: coocOut,
    coocNeg,
    studio: studioOut,
    director: directorOut,
    text: textOut,
    perf: perfOut,
    attr: selectMap(attr, K.attr),
    comp: selectMap(comp, K.comp),
    year: selectMap(year, K.year),
    combo: combos.out,
    comboMaxOrder: maxOrder,
    perfYearK: K.perfYear,
    ps: pss.out,
    hier,
    cc,
    st,
    tp,
    tt,
    studioK: K.studio,
    studioParent: Object.fromEntries([...parentOf].filter(([s]) => studio.has(s))),
    perfNames,
    studioNames: raw.studioNames || {},
  };
  const summary = {
    scenesTagged: N,
    scenesTotal: raw.scenes.length,
    tags: T,
    performers: Object.keys(perfOut).length,
    studios: Object.keys(model.studio).length,
    subStudios: Object.keys(model.studioParent).length,
    directors: Object.keys(directorOut).length,
    textTokens: Object.keys(textOut).length,
    attrKeys: Object.keys(model.attr).length,
    compositions: Object.keys(model.comp).length,
    years: Object.keys(model.year).length,
    combosByOrder: combos.perOrder,
    perfStudios: Object.keys(model.ps).length,
    compCoocTables: ccSummary,
    studioTagTables: stCount,
    tagPairTables: tpCount,
    tagTripleTables: ttCount,
  };
  return { model, summary };
}
