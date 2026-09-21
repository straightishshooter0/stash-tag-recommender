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

import {
  GENDER_CODE, ageBand, performerAttrKeys, compositionKey, comboKey, comboPerformers, directorKey, textTokens, textWords,
  shrunk, logit, clampP,
} from './recommend.mjs';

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

export function buildArtifacts(raw, config) {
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
