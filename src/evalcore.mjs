// Held-out evaluation core, shared by eval.mjs (CLI) and one-off scripts.
// OFFLINE: works from the cached pull (data/raw.json), never touches Stash.
//
// Protocol: sample `testN` tagged scenes (>= minTags tags) as a held-out fold;
// build the model on the remaining scenes only; for each test scene hide a
// random `holdout` fraction of its tags (>= 1 hidden, >= 1 kept) and score
// from the kept tags + performers + studio + director + date. Metrics over the
// hidden tags:
//   recall@15   fraction of hidden tags in the top 15
//   hit@15      scenes with at least one hidden tag in the top 15
//   prec@5      fraction of the top 5 that are hidden tags
//   MRR@15      1/rank of the first hidden tag
//   contra@15   share of the top 15 that a KEPT tag strongly contradicts in the
//               training fold (co-occurrence below prior/4 where >= minExpected
//               co-occurrences were expected) - the "obviously wrong row" rate
//   composite   recall@15 - contraPenalty * contra@15 (the tuning objective)
//   calibration hidden-tag rate per predicted-probability bucket (a lower
//               bound: a suggested tag absent from the scene may be untagged)
// plus breakdowns by kept-tag count and by the size of the scene's studio.

import { buildArtifacts } from './indexer.mjs';
import { recommend, textWords } from './recommend.mjs';

// --- CLI helpers -------------------------------------------------------------

// `--name`, `--name=value`, and repeatable `--set=a.b.c=value` config overrides
// (so build-time parameters can be swept without editing config.json).
export function parseArgs(argv, config) {
  const args = {};
  for (const a of argv) {
    if (a.startsWith('--set=')) {
      const m = a.slice(6).match(/^([^=]+)=(.*)$/);
      if (m) setPath(config, m[1], parseValue(m[2]));
      continue;
    }
    const m = a.match(/^--([^=]+)(?:=(.*))?$/);
    if (m) args[m[1]] = m[2] ?? true;
    else args[a] = true;
  }
  return args;
}
const parseValue = (v) => (v === 'true' ? true : v === 'false' ? false : isNaN(Number(v)) ? v : Number(v));
export function setPath(obj, dotted, v) {
  const parts = dotted.split('.');
  let o = obj;
  for (const k of parts.slice(0, -1)) o = o[k] = o[k] || {};
  o[parts[parts.length - 1]] = v;
}
// Like setPath, but copies each object along the path (for tuning variants).
export function deepSet(obj, dotted, v) {
  const parts = dotted.split('.');
  let o = obj;
  for (const k of parts.slice(0, -1)) o = o[k] = Object.assign({}, o[k]);
  o[parts[parts.length - 1]] = v;
}
export const clone = (s) => JSON.parse(JSON.stringify(s));

// --- fold ------------------------------------------------------------------------

export function mulberry32(a) {
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function shuffle(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

// opts: { seed, testN, holdout, minTags, studioMaxN, subStudioOnly, onlyDirector, onlyDetails }
//   minTags       restrict the fold to richer scenes
//   studioMaxN    only scenes whose studio has at most N tagged scenes (small studios)
//   subStudioOnly only scenes whose studio has a parent network
//   onlyDirector  only scenes with a director
//   onlyDetails   only scenes with >= 10 text words (a real description; needs a --text pull)
// Returns { model, summary, cases, trainRaw, test, describe } where cases are
// { held: Set(tagId), ctx } and describe is a one-line fold description.
export function makeFold(raw, config, opts) {
  const seed = Number(opts.seed ?? 1);
  const testN = Number(opts.testN ?? 4000);
  const holdout = Number(opts.holdout ?? 0.5);
  const minTags = Math.max(2, Number(opts.minTags ?? 2));
  const studioMaxN = opts.studioMaxN != null ? Number(opts.studioMaxN) : null;
  const tagSet = new Set(raw.tags.map((t) => String(t.id)));
  const nTags = (r) => new Set((r[4] || []).filter((t) => tagSet.has(String(t)))).size;

  const allStudioN = {};
  for (const r of raw.scenes) {
    if (r[2] && (r[4] || []).some((t) => tagSet.has(String(t)))) allStudioN[r[2]] = (allStudioN[r[2]] || 0) + 1;
  }
  const hasParent = new Set((raw.studios || []).filter((s) => s.parent).map((s) => String(s.id)));
  const eligible = raw.scenes.filter((r) => nTags(r) >= minTags
    && (studioMaxN == null || (r[2] && (allStudioN[r[2]] || 0) <= studioMaxN))
    && (!opts.subStudioOnly || (r[2] && hasParent.has(String(r[2]))))
    && (!opts.onlyDirector || !!r[5])
    && (!opts.onlyDetails || textWords(typeof r[6] === 'string' ? r[6] : '').length >= 10));
  shuffle(eligible, mulberry32(seed));
  const test = eligible.slice(0, Math.min(testN, eligible.length));
  const testIds = new Set(test.map((r) => r[0]));
  const trainRaw = Object.assign({}, raw, { scenes: raw.scenes.filter((r) => !testIds.has(r[0])) });
  const t0 = Date.now();
  const { model, summary } = buildArtifacts(trainRaw, config);
  const buildMs = Date.now() - t0;

  const perfInfoAll = {};
  for (const p of raw.performers) {
    perfInfoAll[String(p.id)] = {
      name: p.name, gender: p.gender, birthdate: p.birthdate, hair_color: p.hair_color, ethnicity: p.ethnicity,
      tags: p.tags || [],
    };
  }
  const cases = test.map((r, i) => {
    const rng = mulberry32(seed * 1000003 + i);
    const tags = shuffle([...new Set((r[4] || []).map(String).filter((t) => tagSet.has(t)))], rng);
    let k = Math.max(1, Math.round(holdout * tags.length));
    if (k >= tags.length) k = tags.length - 1;
    const performerInfo = {};
    for (const p of r[3] || []) if (perfInfoAll[String(p)]) performerInfo[String(p)] = perfInfoAll[String(p)];
    const ctx = {
      tags: tags.slice(k), performers: (r[3] || []).map(String), studio: r[2], date: r[1],
      director: r[5] || null, details: typeof r[6] === 'string' ? r[6] : '', performerInfo,
    };
    return { held: new Set(tags.slice(0, k)), ctx };
  });

  const filters = [`>= ${minTags} tags`];
  if (studioMaxN != null) filters.push(`studio <= ${studioMaxN} scenes`);
  if (opts.subStudioOnly) filters.push('sub-studios only');
  if (opts.onlyDirector) filters.push('with director');
  if (opts.onlyDetails) filters.push('with description');
  const describe = `fold seed=${seed}: ${test.length} test scenes (${filters.join(', ')}), `
    + `model on ${summary.scenesTagged} tagged train scenes (${buildMs} ms)`;
  return { seed, testN, holdout, model, summary, cases, trainRaw, test, describe };
}

// --- metrics ------------------------------------------------------------------------

const BUCKETS = [0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.01];
const keptBucket = (k) => (k <= 1 ? '1' : k <= 3 ? '2-3' : k <= 6 ? '4-6' : '7+');
export const KEPT_BUCKETS = ['1', '2-3', '4-6', '7+'];
export const STUDIO_BUCKETS = ['none', '<20', '20-199', '200+'];

// Returns { evaluate(scoring, label), evaluateWith(run, label), evaluatePopularity(),
//           fitCalibration(scoring), fmt, pct }. `run(case)` returns [{ tagId, p? }, ...].
export function makeMetrics(fold, config) {
  const { model, cases, trainRaw } = fold;
  const contraPenalty = (config.eval && config.eval.contraPenalty) ?? 1;

  // Full (untruncated) training co-occurrence counts for the contradiction metric.
  const T = model.tags.length;
  const tagIdx = new Map(model.tags.map((id, i) => [id, i]));
  const fullCooc = new Map(); // a*T+b -> count (a<b)
  const trainTagN = new Array(T).fill(0);
  for (const r of trainRaw.scenes) {
    const tids = [...new Set((r[4] || []).map((t) => tagIdx.get(String(t))).filter((x) => x != null))].sort((a, b) => a - b);
    if (!tids.length) continue;
    for (const c of tids) trainTagN[c]++;
    for (let i = 0; i < tids.length; i++) {
      for (let j = i + 1; j < tids.length; j++) {
        const k = tids[i] * T + tids[j];
        fullCooc.set(k, (fullCooc.get(k) || 0) + 1);
      }
    }
  }
  const contradicted = (keptIds, cId, minExpected = 5) => {
    const c = tagIdx.get(cId);
    if (c == null) return false;
    const pc = trainTagN[c] / model.N;
    for (const kid of keptIds) {
      const t = tagIdx.get(kid);
      if (t == null) continue;
      if (trainTagN[t] * pc < minExpected) continue;
      const count = fullCooc.get(t < c ? t * T + c : c * T + t) || 0;
      if (count / trainTagN[t] < pc / 4) return true;
    }
    return false;
  };
  const trainStudioN = {};
  for (const r of trainRaw.scenes) if (r[2] && (r[4] || []).length) trainStudioN[r[2]] = (trainStudioN[r[2]] || 0) + 1;
  const studioBucket = (sid) => {
    if (!sid) return 'none';
    const n = trainStudioN[sid] || 0;
    return n < 20 ? '<20' : n < 200 ? '20-199' : '200+';
  };

  function fresh() {
    return {
      n: 0, recall15: 0, hit15: 0, prec5: 0, mrr: 0, contra: 0, byKept: {}, byStudio: {},
      calib: BUCKETS.slice(0, -1).map((lo, i) => ({ lo, hi: BUCKETS[i + 1], n: 0, hits: 0, psum: 0 })),
    };
  }
  function tally(M, held, top, kept, studioId) {
    M.n++;
    if (kept) M.contra += top.filter((r) => contradicted(kept, r.tagId)).length / Math.max(1, top.length);
    const hits = top.filter((r) => held.has(r.tagId));
    if (kept) {
      const e = M.byKept[keptBucket(kept.length)] || (M.byKept[keptBucket(kept.length)] = { n: 0, recall: 0, hidden: 0 });
      e.n++;
      e.recall += hits.length / held.size;
      e.hidden += held.size;
    }
    {
      const b = studioBucket(studioId);
      const e = M.byStudio[b] || (M.byStudio[b] = { n: 0, recall: 0 });
      e.n++;
      e.recall += hits.length / held.size;
    }
    M.recall15 += hits.length / held.size;
    M.hit15 += hits.length ? 1 : 0;
    M.prec5 += top.slice(0, 5).filter((r) => held.has(r.tagId)).length / 5;
    const rank = top.findIndex((r) => held.has(r.tagId));
    M.mrr += rank >= 0 ? 1 / (rank + 1) : 0;
    for (const r of top) {
      if (r.p == null) continue;
      const b = M.calib.find((x) => r.p >= x.lo && r.p < x.hi);
      if (b) { b.n++; b.hits += held.has(r.tagId) ? 1 : 0; b.psum += r.p; }
    }
  }
  function finish(M, label, ms) {
    const contra = M.contra / M.n;
    return {
      label, n: M.n, recall15: M.recall15 / M.n, hit15: M.hit15 / M.n, prec5: M.prec5 / M.n, mrr: M.mrr / M.n,
      contra, msPerScene: ms / M.n,
      composite: M.recall15 / M.n - contraPenalty * contra,
      byKept: Object.fromEntries(Object.entries(M.byKept).map(([b, e]) => [b, {
        scenes: e.n, recall15: e.recall / e.n, hiddenPerScene: e.hidden / e.n,
      }])),
      byStudio: Object.fromEntries(Object.entries(M.byStudio).map(([b, e]) => [b, { scenes: e.n, recall15: e.recall / e.n }])),
      calib: M.calib.map((b) => ({
        range: `${b.lo.toFixed(2)}-${Math.min(b.hi, 1).toFixed(2)}`, n: b.n,
        meanP: b.n ? b.psum / b.n : null, hitRate: b.n ? b.hits / b.n : null,
      })),
    };
  }

  // Score every case with `run` (case -> results) and summarise.
  function evaluateWith(run, label) {
    const M = fresh();
    const t = Date.now();
    for (const cs of cases) tally(M, cs.held, run(cs).slice(0, 15), cs.ctx.tags, cs.ctx.studio);
    return finish(M, label, Date.now() - t);
  }
  function evaluate(scoring, label) {
    const cfg = { scoring: Object.assign({}, scoring, { topN: 15 }) };
    return evaluateWith((cs) => recommend(cs.ctx, model, cfg), label);
  }
  // Popularity baseline: the 15 most common training tags not already on the scene.
  function evaluatePopularity() {
    const order = model.base.map((n, i) => [i, n]).sort((a, b) => b[1] - a[1]);
    return evaluateWith((cs) => {
      const kept = new Set(cs.ctx.tags);
      const top = [];
      for (const [ci] of order) {
        const id = model.tags[ci];
        if (kept.has(id)) continue;
        top.push({ tagId: id, p: null });
        if (top.length === 15) break;
      }
      return top;
    }, 'popularity baseline');
  }

  // Platt scaling: fit p = sigmoid(a * logit + b) to (raw logit, hidden-tag hit)
  // pairs over the top-15 suggestions of every case (no display floor), by
  // damped Newton-Raphson on standardised x with backtracking; mapped back.
  function fitCalibration(scoring) {
    const cfg = { scoring: Object.assign({}, scoring, { topN: 15, calibration: null, minP: 0 }) };
    const xs = [], ys = [];
    for (const cs of cases) {
      for (const r of recommend(cs.ctx, model, cfg)) { xs.push(r.logit); ys.push(cs.held.has(r.tagId) ? 1 : 0); }
    }
    const n = xs.length;
    const mean = xs.reduce((s, x) => s + x, 0) / n;
    const sd = Math.sqrt(xs.reduce((s, x) => s + (x - mean) * (x - mean), 0) / n) || 1;
    const zs = xs.map((x) => (x - mean) / sd);
    const loss = (a, b) => {
      let l = 0;
      for (let i = 0; i < n; i++) {
        const t = a * zs[i] + b;
        l += Math.max(t, 0) - t * ys[i] + Math.log(1 + Math.exp(-Math.abs(t)));
      }
      return l;
    };
    let a = 1, b = 0, L = loss(a, b);
    for (let it = 0; it < 50; it++) {
      let g0 = 0, g1 = 0, h00 = 0, h01 = 0, h11 = 0;
      for (let i = 0; i < n; i++) {
        const p = 1 / (1 + Math.exp(-(a * zs[i] + b)));
        const e = p - ys[i];
        const wgt = p * (1 - p) + 1e-9;
        g0 += e * zs[i]; g1 += e; h00 += wgt * zs[i] * zs[i]; h01 += wgt * zs[i]; h11 += wgt;
      }
      const det = h00 * h11 - h01 * h01;
      if (Math.abs(det) < 1e-12) break;
      const da = (h11 * g0 - h01 * g1) / det, db = (h00 * g1 - h01 * g0) / det;
      let step = 1, L2;
      while (step > 1e-4) { L2 = loss(a - step * da, b - step * db); if (L2 < L) break; step /= 2; }
      if (!(L2 < L)) break;
      a -= step * da; b -= step * db; L = L2;
      if (Math.abs(step * da) < 1e-7 && Math.abs(step * db) < 1e-7) break;
    }
    const A = a / sd, Bc = b - (a * mean) / sd;
    return { a: Math.round(A * 10000) / 10000, b: Math.round(Bc * 10000) / 10000, n, positives: ys.reduce((s, y) => s + y, 0) };
  }

  const pct = (x) => (x * 100).toFixed(1).padStart(5) + '%';
  const fmt = (r) => `${r.label.padEnd(36)} recall@15 ${pct(r.recall15)}  hit@15 ${pct(r.hit15)}  prec@5 ${pct(r.prec5)}`
    + `  MRR ${r.mrr.toFixed(3)}  contra@15 ${pct(r.contra)}  ${r.msPerScene.toFixed(2)} ms/scene`;
  const fmtByKept = (r) => KEPT_BUCKETS.filter((b) => r.byKept[b]).map((b) => {
    const e = r.byKept[b];
    return `${b}: ${e.scenes} scenes, recall@15 ${pct(e.recall15).trim()} (${e.hiddenPerScene.toFixed(1)} hidden/scene)`;
  }).join(' | ');
  const fmtByStudio = (r, withScenes = true) => STUDIO_BUCKETS.filter((b) => r.byStudio[b]).map((b) => {
    const e = r.byStudio[b];
    return withScenes ? `${b}: ${e.scenes} scenes, recall@15 ${pct(e.recall15).trim()}` : `${b}: ${pct(e.recall15).trim()}`;
  }).join(' | ');

  return { evaluate, evaluateWith, evaluatePopularity, fitCalibration, fmt, fmtByKept, fmtByStudio, pct };
}
