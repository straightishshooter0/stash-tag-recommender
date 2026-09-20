// Held-out evaluation of the recommender. OFFLINE and read-only: works from the
// cached pull (data/raw.json), never touches the live instance.
//
//   node eval.mjs [--seed=1] [--test=4000] [--holdout=0.5] [--ablate] [--tune] [--quiet]
//
// Protocol: sample `test` tagged scenes (>= 2 tags) as a held-out fold; build the
// model on the remaining scenes only; for each test scene hide a random
// `holdout` fraction of its tags (at least 1 hidden, at least 1 kept) and score
// from the kept tags + performers + studio + date. Metrics over the hidden tags:
//   recall@15  fraction of hidden tags in the top 15          (primary)
//   hit@15     scenes with at least one hidden tag in the top 15
//   prec@5     fraction of the top 5 that are hidden tags
//   MRR@15     1/rank of the first hidden tag
//   calibration: hidden-tag rate per predicted-probability bucket (a lower bound,
//                since a suggested tag that is not on the scene may just be untagged)
// Baseline = popularity (tags ranked by base rate). --ablate zeroes one evidence
// group at a time. --tune runs coordinate descent over the scoring grid on this
// fold and writes data/tuned.json (use a different --seed to report afterwards).
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildArtifacts } from './src/indexer.mjs';
import { recommend } from './src/recommend.mjs';

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)));
const config = JSON.parse(readFileSync(path.join(rootDir, 'config.json'), 'utf8'));
const args = Object.fromEntries(process.argv.slice(2).filter((a) => !a.startsWith('--set=')).map((a) => { const m = a.match(/^--([^=]+)(?:=(.*))?$/); return m ? [m[1], m[2] ?? true] : [a, true]; }));
// --set=build.minTagPairN=10 (repeatable): override any config value for this run,
// so build-time parameters can be swept without editing config.json.
for (const a of process.argv.slice(2).filter((a) => a.startsWith('--set='))) {
  const m = a.slice(6).match(/^([^=]+)=(.*)$/); if (!m) continue;
  const parts = m[1].split('.'); let o = config;
  for (const k of parts.slice(0, -1)) o = o[k] = o[k] || {};
  const v = m[2]; o[parts[parts.length - 1]] = v === 'true' ? true : v === 'false' ? false : isNaN(Number(v)) ? v : Number(v);
}
const E = config.eval || {};
const seed = Number(args.seed ?? E.seed ?? 1);
const testN = Number(args.test ?? E.test ?? 4000);
const holdout = Number(args.holdout ?? E.holdout ?? 0.5);
const quiet = !!args.quiet;
const log = (m) => console.log(`[eval] ${m}`);

function mulberry32(a) {
  return function () { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function shuffle(arr, rng) { for (let i = arr.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [arr[i], arr[j]] = [arr[j], arr[i]]; } return arr; }

const rawPath = path.join(rootDir, config.dataDir, 'raw.json');
if (!existsSync(rawPath)) { console.error('no data/raw.json - run `node build/index.mjs` first'); process.exit(1); }
const raw = JSON.parse(readFileSync(rawPath, 'utf8'));
const tagSet = new Set(raw.tags.map((t) => String(t.id)));
const perfInfoAll = {};
for (const p of raw.performers) perfInfoAll[String(p.id)] = { name: p.name, gender: p.gender, birthdate: p.birthdate, hair_color: p.hair_color, ethnicity: p.ethnicity, tags: p.tags || [] };

// --- fold --------------------------------------------------------------------
const minTags = Math.max(2, Number(args.minTags ?? E.minTags ?? 2)); // --minTags=N restricts the fold to richer scenes
// --studioMaxN=N: only scenes whose studio has at most N tagged scenes (small studios);
// --onlyDirector: only scenes with a director. Population-specific folds for features that
// only touch part of the library.
const studioMaxN = args.studioMaxN != null ? Number(args.studioMaxN) : null;
const onlyDirector = !!args.onlyDirector;
const onlyDetails = !!args.onlyDetails; // only scenes with >= 10 text tokens (a real description)
const subStudioOnly = !!args.subStudioOnly; // only scenes whose studio has a parent network
const allStudioN = {};
for (const r of raw.scenes) if (r[2] && (r[4] || []).some((t) => tagSet.has(String(t)))) allStudioN[r[2]] = (allStudioN[r[2]] || 0) + 1;
const hasParent = new Set((raw.studios || []).filter((s) => s.parent).map((s) => String(s.id)));
const eligible = raw.scenes.filter((r) => new Set((r[4] || []).filter((t) => tagSet.has(String(t)))).size >= minTags
  && (studioMaxN == null || (r[2] && (allStudioN[r[2]] || 0) <= studioMaxN))
  && (!subStudioOnly || (r[2] && hasParent.has(String(r[2]))))
  && (!onlyDirector || !!r[5])
  && (!onlyDetails || (r[6] || []).length >= 10));
shuffle(eligible, mulberry32(seed));
const test = eligible.slice(0, Math.min(testN, eligible.length));
const testIds = new Set(test.map((r) => r[0]));
const trainRaw = Object.assign({}, raw, { scenes: raw.scenes.filter((r) => !testIds.has(r[0])) });
const tBuild = Date.now();
const { model, summary } = buildArtifacts(trainRaw, config);
log(`fold seed=${seed}: ${test.length} test scenes (>= ${minTags} tags${studioMaxN != null ? `, studio <= ${studioMaxN} scenes` : ''}${onlyDirector ? ', with director' : ''}${onlyDetails ? ', with description' : ''}), model on ${summary.scenesTagged} tagged train scenes (${Date.now() - tBuild} ms)`);

const cases = test.map((r, i) => {
  const rng = mulberry32(seed * 1000003 + i);
  const tags = shuffle([...new Set((r[4] || []).map(String).filter((t) => tagSet.has(t)))], rng);
  let k = Math.max(1, Math.round(holdout * tags.length));
  if (k >= tags.length) k = tags.length - 1;
  const performerInfo = {};
  for (const p of r[3] || []) if (perfInfoAll[String(p)]) performerInfo[String(p)] = perfInfoAll[String(p)];
  const textTokens = (r[6] || []).map((i) => raw.vocab[i]).filter(Boolean);
  return { held: new Set(tags.slice(0, k)), ctx: { tags: tags.slice(k), performers: (r[3] || []).map(String), studio: r[2], date: r[1], director: r[5] || null, textTokens, performerInfo } };
});

// --- metrics -----------------------------------------------------------------
// contradiction@15: share of top-15 suggestions that a KEPT tag strongly
// contradicts in the training fold - co-occurrence rate below prior/4 where at
// least `minExpected` co-occurrences were expected. Full (untruncated) counts.
const T = model.tags.length;
const tagIdx = new Map(model.tags.map((id, i) => [id, i]));
const fullCooc = new Map(); // a*T+b -> count (a<b), over train scenes
const trainTagN = new Array(T).fill(0);
for (const r of trainRaw.scenes) {
  const tids = [...new Set((r[4] || []).map((t) => tagIdx.get(String(t))).filter((x) => x != null))].sort((a, b) => a - b);
  if (!tids.length) continue;
  for (const c of tids) trainTagN[c]++;
  for (let i = 0; i < tids.length; i++) for (let j = i + 1; j < tids.length; j++) { const k = tids[i] * T + tids[j]; fullCooc.set(k, (fullCooc.get(k) || 0) + 1); }
}
const contradicted = (keptIds, cId, minExpected = 5) => {
  const c = tagIdx.get(cId); if (c == null) return false;
  const pc = trainTagN[c] / model.N;
  for (const kid of keptIds) {
    const t = tagIdx.get(kid); if (t == null) continue;
    if (trainTagN[t] * pc < minExpected) continue;
    const count = fullCooc.get(t < c ? t * T + c : c * T + t) || 0;
    if (count / trainTagN[t] < pc / 4) return true;
  }
  return false;
};

const BUCKETS = [0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.01];
// Breakdown by how many tags the scorer could see (kept tags), since 2-3 tag
// scenes are scored from 1-2 tags and are the hard cases; and by the size of
// the scene's studio in the training fold (sub-studios are mostly tiny).
const keptBucket = (k) => (k <= 1 ? '1' : k <= 3 ? '2-3' : k <= 6 ? '4-6' : '7+');
const trainStudioN = {};
for (const r of trainRaw.scenes) if (r[2] && (r[4] || []).length) trainStudioN[r[2]] = (trainStudioN[r[2]] || 0) + 1;
const studioBucket = (sid) => { if (!sid) return 'none'; const n = trainStudioN[sid] || 0; return n < 20 ? '<20' : n < 200 ? '20-199' : '200+'; };
function fresh() { return { n: 0, recall15: 0, hit15: 0, prec5: 0, mrr: 0, contra: 0, byKept: {}, byStudio: {}, calib: BUCKETS.slice(0, -1).map((lo, i) => ({ lo, hi: BUCKETS[i + 1], n: 0, hits: 0, psum: 0 })) }; }
function tally(M, held, top, kept, studioId) {
  M.n++;
  if (kept) M.contra += top.filter((r) => contradicted(kept, r.tagId)).length / Math.max(1, top.length);
  const hits = top.filter((r) => held.has(r.tagId));
  if (kept) { const b = keptBucket(kept.length); const e = M.byKept[b] || (M.byKept[b] = { n: 0, recall: 0, hidden: 0 }); e.n++; e.recall += hits.length / held.size; e.hidden += held.size; }
  { const b = studioBucket(studioId); const e = M.byStudio[b] || (M.byStudio[b] = { n: 0, recall: 0 }); e.n++; e.recall += hits.length / held.size; }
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
    label, n: M.n, recall15: M.recall15 / M.n, hit15: M.hit15 / M.n, prec5: M.prec5 / M.n, mrr: M.mrr / M.n, contra, msPerScene: ms / M.n,
    composite: M.recall15 / M.n - (E.contraPenalty ?? 1) * contra,
    byKept: Object.fromEntries(Object.entries(M.byKept).map(([b, e]) => [b, { scenes: e.n, recall15: e.recall / e.n, hiddenPerScene: e.hidden / e.n }])),
    byStudio: Object.fromEntries(Object.entries(M.byStudio).map(([b, e]) => [b, { scenes: e.n, recall15: e.recall / e.n }])),
    calib: M.calib.map((b) => ({ range: `${b.lo.toFixed(2)}-${Math.min(b.hi, 1).toFixed(2)}`, n: b.n, meanP: b.n ? b.psum / b.n : null, hitRate: b.n ? b.hits / b.n : null })),
  };
}

function evaluate(scoring, label) {
  const M = fresh(); const t = Date.now();
  const cfg = { scoring: Object.assign({}, scoring, { topN: 15 }) };
  for (const cs of cases) tally(M, cs.held, recommend(cs.ctx, model, cfg), cs.ctx.tags, cs.ctx.studio);
  return finish(M, label, Date.now() - t);
}
// Platt scaling: fit p = sigmoid(a * logit + b) to (raw logit, hidden-tag hit)
// pairs over the top-15 suggestions, by Newton-Raphson on the 2-parameter logistic loss.
function fitCalibration(scoring) {
  const cfg = { scoring: Object.assign({}, scoring, { topN: 15, calibration: null, minP: 0 }) };
  const xs = [], ys = [];
  for (const cs of cases) for (const r of recommend(cs.ctx, model, cfg)) { xs.push(r.logit); ys.push(cs.held.has(r.tagId) ? 1 : 0); }
  // Standardise x, damped Newton with backtracking on the log-loss, map back.
  const n = xs.length;
  const mean = xs.reduce((s, x) => s + x, 0) / n;
  const sd = Math.sqrt(xs.reduce((s, x) => s + (x - mean) * (x - mean), 0) / n) || 1;
  const zs = xs.map((x) => (x - mean) / sd);
  const loss = (a, b) => { let l = 0; for (let i = 0; i < n; i++) { const t = a * zs[i] + b; l += Math.max(t, 0) - t * ys[i] + Math.log(1 + Math.exp(-Math.abs(t))); } return l; };
  let a = 1, b = 0, L = loss(a, b);
  for (let it = 0; it < 50; it++) {
    let g0 = 0, g1 = 0, h00 = 0, h01 = 0, h11 = 0;
    for (let i = 0; i < n; i++) {
      const p = 1 / (1 + Math.exp(-(a * zs[i] + b))); const e = p - ys[i]; const wgt = p * (1 - p) + 1e-9;
      g0 += e * zs[i]; g1 += e; h00 += wgt * zs[i] * zs[i]; h01 += wgt * zs[i]; h11 += wgt;
    }
    const det = h00 * h11 - h01 * h01; if (Math.abs(det) < 1e-12) break;
    let da = (h11 * g0 - h01 * g1) / det, db = (h00 * g1 - h01 * g0) / det;
    let step = 1, L2;
    while (step > 1e-4) { L2 = loss(a - step * da, b - step * db); if (L2 < L) break; step /= 2; }
    if (!(L2 < L)) break;
    a -= step * da; b -= step * db; L = L2;
    if (Math.abs(step * da) < 1e-7 && Math.abs(step * db) < 1e-7) break;
  }
  const A = a / sd, Bc = b - (a * mean) / sd;
  return { a: Math.round(A * 10000) / 10000, b: Math.round(Bc * 10000) / 10000, n, positives: ys.reduce((s, y) => s + y, 0) };
}

function evaluatePopularity() {
  const M = fresh(); const t = Date.now();
  const order = model.base.map((n, i) => [i, n]).sort((a, b) => b[1] - a[1]);
  for (const cs of cases) {
    const kept = new Set(cs.ctx.tags);
    const top = [];
    for (const [ci] of order) { const id = model.tags[ci]; if (kept.has(id)) continue; top.push({ tagId: id, p: null }); if (top.length === 15) break; }
    tally(M, cs.held, top, cs.ctx.tags, cs.ctx.studio);
  }
  return finish(M, 'popularity baseline', Date.now() - t);
}

const pct = (x) => (x * 100).toFixed(1).padStart(5) + '%';
const fmt = (r) => `${r.label.padEnd(36)} recall@15 ${pct(r.recall15)}  hit@15 ${pct(r.hit15)}  prec@5 ${pct(r.prec5)}  MRR ${r.mrr.toFixed(3)}  contra@15 ${pct(r.contra)}  ${r.msPerScene.toFixed(2)} ms/scene`;
const deepSet = (obj, dotted, v) => { const parts = dotted.split('.'); let o = obj; for (const k of parts.slice(0, -1)) o = o[k] = Object.assign({}, o[k]); o[parts[parts.length - 1]] = v; };
const clone = (s) => JSON.parse(JSON.stringify(s));

const results = { seed, test: cases.length, holdout, summary };
results.baseline = evaluatePopularity();
results.full = evaluate(config.scoring, 'full model (config.json)');
console.log(fmt(results.baseline));
console.log(fmt(results.full));
console.log('  by kept tags: ' + ['1', '2-3', '4-6', '7+'].filter((b) => results.full.byKept[b]).map((b) => { const e = results.full.byKept[b]; return `${b}: ${e.scenes} scenes, recall@15 ${pct(e.recall15).trim()} (${e.hiddenPerScene.toFixed(1)} hidden/scene)`; }).join(' | '));
console.log('  by studio size (train scenes): ' + ['none', '<20', '20-199', '200+'].filter((b) => results.full.byStudio[b]).map((b) => { const e = results.full.byStudio[b]; return `${b}: ${e.scenes} scenes, recall@15 ${pct(e.recall15).trim()}`; }).join(' | '));

if (args.ablate) {
  results.ablations = [];
  const groups = Object.keys(config.scoring.weights || {}).filter((k) => config.scoring.weights[k] !== 0);
  for (const g of groups) {
    const s = clone(config.scoring); s.weights[g] = 0;
    const r = evaluate(s, `  - without ${g}`); results.ablations.push(r); console.log(fmt(r));
  }
  const variants = [
    ['  - no date kernel (halfLife=0)', { halfLifeYears: 0 }],
    ['  - no studio hierarchy (sub-studio only)', { studioParent: false }],
    ['  - rank by evidence only', { rankBy: 'evidence' }],
    ['  - no shrinkage (all m=0.01)', { mTag: 0.01, mPerf: 0.01, mYear: 0.01, mStudio: 0.01, mAttr: 0.01, mComp: 0.01, mYearBase: 0.01, mCombo: 0.01, mPerfStudio: 0.01 }],
  ];
  for (const [label, patch] of variants) {
    const r = evaluate(Object.assign(clone(config.scoring), patch), label); results.ablations.push(r); console.log(fmt(r));
    if (/studio/i.test(label)) console.log('      by studio size: ' + ['none', '<20', '20-199', '200+'].filter((b) => r.byStudio[b]).map((b) => `${b}: ${pct(r.byStudio[b].recall15).trim()}`).join(' | '));
  }
}

if (args.tune) {
  const GRID = {
    attrAgg: ['sum', 'mean', 'max'],
    'weights.tag': [0.3, 0.5, 0.7, 1.0, 1.5],
    'weights.performer': [0.5, 0.75, 1, 1.5],
    'weights.attr': [0.25, 0.5, 0.75, 1, 1.5],
    'weights.studio': [0.5, 0.75, 1, 1.5],
    'weights.comp': [0.25, 0.5, 1, 1.5],
    'weights.year': [0, 0.25, 0.5, 1],
    'weights.combo': [0, 0.5, 1, 1.5],
    'weights.perfStudio': [0, 0.5, 1, 1.5],
    'weights.hierarchy': [0, 0.5, 1, 2, 3],
    'weights.tagNeg': [0, 0.5, 1, 1.5, 2],
    'weights.studioNeg': [0, 0.5, 1, 1.5, 2],
    negCap: [2, 4, 8],
    'weights.tagComp': [0, 0.5, 1, 1.5],
    'weights.studioTag': [0, 0.5, 1, 1.5],
    'weights.tagPair': [0, 0.5, 1, 1.5],
    'weights.tagTriple': [0, 0.5, 1, 1.5],
    'weights.director': [0, 0.5, 1, 1.5],
    mDirector: [3, 10, 30],
    'weights.text': [0, 0.25, 0.5, 1, 1.5],
    mText: [3, 10, 30, 100],
    textAgg: ['sum', 'max', 'top3'],
    mTagComp: [3, 10, 30],
    mStudioTag: [3, 10, 30],
    mTagPair: [3, 10, 30],
    mTagTriple: [3, 10, 30],
    negCapComp: [3, 6, 10],
    mTag: [3, 10, 30, 100], mPerf: [3, 10, 30, 100], mYear: [2, 5, 15, 50], mStudio: [5, 20, 60, 200],
    mAttr: [20, 50, 200, 1000], mComp: [20, 50, 200, 1000], mYearBase: [30, 100, 300, 1000], mCombo: [2, 5, 15, 50], mPerfStudio: [2, 5, 15, 50],
    halfLifeYears: [0, 1, 2, 3, 6],
  };
  const objective = args.objective || E.objective || 'composite'; // recall15 - contraPenalty * contra@15
  let best = clone(config.scoring); let bestR = evaluate(best, 'tune start');
  log(`tuning objective=${objective}, start ${(bestR[objective] * 100).toFixed(2)}`);
  for (let pass = 0; pass < 2; pass++) {
    let improved = false;
    for (const [param, values] of Object.entries(GRID)) {
      for (const v of values) {
        const s = clone(best); deepSet(s, param, v);
        const r = evaluate(s, `${param}=${v}`);
        if (r[objective] > bestR[objective] + 1e-6) { best = s; bestR = r; improved = true; if (!quiet) log(`  ${param}=${v} -> ${objective} ${(r[objective] * 100).toFixed(2)}`); }
      }
    }
    log(`pass ${pass + 1}: ${objective} ${(bestR[objective] * 100).toFixed(2)}${improved ? '' : ' (no change)'}`);
    if (!improved) break;
  }
  best.calibration = fitCalibration(best);
  results.tuned = { scoring: best, result: bestR };
  console.log(fmt(Object.assign({}, bestR, { label: 'tuned' })));
  writeFileSync(path.join(rootDir, config.dataDir, 'tuned.json'), JSON.stringify(best, null, 2));
  log(`wrote data/tuned.json with calibration ${JSON.stringify(best.calibration)} (copy into config.json "scoring" to adopt)`);
}

results.calibrationFit = fitCalibration(config.scoring);
log(`Platt fit for config.json scoring: ${JSON.stringify(results.calibrationFit)}${config.scoring.calibration ? ` (config has ${JSON.stringify(config.scoring.calibration)})` : ''}`);
console.log('\ncalibration (full model, top-15 suggestions; hit = hidden tag):');
for (const b of results.full.calib) if (b.n) console.log(`  p ${b.range}  n=${String(b.n).padStart(6)}  mean p ${pct(b.meanP)}  hit rate ${pct(b.hitRate)}`);
writeFileSync(path.join(rootDir, config.dataDir, 'eval.json'), JSON.stringify(results, null, 2));
log('wrote data/eval.json');
