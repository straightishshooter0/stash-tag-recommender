// Experiment (not plugin code): sentence-embedding kNN as text evidence,
// evaluated on the plugin's held-out folds. For each test scene: cosine kNN
// over the TRAINING scenes' description embeddings (from embed.mjs); the
// neighbours' tags, weighted by softmax(similarity / tau), give
// P^(c | reads like this), shrunk toward the prior; shift = logit P^ - logit
// prior. Combined with the plugin's own logit post hoc, which is identical to
// adding it as an evidence group (the combination is additive in log-odds).
// Rows: popularity, kNN alone (prior + kNN), plugin without text, plugin +
// shipped n-gram text, and each of those + kNN.
//   node knn-eval.mjs <tag> [--seed=1] [--onlyDetails] [--strip=tags,performers]
//        [--K=20,50,100] [--tau=0,0.05] [--m=5] [--cap=4] [--w=0.25,0.5,1] [--base=prior|studio]
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs, clone, makeFold, makeMetrics } from '../../src/evalcore.mjs';
import { recommend, logit, clampP } from '../../src/recommend.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(here, '..', '..');
const config = JSON.parse(readFileSync(path.join(root, 'config.json'), 'utf8'));
const args = parseArgs(process.argv.slice(3), config);
const list = (v, d) => (v != null ? String(v).split(',').map(Number) : d);
const tag = process.argv[2];
const meta = JSON.parse(readFileSync(path.join(here, `emb-${tag}.json`), 'utf8'));
const emb = new Float32Array(readFileSync(path.join(here, `emb-${tag}.bin`)).buffer.slice(0));
const dim = meta.dim;
const rowOf = new Map(meta.ids.map((id, i) => [id, i]));
const raw = JSON.parse(readFileSync(path.join(root, 'data', 'raw.json'), 'utf8'));

const foldOpts = { seed: args.seed ?? 1, testN: args.test ?? 4000, holdout: 0.5, minTags: args.minTags ?? 2, onlyDetails: !!args.onlyDetails };
const fold = makeFold(raw, config, foldOpts);
if (args.strip) {
  const strip = new Set(String(args.strip).split(','));
  for (const cs of fold.cases) {
    if (strip.has('tags')) { for (const t of cs.ctx.tags) cs.held.add(t); cs.ctx.tags = []; }
    if (strip.has('performers')) { cs.ctx.performers = []; cs.ctx.performerInfo = {}; }
    if (strip.has('studio')) cs.ctx.studio = null;
  }
}
console.log(`[knn] ${fold.describe}  model ${meta.model}`);
const M = makeMetrics(fold, config);
const model = fold.model;
const T = model.tags.length;
const tagIdx = new Map(model.tags.map((id, i) => [id, i]));

// Training scenes with an embedding and >= 1 tag.
const testIds = new Set(fold.test.map((r) => r[0]));
const train = [];
for (const r of fold.trainRaw.scenes) {
  const ri = rowOf.get(r[0]);
  if (ri == null || testIds.has(r[0])) continue;
  const tids = [...new Set((r[4] || []).map((t) => tagIdx.get(String(t))).filter((x) => x != null))];
  if (!tids.length) continue;
  train.push([ri, tids]);
}
const nTrain = train.length;
const trainEmb = new Float32Array(nTrain * dim);
for (let i = 0; i < nTrain; i++) trainEmb.set(emb.subarray(train[i][0] * dim, (train[i][0] + 1) * dim), i * dim);
console.log(`[knn] ${nTrain} training scenes with text + tags`);

// Neighbours once (top KMAX by cosine); shifts derived per (K, tau, m, cap).
const KMAX = 100;
const nn = [];
const sims = new Float32Array(nTrain);
const t0 = Date.now();
fold.cases.forEach((cs, ci) => {
  const ri = rowOf.get(fold.test[ci][0]);
  if (ri == null) { nn.push(null); return; }
  const q = emb.subarray(ri * dim, (ri + 1) * dim);
  for (let i = 0; i < nTrain; i++) {
    let s = 0;
    const off = i * dim;
    for (let d = 0; d < dim; d++) s += q[d] * trainEmb[off + d];
    sims[i] = s;
  }
  const idx = Array.from({ length: nTrain }, (_, i) => i).sort((a, b) => sims[b] - sims[a]).slice(0, KMAX);
  nn.push({ idx: Int32Array.from(idx), sim: Float32Array.from(idx.map((i) => sims[i])) });
});
console.log(`[knn] neighbours computed in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
const have = nn.filter(Boolean);
console.log(`[knn] mean cosine of neighbour 1: ${(have.reduce((s, x) => s + x.sim[0], 0) / have.length).toFixed(3)}, neighbour 50: ${(have.reduce((s, x) => s + x.sim[49], 0) / have.length).toFixed(3)}`);

const prior = new Float32Array(T);
for (let c = 0; c < T; c++) prior[c] = clampP(model.base[c] / model.N);
// --base=studio measures the neighbours against the query's studio rate instead
// of the global prior (tested: worse - the prior is the right base).
const baseMode = args.base || 'prior';
const studioCounts = new Map();
if (baseMode === 'studio') {
  for (const r of fold.trainRaw.scenes) {
    if (!r[2]) continue;
    const tids = [...new Set((r[4] || []).map((t) => tagIdx.get(String(t))).filter((x) => x != null))];
    if (!tids.length) continue;
    let e = studioCounts.get(String(r[2]));
    if (!e) { e = { n: 0, c: new Float32Array(T) }; studioCounts.set(String(r[2]), e); }
    e.n++;
    for (const c of tids) e.c[c]++;
  }
}
const mStudio = Number(args.mStudio ?? 5);
function baseFor(cs) {
  if (baseMode !== 'studio' || !cs.ctx.studio || !studioCounts.has(String(cs.ctx.studio))) return prior;
  const e = studioCounts.get(String(cs.ctx.studio));
  const b = new Float32Array(T);
  for (let c = 0; c < T; c++) b[c] = clampP((e.c[c] + mStudio * prior[c]) / (e.n + mStudio));
  return b;
}
function shiftsFor(K, tau, mK, cap) {
  return nn.map((x, ci) => {
    const sh = new Float32Array(T);
    if (!x) return sh;
    const base = baseFor(fold.cases[ci]);
    const w = new Float32Array(K);
    let nEff = 0;
    for (let j = 0; j < K; j++) { w[j] = tau > 0 ? Math.exp((x.sim[j] - x.sim[0]) / tau) : Math.max(0, x.sim[j]); nEff += w[j]; }
    const counts = new Float32Array(T);
    for (let j = 0; j < K; j++) for (const c of train[x.idx[j]][1]) counts[c] += w[j];
    for (let c = 0; c < T; c++) {
      const ph = clampP((counts[c] + mK * base[c]) / (nEff + mK));
      sh[c] = Math.max(-cap, logit(ph) - logit(base[c]));
    }
    return sh;
  });
}

const allCfg = (scoring) => ({ scoring: Object.assign({}, scoring, { topN: T, minP: 0, minRows: 0, calibration: null }) });
const noText = clone(config.scoring); noText.weights = Object.assign({}, noText.weights, { text: 0 });
const caseIndex = new Map(fold.cases.map((cs, i) => [cs, i]));
function runner(scoring, sh, wKnn) {
  const cfg = allCfg(scoring);
  return (cs) => {
    const s = sh[caseIndex.get(cs)];
    const res = recommend(cs.ctx, model, cfg);
    for (const r of res) r.score2 = r.logit + wKnn * s[tagIdx.get(r.tagId)];
    res.sort((a, b) => b.score2 - a.score2);
    return res.slice(0, 15).map((r) => ({ tagId: r.tagId, p: null }));
  };
}
function aloneRunner(sh, wKnn) {
  return (cs) => {
    const s = sh[caseIndex.get(cs)];
    const on = new Set(cs.ctx.tags);
    const rows = [];
    for (let c = 0; c < T; c++) if (!on.has(model.tags[c])) rows.push([c, logit(prior[c]) + wKnn * s[c]]);
    rows.sort((a, b) => b[1] - a[1]);
    return rows.slice(0, 15).map(([c]) => ({ tagId: model.tags[c], p: null }));
  };
}
const pct = (x) => (x * 100).toFixed(1) + '%';
const line = (r) => `${r.label.padEnd(44)} recall@15 ${pct(r.recall15)}  prec@5 ${pct(r.prec5)}  MRR ${r.mrr.toFixed(3)}  contra ${pct(r.contra)}`;
const zero = shiftsFor(1, 0, 5, 4);
console.log(line(M.evaluatePopularity()));
console.log(line(M.evaluateWith(runner(noText, zero, 0), 'plugin, no text')));
console.log(line(M.evaluateWith(runner(config.scoring, zero, 0), 'plugin + n-gram text (shipped)')));
const Ks = list(args.K, [20, 50, 100]), taus = list(args.tau, [0, 0.05]), ws = list(args.w, [0.25, 0.5, 1]);
const mK = Number(args.m ?? 5), cap = Number(args.cap ?? 4);
for (const K of Ks) {
  for (const tau of taus) {
    const sh = shiftsFor(K, tau, mK, cap);
    console.log(line(M.evaluateWith(aloneRunner(sh, 1), `kNN alone K=${K} tau=${tau}`)));
    for (const w of ws) {
      console.log(line(M.evaluateWith(runner(noText, sh, w), `  no text + kNN K=${K} tau=${tau} w=${w}`)));
      console.log(line(M.evaluateWith(runner(config.scoring, sh, w), `  n-gram + kNN K=${K} tau=${tau} w=${w}`)));
    }
  }
}
