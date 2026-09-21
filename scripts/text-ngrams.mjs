// Experiment: scene-text evidence with n-grams. OFFLINE (data/raw.json from a
// `node build/index.mjs --text` pull). For each n-gram order it rebuilds the
// model on the training fold with build.text on, then scores the fold with a
// small grid over the text weight / shrinkage / aggregation, alone (prior +
// text) and combined with the rest of the evidence.
//
//   node scripts/text-ngrams.mjs [--orders=1,2,3,5,10] [--seed=1] [--test=4000]
//        [--minTags=2] [--onlyDetails] [--buildOnly] [--quick] [--tag=name]
//        [--w=0.1,0.25] [--m=3,10] [--agg=max,top3]   (scoring grid overrides)
//        [--strip=tags,performers]                     (cold-start fold: score without them)
//        [--set=build.textSubRatio=0.9 ...]
//
// Writes data/text-ngrams-<seed>[-details][-tag].json.
import { readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs, clone, deepSet, makeFold, makeMetrics } from '../src/evalcore.mjs';

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const config = JSON.parse(readFileSync(path.join(rootDir, 'config.json'), 'utf8'));
const args = parseArgs(process.argv.slice(2), config);
const raw = JSON.parse(readFileSync(path.join(rootDir, config.dataDir, 'raw.json'), 'utf8'));
if (!raw.scenes.some((r) => typeof r[6] === 'string' && r[6])) {
  console.error('raw.json has no scene text - run `node build/index.mjs --force --text` first');
  process.exit(1);
}
const orders = String(args.orders || '1,2,3,5,10').split(',').map(Number);
const foldOpts = {
  seed: args.seed ?? 1, testN: args.test ?? 4000, holdout: args.holdout ?? 0.5, minTags: args.minTags ?? 2,
  onlyDetails: !!args.onlyDetails,
};
const log = (m) => console.log(`[text] ${m}`);
const pct = (x) => (x * 100).toFixed(1) + '%';
const line = (r) => `recall@15 ${pct(r.recall15)}  prec@5 ${pct(r.prec5)}  MRR ${r.mrr.toFixed(3)}  contra ${pct(r.contra)}  composite ${pct(r.composite)}`;

const list = (v, d) => (v ? String(v).split(',') : d);
const grid = args.quick
  ? { w: [0.5, 1], m: [30], agg: ['max', 'top3'] }
  : { w: list(args.w, ['0.25', '0.5', '1', '1.5']).map(Number), m: list(args.m, ['10', '30', '100']).map(Number), agg: list(args.agg, ['max', 'top3', 'sum']) };

const results = { seed: foldOpts.seed, opts: foldOpts, build: config.build, orders: {} };
let reference = null;
for (const order of orders) {
  const cfg = clone(config);
  cfg.build.text = true;
  cfg.build.textNgramOrder = order;
  const t0 = Date.now();
  const fold = makeFold(raw, cfg, foldOpts);
  const buildMs = Date.now() - t0;
  // --strip=tags,performers[,studio]: a cold-start fold - the listed context is
  // removed from every case (stripped tags join the hidden set), so the scene is
  // scored from what a fresh scrape would have: studio, date and description.
  if (args.strip) {
    const strip = new Set(String(args.strip).split(','));
    for (const cs of fold.cases) {
      if (strip.has('tags')) { for (const t of cs.ctx.tags) cs.held.add(t); cs.ctx.tags = []; }
      if (strip.has('performers')) { cs.ctx.performers = []; cs.ctx.performerInfo = {}; }
      if (strip.has('studio')) cs.ctx.studio = null;
    }
  }
  const textBytes = JSON.stringify(fold.model.text).length;
  const byOrder = {};
  for (const g of Object.keys(fold.model.text)) { const k = g.split(' ').length; byOrder[k] = (byOrder[k] || 0) + 1; }
  log(`order ${order}: ${fold.describe}`);
  log(`  text tables ${Object.keys(fold.model.text).length} (${JSON.stringify(byOrder)}), ${(textBytes / 1048576).toFixed(2)} MB, fold build ${buildMs} ms`);
  const R = { order, buildMs, textTables: Object.keys(fold.model.text).length, byOrder, textBytes };
  results.orders[order] = R;
  if (args.buildOnly) continue;

  const M = makeMetrics(fold, cfg);
  if (!reference) {
    reference = { popularity: M.evaluatePopularity(), noText: M.evaluate(Object.assign(clone(cfg.scoring), { weights: Object.assign({}, cfg.scoring.weights, { text: 0 }) }), 'no text') };
    log(`  popularity  ${line(reference.popularity)}`);
    log(`  no text     ${line(reference.noText)}`);
    results.reference = reference;
  }
  // Text alone: prior + text evidence only.
  let bestAlone = null;
  for (const m of grid.m) {
    for (const agg of grid.agg) {
      const s = clone(cfg.scoring);
      for (const k of Object.keys(s.weights)) s.weights[k] = 0;
      s.weights.text = 1; s.mText = m; s.textAgg = agg;
      const r = M.evaluate(s, `alone m=${m} ${agg}`);
      if (!bestAlone || r.recall15 > bestAlone.recall15) bestAlone = r;
    }
  }
  log(`  text alone  ${line(bestAlone)}  [${bestAlone.label}]`);
  // Combined: full model + text.
  let best = null;
  const all = [];
  for (const w of grid.w) {
    for (const m of grid.m) {
      for (const agg of grid.agg) {
        const s = clone(cfg.scoring);
        deepSet(s, 'weights.text', w); s.mText = m; s.textAgg = agg;
        const r = M.evaluate(s, `w=${w} m=${m} ${agg}`);
        all.push({ w, m, agg, recall15: r.recall15, prec5: r.prec5, mrr: r.mrr, contra: r.contra, composite: r.composite });
        if (!best || r.composite > best.composite) best = r;
      }
    }
  }
  log(`  combined    ${line(best)}  [${best.label}]  (vs no text: ${((best.recall15 - reference.noText.recall15) * 100).toFixed(2)} recall, ${((best.composite - reference.noText.composite) * 100).toFixed(2)} composite)`);
  log('  by kept tags: ' + M.fmtByKept(best));
  Object.assign(R, { alone: bestAlone, best, all });
}
const outPath = path.join(rootDir, config.dataDir,
  `text-ngrams-${foldOpts.seed}${foldOpts.onlyDetails ? '-details' : ''}${args.strip ? '-cold' : ''}${args.tag ? '-' + args.tag : ''}.json`);
writeFileSync(outPath, JSON.stringify(results, null, 2));
log(`wrote ${path.relative(rootDir, outPath)}`);
