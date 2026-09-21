// Held-out evaluation CLI (see src/evalcore.mjs for the protocol and metrics).
//
//   node eval.mjs [--seed=1] [--test=4000] [--holdout=0.5] [--minTags=2]
//                 [--studioMaxN=20] [--subStudioOnly] [--onlyDirector] [--onlyDetails]
//                 [--ablate] [--tune] [--objective=composite] [--quiet]
//                 [--set=build.minTagPairN=10 ...]
//
// Baseline = popularity (tags ranked by base rate). --ablate zeroes one evidence
// group at a time plus a few structural variants. --tune runs coordinate descent
// over the scoring grid on this fold and writes data/tuned.json (report on a
// different --seed afterwards). Writes data/eval.json.
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs, deepSet, clone, makeFold, makeMetrics } from './src/evalcore.mjs';

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)));
const config = JSON.parse(readFileSync(path.join(rootDir, 'config.json'), 'utf8'));
const args = parseArgs(process.argv.slice(2), config);
const E = config.eval || {};
const quiet = !!args.quiet;
const log = (m) => console.log(`[eval] ${m}`);

const rawPath = path.join(rootDir, config.dataDir, 'raw.json');
if (!existsSync(rawPath)) { console.error('no data/raw.json - run `node build/index.mjs` first'); process.exit(1); }
const raw = JSON.parse(readFileSync(rawPath, 'utf8'));

const fold = makeFold(raw, config, {
  seed: args.seed ?? E.seed ?? 1, testN: args.test ?? E.test ?? 4000, holdout: args.holdout ?? E.holdout ?? 0.5,
  minTags: args.minTags ?? E.minTags ?? 2, studioMaxN: args.studioMaxN,
  subStudioOnly: !!args.subStudioOnly, onlyDirector: !!args.onlyDirector, onlyDetails: !!args.onlyDetails,
});
log(fold.describe);
const M = makeMetrics(fold, config);

const results = { seed: fold.seed, test: fold.cases.length, holdout: fold.holdout, summary: fold.summary };
results.baseline = M.evaluatePopularity();
results.full = M.evaluate(config.scoring, 'full model (config.json)');
console.log(M.fmt(results.baseline));
console.log(M.fmt(results.full));
console.log('  by kept tags: ' + M.fmtByKept(results.full));
console.log('  by studio size (train scenes): ' + M.fmtByStudio(results.full));

if (args.ablate) {
  results.ablations = [];
  const groups = Object.keys(config.scoring.weights || {}).filter((k) => config.scoring.weights[k] !== 0);
  for (const g of groups) {
    const s = clone(config.scoring);
    s.weights[g] = 0;
    const r = M.evaluate(s, `  - without ${g}`);
    results.ablations.push(r);
    console.log(M.fmt(r));
  }
  const noShrink = {
    mTag: 0.01, mPerf: 0.01, mYear: 0.01, mStudio: 0.01, mAttr: 0.01, mComp: 0.01, mYearBase: 0.01, mCombo: 0.01,
    mPerfStudio: 0.01,
  };
  const variants = [
    ['  - no date kernel (halfLife=0)', { halfLifeYears: 0 }],
    ['  - no studio hierarchy (sub-studio only)', { studioParent: false }],
    ['  - rank by evidence only', { rankBy: 'evidence' }],
    ['  - no shrinkage (all m=0.01)', noShrink],
  ];
  for (const [label, patch] of variants) {
    const r = M.evaluate(Object.assign(clone(config.scoring), patch), label);
    results.ablations.push(r);
    console.log(M.fmt(r));
    if (/studio/i.test(label)) console.log('      by studio size: ' + M.fmtByStudio(r, false));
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
    mTag: [3, 10, 30, 100],
    mPerf: [3, 10, 30, 100],
    mYear: [2, 5, 15, 50],
    mStudio: [5, 20, 60, 200],
    mAttr: [20, 50, 200, 1000],
    mComp: [20, 50, 200, 1000],
    mYearBase: [30, 100, 300, 1000],
    mCombo: [2, 5, 15, 50],
    mPerfStudio: [2, 5, 15, 50],
    halfLifeYears: [0, 1, 2, 3, 6],
  };
  const objective = args.objective || E.objective || 'composite';
  let best = clone(config.scoring);
  let bestR = M.evaluate(best, 'tune start');
  log(`tuning objective=${objective}, start ${(bestR[objective] * 100).toFixed(2)}`);
  for (let pass = 0; pass < 2; pass++) {
    let improved = false;
    for (const [param, values] of Object.entries(GRID)) {
      for (const v of values) {
        const s = clone(best);
        deepSet(s, param, v);
        const r = M.evaluate(s, `${param}=${v}`);
        if (r[objective] > bestR[objective] + 1e-6) {
          best = s; bestR = r; improved = true;
          if (!quiet) log(`  ${param}=${v} -> ${objective} ${(r[objective] * 100).toFixed(2)}`);
        }
      }
    }
    log(`pass ${pass + 1}: ${objective} ${(bestR[objective] * 100).toFixed(2)}${improved ? '' : ' (no change)'}`);
    if (!improved) break;
  }
  best.calibration = M.fitCalibration(best);
  results.tuned = { scoring: best, result: bestR };
  console.log(M.fmt(Object.assign({}, bestR, { label: 'tuned' })));
  writeFileSync(path.join(rootDir, config.dataDir, 'tuned.json'), JSON.stringify(best, null, 2));
  log(`wrote data/tuned.json with calibration ${JSON.stringify(best.calibration)} (copy into config.json "scoring" to adopt)`);
}

results.calibrationFit = M.fitCalibration(config.scoring);
const has = config.scoring.calibration ? ` (config has ${JSON.stringify(config.scoring.calibration)})` : '';
log(`Platt fit for config.json scoring: ${JSON.stringify(results.calibrationFit)}${has}`);
console.log('\ncalibration (full model, top-15 suggestions; hit = hidden tag):');
for (const b of results.full.calib) {
  if (b.n) console.log(`  p ${b.range}  n=${String(b.n).padStart(6)}  mean p ${M.pct(b.meanP)}  hit rate ${M.pct(b.hitRate)}`);
}
writeFileSync(path.join(rootDir, config.dataDir, 'eval.json'), JSON.stringify(results, null, 2));
log('wrote data/eval.json');
