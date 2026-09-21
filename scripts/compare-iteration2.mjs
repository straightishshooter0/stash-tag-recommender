// One-off experiment, NOT part of the plugin: score another recommender (a
// separate repo with its own indexer and recommend()) on the same held-out
// fold and cases as eval.mjs, with the same metrics. Nothing under src/ or the
// plugin references the other repo; this script imports it dynamically.
//
//   node scripts/compare-iteration2.mjs <path-to-other-repo> [--seed=2] [--test=4000] [--holdout=0.5] [--minTags=2]
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs, makeFold, makeMetrics } from '../src/evalcore.mjs';

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const config = JSON.parse(readFileSync(path.join(rootDir, 'config.json'), 'utf8'));
const argv = process.argv.slice(2);
const otherDir = path.resolve(rootDir, argv.find((a) => !a.startsWith('--')) || '../stash_tag_rec_plugin');
const args = parseArgs(argv.filter((a) => a.startsWith('--')), config);
const raw = JSON.parse(readFileSync(path.join(rootDir, config.dataDir, 'raw.json'), 'utf8'));

const fold = makeFold(raw, config, {
  seed: args.seed ?? 2, testN: args.test ?? 4000, holdout: args.holdout ?? 0.5, minTags: args.minTags ?? 2,
});
console.log(fold.describe);
const M = makeMetrics(fold, config);
console.log(M.fmt(M.evaluatePopularity()));
console.log(M.fmt(M.evaluate(config.scoring, 'current model')));

// The other recommender, built with its own indexer on the same training scenes.
const otherCfg = JSON.parse(readFileSync(path.join(otherDir, 'config.json'), 'utf8'));
const { buildArtifacts: buildOther } = await import(pathToFileURL(path.join(otherDir, 'src', 'indexer.mjs')).href);
const { recommend: recommendOther } = await import(pathToFileURL(path.join(otherDir, 'src', 'recommend.mjs')).href);
const perfName = Object.fromEntries(raw.performers.map((p) => [p.id, p.name]));
const tagName = Object.fromEntries(raw.tags.map((t) => [t.id, t.name]));
async function* otherScenes() {
  for (const r of fold.trainRaw.scenes) {
    yield {
      id: r[0], date: r[1], studio: r[2] ? { id: r[2], name: raw.studioNames[r[2]] } : null,
      tags: (r[4] || []).map((id) => ({ id, name: tagName[id] })),
      performers: (r[3] || []).map((id) => ({ id, name: perfName[id] })),
    };
  }
}
const tagRows = raw.tags.map((t) => ({
  id: t.id, name: t.name, parents: t.parents.map((id) => ({ id })), children: t.children.map((id) => ({ id })),
}));
const { artifacts: otherModel } = await buildOther(otherScenes(), tagRows, raw.performers, otherCfg);
const run = (cs) => recommendOther(
  { tags: cs.ctx.tags, performers: cs.ctx.performers, studio: cs.ctx.studio, date: cs.ctx.date, title: '' },
  otherModel, otherCfg,
).map((r) => ({ tagId: String(r.tagId), p: null }));
console.log(M.fmt(M.evaluateWith(run, `other (${path.basename(otherDir)})`)));
