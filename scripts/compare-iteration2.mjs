// One-off experiment, NOT part of the plugin: score the iteration-2 plugin
// (a separate repo with its own indexer and recommend()) on the same held-out
// fold and cases as eval.mjs, with the same metrics. Standalone on purpose -
// nothing under src/ or the plugin references the old repo.
//
//   node scripts/compare-iteration2.mjs <path-to-old-repo> [--seed=2] [--test=4000] [--holdout=0.5] [--minTags=2]
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { buildArtifacts } from '../src/indexer.mjs';
import { recommend } from '../src/recommend.mjs';

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const config = JSON.parse(readFileSync(path.join(rootDir, 'config.json'), 'utf8'));
const argv = process.argv.slice(2);
const oldDir = path.resolve(rootDir, argv.find((a) => !a.startsWith('--')) || '../stash_tag_rec_plugin');
const args = Object.fromEntries(argv.filter((a) => a.startsWith('--')).map((a) => { const m = a.match(/^--([^=]+)(?:=(.*))?$/); return [m[1], m[2] ?? true]; }));
const seed = Number(args.seed ?? 2), testN = Number(args.test ?? 4000), holdout = Number(args.holdout ?? 0.5), minTags = Math.max(2, Number(args.minTags ?? 2));

// Same fold construction as eval.mjs (same PRNG, same seeds -> same cases).
function mulberry32(a) { return function () { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const shuffle = (arr, rng) => { for (let i = arr.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [arr[i], arr[j]] = [arr[j], arr[i]]; } return arr; };
const raw = JSON.parse(readFileSync(path.join(rootDir, config.dataDir, 'raw.json'), 'utf8'));
const tagSet = new Set(raw.tags.map((t) => String(t.id)));
const eligible = raw.scenes.filter((r) => new Set((r[4] || []).filter((t) => tagSet.has(String(t)))).size >= minTags);
shuffle(eligible, mulberry32(seed));
const test = eligible.slice(0, Math.min(testN, eligible.length));
const testIds = new Set(test.map((r) => r[0]));
const trainRaw = Object.assign({}, raw, { scenes: raw.scenes.filter((r) => !testIds.has(r[0])) });
const perfInfoAll = Object.fromEntries(raw.performers.map((p) => [String(p.id), { name: p.name, gender: p.gender, birthdate: p.birthdate, hair_color: p.hair_color, ethnicity: p.ethnicity, tags: p.tags || [] }]));
const cases = test.map((r, i) => {
  const rng = mulberry32(seed * 1000003 + i);
  const tags = shuffle([...new Set((r[4] || []).map(String).filter((t) => tagSet.has(t)))], rng);
  let k = Math.max(1, Math.round(holdout * tags.length)); if (k >= tags.length) k = tags.length - 1;
  const performerInfo = {}; for (const p of r[3] || []) if (perfInfoAll[String(p)]) performerInfo[String(p)] = perfInfoAll[String(p)];
  return { held: new Set(tags.slice(0, k)), ctx: { tags: tags.slice(k), performers: (r[3] || []).map(String), studio: r[2], date: r[1], performerInfo } };
});

const metrics = (label, run) => {
  let n = 0, recall = 0, hit = 0, prec5 = 0, mrr = 0; const t0 = Date.now();
  for (const cs of cases) {
    const top = run(cs).slice(0, 15); n++;
    const hits = top.filter((id) => cs.held.has(id));
    recall += hits.length / cs.held.size; hit += hits.length ? 1 : 0;
    prec5 += top.slice(0, 5).filter((id) => cs.held.has(id)).length / 5;
    const rank = top.findIndex((id) => cs.held.has(id)); mrr += rank >= 0 ? 1 / (rank + 1) : 0;
  }
  const pct = (x) => (x * 100).toFixed(1).padStart(5) + '%';
  console.log(`${label.padEnd(34)} recall@15 ${pct(recall / n)}  hit@15 ${pct(hit / n)}  prec@5 ${pct(prec5 / n)}  MRR ${(mrr / n).toFixed(3)}  ${((Date.now() - t0) / n).toFixed(2)} ms/scene`);
};

console.log(`fold seed=${seed}: ${cases.length} test scenes (>= ${minTags} tags)`);
const { model } = buildArtifacts(trainRaw, config);
metrics('current model', (cs) => recommend(cs.ctx, model, config).map((r) => r.tagId));

const oldCfg = JSON.parse(readFileSync(path.join(oldDir, 'config.json'), 'utf8'));
const { buildArtifacts: buildOld } = await import(pathToFileURL(path.join(oldDir, 'src', 'indexer.mjs')).href);
const { recommend: recommendOld } = await import(pathToFileURL(path.join(oldDir, 'src', 'recommend.mjs')).href);
const perfName = Object.fromEntries(raw.performers.map((p) => [p.id, p.name]));
const tagName = Object.fromEntries(raw.tags.map((t) => [t.id, t.name]));
async function* oldScenes() {
  for (const r of trainRaw.scenes) yield { id: r[0], date: r[1], studio: r[2] ? { id: r[2], name: raw.studioNames[r[2]] } : null, tags: (r[4] || []).map((id) => ({ id, name: tagName[id] })), performers: (r[3] || []).map((id) => ({ id, name: perfName[id] })) };
}
const tagRows = raw.tags.map((t) => ({ id: t.id, name: t.name, parents: t.parents.map((id) => ({ id })), children: t.children.map((id) => ({ id })) }));
const { artifacts: oldModel } = await buildOld(oldScenes(), tagRows, raw.performers, oldCfg);
metrics(`iteration 2 (${path.basename(oldDir)})`, (cs) => recommendOld({ tags: cs.ctx.tags, performers: cs.ctx.performers, studio: cs.ctx.studio, date: cs.ctx.date, title: '' }, oldModel, oldCfg).map((r) => String(r.tagId)));
