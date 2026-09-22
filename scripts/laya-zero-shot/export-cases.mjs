// Export held-out cases for the Laya experiment: description-only fold, the
// scene's description, kept/held tags, and the plugin's ranked candidates with
// logits (all tags, no floor), so Python only has to attach a probability per
// (scene, tag) and Node can score the combinations.
//   node export-cases.mjs [--seed=1] [--n=1000] [--strip=tags,performers]
import { readFileSync, writeFileSync } from 'node:fs';
import { parseArgs, makeFold } from '../../src/evalcore.mjs';
import { recommend } from '../../src/recommend.mjs';

import path from 'node:path'; import { fileURLToPath } from 'node:url';
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', '..') + '/';
const config = JSON.parse(readFileSync(root + 'config.json', 'utf8'));
const args = parseArgs(process.argv.slice(2), config);
const raw = JSON.parse(readFileSync(root + 'data/raw.json', 'utf8'));
const n = Number(args.n ?? 1000);
const fold = makeFold(raw, config, { seed: args.seed ?? 1, testN: 4000, holdout: 0.5, minTags: 2, onlyDetails: true });
if (args.strip) {
  const strip = new Set(String(args.strip).split(','));
  for (const cs of fold.cases) {
    if (strip.has('tags')) { for (const t of cs.ctx.tags) cs.held.add(t); cs.ctx.tags = []; }
    if (strip.has('performers')) { cs.ctx.performers = []; cs.ctx.performerInfo = {}; }
  }
}
const model = fold.model;
const T = model.tags.length;
const nameOf = new Map(model.tags.map((id, i) => [id, model.names[i]]));
const aliasOf = new Map(raw.tags.map((t) => [String(t.id), t.aliases || []]));
const cfgAll = { scoring: Object.assign({}, config.scoring, { topN: T, minP: 0, minRows: 0, calibration: null }) };
const cfgNoText = { scoring: Object.assign({}, cfgAll.scoring, { weights: Object.assign({}, config.scoring.weights, { text: 0 }) }) };
const cases = fold.cases.slice(0, n).map((cs, i) => {
  const withText = recommend(cs.ctx, model, cfgAll).map((r) => [r.tagId, +r.logit.toFixed(4)]);
  const noText = recommend(cs.ctx, model, cfgNoText).map((r) => [r.tagId, +r.logit.toFixed(4)]);
  return {
    id: fold.test[i][0], details: cs.ctx.details.slice(0, 3000), kept: cs.ctx.tags, held: [...cs.held],
    withText, noText,
  };
});
const out = {
  describe: fold.describe, N: model.N, base: model.base,
  tags: model.tags.map((id) => ({ id, name: nameOf.get(id), aliases: aliasOf.get(id) || [] })),
  cases,
};
const file = `laya-cases-seed${args.seed ?? 1}${args.strip ? '-cold' : ''}.json`;
writeFileSync(file, JSON.stringify(out));
console.log(`wrote ${file}: ${cases.length} cases, ${T} tags; ${fold.describe}`);
