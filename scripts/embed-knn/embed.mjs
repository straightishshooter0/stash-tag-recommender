// Experiment (not plugin code): embed every scene description in data/raw.json
// with a sentence-embedding model via transformers.js (ONNX, CPU). Writes
// emb-<tag>.bin (Float32, n x dim, L2-normalised rows) and emb-<tag>.json
// ({ model, dim, ids }) into this directory. Needs `npm install` here and a
// `node build/index.mjs --text` pull.
//   node embed.mjs Xenova/all-MiniLM-L6-v2 minilm [dtype=q8]
import { readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { pipeline, env } from '@huggingface/transformers';

const here = path.dirname(fileURLToPath(import.meta.url));
env.cacheDir = path.join(here, 'models');
env.allowLocalModels = true;
env.localModelPath = here;
const [model, tag] = [process.argv[2], process.argv[3]];
const dtype = process.argv[4] || 'q8';
const raw = JSON.parse(readFileSync(path.join(here, '..', '..', 'data', 'raw.json'), 'utf8'));
const rows = raw.scenes.filter((r) => typeof r[6] === 'string' && r[6].trim().length > 0);
if (!rows.length) { console.error('no scene text in data/raw.json - run `node build/index.mjs --force --text`'); process.exit(1); }
console.log(`${rows.length} scenes with text; model ${model} (${dtype})`);
const t0 = Date.now();
const ext = await pipeline('feature-extraction', model, { dtype });
console.log(`loaded in ${Date.now() - t0} ms`);
const B = 64;
let dim = 0, out = null;
const t1 = Date.now();
for (let i = 0; i < rows.length; i += B) {
  const batch = rows.slice(i, i + B).map((r) => r[6].slice(0, 2000));
  const res = await ext(batch, { pooling: 'mean', normalize: true });
  if (!out) { dim = res.dims[1]; out = new Float32Array(rows.length * dim); }
  out.set(res.data, i * dim);
  if ((i / B) % 50 === 0) console.log(`  ${i}/${rows.length} (${((Date.now() - t1) / 1000).toFixed(0)} s)`);
}
console.log(`embedded in ${((Date.now() - t1) / 1000).toFixed(0)} s, dim ${dim}`);
writeFileSync(path.join(here, `emb-${tag}.bin`), Buffer.from(out.buffer));
writeFileSync(path.join(here, `emb-${tag}.json`), JSON.stringify({ model, dim, ids: rows.map((r) => r[0]) }));
console.log('done');
