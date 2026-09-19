// One-shot build: ingest the live Stash DB (READ-ONLY, cached by fingerprint)
// into data/raw.json, build data/model.json from it, and emit the
// self-contained dist/recommender.js bundle.
//
//   node build/index.mjs            fingerprint check; pull only if the DB changed
//   node build/index.mjs --force    re-pull regardless
//   node build/index.mjs --no-pull  rebuild model + bundle from the cached pull only
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createClient, fetchScenes, fetchPerformers, fetchTags } from '../src/graphql.mjs';
import { buildArtifacts } from '../src/indexer.mjs';

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const config = JSON.parse(readFileSync(path.join(rootDir, 'config.json'), 'utf8'));
const dataDir = path.join(rootDir, config.dataDir);
const distDir = path.join(rootDir, config.distDir);
const args = process.argv.slice(2);
const force = args.includes('--force');
const noPull = args.includes('--no-pull');

const rawPath = path.join(dataDir, 'raw.json');
const modelPath = path.join(dataDir, 'model.json');
const metaPath = path.join(dataDir, 'meta.json');
const log = (msg) => console.log(`[build] ${msg}`);
const mb = (n) => (n / 1048576).toFixed(2) + ' MB';

async function currentFingerprint(client) {
  const sceneCount = (await client.query('{ findScenes(filter:{page:1, per_page:1}){ count } }')).findScenes.count;
  const tagCount = (await client.query('{ findTags(filter:{page:1, per_page:1}){ count } }')).findTags.count;
  const performerCount = (await client.query('{ findPerformers(filter:{page:1, per_page:1}){ count } }')).findPerformers.count;
  let latestUpdatedAt = null;
  try {
    const d = await client.query('{ findScenes(filter:{page:1, per_page:1, sort:"updated_at", direction:DESC}){ scenes { updated_at } } }');
    const sc = d.findScenes.scenes && d.findScenes.scenes[0];
    if (sc) latestUpdatedAt = sc.updated_at;
  } catch { /* older schema — counts only */ }
  return { sceneCount, tagCount, performerCount, latestUpdatedAt };
}

async function pull(client, fp) {
  const progress = (label) => { let last = -1; return (done, total) => { const pct = Math.floor((done / total) * 10); if (pct !== last) { last = pct; log(`${label}: ${done}/${total}`); } }; };
  const tags = [];
  for await (const rows of fetchTags(client, config.perPage, progress('tags'), config.pageDelayMs)) {
    for (const t of rows) tags.push({ id: String(t.id), name: t.name, parents: (t.parents || []).map((x) => String(x.id)), children: (t.children || []).map((x) => String(x.id)) });
  }
  const performers = [];
  for await (const rows of fetchPerformers(client, config.perPage, progress('performers'), config.pageDelayMs)) {
    for (const p of rows) performers.push({ id: String(p.id), name: p.name, gender: p.gender || null, birthdate: p.birthdate || null, hair_color: p.hair_color || null, ethnicity: p.ethnicity || null, tags: (p.tags || []).map((x) => String(x.id)) });
  }
  const scenes = [];
  const studioNames = {};
  const seen = new Set();
  for await (const rows of fetchScenes(client, config.perPage, progress('scenes'), config.pageDelayMs)) {
    for (const sc of rows) {
      if (seen.has(sc.id)) continue; // defensive: pagination repeats
      seen.add(sc.id);
      const sid = sc.studio && sc.studio.id != null ? String(sc.studio.id) : null;
      if (sid) studioNames[sid] = sc.studio.name;
      scenes.push([String(sc.id), sc.date || null, sid, (sc.performers || []).map((p) => String(p.id)), (sc.tags || []).map((t) => String(t.id))]);
    }
  }
  return { pulledAt: new Date().toISOString(), endpoint: config.endpoint, fingerprint: fp, tags, performers, studioNames, scenes };
}

async function main() {
  let meta = null;
  if (existsSync(metaPath) && existsSync(rawPath)) { try { meta = JSON.parse(readFileSync(metaPath, 'utf8')); } catch { meta = null; } }

  let raw = null;
  if (noPull) {
    if (!existsSync(rawPath)) throw new Error('--no-pull but no data/raw.json yet');
    raw = JSON.parse(readFileSync(rawPath, 'utf8'));
    log(`using cached pull from ${raw.pulledAt} (${raw.scenes.length} scenes)`);
  } else {
    const client = createClient(config.endpoint);
    log(`endpoint: ${config.endpoint}`);
    const fp = await currentFingerprint(client);
    log(`live DB: ${fp.sceneCount} scenes, ${fp.tagCount} tags, ${fp.performerCount} performers, latest updated_at=${fp.latestUpdatedAt || 'n/a'}`);
    const m = meta && meta.fingerprint;
    const upToDate = !force && m && m.sceneCount === fp.sceneCount && m.tagCount === fp.tagCount && m.performerCount === fp.performerCount && (!fp.latestUpdatedAt || m.latestUpdatedAt === fp.latestUpdatedAt);
    if (upToDate) {
      log('fingerprint unchanged — reusing data/raw.json (no pull).');
      raw = JSON.parse(readFileSync(rawPath, 'utf8'));
    } else {
      log(meta ? 'fingerprint changed — full re-pull.' : 'no prior pull — full pull.');
      raw = await pull(client, fp);
      mkdirSync(dataDir, { recursive: true });
      writeFileSync(rawPath, JSON.stringify(raw));
      writeFileSync(metaPath, JSON.stringify({ fingerprint: fp, pulledAt: raw.pulledAt, endpoint: config.endpoint }));
      log(`wrote ${rawPath} (${mb(readFileSync(rawPath).length)}): ${raw.scenes.length} scenes, ${raw.tags.length} tags, ${raw.performers.length} performers`);
    }
  }

  const t0 = Date.now();
  const { model, summary } = buildArtifacts(raw, config);
  log(`model built in ${Date.now() - t0} ms: ${JSON.stringify(summary)}`);
  mkdirSync(dataDir, { recursive: true });
  const modelJson = JSON.stringify(model);
  writeFileSync(modelPath, modelJson);
  const sizes = {};
  for (const k of ['cooc', 'studio', 'perf', 'attr', 'comp', 'year', 'combo', 'ps', 'hier', 'names', 'perfNames', 'studioNames']) sizes[k] = mb(JSON.stringify(model[k]).length);
  log(`wrote ${modelPath} (${mb(modelJson.length)}) — ${Object.entries(sizes).map(([k, v]) => `${k} ${v}`).join(', ')}`);

  // Self-contained browser bundle: config + model + scoring core + panel.
  const recommendSrc = readFileSync(path.join(rootDir, 'src', 'recommend.mjs'), 'utf8').replace(/^export /gm, '');
  const uiSrc = readFileSync(path.join(rootDir, 'src', 'ui.js'), 'utf8');
  const bundle = `(function () {
'use strict';
if (window.__TAGREC_LOADED__) return;
window.__TAGREC_LOADED__ = true;

const CONFIG = ${JSON.stringify(config.scoring)};
const MODEL = ${modelJson};

${recommendSrc}
${uiSrc}
})();
`;
  mkdirSync(distDir, { recursive: true });
  const distPath = path.join(distDir, 'recommender.js');
  writeFileSync(distPath, bundle);
  log(`wrote ${distPath} (${mb(bundle.length)})`);
  log('done.');
}

main().catch((err) => { console.error('[build] FAILED:', err); process.exit(1); });
