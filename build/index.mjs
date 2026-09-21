// Developer build: pull the library (READ-ONLY, cached by fingerprint) into
// data/raw.json, build data/model.json from it (for eval/check/server), and
// emit dist/recommender.js. The bundle contains CODE ONLY: the installed
// plugin pulls and builds its own model in the browser (src/worker.js) using
// the same indexer, so nothing has to run on the Stash host.
//
//   node build/index.mjs            fingerprint check; pull only if the DB changed
//   node build/index.mjs --force    re-pull regardless
//   node build/index.mjs --no-pull  rebuild model + bundle from the cached pull only
//   node build/index.mjs --text     include scene title/details in the pull even when
//                                   build.text is off (so text experiments can run offline)
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createClient } from '../src/graphql.mjs';
import { pullLibrary, fingerprint, sameFingerprint } from '../src/pull.mjs';
import { buildArtifacts } from '../src/indexer.mjs';

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const config = JSON.parse(readFileSync(path.join(rootDir, 'config.json'), 'utf8'));
const dataDir = path.join(rootDir, config.dataDir);
const distDir = path.join(rootDir, config.distDir);
const args = process.argv.slice(2);
const force = args.includes('--force');
const noPull = args.includes('--no-pull');
const withText = args.includes('--text') || config.build.text === true;

const rawPath = path.join(dataDir, 'raw.json');
const modelPath = path.join(dataDir, 'model.json');
const metaPath = path.join(dataDir, 'meta.json');
const log = (msg) => console.log(`[build] ${msg}`);
const mb = (n) => (n / 1048576).toFixed(2) + ' MB';
const src = (f) => readFileSync(path.join(rootDir, 'src', f), 'utf8');
// Inline an ES module verbatim into the bundle scope: drop import lines, strip `export`.
const inline = (f) => src(f).replace(/^import [^;]*;$/gm, '').replace(/^export /gm, '');

async function pullOrReuse() {
  let meta = null;
  if (existsSync(metaPath) && existsSync(rawPath)) {
    try { meta = JSON.parse(readFileSync(metaPath, 'utf8')); } catch { meta = null; }
  }
  if (noPull) {
    if (!existsSync(rawPath)) throw new Error('--no-pull but no data/raw.json yet');
    const raw = JSON.parse(readFileSync(rawPath, 'utf8'));
    log(`using cached pull from ${raw.pulledAt} (${raw.scenes.length} scenes)`);
    return raw;
  }
  const client = createClient(config.endpoint);
  log(`endpoint: ${config.endpoint}`);
  const fp = await fingerprint(client.query);
  log(`live DB: ${fp.sceneCount} scenes, ${fp.tagCount} tags, ${fp.performerCount} performers, latest updated_at=${fp.latestUpdatedAt || 'n/a'}`);
  if (!force && meta && sameFingerprint(meta.fingerprint, fp)) {
    log('fingerprint unchanged - reusing data/raw.json (no pull).');
    return JSON.parse(readFileSync(rawPath, 'utf8'));
  }
  log(meta ? 'fingerprint changed - full re-pull.' : 'no prior pull - full pull.');
  let last = '';
  const opts = { perPage: config.perPage, pageDelayMs: config.pageDelayMs, text: withText };
  const raw = await pullLibrary(client.query, opts, (label, done, total) => {
    const key = `${label}:${Math.floor((done / total) * 10)}`;
    if (key !== last) { last = key; log(`${label}: ${done}/${total}`); }
  });
  raw.endpoint = config.endpoint;
  raw.fingerprint = fp;
  mkdirSync(dataDir, { recursive: true });
  writeFileSync(rawPath, JSON.stringify(raw));
  writeFileSync(metaPath, JSON.stringify({ fingerprint: fp, pulledAt: raw.pulledAt, endpoint: config.endpoint }));
  log(`wrote ${rawPath} (${mb(readFileSync(rawPath).length)}): ${raw.scenes.length} scenes, ${raw.tags.length} tags, ${raw.performers.length} performers`);
  return raw;
}

// Code-only bundle. Loaded once by the page (UI) and once more as a Worker
// (build); the worker branch is taken when there is no `window`.
function emitBundle() {
  const browserConfig = {
    scoring: config.scoring,
    build: config.build,
    perPage: config.perPage,
    pageDelayMs: 0,
    cadenceHoursDefault: (config.browser && config.browser.cadenceHoursDefault) || 24,
    version: (readFileSync(path.join(rootDir, 'tag-recommender.yml'), 'utf8').match(/^version:\s*(\S+)/m) || [])[1] || '',
  };
  const bundle = `(function () {
'use strict';
const CONFIG = ${JSON.stringify(browserConfig)};

${inline('recommend.mjs')}
${inline('indexer.mjs')}
${inline('pull.mjs')}

if (typeof window === 'undefined' && typeof self !== 'undefined') {
${src('worker.js')}
  return;
}
if (window.__TAGREC_LOADED__) return;
window.__TAGREC_LOADED__ = true;

${src('store.js')}
${src('ui.js')}
})();
`;
  mkdirSync(distDir, { recursive: true });
  const distPath = path.join(distDir, 'recommender.js');
  writeFileSync(distPath, bundle);
  log(`wrote ${distPath} (${(bundle.length / 1024).toFixed(0)} KB, code only)`);
}

async function main() {
  const raw = await pullOrReuse();
  const t0 = Date.now();
  const { model, summary } = buildArtifacts(raw, config);
  log(`model built in ${Date.now() - t0} ms: ${JSON.stringify(summary)}`);
  mkdirSync(dataDir, { recursive: true });
  const modelJson = JSON.stringify(model);
  writeFileSync(modelPath, modelJson);
  log(`wrote ${modelPath} (${mb(modelJson.length)}) - what the browser builds for itself`);
  emitBundle();
  log('done.');
}

main().catch((err) => { console.error('[build] FAILED:', err); process.exit(1); });
