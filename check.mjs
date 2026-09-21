// Sanity checks: static read-only guard, model integrity, live counts (queries
// only), known associations, regression cases, speed, bundle smoke test,
// eval-beats-baseline.
//   node check.mjs
import { readFileSync, existsSync } from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
import { createClient, SCENE_CONTEXT_QUERY, sceneToContext } from './src/graphql.mjs';
import { recommend, tagIndexOf } from './src/recommend.mjs';

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)));
const config = JSON.parse(readFileSync(path.join(rootDir, 'config.json'), 'utf8'));
const model = JSON.parse(readFileSync(path.join(rootDir, config.dataDir, 'model.json'), 'utf8'));
let failures = 0;
function check(label, ok, detail = '') {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? ' - ' + detail : ''}`);
  if (!ok) failures++;
}
const idx = tagIndexOf(model);
const nameToId = {};
model.names.forEach((nm, i) => { nameToId[nm.toLowerCase()] = model.tags[i]; });
const nameOf = (id) => model.names[idx.get(id)];
const rankOf = (res, id) => res.findIndex((r) => r.tagId === id) + 1;
const wide = { scoring: Object.assign({}, config.scoring, { topN: 400 }) };

// Tag lookup tolerant of catalogue renames: exact name first, else the most
// used tag whose name matches the pattern (e.g. "Blonde" -> "Blonde Hair (Female)").
function tagLike(exact, re) {
  if (nameToId[exact]) return nameToId[exact];
  let best = null;
  model.names.forEach((nm, i) => { if (re.test(nm) && (best == null || model.base[i] > model.base[best])) best = i; });
  return best == null ? undefined : model.tags[best];
}
const FEMALE = { name: 'x', gender: 'FEMALE' };

// 1. Static read-only guard: no GraphQL mutation operation anywhere in the sources.
{
  const files = [
    'src/graphql.mjs', 'src/pull.mjs', 'src/recommend.mjs', 'src/indexer.mjs', 'src/evalcore.mjs', 'src/store.js',
    'src/worker.js', 'src/ui.js', 'build/index.mjs', 'server.mjs', 'eval.mjs', 'check.mjs',
  ];
  const bad = files.filter((f) => /\bmutation\s*\w*\s*[({]/.test(readFileSync(path.join(rootDir, f), 'utf8')));
  check('no GraphQL mutation operation in any source file', bad.length === 0, bad.join(', '));
}

// 2. Model integrity.
const consistent = model.tags.length === model.names.length && model.base.length === model.tags.length;
check('model v3 with tables', model.v === 3 && model.N > 0 && consistent, `N=${model.N} tags=${model.tags.length}`);

// 3. Live counts (fresh queries): tagged scenes and tags.
const client = createClient(config.endpoint);
{
  const live = await client.query('{ findScenes(filter:{page:1, per_page:1}, scene_filter:{tag_count:{value:0, modifier:GREATER_THAN}}){ count }'
    + ' findTags(filter:{page:1, per_page:1}){ count } }');
  check('tagged scene count matches live DB', model.N === live.findScenes.count, `model=${model.N} live=${live.findScenes.count}`);
  check('tag count matches live DB', model.tags.length === live.findTags.count, `model=${model.tags.length} live=${live.findTags.count}`);
}

// 4. Known association: the strongest co-occurrence partner of "Trans Fucks Trans" surfaces it.
const tft = tagLike('trans fucks trans', /^trans fucks trans/i);
if (tft) {
  const tftCi = idx.get(tft);
  // Strongest well-supported partner by shrunk shift (raw lift would pick a support-2 artifact).
  let best = null;
  const prior = model.base[tftCi] / model.N;
  for (const [t, flat] of Object.entries(model.cooc)) {
    for (let i = 0; i < flat.length; i += 2) {
      if (flat[i] !== tftCi || flat[i + 1] < 10) continue;
      const lift = (flat[i + 1] + 10 * prior) / (model.base[Number(t)] + 10) / prior;
      if (!best || lift > best.lift) best = { t: Number(t), lift, count: flat[i + 1] };
    }
  }
  const res = best ? recommend({ tags: [model.tags[best.t]] }, model, config) : [];
  const hit = res.find((r) => r.tagId === tft);
  const detail = best ? `lift ${best.lift.toFixed(1)} support ${best.count} rank ${rankOf(res, tft)} p=${hit && hit.p}` : 'no partner';
  check(`cooc: "${best && model.names[best.t]}" -> "Trans Fucks Trans" in top-N`, !!hit, detail);
} else check('tag "Trans Fucks Trans" exists', false);

// 4b. Negative evidence: a present "Threesome (BBG)" must lower "Lesbian" (P(L|BBG) = 0.6% vs 10% prior).
{
  const les = tagLike('lesbian', /^lesbian$/i);
  const bbg = tagLike('threesome (bbg)', /^threesome \(bbg\)/i);
  const bh = tagLike('brown hair (female)', /^brown hair \(female\)/i);
  if (les && bbg && bh) {
    const pOf = (tags) => { const r = recommend({ tags }, model, wide).find((x) => x.tagId === les); return r ? r.p : 0; };
    const without = pOf([bh]), withBbg = pOf([bh, bbg]);
    const top = recommend({ tags: [bh, bbg] }, model, config);
    check('negative evidence: "Threesome (BBG)" lowers "Lesbian" and keeps it out of the top-N',
      withBbg < without && !top.some((r) => r.tagId === les), `p ${without} -> ${withBbg}`);
  } else check('tags for the negative-evidence check exist', false);
}

// 4d. Studio x tag: "Asshole Fever" is mostly twosomes but never tags one on its BBG scenes.
{
  const bbg = tagLike('threesome (bbg)', /^threesome \(bbg\)/i);
  const ts = tagLike('twosome (straight)', /^twosome \(straight\)/i);
  const sid = Object.entries(model.studioNames).find(([, n]) => n === 'Asshole Fever');
  if (bbg && ts && sid) {
    const res = recommend({ tags: [bbg], studio: sid[0] }, model, config);
    const tables = Object.keys((model.st || {})[sid[0]] || {}).length;
    check('studio x tag: BBG at Asshole Fever -> no "Twosome (Straight)"', !res.some((r) => r.tagId === ts),
      `${res.length} suggestions, tables for studio: ${tables}`);
  } else check('tags/studio for the studio x tag check exist', false);
}

// 4f. Text: a description alone (no tags/performers/studio) pulls in the tags it talks about.
{
  const anal = tagLike('anal', /^anal$/i), creampie = tagLike('creampie', /^creampie$/i);
  if (!config.build || config.build.text === false) console.log('SKIP  text evidence is disabled (build.text = false)');
  else if (anal && creampie && model.text) {
    const details = 'She takes it in the ass and gets an anal creampie at the end.';
    const res = recommend({ title: 'Backdoor creampie', details }, model, config);
    const ids = new Set(res.map((r) => r.tagId));
    check(`text: description mentioning anal + creampie -> both tags suggested (${Object.keys(model.text).length} token tables)`,
      ids.has(anal) && ids.has(creampie), res.slice(0, 5).map((r) => r.name).join(', '));
  } else check('text tables and the Anal / Creampie tags exist', false);
}

// 4e. Studio hierarchy: a tiny sub-studio inherits its network's profile.
{
  const subs = Object.entries(model.studioParent || {})
    .map(([s, p]) => ({ s, p, n: model.studio[s] ? model.studio[s].n : 0, pn: model.studio[p] ? model.studio[p].n : 0 }))
    .filter((x) => x.n >= 1 && x.n <= 3 && x.pn >= 500)
    .sort((a, b) => b.pn - a.pn);
  if (subs.length) {
    const { s, p, n, pn } = subs[0];
    const res = recommend({ studio: s }, model, config);
    const viaNetwork = res.filter((r) => r.reasons.some((x) => /^network "/.test(x)));
    check(`studio hierarchy: "${model.studioNames[s]}" (${n} scenes) inherits network "${model.studioNames[p]}" (${pn} scenes)`,
      res.length >= 5 && viaNetwork.length >= 3, `${res.length} suggestions, ${viaNetwork.length} via the network`);
  } else check('a tiny sub-studio under a large network exists', false);
}

// 4c. Composition-conditioned co-occurrence: one female performer + "Brown Hair (Female)"
//     -> other hair-colour tags drop out; with two females "Blonde" stays possible.
{
  const bh = tagLike('brown hair (female)', /^brown hair \(female\)/i);
  const blonde = tagLike('blonde', /^blond(e)? hair \(female\)|^blonde$/i);
  const others = [
    blonde, tagLike('black hair (female)', /^black hair \(female\)/i), tagLike('redhead (female)', /^red(head| hair) \(female\)/i),
  ].filter(Boolean);
  const tables = model.cc && model.cc.F;
  if (bh && others.length && tables) {
    const one = recommend({ tags: [bh], performers: ['x'], performerInfo: { x: FEMALE } }, model, config);
    const leaked = one.filter((r) => others.includes(r.tagId)).map((r) => r.name);
    check(`cast-conditioned cooc: 1 female + "Brown Hair (Female)" -> no other hair tags (${Object.keys(tables).length} tags conditioned on "F")`,
      leaked.length === 0, leaked.length ? 'leaked ' + leaked.join(', ') : `${one.length} suggestions`);
    const pOf = (perfs) => {
      const r = recommend({ tags: [bh], performers: Object.keys(perfs), performerInfo: perfs }, model, wide).find((x) => x.tagId === blonde);
      return r ? r.p : 0;
    };
    const p1 = pOf({ x: FEMALE }), p2 = pOf({ x: FEMALE, y: { name: 'y', gender: 'FEMALE' } });
    check(`cast-conditioned cooc: two females -> "${nameOf(blonde)}" more likely than with one`, p2 > p1, `p ${p1} (F) vs ${p2} (F,F)`);
  } else check('composition-conditioned tables and hair tags exist', false);
}

// 5. Cast composition alone (unknown performers, only genders) surfaces the composition's top tag.
{
  const key = Object.keys(model.comp).filter((k) => k.includes('TF')).sort((a, b) => model.comp[b].n - model.comp[a].n)[0];
  if (key) {
    const inv = { F: 'FEMALE', M: 'MALE', TF: 'TRANSGENDER_FEMALE', TM: 'TRANSGENDER_MALE', I: 'INTERSEX', NB: 'NON_BINARY' };
    const performerInfo = {};
    key.split(',').forEach((c, i) => { performerInfo['x' + i] = { name: 'x' + i, gender: inv[c] || null }; });
    const res = recommend({ performers: Object.keys(performerInfo), performerInfo }, model, config);
    const top = model.tags[model.comp[key].t[0]];
    check(`composition "${key}" (n=${model.comp[key].n}) -> "${nameOf(top)}" in top-N`, res.some((r) => r.tagId === top),
      `rank ${rankOf(res, top)}`);
  } else check('a trans composition exists', false);
}

// 6. Performer attribute plumbing: an attribute alone is weak evidence by design (tuned
//    weight/shrinkage), so check that ranking by evidence surfaces the attribute's top tag.
{
  const key = Object.keys(model.attr).filter((k) => k.startsWith('hair:')).sort((a, b) => model.attr[b].n - model.attr[a].n)[0];
  if (key) {
    const cfg = { scoring: Object.assign({}, config.scoring, { rankBy: 'evidence' }) };
    const res = recommend({ performers: ['x'], performerInfo: { x: { name: 'x', hair_color: key.slice(5) } } }, model, cfg);
    const top = model.tags[model.attr[key].t[0]];
    check(`attribute "${key}" (n=${model.attr[key].n}) -> "${nameOf(top)}" in top-N by evidence`, res.some((r) => r.tagId === top),
      `rank ${rankOf(res, top)}`);
  } else check('a hair attribute exists', false);
}

// 7. Live scenes from the middle of the library get suggestions; existing tags never suggested; deterministic.
{
  const data = await client.query('{ findScenes(filter:{page:1753, per_page:25, sort:"id", direction:DESC}){ scenes { id title date'
    + ' studio{id name} tags{id name} performers{id name gender birthdate hair_color ethnicity tags{id}} } } }');
  let scored = 0, withContext = 0, leak = false, nondet = false;
  for (const sc of data.findScenes.scenes) {
    const ctx = sceneToContext(sc);
    if (ctx.tags.length || ctx.performers.length || ctx.studio) withContext++;
    const res = recommend(ctx, model, config);
    if (res.length) scored++;
    const ex = new Set(ctx.tags);
    if (res.some((r) => ex.has(r.tagId))) leak = true;
    if (JSON.stringify(res) !== JSON.stringify(recommend(ctx, model, config))) nondet = true;
  }
  check('live mid-library scenes get suggestions', scored >= Math.max(1, withContext - 2), `${scored}/${withContext} with context`);
  check('no already-present tag in results', !leak);
  check('scoring is deterministic', !nondet);
  const sc = data.findScenes.scenes.find((s) => (s.tags || []).length >= 3 && (s.performers || []).length) || data.findScenes.scenes[0];
  const ctx = sceneToContext(sc);
  const res = recommend(ctx, model, config);
  console.log(`\nexample scene ${sc.id} "${sc.title}" (${ctx.tags.length} tags, ${ctx.performers.length} performers, ${ctx.date || 'undated'}):`);
  for (const r of res.slice(0, 6)) console.log(`  ${(r.p * 100).toFixed(0).padStart(3)}%  ${r.name}   [${r.reasons.join(' | ')}]`);
  // 8. Speed.
  const t0 = process.hrtime.bigint();
  for (let i = 0; i < 500; i++) recommend(ctx, model, config);
  const ms = Number(process.hrtime.bigint() - t0) / 1e6 / 500;
  check('scoring speed < 5 ms per scene', ms < 5, `${ms.toFixed(3)} ms`);
}

// 9. The exact query the panel uses (read-only).
{
  const d = await client.query(SCENE_CONTEXT_QUERY(86265));
  check('findScene context query works', !!(d && d.findScene), d && d.findScene ? `"${d.findScene.title}"` : 'not found');
}

// 10. Bundle smoke test in a VM with a minimal fake DOM: page branch loads, exposes
//     recommend()/buildArtifacts(), scores the on-disk model, and its inlined
//     buildArtifacts reproduces data/model.json from data/raw.json (same code).
{
  const distPath = path.join(rootDir, config.distDir, 'recommender.js');
  if (existsSync(distPath)) {
    const src = readFileSync(distPath, 'utf8');
    const fakeEl = () => ({
      style: {}, classList: { add() {}, remove() {}, toggle() {} }, appendChild() {}, setAttribute() {}, addEventListener() {}, remove() {},
    });
    const fake = { location: { pathname: '/', search: '' }, addEventListener() {}, HTMLInputElement: { prototype: {} } };
    const sandbox = {
      window: fake, navigator: {}, setInterval: () => 0, setTimeout: () => 0, clearTimeout() {}, fetch: async () => ({ ok: false }),
      Event: class {}, URLSearchParams, console: { log() {}, info() {}, warn() {}, error() {} },
      document: {
        querySelectorAll: () => [], querySelector: () => null, getElementById: () => null, body: { appendChild() {} },
        createElement: fakeEl, currentScript: null,
      },
    };
    fake.document = sandbox.document;
    let err = null;
    try { vm.runInNewContext(src, sandbox, { timeout: 20000 }); } catch (e) { err = e; }
    const api = fake.__TAGREC__;
    let res = null, rebuilt = null;
    if (api && !err) {
      try { res = api.recommend({ tags: [], performers: [], studio: null }, model, api.config.scoring); } catch (e) { err = e; }
      try {
        const raw = JSON.parse(readFileSync(path.join(rootDir, config.dataDir, 'raw.json'), 'utf8'));
        rebuilt = api.buildArtifacts(raw, { scoring: api.config.scoring, build: api.config.build }).model;
      } catch (e) { err = e; }
    }
    check('bundle loads in VM and exposes recommend()', !err && api && typeof api.recommend === 'function' && Array.isArray(res),
      err ? String(err) : `${(src.length / 1024).toFixed(0)} KB`);
    const same = (k) => JSON.stringify(rebuilt[k]) === JSON.stringify(model[k]);
    check('bundle buildArtifacts reproduces data/model.json', !!rebuilt && rebuilt.N === model.N && same('cooc') && same('st'),
      rebuilt ? `N=${rebuilt.N}` : 'no rebuild');
    check('bundle is code only (<= 512 KB)', src.length <= 512 * 1024, `${(src.length / 1024).toFixed(0)} KB`);
    check('worker branch present in bundle',
      /typeof window === 'undefined' && typeof self !== 'undefined'/.test(src) && /self\.onmessage/.test(src));
  } else check('dist/recommender.js exists (run build)', false);
}

// 11. Held-out eval beats the popularity baseline (if eval.mjs has been run).
{
  const p = path.join(rootDir, config.dataDir, 'eval.json');
  if (existsSync(p)) {
    const ev = JSON.parse(readFileSync(p, 'utf8'));
    check('held-out recall@15 beats popularity baseline', ev.full.recall15 > ev.baseline.recall15,
      `${(ev.full.recall15 * 100).toFixed(1)}% vs ${(ev.baseline.recall15 * 100).toFixed(1)}% (seed ${ev.seed}, ${ev.test} scenes)`);
  } else check('data/eval.json present (run eval.mjs)', false);
}

console.log(failures ? `\n${failures} check(s) FAILED` : '\nall checks passed');
process.exit(failures ? 1 : 0);
