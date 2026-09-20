// Library pull, shared by Node (build/index.mjs) and the browser (the plugin
// builds its own model in a Web Worker). Pure: takes a `query(gql)` function
// that returns the GraphQL `data` object, and issues QUERIES ONLY.
//
// pullLibrary(query, { perPage, pageDelayMs }, onProgress) -> raw
//   raw = { pulledAt, tags:[{id,name,parents,children}], performers:[{id,name,gender,
//           birthdate,hair_color,ethnicity,tags}], studios:[{id,name,parent}],
//           studioNames:{sid:name}, vocab:[token],
//           scenes:[[id, date, studioId, [performerIds], [tagIds], director|null, [vocabIds]]] }
// fingerprint(query) -> { sceneCount, tagCount, performerCount, latestUpdatedAt }

import { textTokens } from './recommend.mjs';

const pullSleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Sorted by id so pagination is stable across pages (page is 1-based).
// Scene text (title, details) is only requested when text evidence is enabled:
// it is ~20 MB of description for an 88k-scene library.
export const SCENE_QUERY = (page, perPage, withText = false) =>
  `{ findScenes(filter:{page:${page}, per_page:${perPage}, sort:"id", direction:DESC}){ count scenes { id date director${withText ? ' title details' : ''} studio{id name} tags{id} performers{id} } } }`;
export const PERFORMER_QUERY = (page, perPage) =>
  `{ findPerformers(filter:{page:${page}, per_page:${perPage}, sort:"id", direction:DESC}){ count performers { id name gender birthdate hair_color ethnicity tags{id} } } }`;
export const TAG_QUERY = (page, perPage) =>
  `{ findTags(filter:{page:${page}, per_page:${perPage}, sort:"id", direction:DESC}){ count tags { id name aliases parents{id} children{id} } } }`;
export const STUDIO_QUERY = (page, perPage) =>
  `{ findStudios(filter:{page:${page}, per_page:${perPage}, sort:"id", direction:DESC}){ count studios { id name parent_studio { id } } } }`;

export async function* paginate(query, buildQuery, pick, perPage, onProgress, delayMs = 0) {
  let page = 1;
  let total = null;
  for (;;) {
    const data = await query(buildQuery(page, perPage));
    const { count, rows } = pick(data);
    if (total === null) total = count ?? rows.length;
    if (rows.length === 0) break;
    yield rows;
    if (onProgress) onProgress(Math.min(page * perPage, total), total);
    if (rows.length < perPage || page * perPage >= total) break;
    page++;
    if (delayMs > 0) await pullSleep(delayMs);
  }
}

// Cheap change detector: 4 small queries.
export async function fingerprint(query) {
  const sceneCount = (await query('{ findScenes(filter:{page:1, per_page:1}){ count } }')).findScenes.count;
  const tagCount = (await query('{ findTags(filter:{page:1, per_page:1}){ count } }')).findTags.count;
  const performerCount = (await query('{ findPerformers(filter:{page:1, per_page:1}){ count } }')).findPerformers.count;
  let latestUpdatedAt = null;
  try {
    const d = await query('{ findScenes(filter:{page:1, per_page:1, sort:"updated_at", direction:DESC}){ scenes { updated_at } } }');
    const sc = d.findScenes.scenes && d.findScenes.scenes[0];
    if (sc) latestUpdatedAt = sc.updated_at;
  } catch { /* older schema: counts only */ }
  return { sceneCount, tagCount, performerCount, latestUpdatedAt };
}
export const sameFingerprint = (a, b) => !!a && !!b && a.sceneCount === b.sceneCount && a.tagCount === b.tagCount && a.performerCount === b.performerCount && (!b.latestUpdatedAt || a.latestUpdatedAt === b.latestUpdatedAt);

export async function pullLibrary(query, opts, onProgress) {
  const perPage = (opts && opts.perPage) || 1000;
  const delay = (opts && opts.pageDelayMs) || 0;
  const withText = !!(opts && opts.text);
  const prog = (label) => (done, total) => { if (onProgress) onProgress(label, done, total); };

  const tags = [];
  for await (const rows of paginate(query, TAG_QUERY, (d) => ({ count: d.findTags.count, rows: d.findTags.tags }), perPage, prog('tags'), delay)) {
    for (const t of rows) tags.push({ id: String(t.id), name: t.name, aliases: t.aliases || [], parents: (t.parents || []).map((x) => String(x.id)), children: (t.children || []).map((x) => String(x.id)) });
  }
  const studios = []; // { id, name, parent } - parent = the network a sub-studio belongs to
  for await (const rows of paginate(query, STUDIO_QUERY, (d) => ({ count: d.findStudios.count, rows: d.findStudios.studios }), perPage, prog('studios'), delay)) {
    for (const s of rows) studios.push({ id: String(s.id), name: s.name, parent: s.parent_studio && s.parent_studio.id != null ? String(s.parent_studio.id) : null });
  }
  const performers = [];
  for await (const rows of paginate(query, PERFORMER_QUERY, (d) => ({ count: d.findPerformers.count, rows: d.findPerformers.performers }), perPage, prog('performers'), delay)) {
    for (const p of rows) performers.push({ id: String(p.id), name: p.name, gender: p.gender || null, birthdate: p.birthdate || null, hair_color: p.hair_color || null, ethnicity: p.ethnicity || null, tags: (p.tags || []).map((x) => String(x.id)) });
  }
  // Scene text is tokenised here and stored as vocabulary ids, so the cached
  // pull stays small and the raw text never has to be kept.
  const scenes = [];
  const studioNames = {};
  const seen = new Set();
  const vocab = [];
  const vocabIdx = new Map();
  for await (const rows of paginate(query, (p, n) => SCENE_QUERY(p, n, withText), (d) => ({ count: d.findScenes.count, rows: d.findScenes.scenes }), perPage, prog('scenes'), delay)) {
    for (const sc of rows) {
      if (seen.has(sc.id)) continue; // defensive: pagination repeats
      seen.add(sc.id);
      const sid = sc.studio && sc.studio.id != null ? String(sc.studio.id) : null;
      if (sid) studioNames[sid] = sc.studio.name;
      const toks = withText ? textTokens(`${sc.title || ''} ${sc.details || ''}`).map((t) => { let i = vocabIdx.get(t); if (i == null) { i = vocab.length; vocab.push(t); vocabIdx.set(t, i); } return i; }) : [];
      scenes.push([String(sc.id), sc.date || null, sid, (sc.performers || []).map((p) => String(p.id)), (sc.tags || []).map((t) => String(t.id)), sc.director ? String(sc.director) : null, toks]);
    }
  }
  for (const s of studios) if (!studioNames[s.id]) studioNames[s.id] = s.name; // networks with no scenes of their own
  return { pulledAt: new Date().toISOString(), tags, performers, studios, studioNames, vocab, scenes };
}
