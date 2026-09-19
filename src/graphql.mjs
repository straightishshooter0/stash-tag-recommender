// Read-only GraphQL client for a Stash instance. Only issues queries — never issues a
// mutation: the client refuses any operation that is not a query. Uses global
// fetch (Node 18+).

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export function createClient(endpoint, { timeoutMs = 120000 } = {}) {
  async function query(gql, { retries = 3 } = {}) {
    if (!/^\s*(query\b|\{)/.test(gql)) throw new Error('read-only client: only query operations are allowed');
    let lastErr;
    for (let attempt = 0; attempt < retries; attempt++) {
      try {
        const ctrl = new AbortController();
        const timer = setTimeout(() => ctrl.abort(), timeoutMs);
        const res = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query: gql }),
          signal: ctrl.signal,
        });
        clearTimeout(timer);
        if (!res.ok) throw new Error(`HTTP ${res.status} from ${endpoint}`);
        const json = await res.json();
        if (json.errors && json.errors.length > 0) {
          const e = new Error('GraphQL error: ' + json.errors.map((x) => x.message).join('; '));
          e.fatal = true; // schema/validation errors are not transient
          throw e;
        }
        return json.data;
      } catch (err) {
        lastErr = err;
        if (err && err.fatal) break;
        await sleep(500 * (attempt + 1));
      }
    }
    throw lastErr;
  }
  return { query };
}

// Walks `find*` pages (1-based) and yields each page's rows.
export async function* paginate(client, buildQuery, pick, perPage, onProgress, delayMs = 0) {
  let page = 1;
  let total = null;
  for (;;) {
    const data = await client.query(buildQuery(page, perPage));
    const { count, rows } = pick(data);
    if (total === null) total = count ?? rows.length;
    if (rows.length === 0) break;
    yield rows;
    onProgress?.(Math.min(page * perPage, total), total);
    if (rows.length < perPage || page * perPage >= total) break;
    page++;
    if (delayMs > 0) await sleep(delayMs);
  }
}

// Sorted by id so pagination is stable across pages.
const SCENE_QUERY = (page, perPage) =>
  `{ findScenes(filter:{page:${page}, per_page:${perPage}, sort:"id", direction:DESC}){ count scenes { id date studio{id name} tags{id} performers{id} } } }`;
const PERFORMER_QUERY = (page, perPage) =>
  `{ findPerformers(filter:{page:${page}, per_page:${perPage}, sort:"id", direction:DESC}){ count performers { id name gender birthdate hair_color ethnicity tags{id} } } }`;
const TAG_QUERY = (page, perPage) =>
  `{ findTags(filter:{page:${page}, per_page:${perPage}, sort:"id", direction:DESC}){ count tags { id name parents{id} children{id} } } }`;

export async function* fetchScenes(client, perPage, onProgress, delayMs = 0) {
  yield* paginate(client, SCENE_QUERY, (d) => ({ count: d.findScenes.count, rows: d.findScenes.scenes }), perPage, onProgress, delayMs);
}
export async function* fetchPerformers(client, perPage, onProgress, delayMs = 0) {
  yield* paginate(client, PERFORMER_QUERY, (d) => ({ count: d.findPerformers.count, rows: d.findPerformers.performers }), perPage, onProgress, delayMs);
}
export async function* fetchTags(client, perPage, onProgress, delayMs = 0) {
  yield* paginate(client, TAG_QUERY, (d) => ({ count: d.findTags.count, rows: d.findTags.tags }), perPage, onProgress, delayMs);
}

// The scene query used at recommend time (server + browser panel): the scene's
// own fields plus the performer attributes the scorer uses as evidence.
export const SCENE_CONTEXT_QUERY = (id) =>
  `{ findScene(id:${Number(id)}){ id title details date studio{id name} tags{id name} performers{id name gender birthdate hair_color ethnicity tags{id}} } }`;

export function sceneToContext(sc) {
  if (!sc) return null;
  const performerInfo = {};
  for (const p of sc.performers || []) {
    performerInfo[String(p.id)] = {
      name: p.name, gender: p.gender || null, birthdate: p.birthdate || null,
      hair_color: p.hair_color || null, ethnicity: p.ethnicity || null,
      tags: (p.tags || []).map((t) => String(t.id)),
    };
  }
  return {
    tags: (sc.tags || []).map((t) => String(t.id)),
    performers: (sc.performers || []).map((p) => String(p.id)),
    studio: sc.studio && sc.studio.id != null ? String(sc.studio.id) : null,
    title: sc.title || '',
    details: sc.details || '',
    date: sc.date || null,
    performerInfo,
  };
}
