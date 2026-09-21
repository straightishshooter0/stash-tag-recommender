// Read-only GraphQL client for a Stash instance (Node side: build, eval,
// check, server). Only issues queries: the client refuses any operation that
// is not a query. Uses global fetch (Node 18+). The pull itself lives in
// src/pull.mjs, shared with the browser.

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

// The scene query used at recommend time (server + browser panel): the scene's
// own fields plus the performer attributes the scorer uses as evidence.
export const SCENE_CONTEXT_QUERY = (id) =>
  `{ findScene(id:${Number(id)}){ id title details date director studio{id name} tags{id name}`
  + ' performers{id name gender birthdate hair_color ethnicity tags{id}} } }';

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
    director: sc.director || null,
    performerInfo,
  };
}
