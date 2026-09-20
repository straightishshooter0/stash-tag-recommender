// Web Worker branch of the bundle: the plugin script is loaded a second time
// as a Worker (same file, no `window`), and this code runs the read-only pull
// + model build off the main thread. Inlined into the bundle after
// recommend/indexer/pull, so buildArtifacts, pullLibrary and fingerprint are
// in scope. Messages:
//   in : { cmd: 'build', config }
//   out: { type: 'progress', label, done, total } | { type: 'done', model, meta } | { type: 'error', message }

self.onmessage = async (e) => {
  const msg = e.data || {};
  if (msg.cmd !== 'build') return;
  const endpoint = (self.location && self.location.origin ? self.location.origin : '') + '/graphql';
  const query = async (gql) => {
    const res = await fetch(endpoint, { method: 'POST', headers: { 'Content-Type': 'application/json' }, credentials: 'same-origin', body: JSON.stringify({ query: gql }) });
    if (!res.ok) throw new Error('HTTP ' + res.status + ' from ' + endpoint);
    const json = await res.json();
    if (json.errors && json.errors.length) throw new Error(json.errors.map((x) => x.message).join('; '));
    return json.data;
  };
  try {
    const fp = await fingerprint(query);
    const raw = await pullLibrary(query, { perPage: msg.config.perPage || 1000, pageDelayMs: msg.config.pageDelayMs || 0, text: !!(msg.config.build && msg.config.build.text) }, (label, done, total) => self.postMessage({ type: 'progress', label, done, total }));
    self.postMessage({ type: 'progress', label: 'building model', done: 0, total: 1 });
    const { model, summary } = buildArtifacts(raw, msg.config);
    self.postMessage({ type: 'done', model, meta: { builtAt: new Date().toISOString(), pulledAt: raw.pulledAt, fingerprint: fp, summary, pluginVersion: msg.config.version || '' } });
  } catch (err) {
    self.postMessage({ type: 'error', message: String((err && err.message) || err) });
  }
};
