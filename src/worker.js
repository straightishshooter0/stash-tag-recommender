// Web Worker branch of the bundle: the plugin script is loaded a second time
// as a Worker (from a blob: URL of its own source, which is what Stash's CSP
// allows), and this code runs the read-only pull + model build off the main
// thread. Inlined into the bundle after recommend/indexer/pull, so
// buildArtifacts, pullLibrary and fingerprint are in scope. Messages:
//   in : { cmd: 'build', config }
//   out: { type: 'progress', label, done, total }
//        { type: 'done', model, meta } | { type: 'error', message }

self.onmessage = async (e) => {
  const msg = e.data || {};
  if (msg.cmd !== 'build') return;
  const origin = self.location && self.location.origin ? self.location.origin : '';
  const endpoint = origin + '/graphql';
  const query = async (gql) => {
    const res = await fetch(endpoint, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, credentials: 'same-origin',
      body: JSON.stringify({ query: gql }),
    });
    if (!res.ok) throw new Error('HTTP ' + res.status + ' from ' + endpoint);
    const json = await res.json();
    if (json.errors && json.errors.length) throw new Error(json.errors.map((x) => x.message).join('; '));
    return json.data;
  };
  try {
    const cfg = msg.config;
    const fp = await fingerprint(query);
    const opts = { perPage: cfg.perPage || 1000, pageDelayMs: cfg.pageDelayMs || 0, text: !!(cfg.build && cfg.build.text) };
    const progress = (label, done, total) => self.postMessage({ type: 'progress', label, done, total });
    const raw = await pullLibrary(query, opts, progress);
    self.postMessage({ type: 'progress', label: 'building model', done: 0, total: 1 });
    const { model, summary } = buildArtifacts(raw, cfg);
    const meta = { builtAt: new Date().toISOString(), pulledAt: raw.pulledAt, fingerprint: fp, summary, pluginVersion: cfg.version || '' };
    self.postMessage({ type: 'done', model, meta });
  } catch (err) {
    self.postMessage({ type: 'error', message: String((err && err.message) || err) });
  }
};
