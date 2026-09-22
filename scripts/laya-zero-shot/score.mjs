// Score Laya probabilities against the held-out cases.
//   node score.mjs laya-cases-seed1.json laya-out.json [--mode=rerank|all]
// rerank: the plugin's top-K candidates get score = logit + w * logit(p_laya),
//         everything below stays in plugin order. Also "laya only" over the top-K.
// all:    laya alone over every tag (prior + w * logit(p)), and combined.
import { readFileSync } from 'node:fs';
const [casesFile, outFile] = process.argv.slice(2);
const args = Object.fromEntries(process.argv.slice(4).map((a) => a.replace(/^--/, '').split('=')));
const data = JSON.parse(readFileSync(casesFile, 'utf8'));
const probs = JSON.parse(readFileSync(outFile, 'utf8'));
const cases = data.cases.filter((c) => probs[c.id]);
const N = data.N;
const idx = new Map(data.tags.map((t, i) => [t.id, i]));
const clamp = (p) => Math.min(1 - 1e-4, Math.max(1e-4, p));
const logit = (p) => Math.log(clamp(p) / (1 - clamp(p)));
const prior = (id) => clamp(data.base[idx.get(id)] / N);

function metrics(rankFn, label) {
  let recall = 0, prec5 = 0, mrr = 0, hit = 0;
  for (const cs of cases) {
    const held = new Set(cs.held);
    const top = rankFn(cs).slice(0, 15);
    const hits = top.filter((t) => held.has(t));
    recall += hits.length / held.size;
    prec5 += top.slice(0, 5).filter((t) => held.has(t)).length / 5;
    const r = top.findIndex((t) => held.has(t));
    mrr += r >= 0 ? 1 / (r + 1) : 0;
    hit += hits.length ? 1 : 0;
  }
  const n = cases.length, pct = (x) => (x * 100).toFixed(1) + '%';
  console.log(`${label.padEnd(40)} recall@15 ${pct(recall / n)}  hit@15 ${pct(hit / n)}  prec@5 ${pct(prec5 / n)}  MRR ${(mrr / n).toFixed(3)}`);
}
const plain = (key) => (cs) => cs[key].map(([id]) => id);
const rerank = (key, w, K) => (cs) => {
  const list = cs[key];
  const head = list.slice(0, K).map(([id, lg]) => [id, lg + w * (probs[cs.id][id] != null ? logit(probs[cs.id][id]) : 0)]);
  head.sort((a, b) => b[1] - a[1]);
  return head.map(([id]) => id).concat(list.slice(K).map(([id]) => id));
};
const layaOnlyTop = (key, K) => (cs) => {
  const head = cs[key].slice(0, K).map(([id]) => [id, probs[cs.id][id] ?? 0]);
  head.sort((a, b) => b[1] - a[1]);
  return head.map(([id]) => id);
};
const layaAll = (w) => (cs) => {
  const kept = new Set(cs.kept);
  const rows = data.tags.filter((t) => !kept.has(t.id)).map((t) => [t.id, logit(prior(t.id)) + w * logit(probs[cs.id][t.id] ?? prior(t.id))]);
  rows.sort((a, b) => b[1] - a[1]);
  return rows.map(([id]) => id);
};
const popularity = (cs) => { const kept = new Set(cs.kept); return data.tags.filter((t) => !kept.has(t.id)).sort((a, b) => data.base[idx.get(b.id)] - data.base[idx.get(a.id)]).map((t) => t.id); };

console.log(`${cases.length} cases scored; ${data.describe}`);
metrics(popularity, 'popularity');
metrics(plain('noText'), 'plugin, no text');
metrics(plain('withText'), 'plugin + n-gram text (shipped)');
const K = Number(args.topk ?? 100);
if ((args.mode || 'rerank') === 'rerank') {
  metrics(layaOnlyTop('withText', K), `laya only, ordering plugin top-${K}`);
  for (const w of [0.25, 0.5, 1, 2]) {
    metrics(rerank('noText', w, K), `  no text + laya w=${w} (top-${K})`);
    metrics(rerank('withText', w, K), `  n-gram + laya w=${w} (top-${K})`);
  }
} else {
  for (const w of [0.5, 1, 2, 4]) metrics(layaAll(w), `laya alone (prior + w=${w} logit p)`);
  metrics(layaAll(1000), 'laya alone (pure p)');
  for (const w of [0.25, 0.5, 1]) {
    metrics(rerank('noText', w, data.tags.length), `  no text + laya w=${w} (all tags)`);
    metrics(rerank('withText', w, data.tags.length), `  n-gram + laya w=${w} (all tags)`);
  }
}
