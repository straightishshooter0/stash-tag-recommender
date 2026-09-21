// Companion API + web page for verifying the recommender against live data.
// READ-ONLY: only issues GraphQL queries to the configured endpoint.
//   node server.mjs   ->  http://localhost:<serverPort>
//     GET  /health       model summary
//     POST /recommend    { sceneId } or manual { tags, performers, studio, date, director, title }
//                        (tag / performer / studio values may be ids OR names)
import http from 'node:http';
import path from 'node:path';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createClient, SCENE_CONTEXT_QUERY, sceneToContext } from './src/graphql.mjs';
import { recommend } from './src/recommend.mjs';

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)));
const config = JSON.parse(readFileSync(path.join(rootDir, 'config.json'), 'utf8'));
const model = JSON.parse(readFileSync(path.join(rootDir, config.dataDir, 'model.json'), 'utf8'));
const client = createClient(config.endpoint);

const byName = (entries) => Object.fromEntries(entries.map(([id, nm]) => [String(nm).toLowerCase(), id]));
const tagIdByName = byName(model.tags.map((id, i) => [id, model.names[i]]));
const perfIdByName = byName(Object.entries(model.perfNames || {}));
const studioIdByName = byName(Object.entries(model.studioNames || {}));
const resolve = (s, map) => (/^\d+$/.test(s) ? s : map[s.toLowerCase()] || null);
const asIds = (vals, map) => (Array.isArray(vals) ? vals : String(vals || '').split(','))
  .map((v) => String(v).trim()).filter(Boolean).map((s) => resolve(s, map)).filter(Boolean);

function readBody(req) {
  return new Promise((resolve, reject) => {
    let data = '';
    req.on('data', (c) => {
      data += c;
      if (data.length > 1e6) { reject(new Error('body too large')); req.destroy(); }
    });
    req.on('end', () => resolve(data));
    req.on('error', reject);
  });
}
function send(res, code, obj) {
  res.writeHead(code, { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*' });
  res.end(JSON.stringify(obj));
}

const server = http.createServer(async (req, res) => {
  try {
    if (req.method === 'OPTIONS') {
      res.writeHead(204, {
        'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Methods': 'GET,POST,OPTIONS',
        'Access-Control-Allow-Headers': 'Content-Type',
      });
      return res.end();
    }
    if (req.method === 'GET' && req.url === '/health') {
      return send(res, 200, {
        ok: true, scenesTagged: model.N, tags: model.tags.length, performers: Object.keys(model.perf).length,
        combos: Object.keys(model.combo).length,
      });
    }
    if (req.method === 'GET' && (req.url === '/' || req.url === '/index.html')) {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      return res.end(readFileSync(path.join(rootDir, 'public', 'index.html')));
    }
    if (req.method === 'POST' && req.url === '/recommend') {
      const body = JSON.parse((await readBody(req)) || '{}');
      let ctx;
      if (body.sceneId != null && String(body.sceneId).trim() !== '') {
        const d = await client.query(SCENE_CONTEXT_QUERY(body.sceneId));
        ctx = sceneToContext(d && d.findScene);
        if (!ctx) return send(res, 404, { error: `scene ${body.sceneId} not found` });
        if (body.date) ctx.date = body.date;
      } else {
        const st = body.studio != null ? String(body.studio).trim() : '';
        ctx = {
          tags: asIds(body.tags, tagIdByName), performers: asIds(body.performers, perfIdByName),
          studio: st ? resolve(st, studioIdByName) : null,
          title: body.title || '', details: body.details || '', date: body.date || null, director: body.director || null,
        };
      }
      const t0 = process.hrtime.bigint();
      const results = recommend(ctx, model, config);
      return send(res, 200, { context: ctx, ms: Math.round(Number(process.hrtime.bigint() - t0) / 1e4) / 100, results });
    }
    return send(res, 404, { error: 'not found' });
  } catch (err) {
    return send(res, err.message && err.message.includes('JSON') ? 400 : 500, { error: String(err.message || err) });
  }
});
server.listen(config.serverPort, () => {
  console.log(`[server] tag recommender companion on http://localhost:${config.serverPort} (model: ${model.N} tagged scenes)`);
});
