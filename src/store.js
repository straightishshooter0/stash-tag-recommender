// Browser-side persistence for the built model: a tiny IndexedDB key-value
// store (per browser profile). Inlined into the bundle. Every call tolerates
// a missing or blocked IndexedDB (private windows): reads return undefined,
// writes are no-ops, and the plugin then simply rebuilds on each load.

const TAGREC_DB = 'tagrec';
const TAGREC_STORE = 'kv';

function tagrecOpenDb() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') return resolve(null);
    try {
      const req = indexedDB.open(TAGREC_DB, 1);
      req.onupgradeneeded = () => { req.result.createObjectStore(TAGREC_STORE); };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
      req.onblocked = () => resolve(null);
    } catch (e) { reject(e); }
  });
}

async function kvGet(key) {
  try {
    const db = await tagrecOpenDb();
    if (!db) return undefined;
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(TAGREC_STORE, 'readonly');
      const req = tx.objectStore(TAGREC_STORE).get(key);
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
      tx.oncomplete = () => db.close();
    });
  } catch { return undefined; }
}

async function kvSet(key, value) {
  try {
    const db = await tagrecOpenDb();
    if (!db) return false;
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(TAGREC_STORE, 'readwrite');
      tx.objectStore(TAGREC_STORE).put(value, key);
      tx.oncomplete = () => { db.close(); resolve(true); };
      tx.onerror = () => reject(tx.error);
    });
  } catch { return false; }
}
