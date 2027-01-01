// Runs arena matches away from the page, because bots are code written by strangers.
//
// Two layers:
//   1. A hidden iframe with sandbox="allow-scripts". It has its own throwaway origin, so nothing
//      inside it can read this site's storage, cookies or API responses.
//   2. Inside it, a Web Worker per batch of matches. The engine and both bots run there. If the
//      worker has not answered in time (a bot that loops forever), it is terminated.
//
// The engine source is handed in as text; this file knows nothing about the rules.
import engineSource from '../arena/engine.js?raw';

// Runs inside the worker, after the engine. Takes the engine off the global object, removes what
// a bot has no business touching, and freezes the built-ins so one bot cannot rig them against
// the other or against the engine.
const WORKER_GLUE = `
;(function () {
  var A = self.Arena, post = self.postMessage.bind(self);
  delete self.Arena;
  ['fetch', 'XMLHttpRequest', 'WebSocket', 'EventSource', 'importScripts', 'Worker', 'BroadcastChannel',
   'indexedDB', 'caches', 'postMessage', 'close', 'setTimeout', 'setInterval', 'queueMicrotask'].forEach(function (k) {
    try { Object.defineProperty(self, k, { value: undefined, writable: false, configurable: false }); } catch (e) { try { self[k] = undefined; } catch (e2) {} }
  });
  [Object, Array, Function, String, Number, Boolean, Symbol, RegExp, Date, Error, Map, Set, Promise, Math, JSON, Reflect].forEach(function (o) {
    try { Object.freeze(o); if (o.prototype) Object.freeze(o.prototype); } catch (e) {}
  });
  self.onmessage = function (ev) {
    var jobs = ev.data.jobs;
    for (var i = 0; i < jobs.length; i++) {
      var j = jobs[i];
      post({ i: i, result: j.kind === 'rules' ? { rules: A.RULES, version: A.VERSION } : A.runMatch(j.seed, [j.a, j.b], { record: !!j.record, teamSize: j.teamSize }) });
    }
    post({ done: true });
  };
})();
`;

// Runs inside the iframe: starts a worker per request and enforces the time limit.
const FRAME_HTML = `<!doctype html><meta charset="utf-8"><script>
var source = null;
addEventListener('message', function (ev) {
  if (ev.source !== parent) return;
  var m = ev.data || {};
  if (m.type === 'init') { source = m.source; parent.postMessage({ type: 'ready' }, '*'); return; }
  if (m.type !== 'run' || !source) return;
  var url = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
  var results = [], finished = false, worker;
  function end(extra) {
    if (finished) return; finished = true;
    clearTimeout(timer); try { worker.terminate(); } catch (e) {} URL.revokeObjectURL(url);
    var out = { type: 'result', id: m.id, results: results };
    for (var k in extra) out[k] = extra[k];
    parent.postMessage(out, '*');
  }
  var timer = setTimeout(function () { end({ timeout: true }); }, m.timeoutMs);
  try { worker = new Worker(url); } catch (e) { end({ error: String(e && e.message || e) }); return; }
  worker.onmessage = function (e) { if (e.data && e.data.done) end({}); else if (e.data) results[e.data.i] = e.data.result; };
  worker.onerror = function (e) { end({ error: String(e && e.message || 'The match worker failed.') }); };
  worker.postMessage({ jobs: m.jobs });
});
</` + `script>`;

// Returns { ready, run, destroy }.
//   ready: resolves to { rules, version } once the engine has loaded in the sandbox.
//   run(jobs, timeoutMs): jobs are { seed, a, b, teamSize?, record? } with a and b as bot source text.
//     Resolves to { results, timeout?, error? }; results can be short if the batch timed out.
export function createSandbox() {
  const frame = document.createElement('iframe');
  frame.setAttribute('sandbox', 'allow-scripts');
  frame.setAttribute('aria-hidden', 'true');
  frame.style.display = 'none';
  frame.srcdoc = FRAME_HTML;

  const pending = new Map();
  let nextId = 1;
  let markLoaded;
  const loaded = new Promise((resolve) => { markLoaded = resolve; });

  function onMessage(ev) {
    if (ev.source !== frame.contentWindow) return;
    const m = ev.data || {};
    if (m.type === 'ready') markLoaded();
    if (m.type === 'result' && pending.has(m.id)) {
      pending.get(m.id)(m);
      pending.delete(m.id);
    }
  }
  window.addEventListener('message', onMessage);
  frame.addEventListener('load', () => {
    frame.contentWindow.postMessage({ type: 'init', source: engineSource + WORKER_GLUE }, '*');
  });
  document.body.appendChild(frame);

  async function run(jobs, timeoutMs) {
    await loaded;
    return new Promise((resolve) => {
      const id = nextId++;
      pending.set(id, resolve);
      frame.contentWindow.postMessage({ type: 'run', id, jobs, timeoutMs }, '*');
    });
  }

  const ready = run([{ kind: 'rules' }], 10000).then((r) => {
    if (!r.results[0]) throw new Error(r.error || 'The arena engine did not start.');
    return r.results[0];
  });

  function destroy() {
    window.removeEventListener('message', onMessage);
    frame.remove();
    for (const resolve of pending.values()) resolve({ results: [], error: 'The arena was closed.' });
    pending.clear();
  }

  return { ready, run, destroy };
}
