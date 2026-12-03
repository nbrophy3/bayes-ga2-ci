// Chunked checkpoint I/O: lets state exceed V8's ~512MB single-string limit.
// New format: first line "#GA2CHUNK1", then one JSON line per record:
//   ["s",key,value]            scalar / small value
//   ["a",key,n]  then n x ["e",value]     array elements
//   ["o",key]    then m x ["p",k,value]   object entries
// Old format (a single JSON object, first byte "{") is still loaded.
import { openSync, closeSync, writeSync, readSync, fstatSync, readFileSync } from "node:fs";
const MAGIC = "#GA2CHUNK1\n";
export function saveChunked(path, state, replacer) {
  const fd = openSync(path, "w");
  const w = (arr) => { const s = JSON.stringify(arr, replacer) + "\n"; writeSync(fd, s); };
  try {
    writeSync(fd, MAGIC);
    // meta line first so cheap head-readers (watchdog, CI scripts) can see gen without parsing everything
    w(["h", { version: state.version, seed: state.seed, gen: state.gen, maxGen: state.maxGen, done: !!state.done, workers: state.workers }]);
    for (const [key, v0] of Object.entries(state)) {
      if (v0 === undefined) continue;
      const v = typeof v0?.toJSON === "function" ? v0.toJSON() : v0;
      if (Array.isArray(v)) {
        w(["a", key, v.length]);
        for (const e of v) w(["e", e === undefined ? null : e]);
      } else if (v && typeof v === "object" && !(v instanceof Float64Array)) {
        w(["o", key]);
        for (const [k, x] of Object.entries(v)) if (x !== undefined) w(["p", k, x]);
        writeSync(fd, '["end"]\n');
      } else w(["s", key, v]);
    }
  } finally { closeSync(fd); }
}
export function loadChunked(path) {
  const fd = openSync(path, "r");
  try {
    const size = fstatSync(fd).size;
    const first = Buffer.alloc(1); readSync(fd, first, 0, 1, 0);
    if (first[0] === 0x7b) { return JSON.parse(readFileSync(path, "utf8")); }
    const st = {}; let cur = null, curKind = null;
    const CH = 64 * 1024 * 1024; const buf = Buffer.allocUnsafe(CH);
    let pos = 0, pend = [], pendLen = 0, first1 = true;
    const handle = (b) => {
      const line = b.toString("utf8");
      if (first1) { first1 = false; if (line !== "#GA2CHUNK1") throw new Error("bad checkpoint header"); return; }
      const r = JSON.parse(line);
      switch (r[0]) {
        case "h": break;
        case "s": st[r[1]] = r[2]; break;
        case "a": st[r[1]] = []; cur = st[r[1]]; curKind = "a"; break;
        case "o": st[r[1]] = {}; cur = st[r[1]]; curKind = "o"; break;
        case "e": cur.push(r[1]); break;
        case "p": cur[r[1]] = r[2]; break;
        case "end": cur = null; break;
        default: throw new Error("bad checkpoint record " + r[0]);
      }
    };
    while (pos < size) {
      const n = readSync(fd, buf, 0, Math.min(CH, size - pos), pos); if (n <= 0) break; pos += n;
      let s = 0;
      for (;;) {
        const i = buf.indexOf(10, s);
        if (i < 0 || i >= n) { if (s < n) { pend.push(Buffer.from(buf.subarray(s, n))); pendLen += n - s; } break; }
        pend.push(Buffer.from(buf.subarray(s, i)));
        handle(pend.length === 1 ? pend[0] : Buffer.concat(pend)); pend = []; pendLen = 0;
        s = i + 1;
      }
    }
    if (pendLen) throw new Error("truncated checkpoint (no trailing newline)");
    return st;
  } finally { try { closeSync(fd); } catch {} }
}
