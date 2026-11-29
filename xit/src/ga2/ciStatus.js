/**
 * CI health status for the watchdog: a small JSON file (atomic write) with counters, the
 * auto-off state and a ring of recent events. No secrets are ever written here.
 */
import { writeFileSync, renameSync, mkdirSync } from "node:fs";
import path from "node:path";

export class CiStatus {
  constructor(file, opts = {}) {
    this.file = file || null;
    this.maxEvents = opts.maxEvents ?? 60;
    this.s = {
      v: 1, pid: process.pid, mode: "", updatedAt: 0, lastShardOkAt: 0, lastFailAt: 0,
      shardsOk: 0, shardsFailed: 0, hedged: 0, stolen: 0, canaryOk: 0, canaryMismatch: 0,
      disabled: false, disabledAt: 0, disabledReason: "", disabledKind: "", reenableAt: 0, reenables: 0,
      authFailed: false, orphansCleaned: 0, runsCancelled: 0, tokenExpiresAt: 0, seq: 0, events: [],
    };
  }
  event(kind, msg) {
    this.s.seq += 1;
    this.s.events.push({ seq: this.s.seq, t: Date.now(), kind, msg: String(msg).slice(0, 240) });
    if (this.s.events.length > this.maxEvents) this.s.events.splice(0, this.s.events.length - this.maxEvents);
    this.flush();
  }
  set(patch) { Object.assign(this.s, patch); this.flush(); }
  inc(key, n = 1) {
    this.s[key] = (this.s[key] || 0) + n;
    if (!this._t) { this._t = setTimeout(() => { this._t = null; this.flush(); }, 1000); if (this._t.unref) this._t.unref(); }
  }
  flush() {
    if (!this.file) return;
    this.s.updatedAt = Date.now();
    try {
      mkdirSync(path.dirname(this.file), { recursive: true });
      const tmp = `${this.file}.tmp`;
      writeFileSync(tmp, JSON.stringify(this.s));
      renameSync(tmp, this.file);
    } catch { /* monitoring only */ }
  }
}
