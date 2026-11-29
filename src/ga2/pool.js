/** RAM-aware worker pool. Drops workers when MemAvailable gets tight. */
import { Worker } from "node:worker_threads";
import { readFileSync } from "node:fs";
import os from "node:os";

export function memAvailableMb() {
  try {
    const t = readFileSync("/proc/meminfo", "utf8");
    const m = /MemAvailable:\s+(\d+)/.exec(t);
    return m ? Number(m[1]) / 1024 : 0;
  } catch {
    return 0;
  }
}

export function suggestWorkers(cap = 6, reserveMb = 1500, perMb = 450) {
  const avail = memAvailableMb();
  const byMem = Math.max(1, Math.floor((avail - reserveMb) / perMb));
  const n = Math.max(1, Math.min(cap, Math.max(1, os.cpus().length - 1), byMem));
  return { n, avail };
}

function taskMeta(task) {
  return `${task.op}/${task.region || "-"}/n=${task.opponents ? task.opponents.length : "-"}${task.pg ? "/pg" : ""}`;
}

export class Pool {
  constructor(n, opts = {}) {
    this.workerUrl = opts.workerUrl || new URL("./worker.js", import.meta.url);
    this.memMb = opts.memMb ?? 384;
    this.workers = [];
    this.idle = [];
    this.queue = [];
    this.pending = new Map();
    this.nextId = 1;
    this.target = n;
    // Upper bound for RAM-driven regrowth (a pool started small on a tight box grows back).
    this.cap = Math.max(n, opts.cap ?? n);
    this.growMb = opts.growMb ?? 2800; // MemAvailable needed before adding one worker
    this.lastRamCheck = Date.now();
    this.onProgress = null; // "green" hook: a worker task really finished
    this.onDone = null; // event-driven hook (heartbeats/deadlines that do not rely on libuv timers)
    this.respawns = 0;
    for (let i = 0; i < n; i++) this._spawn();
  }
  _spawn() {
    const w = new Worker(this.workerUrl, {
      resourceLimits: { maxOldGenerationSizeMb: this.memMb, maxYoungGenerationSizeMb: 64 },
    });
    w._taskId = null;
    w._closing = false;
    w.on("message", (m) => this._done(w, m));
    w.on("error", (e) => {
      // Only the task this worker was running is affected; it is requeued once on exit.
      w._lastError = e;
    });
    w.on("exit", () => this._lost(w));
    this.workers.push(w);
    this.idle.push(w);
  }
  async setSize(n) {
    n = Math.max(1, n);
    this.target = n;
    while (this.workers.length < n) this._spawn();
    while (this.workers.length > n) {
      // prefer terminating an idle worker
      const idle = this.idle.pop();
      if (idle) {
        const i = this.workers.indexOf(idle);
        if (i >= 0) this.workers.splice(i, 1);
        idle._closing = true;
        await idle.terminate();
      } else break;
    }
  }
  /** If RAM is tight, drop workers. Returns {avail, workers, dropped}. */
  async checkRam(opts = {}) {
    const avail = memAvailableMb();
    const low = opts.lowMb ?? 2000;
    const critical = opts.criticalMb ?? 1200;
    let dropped = 0;
    if (avail < critical && this.workers.length > 1) {
      const want = 1;
      dropped = this.workers.length - want;
      await this.setSize(want);
    } else if (avail < low && this.workers.length > 2) {
      const want = this.workers.length - 1;
      dropped = 1;
      await this.setSize(want);
    }
    else if (avail >= this.growMb && this.workers.length < this.cap) {
      await this.setSize(this.workers.length + 1);
    }
    return { avail, workers: this.workers.length, dropped };
  }
  /** Pending-task summary for heartbeats: counts by kind and the oldest age (s). */
  stats() {
    const by = {};
    let oldest = 0;
    for (const [, p] of this.pending) {
      const age = (Date.now() - (p.t0 || Date.now())) / 1000;
      oldest = Math.max(oldest, age);
      const b = by[p.meta || "?"] || (by[p.meta || "?"] = { n: 0, maxAge: 0 });
      b.n += 1;
      b.maxAge = Math.max(b.maxAge, age);
    }
    return { running: this.pending.size, queued: this.queue.length, workers: this.workers.length, oldest, by };
  }
  /** A worker died (crash, OOM in its isolate, killed). Requeue its task once and replace it. */
  _lost(w) {
    const i = this.workers.indexOf(w);
    if (i >= 0) this.workers.splice(i, 1);
    const ii = this.idle.indexOf(w);
    if (ii >= 0) this.idle.splice(ii, 1);
    if (w._closing) return;
    const id = w._taskId;
    w._taskId = null;
    if (id != null && this.pending.has(id)) {
      const p = this.pending.get(id);
      if ((p.tries || 0) >= 1) {
        this.pending.delete(id);
        p.reject(w._lastError || new Error("worker exited"));
      } else {
        p.tries = (p.tries || 0) + 1;
        this.queue.unshift({ id, task: p.task });
      }
    }
    if (this.workers.length < this.target) {
      this.respawns += 1;
      this._spawn();
    }
    this._pump();
  }
  /** Throttled RAM check on task completion: add a worker back when memory recovers. */
  _maybeGrow() {
    const t = Date.now();
    if (t - this.lastRamCheck < 30_000) return;
    this.lastRamCheck = t;
    const avail = memAvailableMb();
    if (avail > 0 && avail < 1200 && this.workers.length > 1) {
      // Tight box: retire one idle worker now rather than waiting for the next generation.
      this.target = this.workers.length - 1;
      const idle = this.idle.pop();
      if (idle) {
        this.workers.splice(this.workers.indexOf(idle), 1);
        idle._closing = true;
        idle.terminate();
      }
      return;
    }
    if (this.workers.length >= this.cap) return;
    if (avail >= this.growMb) {
      this.target = this.workers.length + 1;
      this._spawn();
    }
  }
  _done(w, m) {
    w._taskId = null;
    const p = this.pending.get(m.id);
    this.pending.delete(m.id);
    if (!p) return;
    if (m.error) p.reject(new Error(m.error));
    else p.resolve(m.result);
    if (this.workers.includes(w) && this.workers.length <= this.target) this.idle.push(w);
    else if (this.workers.includes(w) && this.workers.length > this.target) {
      const i = this.workers.indexOf(w);
      this.workers.splice(i, 1);
      w._closing = true;
      w.terminate();
    }
    this._maybeGrow();
    this._pump();
    if (this.onProgress) {
      try { this.onProgress(); } catch { /* monitoring only */ }
    }
    if (this.onDone) {
      try { this.onDone(); } catch { /* monitoring only */ }
    }
  }
  _pump() {
    while (this.idle.length && this.queue.length) {
      const w = this.idle.pop();
      const { id, task } = this.queue.shift();
      w._taskId = id;
      w.postMessage({ id, task });
    }
  }
  run1(task) {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      this.pending.set(id, { resolve, reject, task, t0: Date.now(), meta: taskMeta(task) });
      this.queue.push({ id, task });
      this._pump();
    });
  }
  run(tasks) {
    return Promise.all(tasks.map((t) => this.run1(t)));
  }
  close() {
    for (const w of this.workers) w._closing = true;
    return Promise.all(this.workers.map((w) => w.terminate()));
  }
}
