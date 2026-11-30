/**
 * HybridPool: a drop-in Pool that can also farm eval tasks out to remote runners (e.g. GitHub
 * Actions) through a pluggable transport. OFF unless a transport is passed in.
 *
 * Why this is safe: every worker task is a pure function of its payload (seeds, genomes, opponents
 * all inside), so a remote result is byte-identical to the local one (verified by tests, plus a
 * per-run canary re-run). The local pool never idles: it works the front of the queue, remote shards
 * get the tail, and when the local queue drains it steals any still-outstanding remote task. A failed
 * or late shard is simply re-run locally, so a run is never slower than local-only (plus transfer).
 * Three consecutive shard failures, or a canary mismatch, switch remote off for the rest of the run.
 */
import { Pool } from "./pool.js";
import { packShard, shardDigest, taskCost } from "./shardio.js";
import { CiStatus } from "./ciStatus.js";

export class HybridPool extends Pool {
  constructor(n, opts = {}) {
    super(n, opts);
    this.transport = opts.transport || null;
    this.remoteShare = opts.remoteShare ?? 0.7; // fraction of a batch offered to remote
    this.tasksPerShard = opts.tasksPerShard ?? 4;
    this.maxShards = opts.maxShards ?? 20;
    this.minRemoteTasks = opts.minRemoteTasks ?? 8;
    this.shardTimeoutMs = opts.shardTimeoutMs ?? 45 * 60_000;
    this.maxFails = opts.maxFails ?? 3;
    this.canary = opts.canary ?? true;
    this.stealing = opts.stealing ?? true;
    this.modeFn = opts.modeFn || null; // () => "on" | "shadow" | "off", consulted on every batch (switch without a restart)
    this.minRemoteCost = opts.minRemoteCost ?? 0; // skip remote for cheap batches (gate/validate rounds)
    this.shadow = Boolean(opts.shadow); // shadow: local computes everything; remote copies are only compared
    this.shadowStats = { batches: 0, tasks: 0, identical: 0, differ: 0, shardsOk: 0, shardsFailed: 0 };
    this.log = opts.log || (() => {});
    this.status = opts.status || new CiStatus(opts.statusFile || null);
    this.cooldownMs = opts.cooldownMs ?? 30 * 60_000; // re-enable after failures
    this.mismatchCooldownMs = opts.mismatchCooldownMs ?? 3 * 3600_000; // after a canary mismatch
    this.reenableAt = 0;
    this.disabledKind = "";
    this._probing = false;
    this.remoteFails = 0;
    this.remoteDisabled = false;
    this.remoteStats = { shardsOk: 0, shardsFailed: 0, tasksRemote: 0, tasksLocal: 0, stolen: 0, hedged: 0, canaryOk: 0 };
    this._batch = 0;
    // Live tuning (re-read every batch, no restart): () => ({ remoteShare, tasksPerShard, maxShards,
    // minRemoteTasks, minRemoteCost, smallMinTasks, smallMinCost }). Unknown/invalid keys are ignored.
    this.tuneFn = opts.tuneFn || null;
    // Small-but-heavy batches (e.g. exploitability rounds of ~12 long PG tasks): below minRemoteTasks
    // they still go remote, one task per shard, when n >= smallMinTasks and total cost >= smallMinCost.
    this.smallMinTasks = opts.smallMinTasks ?? 0; // 0 = off
    this.smallMinCost = opts.smallMinCost ?? 0;
    this.lastRoute = "";
  }

  _applyTune() {
    if (!this.tuneFn) return;
    let t;
    try { t = this.tuneFn(); } catch { return; }
    if (!t || typeof t !== "object") return;
    const num = (k, lo, hi) => { const v = Number(t[k]); if (t[k] != null && Number.isFinite(v) && v >= lo && v <= hi) this[k] = v; };
    num("remoteShare", 0, 0.99); num("tasksPerShard", 1, 64); num("maxShards", 1, 40);
    num("minRemoteTasks", 1, 100000); num("minRemoteCost", 0, 1e9); num("smallMinTasks", 0, 100000); num("smallMinCost", 0, 1e9);
  }

  _notify() {
    if (this.onProgress) { try { this.onProgress(); } catch { /* monitoring only */ } }
    if (this.onDone) { try { this.onDone(); } catch { /* monitoring only */ } }
  }

  _runLocal(task) {
    const id = this.nextId++;
    const p = new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, task, t0: Date.now(), meta: "hybrid" });
      this.queue.push({ id, task });
      this._pump();
    });
    return { id, p };
  }

  /** Drop a not-yet-started local task. Returns true if it was still queued. */
  _cancelQueued(id) {
    const i = this.queue.findIndex((q) => q.id === id);
    if (i < 0) return false;
    this.queue.splice(i, 1);
    this.pending.delete(id);
    return true;
  }

  _disable(kind, reason, cooldownMs) {
    if (this.remoteDisabled) return;
    this.remoteDisabled = true;
    this.disabledKind = kind;
    this.reenableAt = cooldownMs == null ? 0 : Date.now() + cooldownMs;
    this.status.set({ disabled: true, disabledAt: Date.now(), disabledReason: reason, disabledKind: kind, reenableAt: this.reenableAt, authFailed: kind === "auth" });
    this.status.event("auto-off", `${kind}: ${reason}${this.reenableAt ? `; retry after ${(cooldownMs / 60000).toFixed(0)} min` : ""}`);
    this.log(`remote compute disabled (${kind}): ${reason}; continuing locally`);
  }

  /** After the cooldown, probe the transport and turn remote back on (never blindly). */
  async _maybeReenable() {
    if (!this.remoteDisabled || this._probing || !this.reenableAt || Date.now() < this.reenableAt) return;
    this._probing = true;
    try {
      const ok = this.transport && this.transport.probe ? await this.transport.probe() : true;
      if (ok) {
        this.remoteDisabled = false;
        this.remoteFails = 0;
        this.status.set({ disabled: false, disabledReason: "", disabledKind: "", reenableAt: 0, authFailed: false });
        this.status.inc("reenables");
        this.status.event("re-enabled", `after ${this.disabledKind}; probe ok`);
        this.log("remote compute re-enabled after cooldown (probe ok)");
      } else {
        this.reenableAt = Date.now() + this.cooldownMs;
        this.status.set({ reenableAt: this.reenableAt });
        this.status.event("probe-failed", "transport probe failed; staying local");
      }
    } catch (e) {
      this.reenableAt = Date.now() + this.cooldownMs;
      this.status.set({ reenableAt: this.reenableAt });
      this.status.event("probe-failed", e.message);
    } finally { this._probing = false; }
  }

  _failShard(err) {
    this.remoteStats.shardsFailed += 1;
    this.remoteFails += 1;
    this.status.inc("shardsFailed");
    this.status.set({ lastFailAt: Date.now() });
    const msg = err && err.message ? err.message : "failed";
    this.status.event("shard-failed", msg);
    if (err && err.code === "auth") this._disable("auth", msg, this.cooldownMs);
    else if (this.remoteFails >= this.maxFails) this._disable("failures", `${this.remoteFails} consecutive shard failures`, this.cooldownMs);
  }

  /** Shadow mode: results always come from the local pool; remote shards run in parallel and are compared. */
  _shadowCompare(tasks, localP) {
    const n = tasks.length;
    const batch = ++this._batch;
    const t0 = Date.now();
    const nRemote = Math.max(1, Math.min(n, Math.floor(n * this.remoteShare)));
    const idx = Array.from({ length: nRemote }, (_, k) => n - nRemote + k);
    const nShards = Math.max(1, Math.min(this.maxShards, Math.ceil(nRemote / this.tasksPerShard)));
    const shards = Array.from({ length: nShards }, () => ({ idx: [], cost: 0 }));
    for (const i of idx.slice().sort((a, b) => taskCost(tasks[b]) - taskCost(tasks[a]))) {
      const s = shards.reduce((m, x) => (x.cost < m.cost ? x : m), shards[0]);
      s.idx.push(i); s.cost += taskCost(tasks[i]);
    }
    let localMs = null;
    localP.then(() => { localMs = Date.now() - t0; }, () => {});
    const st = { tasks: 0, identical: 0, differ: 0, ok: 0, failed: 0, slowestMs: 0 };
    const jobs = shards.map((s, k) => {
      s.idx.sort((a, b) => a - b);
      const body = packShard(s.idx.map((i) => tasks[i]), { shardId: `sh${batch}-s${k}-${t0}`, key: `sh${batch}` });
      const digest = shardDigest(body);
      let timer;
      const deadline = new Promise((_, rej) => { timer = setTimeout(() => rej(new Error("shard deadline")), this.shardTimeoutMs); });
      if (timer.unref) timer.unref();
      return Promise.race([Promise.resolve().then(() => this.transport.run(body, { shardId: body.shardId })), deadline])
        .then(async (out) => {
          clearTimeout(timer);
          if (!out || out.shardId !== body.shardId || out.digest !== digest || !Array.isArray(out.results) || out.results.length !== s.idx.length) throw new Error("bad shard result");
          st.ok += 1; st.slowestMs = Math.max(st.slowestMs, Date.now() - t0);
          this.status.inc("shardsOk"); this.status.set({ lastShardOkAt: Date.now() });
          this._notify(); // watchdog green: a CI shard really came back
          const local = await localP;
          s.idx.forEach((i, j) => { st.tasks += 1; if (JSON.stringify(local[i]) === JSON.stringify(out.results[j])) st.identical += 1; else st.differ += 1; });
          if (st.differ) this.status.event("shadow-mismatch", `${st.differ} task(s) differ from local in ${body.shardId}`);
        })
        .catch((e) => { clearTimeout(timer); st.failed += 1; this.status.inc("shardsFailed"); this.status.set({ lastFailAt: Date.now() }); this.status.event("shard-failed", `shadow: ${e.message}`); if (e && e.code === "auth") this._disable("auth", e.message, this.cooldownMs); if (this.transport.abandon) this.transport.abandon(body.shardId); this.log(`shadow shard ${body.shardId} failed: ${e.message}`); });
    });
    Promise.all(jobs).then(() => {
      const S = this.shadowStats;
      S.batches += 1; S.tasks += st.tasks; S.identical += st.identical; S.differ += st.differ; S.shardsOk += st.ok; S.shardsFailed += st.failed;
      this.log(`shadow batch ${batch}: ${n} tasks (${nRemote} offered to CI in ${nShards} shards) | identical ${st.identical}/${st.tasks}, differ ${st.differ} | shards ok ${st.ok} failed ${st.failed} | CI all-done ${(st.slowestMs / 1000).toFixed(0)}s vs local batch ${localMs == null ? "?" : (localMs / 1000).toFixed(0)}s | totals identical ${S.identical}/${S.tasks} differ ${S.differ}`);
    });
  }

  async run(tasks) {
    const n = tasks.length;
    if (this.remoteDisabled) await this._maybeReenable();
    this._applyTune();
    const totalCost = tasks.reduce((a, t) => a + taskCost(t), 0);
    const small = n < this.minRemoteTasks && this.smallMinTasks > 0 && n >= this.smallMinTasks && totalCost >= this.smallMinCost;
    if (!this.transport || this.remoteDisabled || (n < this.minRemoteTasks && !small)) return super.run(tasks);
    let mode = this.shadow ? "shadow" : "on";
    if (this.modeFn) { try { mode = this.modeFn() || mode; } catch { /* keep default */ } }
    if (this.status.s.mode !== mode) this.status.set({ mode });
    if (mode === "off") return super.run(tasks);
    if (!small && this.minRemoteCost && totalCost < this.minRemoteCost) return super.run(tasks);
    const tasksPerShard = small ? 1 : this.tasksPerShard;
    this.lastRoute = small ? "small" : "bulk";
    if (mode === "shadow") {
      const localP = super.run(tasks);
      this._shadowCompare(tasks, localP);
      return localP;
    }
    const batch = ++this._batch;
    const results = new Array(n);
    const settled = new Array(n).fill(false);
    const source = new Array(n).fill("");
    const localRuns = new Array(n).fill(null); // {id,p} when a local copy was queued
    let left = n;
    let fatal = null;
    let resolveAll;
    const allDone = new Promise((r) => { resolveAll = r; });

    const settle = (i, value, src) => {
      if (settled[i]) return false;
      settled[i] = true;
      results[i] = value;
      source[i] = src;
      left -= 1;
      if (src === "remote") {
        this.remoteStats.tasksRemote += 1;
        const lr = localRuns[i];
        if (lr && this._cancelQueued(lr.id)) { /* local copy had not started */ }
        this._notify();
      } else this.remoteStats.tasksLocal += 1;
      if (left === 0) resolveAll();
      return true;
    };
    const startLocal = (i, why) => {
      if (settled[i] || localRuns[i]) return;
      const lr = this._runLocal(tasks[i]);
      localRuns[i] = lr;
      if (why === "steal") { this.remoteStats.stolen += 1; this.status.inc("stolen"); }
      if (why === "hedge") { this.remoteStats.hedged += 1; this.status.inc("hedged"); }
      lr.p.then((v) => settle(i, v, "local"), (e) => { fatal = fatal || e; resolveAll(); });
    };

    // Front of the batch runs locally; the tail is offered to remote shards.
    const nRemote = Math.max(1, Math.min(n - 1, Math.floor(n * this.remoteShare)));
    const localIdx = [];
    const remoteIdx = [];
    for (let i = 0; i < n; i++) (i < n - nRemote ? localIdx : remoteIdx).push(i);
    for (const i of localIdx) startLocal(i, "front");

    // Balance remote tasks over shards by estimated cost (greedy, largest first).
    const nShards = Math.max(1, Math.min(this.maxShards, Math.ceil(nRemote / tasksPerShard)));
    const shards = Array.from({ length: nShards }, () => ({ idx: [], cost: 0 }));
    for (const i of remoteIdx.slice().sort((a, b) => taskCost(tasks[b]) - taskCost(tasks[a]))) {
      const s = shards.reduce((m, x) => (x.cost < m.cost ? x : m), shards[0]);
      s.idx.push(i);
      s.cost += taskCost(tasks[i]);
    }

    let canaryP = Promise.resolve();
    let canaryStarted = false;
    const remoteDone = shards.map((s, k) => {
      s.idx.sort((a, b) => a - b);
      const body = packShard(s.idx.map((i) => tasks[i]), { shardId: `b${batch}-s${k}`, key: `b${batch}` });
      const digest = shardDigest(body);
      let timer;
      const deadline = new Promise((_, rej) => { timer = setTimeout(() => rej(new Error("shard deadline")), this.shardTimeoutMs); });
      if (timer.unref) timer.unref();
      return Promise.race([Promise.resolve().then(() => this.transport.run(body, { shardId: body.shardId })), deadline])
        .then((out) => {
          clearTimeout(timer);
          if (!out || out.shardId !== body.shardId || out.digest !== digest || !Array.isArray(out.results) || out.results.length !== s.idx.length) {
            throw new Error("bad shard result (id/digest/count mismatch)");
          }
          this.remoteFails = 0;
          this.remoteStats.shardsOk += 1;
          this.status.inc("shardsOk");
          this.status.set({ lastShardOkAt: Date.now() });
          s.idx.forEach((i, j) => {
            if (settle(i, out.results[j], "remote") && this.canary && !canaryStarted) {
              canaryStarted = true;
              const lr = this._runLocal(tasks[i]);
              canaryP = lr.p.then((local) => {
                if (JSON.stringify(local) === JSON.stringify(out.results[j])) { this.remoteStats.canaryOk += 1; this.status.inc("canaryOk"); return; }
                this.status.inc("canaryMismatch");
                this._disable("canary-mismatch", "remote result differs from local recompute", this.mismatchCooldownMs);
                this.log("remote canary MISMATCH: recomputing remote results locally");
                return Promise.all(remoteIdx.filter((x) => source[x] === "remote").map((x) =>
                  this._runLocal(tasks[x]).p.then((v) => { results[x] = v; source[x] = "local"; })));
              });
            }
          });
        })
        .catch((e) => {
          clearTimeout(timer);
          this._failShard(e);
          if (this.transport.abandon) this.transport.abandon(body.shardId);
          this.log(`remote shard ${body.shardId} failed (${e.message}); running its ${s.idx.length} tasks locally`);
          for (const i of s.idx) startLocal(i, "hedge");
        });
    });

    // Work stealing: once the local queue is drained, take over any remote task still outstanding (tail first).
    const steal = setInterval(() => {
      if (!this.stealing) return;
      if (left === 0 || this.queue.length > 0) return;
      for (const i of remoteIdx.slice().reverse()) if (!settled[i] && !localRuns[i]) { startLocal(i, "steal"); break; }
    }, 500);
    if (steal.unref) steal.unref();

    await allDone;
    clearInterval(steal);
    if (fatal) throw fatal;
    await canaryP;
    void remoteDone; // late shards keep running in the background; their results are ignored
    return results;
  }
}
