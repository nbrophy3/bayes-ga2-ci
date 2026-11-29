/** Transports for HybridPool. A transport is { run(shardBody, ctx) -> Promise<{shardId,digest,results}> }. */
import { spawn } from "node:child_process";
import { mkdtempSync, writeFileSync, readFileSync, rmSync } from "node:fs";
import { gzipSync, gunzipSync, gzip as gzipCb, gunzip as gunzipCb } from "node:zlib";
import { promisify } from "node:util";
const gzipA = promisify(gzipCb);
const gunzipA = promisify(gunzipCb);
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

/** Runs shards in child processes on this machine. Used by tests and as a dry-run stand-in for a CI runner. */
export class LocalProcessTransport {
  constructor(opts = {}) {
    this.workers = opts.workers ?? 1;
    this.nice = opts.nice ?? 19;
    this.dir = mkdtempSync(path.join(opts.tmpDir || os.tmpdir(), "ga2-shards-"));
  }
  run(body, ctx = {}) {
    const inp = path.join(this.dir, `${body.shardId}.in.json.gz`);
    const out = path.join(this.dir, `${body.shardId}.out.json.gz`);
    writeFileSync(inp, gzipSync(JSON.stringify(body)));
    return new Promise((resolve, reject) => {
      const p = spawn("nice", ["-n", String(this.nice), process.execPath, "--max-old-space-size=3000", path.join(ROOT, "scripts/ci-shard.mjs"), inp, out, String(this.workers)], { stdio: "ignore" });
      p.on("error", reject);
      p.on("exit", (code) => {
        if (code !== 0) return reject(new Error(`ci-shard exited ${code}`));
        try { resolve(JSON.parse(gunzipSync(readFileSync(out)))); } catch (e) { reject(e); } finally { rmSync(inp, { force: true }); rmSync(out, { force: true }); }
      });
    });
  }
  close() { rmSync(this.dir, { recursive: true, force: true }); }
}

/**
 * GitHub Actions transport. Protocol: shard input is uploaded as a release asset on the long-lived
 * release `ga2-shards`, the `ga2-shard` workflow is dispatched with the asset names, the runner uploads
 * `<id>.out.json.gz`, and one shared poller (every pollMs) picks results up and deletes both assets.
 * The token is read at call time from the file named by GA2_CI_TOKEN_FILE (or the env var
 * GA2_CI_TOKEN); it is never logged, written anywhere, or put in the public repo.
 */
export class GithubActionsTransport {
  constructor(opts = {}) {
    this.repo = opts.repo || process.env.GA2_CI_REPO; // "owner/name"
    this.apiBase = (opts.apiBase || process.env.GA2_CI_API || "https://api.github.com").replace(/\/$/, "");
    this.status = opts.status || null; // CiStatus (optional): token expiry, cancelled runs
    this.abandoned = new Set();
    this.tokenFile = opts.tokenFile || process.env.GA2_CI_TOKEN_FILE || "";
    this.ref = opts.ref || "main";
    this.pollMs = opts.pollMs ?? 15_000;
    this.workers = opts.workers ?? 4;
    this.release = opts.release || "ga2-shards";
    this.waiting = new Map(); // asset name -> {resolve, reject, nameIn}
    this._rel = null;
    this._timer = null;
  }
  _token() {
    let t = process.env.GA2_CI_TOKEN || "";
    if (this.tokenFile) t = readFileSync(this.tokenFile, "utf8").trim();
    if (!t) throw new Error("no CI token configured");
    return t;
  }
  async _api(method, url, body, extra = {}) {
    const full = url.startsWith("http") ? url : `${this.apiBase}/repos/${this.repo}${url}`;
    let r;
    try {
      r = await fetch(full, { method, body, headers: { Authorization: `Bearer ${this._token()}`, Accept: "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", ...extra } });
    } catch (e) {
      const c = e && e.cause; // network-level failure: say why (code only, never headers)
      throw new Error(`${e.message}${c ? ` (${c.code || c.name || c.message})` : ""} on ${method} ${String(url).replace(/\?.*$/, "").slice(0, 60)}`);
    }
    const exp = r.headers.get("github-authentication-token-expiration");
    if (exp && this.status) { const t = Date.parse(exp); if (t) this.status.s.tokenExpiresAt = t; }
    if (!r.ok && r.status !== 204) {
      const e = new Error(`${method} ${url.replace(/\?.*$/, "").replace(/^https?:\/\/[^/]+/, "")} -> HTTP ${r.status}`);
      if (r.status === 401 || r.status === 403) e.code = "auth";
      e.status = r.status;
      throw e;
    }
    return r;
  }
  async _release() {
    if (!this._rel) this._rel = await (await this._api("GET", `/releases/tags/${this.release}`)).json();
    return this._rel;
  }
  _ensurePoller() {
    if (this._timer) return;
    this._pollFails = 0;
    this._timer = setInterval(() => this._poll().then(() => { this._pollFails = 0; }, (e) => {
      this._pollFails += 1;
      // Token revoked/expired, or the API is unreachable for several polls: fail the waiting shards now
      // (the pool re-runs them locally) instead of letting each one sit until its deadline.
      if ((e && e.code === "auth") || this._pollFails >= 5) {
        const err = e && e.code === "auth" ? e : Object.assign(new Error(`poll failing: ${e && e.message}`), { code: "poll" });
        for (const [name, w] of this.waiting) { this.waiting.delete(name); w.reject(err); }
      }
    }), this.pollMs);
    if (this._timer.unref) this._timer.unref();
  }
  async _poll() {
    if (!this.waiting.size) { clearInterval(this._timer); this._timer = null; return; }
    const rel = await this._release();
    let assets = [];
    for (let page = 1; page <= 10; page++) {
      const a = await (await this._api("GET", `/releases/${rel.id}/assets?per_page=100&page=${page}`)).json();
      assets = assets.concat(a);
      if (a.length < 100) break;
    }
    for (const a of assets) {
      const w = this.waiting.get(a.name);
      if (!w) {
        // Orphan result (shard abandoned): delete it and its input.
        if (a.name.endsWith(".out.json.gz")) {
          const nin = a.name.replace(/\.out\.json\.gz$/, ".in.json.gz");
          for (const x of assets) if (x.name === a.name || x.name === nin) this._api("DELETE", x.url).catch(() => {});
          if (this.status) { this.status.inc("orphansCleaned"); this.status.event("orphan-cleaned", a.name); }
        }
        continue;
      }
      this.waiting.delete(a.name);
      try {
        const bin = await (await this._api("GET", a.url, undefined, { Accept: "application/octet-stream" })).arrayBuffer();
        w.resolve(JSON.parse(await gunzipA(Buffer.from(bin))));
      } catch (e) { w.reject(e); }
      for (const x of assets) if (x.name === a.name || x.name === w.nameIn) this._api("DELETE", x.url).catch(() => {});
    }
  }
  async run(body) {
    const rel = await this._release();
    const nameIn = `${body.shardId}.in.json.gz`;
    const nameOut = `${body.shardId}.out.json.gz`;
    const up = rel.upload_url.replace(/\{.*$/, "");
    // Memory guard: stringify+gzip of a shard is ~100+ MB transient; do at most `uploadConcurrency` at once so
    // 20 shards cannot spike RAM on the training box (that once pushed MemAvailable under the watchdog floor).
    await this._acquire();
    let data;
    try {
      data = await gzipA(JSON.stringify(body));
      await this._upload(up, nameIn, nameOut, rel, data);
    } finally { data = null; this._release2(); }
    const p = new Promise((resolve, reject) => this.waiting.set(nameOut, { resolve, reject, nameIn }));
    await this._api("POST", `/actions/workflows/ga2-shard.yml/dispatches`, JSON.stringify({ ref: this.ref, inputs: { asset_in: nameIn, asset_out: nameOut, workers: String(this.workers) } }), { "Content-Type": "application/json" });
    this._ensurePoller();
    return p;
  }
  _acquire() {
    this._slots = this._slots ?? 0;
    this._q = this._q || [];
    const max = this.uploadConcurrency ?? 3;
    if (this._slots < max) { this._slots += 1; return Promise.resolve(); }
    return new Promise((r) => this._q.push(r));
  }
  _release2() {
    const n = this._q && this._q.shift();
    if (n) n(); else this._slots -= 1;
  }
  async _upload(up, nameIn, nameOut, rel, data) {
    try {
      await this._api("POST", `${up}?name=${encodeURIComponent(nameIn)}`, data, { "Content-Type": "application/gzip" });
    } catch (e) {
      if (!/HTTP 422/.test(e.message)) throw e;
      // A stale asset with this name (e.g. from an interrupted run): remove it and retry once.
      const stale = await (await this._api("GET", `/releases/${rel.id}/assets?per_page=100`)).json();
      for (const x of stale) if (x.name === nameIn || x.name === nameOut) await this._api("DELETE", x.url);
      await this._api("POST", `${up}?name=${encodeURIComponent(nameIn)}`, data, { "Content-Type": "application/gzip" });
    }
  }
  /** Cheap health check used before re-enabling: token valid, repo and release reachable. */
  async probe() {
    this._rel = null;
    await this._api("GET", "");
    await this._release();
    return true;
  }
  /**
   * Forget a shard we no longer need (late/failed): its out-asset is cleaned up if it appears, and any
   * still-running workflow run for it is cancelled (best effort) so it does not burn runner time.
   */
  abandon(shardId) {
    this.waiting.delete(`${shardId}.out.json.gz`);
    this.abandoned.add(shardId);
    this.cancelRuns([shardId]).catch(() => {});
  }
  async cancelRuns(shardIds) {
    let n = 0;
    for (const st of ["queued", "in_progress"]) {
      const r = await (await this._api("GET", `/actions/workflows/ga2-shard.yml/runs?status=${st}&per_page=100`)).json();
      for (const run of r.workflow_runs || []) {
        if (shardIds.some((id) => (run.display_title || run.name || "").includes(id))) {
          await this._api("POST", `/actions/runs/${run.id}/cancel`).catch(() => {});
          n += 1;
        }
      }
    }
    if (n && this.status) { this.status.inc("runsCancelled", n); this.status.event("runs-cancelled", `${n} stuck/abandoned run(s) cancelled`); }
    return n;
  }
}
