/** Minimal worker pool: run(tasks) -> Promise<results[]> (same order). */
import { Worker } from "node:worker_threads";

export class Pool {
  constructor(n) {
    this.workers = [];
    this.idle = [];
    this.queue = [];
    this.pending = new Map();
    this.nextId = 1;
    const url = new URL("./worker.js", import.meta.url);
    for (let i = 0; i < n; i++) {
      const w = new Worker(url);
      w.on("message", (m) => this._done(w, m));
      w.on("error", (e) => {
        for (const [, p] of this.pending) p.reject(e);
      });
      this.workers.push(w);
      this.idle.push(w);
    }
  }
  _done(w, m) {
    const p = this.pending.get(m.id);
    this.pending.delete(m.id);
    if (m.error) p.reject(new Error(m.error));
    else p.resolve(m.result);
    this.idle.push(w);
    this._pump();
  }
  _pump() {
    while (this.idle.length && this.queue.length) {
      const w = this.idle.pop();
      const { id, task } = this.queue.shift();
      w.postMessage({ id, task });
    }
  }
  run1(task) {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      this.pending.set(id, { resolve, reject });
      this.queue.push({ id, task });
      this._pump();
    });
  }
  run(tasks) {
    return Promise.all(tasks.map((t) => this.run1(t)));
  }
  close() {
    return Promise.all(this.workers.map((w) => w.terminate()));
  }
}
