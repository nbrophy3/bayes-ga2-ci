#!/usr/bin/env node
/**
 * CI / local job runner. Usage: node xit/scripts/xit-job.mjs <in.json.gz> <out.json.gz> [threads]
 * Job types: series (eval), exit-gen (searched self-play + league games -> distill samples),
 * exit-distill (imitate searched moves), exploit (best-response league member vs frozen champs).
 * No secrets, no network: input and output are files.
 */
import fs from "node:fs";
import zlib from "node:zlib";
import os from "node:os";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { fileURLToPath } from "node:url";
import * as L from "./xit-lib.mjs";

const SELF = fileURLToPath(import.meta.url);

function readGz(p) {
  return JSON.parse(zlib.gunzipSync(fs.readFileSync(p)).toString("utf8"));
}
function writeGz(p, obj) {
  fs.writeFileSync(p, zlib.gzipSync(Buffer.from(JSON.stringify(obj)), { level: 6 }));
}

// ---------- thread pool ----------
function pool(tasks, threads, kind, extra = {}) {
  L.setGenomeTable(extra.genomes || {});
  if (threads <= 1 || tasks.length <= 1) {
    return Promise.resolve(tasks.map((t) => doTask(kind, t, extra)));
  }
  return new Promise((resolve, reject) => {
    const out = new Array(tasks.length);
    let next = 0, done = 0;
    const ws = [];
    const feed = (w) => {
      if (next >= tasks.length) { w.terminate(); return; }
      const i = next++;
      w.postMessage({ i, task: tasks[i] });
    };
    for (let k = 0; k < Math.min(threads, tasks.length); k++) {
      const w = new Worker(SELF, { workerData: { kind, extra } });
      w.on("message", (m) => {
        out[m.i] = m.r;
        done += 1;
        if (done === tasks.length) { for (const x of ws) x.terminate(); resolve(out); } else feed(w);
      });
      w.on("error", reject);
      ws.push(w);
      feed(w);
    }
  });
}

function doTask(kind, t, extra) {
  if (kind === "series") return L.runSeries(t);
  if (kind === "exit-gen") {
    const rec = [];
    const r = L.runSeries(t, rec);
    return { ...r, samples: rec };
  }
  if (kind === "pg") return L.runSeriesPg(t);
  throw new Error(`bad kind ${kind}`);
}

if (!isMainThread) {
  L.setGenomeTable((workerData.extra && workerData.extra.genomes) || {});
  parentPort.on("message", ({ i, task }) => {
    let r;
    try { r = doTask(workerData.kind, task, workerData.extra); } catch (e) { r = { error: String(e && e.stack || e) }; }
    parentPort.postMessage({ i, r });
  });
} else {
  main().catch((e) => { console.error(e); process.exit(1); });
}

async function main() {
  const [inP, outP, thr] = process.argv.slice(2);
  const job = readGz(inP);
  const threads = Number(thr) || job.threads || os.cpus().length;
  const t0 = Date.now();
  let out;
  if (job.type === "series") out = await seriesJob(job, threads);
  else if (job.type === "exit-gen") out = await exitGen(job, threads);
  else if (job.type === "exit-distill") out = await exitDistill(job, threads);
  else if (job.type === "exploit") out = await exploitJob(job, threads);
  else throw new Error(`unknown job type ${job.type}`);
  out.jobId = job.jobId;
  out.type = job.type;
  out.ms = Date.now() - t0;
  out.threads = threads;
  writeGz(outP, out);
  console.log(`job ${job.jobId} ${job.type} done in ${Math.round(out.ms / 1000)}s`);
}

async function seriesJob(job, threads) {
  const tasks = job.tasks.map((t) => ({ region: job.region, subject: t.subject || job.subjects[t.s], ...t }));
  const res = await pool(tasks, threads, "series", { genomes: job.genomes || {} });
  return { results: res.map((r, i) => ({ s: job.tasks[i].s, ...r })) };
}

/** Searched games for the subject (seat 0) vs a league; returns imitation samples. */
async function exitGen(job, threads) {
  const deadline = Date.now() + (job.budgetMin || 60) * 60_000;
  const tasks = job.tasks.map((t) => ({ region: job.region, subject: { kind: "search", genome: job.genome, config: job.config || {} }, ...t }));
  const out = [];
  const samples = [];
  // Chunks so the deadline is respected.
  for (let i = 0; i < tasks.length && Date.now() < deadline; i += threads * 2) {
    const part = await pool(tasks.slice(i, i + threads * 2), threads, "exit-gen", { genomes: job.genomes || {} });
    for (const r of part) {
      if (r.error) { out.push({ error: r.error }); continue; }
      for (const s of r.samples) samples.push(s);
      delete r.samples;
      out.push(r);
    }
  }
  return { results: out, samples };
}

/** Distil searched moves into the net (cross-entropy on the searched choice). */
async function exitDistill(job) {
  const g = L.unpackGenome(job.genome);
  const g2 = Float64Array.from(g);
  const data = job.samples.map((s) => ({
    events: s.events.map((e) => Float64Array.from(e)),
    glob: Float64Array.from(s.glob),
    cands: s.cands.map((c) => ({ x: Float64Array.from(c.x), head: c.head })),
    y: s.y,
    h0: s.h0 ? Float64Array.from(s.h0) : undefined,
  }));
  // Hold out 10% to report imitation accuracy before / after.
  const rng = L.makeRng(job.seed || 7);
  const idx = data.map((_, i) => i);
  for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  const nHeld = Math.max(1, Math.floor(idx.length * 0.1));
  const held = idx.slice(0, nHeld).map((i) => data[i]);
  const train = idx.slice(nHeld).map((i) => data[i]);
  const acc = (gg) => {
    let ok = 0;
    for (const d of held) {
      const { h } = L.gruForward(gg, d.events, d.h0);
      const { t } = L.torsoOf(gg, h, d.glob);
      const s = d.cands.map((c) => scoreOne(gg, t, c));
      let bi = 0;
      for (let i = 1; i < s.length; i++) if (s[i] > s[bi]) bi = i;
      if (bi === d.y) ok += 1;
    }
    return ok / held.length;
  };
  const before = acc(g);
  const epochs = job.epochs ?? 3;
  const history = [];
  for (let ep = 0; ep < epochs; ep++) {
    L.adamTrain(g2, train, L.makeRng((job.seed || 7) + ep), { epochs: 1, lr: job.lr ?? 0.0005 });
    history.push(acc(g2));
  }
  return { genome: L.packGenome(g2), nTrain: train.length, nHeld, accBefore: before, accAfter: history };
}

import { headScore } from "../src/ga2/gru.js";
function scoreOne(g, t, c) {
  return headScore(g, t, c.x, c.head).s;
}

/**
 * Best-response league member: GA + PG against frozen champions, fitness = match
 * wins vs those champions; final held-out test on fresh seeds.
 */
async function exploitJob(job, threads) {
  const deadline = Date.now() + (job.budgetMin || 300) * 60_000;
  const rng = L.makeRng(job.seed || 1);
  const targets = job.targets; // [{id, genome}]
  const P = job.pop || 32;
  const keep = job.keep || 8;
  const nPer = job.seriesPerTarget || 8;
  const maxGens = job.maxGens || 400;
  const snapMs = (job.snapMin || 60) * 60_000;
  const snapPath = process.env.XIT_SNAP_PATH || job.snapPath || null;
  let pop, gen, log, best, bestFits, lastSnapAt;
  if (job.resume && Array.isArray(job.resume.pop) && job.resume.pop.length) {
    pop = job.resume.pop.map((x) => ({ id: x.id, genome: x.genome }));
    while (pop.length < P) {
      const p = pop[pop.length % Math.max(1, pop.length)];
      pop.push({ id: `m${pop.length}`, genome: L.packGenome(L.mutate(L.unpackGenome(p.genome), rng, { sigma: 0.08 })) });
    }
    if (pop.length > P) pop = pop.slice(0, P);
    gen = job.resume.gen || 0;
    log = job.resume.log || [];
    best = job.resume.best || null;
    bestFits = job.resume.bestFits || [];
    lastSnapAt = 0;
  } else {
    pop = (job.init || []).slice(0, P).map((x, i) => ({ id: x.id || `init${i}`, genome: x.genome }));
    while (pop.length < P) {
      const p = pop[pop.length % Math.max(1, (job.init || pop).length || 1)] || pop[0];
      pop.push({ id: `m${pop.length}`, genome: L.packGenome(L.mutate(L.unpackGenome(p.genome), rng, { sigma: 0.08 })) });
    }
    log = [];
    gen = 0;
    best = null;
    bestFits = [];
    lastSnapAt = Date.now();
  }
  const evalPop = async (members, seedBase, withPg) => {
    const tasks = [];
    const genomes = {};
    members.forEach((m, mi) => { genomes[`m${mi}`] = m.genome; });
    targets.forEach((t, ti) => { genomes[`t${ti}`] = t.genome; });
    members.forEach((m, mi) => {
      targets.forEach((t, ti) => {
        for (let k = 0; k < nPer; k++) {
          tasks.push({ mi, region: job.region, subject: { kind: "net", ref: `m${mi}` }, opp: { kind: "net", ref: `t${ti}` }, seed: seedBase + ti * 1000 + (k >> 1), startingFirst: k & 1 });
        }
      });
    });
    const res = await pool(tasks, threads, withPg ? "pg" : "series", { genomes });
    const fit = members.map(() => ({ w: 0, n: 0, pg: [] }));
    res.forEach((r, i) => {
      const f = fit[tasks[i].mi];
      f.n += 1;
      f.w += L.score(r);
      if (withPg && r.pg) for (const d of r.pg) f.pg.push(d);
    });
    return fit;
  };
  const testOne = async (member, seedBase, nTest) => {
    const tasks = [];
    const genomes = { m0: member.genome };
    targets.forEach((t, ti) => { genomes[`t${ti}`] = t.genome; });
    targets.forEach((t, ti) => {
      for (let k = 0; k < nTest; k++) tasks.push({ ti, region: job.region, subject: { kind: "net", ref: "m0" }, opp: { kind: "net", ref: `t${ti}` }, seed: seedBase + ti * 10_000 + (k >> 1), startingFirst: k & 1 });
    });
    const res = await pool(tasks, threads, "series", { genomes });
    const cell = () => ({ w: 0, l: 0, h: 0, n: 0 });
    const rows = targets.map(() => ({ ...cell(), halves: [cell(), cell()] }));
    res.forEach((r, i) => {
      const t = tasks[i];
      const c = rows[t.ti];
      const hc = c.halves[(t.seed - seedBase - t.ti * 10_000) & 1];
      for (const x of [c, hc]) {
        x.n += 1;
        if (r.winner === 0) x.w += 1; else if (r.house || r.winner == null) x.h += 1; else x.l += 1;
      }
    });
    const w = rows.reduce((a, b) => a + b.w, 0), n = rows.reduce((a, b) => a + b.n, 0);
    return { id: member.id, genome: member.genome, test: rows.map((r, ti) => ({ target: targets[ti].id, ...r, ci: L.wilson(r.w, r.n) })), win: n ? w / n : 0, ci: L.wilson(w, n) };
  };
  const resumeState = () => ({ pop: pop.map((p) => ({ id: p.id, genome: p.genome })), gen, log, best, bestFits });
  const writeSnap = (payload) => {
    if (!snapPath) return;
    const tmp = snapPath + ".tmp";
    writeGz(tmp, { jobId: job.jobId, region: job.region, ...payload });
    fs.renameSync(tmp, snapPath);
  };

  let stopReason = null;
  let lastGenMs = 0;
  while (gen < maxGens) {
    const testPad = (job.testMin || 25) * 60_000;
    if (Date.now() + lastGenMs * 1.2 + testPad > deadline) { stopReason = "time-budget"; break; }
    const tGen = Date.now();
    const fit = await evalPop(pop, (job.seedBase || 7_000_000) + gen * 50_000, true);
    const ranked = pop.map((m, i) => ({ ...m, fit: fit[i].n ? fit[i].w / fit[i].n : 0, pg: fit[i].pg })).sort((a, b) => b.fit - a.fit);
    lastGenMs = Date.now() - tGen;
    log.push({ gen, best: ranked[0].fit, mean: ranked.reduce((a, b) => a + b.fit, 0) / ranked.length, ms: lastGenMs });
    bestFits.push(ranked[0].fit);
    if (!best || ranked[0].fit >= best.fit) best = { id: ranked[0].id, genome: ranked[0].genome, fit: ranked[0].fit, gen };
    const dec = L.plateauDecision(bestFits);
    log[log.length - 1].projectedGain = dec.ready ? dec.gain : null;
    log[log.length - 1].plateauStreak = dec.streak;
    if (dec.stop) { stopReason = "plateau"; gen += 1; break; }
    const parents = ranked.slice(0, keep);
    const next = parents.map((p) => ({ id: p.id, genome: p.genome }));
    let c = 0;
    while (next.length < P) {
      const p = parents[c % parents.length];
      let g = L.unpackGenome(p.genome);
      if (c % 2 === 0 && p.pg.length) g = L.pgUpdate(g, p.pg, (job.seed || 1) + gen * 997 + c);
      else g = L.mutate(g, rng, { sigma: [0.02, 0.04, 0.08][c % 3] });
      next.push({ id: `${p.id.split("~")[0]}~g${gen}c${c}`, genome: L.packGenome(g) });
      c += 1;
    }
    pop = next;
    gen += 1;
    if (Date.now() - lastSnapAt >= snapMs && best) {
      const snap = await testOne(best, (job.testSeedBase || 8_800_000) + gen * 1000, job.testSeries || 160);
      writeSnap({ gen, stopReason: null, snapshot: true, best: snap, trainFit: best.fit, trainGen: best.gen, resume: resumeState() });
      lastSnapAt = Date.now();
    }
  }
  if (!stopReason) stopReason = gen >= maxGens ? "safety-cap" : "time-budget";
  const leveledOff = stopReason === "plateau" || stopReason === "safety-cap";

  if (!leveledOff) {
    let snap = null;
    if (best) snap = await testOne(best, (job.testSeedBase || 8_800_000) + gen * 1000, job.testSeries || 160);
    writeSnap({ gen, stopReason, snapshot: true, leveledOff: false, best: snap, trainFit: best && best.fit, trainGen: best && best.gen, resume: resumeState() });
    return { gens: gen, log, stopReason, leveledOff: false, bestTrain: best && { id: best.id, fit: best.fit, gen: best.gen }, finals: snap ? [snap] : [], resume: resumeState() };
  }

  // Held-out test: the best few on fresh deals, both seats.
  const finals = pop.slice(0, keep);
  const nTest = job.testSeries || 160;
  const tasks = [];
  const genomes = {};
  finals.forEach((m, mi) => { genomes[`m${mi}`] = m.genome; });
  targets.forEach((t, ti) => { genomes[`t${ti}`] = t.genome; });
  finals.forEach((m, mi) => targets.forEach((t, ti) => {
    for (let k = 0; k < nTest; k++) tasks.push({ mi, ti, region: job.region, subject: { kind: "net", ref: `m${mi}` }, opp: { kind: "net", ref: `t${ti}` }, seed: (job.testSeedBase || 8_800_000) + ti * 10_000 + (k >> 1), startingFirst: k & 1 });
  }));
  const res = await pool(tasks, threads, "series", { genomes });
  const cell = () => ({ w: 0, l: 0, h: 0, n: 0 });
  const tab = finals.map(() => targets.map(() => ({ ...cell(), halves: [cell(), cell()] })));
  res.forEach((r, i) => {
    const t = tasks[i];
    const c = tab[t.mi][t.ti];
    const hc = c.halves[(t.seed - (job.testSeedBase || 8_800_000) - t.ti * 10_000) & 1];
    for (const x of [c, hc]) {
      x.n += 1;
      if (r.winner === 0) x.w += 1; else if (r.house || r.winner == null) x.h += 1; else x.l += 1;
    }
  });
  const summ = finals.map((m, mi) => {
    const rows = tab[mi];
    const w = rows.reduce((a, b) => a + b.w, 0), n = rows.reduce((a, b) => a + b.n, 0);
    return { id: m.id, genome: m.genome, test: rows.map((r, ti) => ({ target: targets[ti].id, ...r, ci: L.wilson(r.w, r.n) })), win: n ? w / n : 0, ci: L.wilson(w, n) };
  }).sort((a, b) => b.win - a.win);
  writeSnap({ gen, stopReason, snapshot: true, leveledOff: true, best: summ[0], trainFit: best && best.fit, trainGen: best && best.gen });
  return { gens: gen, log, stopReason, leveledOff: true, bestTrain: best && { id: best.id, fit: best.fit, gen: best.gen }, finals: summ };
}
