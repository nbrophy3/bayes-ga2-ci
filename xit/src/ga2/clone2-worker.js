/**
 * clone2 worker: for one handmade teacher, collect many decisions across all 4 rule
 * regions against varied opponents, train a GRU clone with held-out early stopping
 * (fresh init and warm start from the old clone; keep the better), then validate by play.
 * Budgets use CPU time so VM freezes don't eat them.
 */
import { parentPort } from "node:worker_threads";
import { readFileSync } from "node:fs";
import { makeRng } from "../rng.js";
import { playSeries } from "./players.js";
import { adamTrain, cloneAccuracy, unpackGenome, packGenome, randomGenome, copyGenome } from "./gru.js";
import { REGIONS } from "../match.js";

const OPPS = ["v1", "v2", "rusher", "slow", "bluffer", "hard", "v3", "v4", "random"];
const cpuSec = () => process.cpuUsage().user / 1e6 + process.cpuUsage().system / 1e6;
const memAvail = () => {
  try {
    const m = /MemAvailable:\s+(\d+)/.exec(readFileSync("/proc/meminfo", "utf8"));
    return m ? Number(m[1]) / 1024 : 1e9;
  } catch { return 1e9; }
};
const sleepMs = (ms) => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
function waitMem(minMb, log) {
  let warned = false;
  while (memAvail() < minMb) {
    if (!warned) { log(`low memory (${memAvail().toFixed(0)} MB), pausing`); warned = true; }
    sleepMs(30_000);
  }
}
const f32 = (a) => Float32Array.from(a);
function slimSample(d) {
  return { events: d.events.map(f32), glob: f32(d.glob), cands: d.cands.map((c) => ({ x: f32(c.x), head: c.head })), y: d.y };
}

function collect(job, log) {
  const perRegion = Math.ceil(job.nTrain / REGIONS.length);
  const heldPerRegion = Math.ceil(job.nHeld / REGIONS.length);
  const train = [], held = [];
  const cnt = REGIONS.map(() => ({ train: 0, held: 0 }));
  const c0 = cpuSec();
  let i = 0;
  while (true) {
    const ri = i % REGIONS.length;
    const k = Math.floor(i / REGIONS.length);
    const isHeld = k % 7 === 6;
    const c = cnt[ri];
    const full = (r) => cnt[r].train >= perRegion && cnt[r].held >= heldPerRegion;
    if (REGIONS.every((_, r) => full(r))) break;
    if (cpuSec() - c0 > job.collectCpuSec) { log(`collect CPU cap hit at ${train.length}+${held.length}`); break; }
    if ((isHeld ? c.held >= heldPerRegion : c.train >= perRegion)) { i++; continue; }
    if (i % 50 === 0) waitMem(job.minMemMb, log);
    const opp = OPPS[(k + ri) % OPPS.length];
    const seed = (job.seedBase + i) >>> 0;
    const r = playSeries(seed, { kind: job.name }, { kind: opp }, REGIONS[ri], { pg: true, startingFirst: k % 2 });
    const dst = isHeld ? held : train;
    for (const d of r.pg || []) {
      if (isHeld ? c.held >= heldPerRegion : c.train >= perRegion) break;
      dst.push(slimSample(d));
      if (isHeld) c.held++; else c.train++;
    }
    i++;
  }
  return { train, held, series: i, cpu: cpuSec() - c0, perRegion: cnt };
}

function fit(init, train, held, seed, job, log, label) {
  const g = init;
  const rng = makeRng(seed);
  let best = copyGenome(g), bestAcc = cloneAccuracy(g, held), lr = job.lr, bad = 0, ep = 0;
  const c0 = cpuSec();
  while (ep < job.maxEpochs && cpuSec() - c0 < job.trainCpuSec) {
    adamTrain(g, train, rng, { epochs: 2, lr });
    ep += 2;
    const acc = cloneAccuracy(g, held);
    log(`${label} ep ${ep} lr ${lr} held ${(acc * 100).toFixed(1)}%`);
    if (acc > bestAcc + 0.002) { bestAcc = acc; best = copyGenome(g); bad = 0; }
    else {
      bad++;
      if (bad === 2) { lr /= 2; g.set(best); }
      if (bad >= 4) break;
    }
  }
  return { genome: best, held: bestAcc, epochs: ep, cpu: cpuSec() - c0 };
}

function play(genomePacked, job, seedBase) {
  const me = { kind: "net", genome: genomePacked };
  const out = { val: { n: 0, w: 0, both: 0 }, teacher: { n: 0, w: 0, both: 0 }, byRegion: {} };
  let s = seedBase;
  for (const region of REGIONS) {
    const br = { val: { n: 0, w: 0 }, teacher: { n: 0, w: 0 } };
    const blocks = [...Object.entries(job.valSeeds).map(([k, n]) => ["val", k, n]), ["teacher", job.name, job.teacherSeeds]];
    for (const [bucket, kind, n] of blocks) {
      for (let j = 0; j < n; j++) {
        s++;
        for (const sf of [0, 1]) {
          const r = playSeries(s, me, { kind }, region, { startingFirst: sf });
          out[bucket].n++; br[bucket].n++;
          if (r.winner === 0) { out[bucket].w++; br[bucket].w++; }
          else if (r.winner == null) out[bucket].both++;
        }
      }
    }
    out.byRegion[region] = br;
  }
  return out;
}

parentPort.on("message", ({ id, job }) => {
  const log = (m) => parentPort.postMessage({ id, log: `[${job.name}] ${m}` });
  try {
    waitMem(job.minMemMb, log);
    const data = collect(job, log);
    log(`collected ${data.train.length} train + ${data.held.length} held-out decisions from ${data.series} series (${data.cpu.toFixed(0)} cpu s)`);
    const old = job.oldGenome ? unpackGenome(job.oldGenome) : null;
    const oldHeld = old ? cloneAccuracy(old, data.held) : 0;
    const oldTrainAcc = old ? cloneAccuracy(old, data.train.slice(0, 2000)) : 0;
    log(`old clone agreement on new held-out: ${(oldHeld * 100).toFixed(1)}%`);
    const cands = [];
    cands.push({ init: "fresh", ...fit(randomGenome(makeRng(job.seedBase ^ 0xabc), 0.5), data.train, data.held, job.seedBase + 1, job, log, "fresh") });
    if (old) cands.push({ init: "warm", ...fit(copyGenome(old), data.train, data.held, job.seedBase + 2, job, log, "warm") });
    cands.sort((a, b) => b.held - a.held);
    const best = cands[0];
    const trainAcc = cloneAccuracy(best.genome, data.train.slice(0, 2000));
    const nTrain = data.train.length, nHeld = data.held.length;
    data.train.length = 0; data.held.length = 0; // free before play
    const packed = packGenome(best.genome);
    log(`best ${best.init}: held-out ${(best.held * 100).toFixed(1)}% (train ${(trainAcc * 100).toFixed(1)}%); validating by play`);
    const c0 = cpuSec();
    const playNew = play(packed, job, job.seedBase + 50_000);
    const playOld = job.oldGenome ? play(job.oldGenome, job, job.seedBase + 50_000) : null;
    parentPort.postMessage({ id, result: {
      name: job.name, genome: packed, init: best.init, epochs: best.epochs,
      heldNew: best.held, trainNew: trainAcc, heldOld: oldHeld, trainOld: oldTrainAcc,
      candidates: cands.map((c) => ({ init: c.init, held: c.held, epochs: c.epochs, cpu: c.cpu })),
      nTrain, nHeld, series: data.series, perRegion: data.perRegion, collectCpu: data.cpu,
      playNew, playOld, playCpu: cpuSec() - c0,
    } });
  } catch (err) {
    parentPort.postMessage({ id, error: String(err && err.stack ? err.stack : err) });
  }
});
