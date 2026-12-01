/**
 * Shared ExIt / league / eval primitives. Pure functions of their inputs, so a
 * job gives the same answer on CI and on the box. Training rules untouched:
 * fitness everywhere is match wins (a house / both-lose match counts as a loss).
 */
import { playSeries, heuristicChooser } from "../src/ga2/players.js";
import { unpackGenome, packGenome, adamTrain, gruForward, torsoOf, valueOf } from "../src/ga2/gru.js";
import { searchChooser } from "../src/ga2/netSearch.js";
import { mutate } from "../src/ga2/search.js";
import { makeRng } from "../src/rng.js";

export const VAL_MIX = [["v1", 20], ["rusher", 8], ["slow", 6], ["bluffer", 6], ["hard", 4]];

export function seedish(id) {
  let h = 0;
  for (let i = 0; i < String(id).length; i++) h = (Math.imul(h, 31) + String(id).charCodeAt(i)) >>> 0;
  return h;
}

/** Same schedule shape as ga2-fresh-retest (88 series x mult, both seats). */
export function valSchedule(base, mult) {
  const jobs = [];
  let b = base;
  for (const [name, n0] of VAL_MIX) {
    for (let i = 0; i < n0 * mult; i++) {
      jobs.push({ opp: { kind: name }, oppId: name, seed: b + i, startingFirst: 0 });
      jobs.push({ opp: { kind: name }, oppId: name, seed: b + i, startingFirst: 1 });
    }
    b += 500;
  }
  return jobs;
}

const gcache = new Map();
function genomeOf(packed) {
  if (packed instanceof Float64Array) return packed;
  let g = gcache.get(packed);
  if (!g) {
    g = unpackGenome(packed);
    if (gcache.size > 64) gcache.clear();
    gcache.set(packed, g);
  }
  return g;
}

/** spec: {kind:"net", genome} | {kind:"search", genome, config} | {kind:"<heuristic>"} */
let TABLE = {};
/** Genome table for {ref} specs (set once per worker thread). */
export function setGenomeTable(t) {
  TABLE = t || {};
}
function gOf(spec) {
  if (spec.ref != null) {
    const p = TABLE[spec.ref];
    if (!p) throw new Error(`missing genome ref ${spec.ref}`);
    return genomeOf(p);
  }
  return genomeOf(spec.genome);
}

export function descOf(spec, onSearch = null) {
  if (spec.kind === "net") return { kind: "net", genome: gOf(spec) };
  if (spec.kind === "search") {
    const g = gOf(spec);
    return { kind: "custom", make: (match) => searchChooser(g, match, { config: spec.config || {}, onSearch }) };
  }
  return { kind: spec.kind };
}

export function seriesOutcome(r) {
  return { winner: r.winner, house: Boolean(r.house), games: r.games, matchScores: r.matchScores, bothLoseGames: r.bothLoseGames || 0 };
}

/** One series, subject in seat 0. Optional ExIt recording of the subject's searched moves. */
export function runSeries(task, rec = null) {
  const searchStats = { searched: 0, changed: 0, ms: 0, worlds: 0 };
  const onSearch = (info) => {
    if (info.player !== 0) return;
    searchStats.searched += 1;
    searchStats.ms += info.ms;
    searchStats.worlds += info.n;
    if (info.changed) searchStats.changed += 1;
    if (rec && info.used && info.y != null) {
      const d = info.d;
      rec.push({
        events: d.events.map((e) => Array.from(e)),
        glob: Array.from(d.glob),
        cands: d.cands.map((c) => ({ x: Array.from(c.x), head: c.head })),
        y: info.y,
        h0: info.h0 ? Array.from(info.h0) : undefined,
        vals: info.top.map((t) => [t.i, t.v]),
      });
    }
  };
  const s0 = descOf(task.subject, onSearch);
  const s1 = descOf(task.opp);
  const r = playSeries(task.seed, s0, s1, task.region, { startingFirst: task.startingFirst || 0 });
  return { tag: task.tag, oppId: task.oppId, seed: task.seed, startingFirst: task.startingFirst || 0, ...seriesOutcome(r), search: task.subject.kind === "search" ? searchStats : undefined };
}

/** Series with policy-gradient data for player 0 (same PG recipe as train-v3 worker). */
export function runSeriesPg(task) {
  const s0 = descOf(task.subject);
  const s1 = descOf(task.opp);
  const r = playSeries(task.seed, s0, s1, task.region, { startingFirst: task.startingFirst || 0, pg: true, pgCredit: "series" });
  // Keep at most 8 decisions per series (uniform, seeded) so a generation's PG data stays small.
  let pg = r.pg || [];
  if (pg.length > 8) {
    const rr = makeRng((task.seed ^ 0x2545f491) >>> 0);
    pg = pg.slice();
    for (let i = pg.length - 1; i > 0; i--) { const j = Math.floor(rr() * (i + 1)); [pg[i], pg[j]] = [pg[j], pg[i]]; }
    pg = pg.slice(0, 8);
  }
  return { ...seriesOutcome(r), pg };
}

export function pgUpdate(genome, pg, seed) {
  const r = makeRng(seed ^ 0x7f4a7c15);
  let data = pg;
  if (data.length > 256) {
    data = data.slice();
    for (let i = data.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [data[i], data[j]] = [data[j], data[i]]; }
    data = data.slice(0, 256);
  }
  if (!data.length) return genome;
  const rets = data.map((d) => d.ret);
  const m = rets.reduce((a, b) => a + b, 0) / rets.length;
  const sd = Math.sqrt(rets.reduce((a, b) => a + (b - m) ** 2, 0) / rets.length);
  if (sd <= 1e-6) return genome;
  const g = Float64Array.from(genomeOf(genome));
  adamTrain(g, data.map((d) => ({ ...d, adv: (0.5 * (d.ret - m)) / sd })), makeRng(seed), { epochs: 2, lr: 0.0008 });
  return g;
}

export function score(out) {
  // Match wins only: house / both-lose / loss = 0.
  return out.winner === 0 ? 1 : 0;
}

export function wilson(k, n, z = 1.959964) {
  if (!n) return [0, 1];
  const p = k / n, d = 1 + (z * z) / n;
  const c = p + (z * z) / (2 * n), h = z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n));
  return [(c - h) / d, (c + h) / d];
}

export { packGenome, unpackGenome, mutate, makeRng, heuristicChooser, adamTrain, gruForward, torsoOf, valueOf };


/** Exploiter early-stop: projected remaining gain on a smoothed running-best curve. */
export const PLATEAU = {
  window: 20,
  horizon: 20,
  gain: 0.01,       // stop when projected gain over the next 20 gens is below 1pp
  sustain: 8,       // consecutive gens the projection must stay below the threshold
  minGens: 24,
  smooth: 5,
};

function runningBest(xs) {
  let b = -Infinity;
  return xs.map((x) => { if (x > b) b = x; return b; });
}
function sma(xs, k) {
  const out = [];
  let s = 0;
  for (let i = 0; i < xs.length; i++) {
    s += xs[i];
    if (i >= k) s -= xs[i - k];
    out.push(s / Math.min(i + 1, k));
  }
  return out;
}
function linSlope(xs) {
  const n = xs.length;
  if (n < 2) return 0;
  let sx = 0, sy = 0, sxy = 0, sxx = 0;
  for (let i = 0; i < n; i++) { sx += i; sy += xs[i]; sxy += i * xs[i]; sxx += i * i; }
  const d = n * sxx - sx * sx;
  return d ? (n * sxy - sx * sy) / d : 0;
}

/** Projected gain over the next `horizon` gens from the trailing window of a running-best curve. */
export function projectedGain(bestFits, cfg = PLATEAU) {
  if (!bestFits.length) return { ready: false, gain: Infinity, slope: 0 };
  const sm = sma(runningBest(bestFits), cfg.smooth);
  if (sm.length < cfg.minGens) return { ready: false, gain: Infinity, slope: 0, n: sm.length };
  const win = sm.slice(-Math.min(cfg.window, sm.length));
  const slope = linSlope(win);
  return { ready: true, gain: Math.max(0, slope * cfg.horizon), slope, n: sm.length };
}

/** True when the projection has stayed under `cfg.gain` for `cfg.sustain` consecutive gens. */
export function plateauDecision(bestFits, cfg = PLATEAU) {
  let streak = 0, last = projectedGain(bestFits, cfg);
  const start = Math.max(cfg.minGens, (bestFits.length - cfg.sustain + 1));
  for (let i = start; i <= bestFits.length; i++) {
    last = projectedGain(bestFits.slice(0, i), cfg);
    if (last.ready && last.gain < cfg.gain) streak += 1;
    else streak = 0;
  }
  return { stop: Boolean(last.ready && streak >= cfg.sustain), streak, ...last };
}
