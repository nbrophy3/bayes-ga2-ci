/**
 * Adaptive-growth decisions from logs/ga2-counter-holds*.jsonl (training-only; no extra games).
 *  - growthTrigger(): is a region's hold vs ALL counters stuck or cycling for N gens?
 *  - growthVerdict(): did the grown (big) lineage beat the small lineage with confidence?
 * Same rule for both regions. Verdict "keep" needs a significantly higher pooled hold on the
 * counters both lineages faced, and a handmade-val no more than 2pp lower. Otherwise "rollback"
 * (discard the big lineage, the small one was never touched).
 */
import { readFileSync, existsSync } from "node:fs";
import { diffBound } from "./promoGuards.js";

export const GROWTH = { stuckN: 8, slopePerGen: 0.003, cycleFlips: 4, cycleRange: 0.08, minGensSinceGrowth: 40, probationGens: 10, zKeep: 1.2816, valMargin: 0.02, minGain: 0.02, valN: 264, zVal: 0.8416 };

export function readJsonl(file) {
  if (!existsSync(file)) return [];
  const out = [];
  for (const line of readFileSync(file, "utf8").split("\n")) { if (!line) continue; try { out.push(JSON.parse(line)); } catch { /* skip */ } }
  return out;
}
const median = (xs) => { const s = xs.slice().sort((a, b) => a - b); return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : null; };

/** Series of {gen, all} for a region (last row per gen). */
export function holdSeries(rows, region) {
  const m = new Map();
  for (const r of rows) if (r.type === "holds" && r.region === region && r.all != null) m.set(r.gen, r.all);
  return [...m.entries()].sort((a, b) => a[0] - b[0]).map(([gen, all]) => ({ gen, all }));
}

/** Theil-Sen slope with the 10th/90th percentile of pairwise slopes as an ~80% interval. */
export function theilSen(ys) {
  const sl = [];
  for (let i = 0; i < ys.length; i++) for (let j = i + 1; j < ys.length; j++) sl.push((ys[j] - ys[i]) / (j - i));
  sl.sort((a, b) => a - b);
  if (!sl.length) return null;
  return { slope: median(sl), lo: sl[Math.floor(0.1 * (sl.length - 1))], hi: sl[Math.ceil(0.9 * (sl.length - 1))] };
}

export function growthTrigger(rows, region, { gen = null, lastGrowthGen = null, lastPromoGen = null, cfg = GROWTH } = {}) {
  const ser = holdSeries(rows, region).filter((p) => gen == null || p.gen <= gen).slice(-cfg.stuckN);
  if (ser.length < cfg.stuckN) return { stuck: false, reason: `need ${cfg.stuckN} gens, have ${ser.length}` };
  const ys = ser.map((p) => p.all), ts = theilSen(ys);
  let flips = 0;
  for (let i = 2; i < ys.length; i++) if ((ys[i] - ys[i - 1]) * (ys[i - 1] - ys[i - 2]) < 0) flips++;
  const range = Math.max(...ys) - Math.min(...ys);
  const flat = ts.slope < cfg.slopePerGen && ts.lo <= 0 && ts.hi >= 0 || (ts.slope < cfg.slopePerGen && ts.hi < cfg.slopePerGen * 3);
  const cycling = flips >= cfg.cycleFlips && range > cfg.cycleRange;
  const lastGen = ser.at(-1).gen;
  const sinceGrowth = lastGrowthGen == null ? Infinity : lastGen - lastGrowthGen;
  const sincePromo = lastPromoGen == null ? Infinity : lastGen - lastPromoGen;
  const stuck = (flat || cycling) && sinceGrowth >= cfg.minGensSinceGrowth && sincePromo >= 15;
  return { stuck, flat, cycling, slope: ts.slope, flips, range, sinceGrowth, sincePromo, reason: stuck ? (cycling ? "cycling" : "flat") : "not stuck" };
}

/** Pool the last `last` gens of a lineage's per-counter holds over the given counter ids. */
export function pooledHold(rows, region, ids, { fromGen = -Infinity, last = GROWTH.probationGens } = {}) {
  const gens = [...new Set(rows.filter((r) => r.type === "holds" && r.region === region && r.gen > fromGen).map((r) => r.gen))].sort((a, b) => a - b).slice(-last);
  const set = new Set(gens);
  let n = 0, wins = 0;
  for (const r of rows) {
    if (r.type !== "holds" || r.region !== region || !set.has(r.gen)) continue;
    for (const [id, c] of Object.entries(r.perCounter || {})) if (ids.has(id) && c.hold != null && c.n) { n += c.n; wins += c.hold * c.n; }
  }
  return { n, wins, gens: gens.length };
}
const sharedIds = (a, b, region) => {
  const ids = (rows) => new Set(rows.filter((r) => r.type === "holds" && r.region === region).flatMap((r) => Object.keys(r.perCounter || {})));
  const x = ids(a), y = ids(b);
  return new Set([...x].filter((i) => y.has(i)));
};
const lastVal = (rows, region, from = -Infinity, last = 2) => {
  const v = rows.filter((r) => r.type === "val" && r.region === region && r.gen > from && r.top3 != null).slice(-last);
  return v.length ? v.reduce((a, r) => a + r.top3, 0) / v.length : null;
};

/**
 * mainRows: the small lineage's holds log; bigRows: the big lineage's. baseGen = gen the big lineage branched at.
 * Compares the same counters, the same number of gens: big = its last M gens; small = its M gens right
 * before the branch (the counters are a frozen copy at the branch, so the shared set is fair for both).
 */
export function growthVerdict(mainRows, bigRows, region, baseGen, cfg = GROWTH) {
  const ids = sharedIds(mainRows, bigRows, region);
  const big = pooledHold(bigRows, region, ids, { fromGen: baseGen, last: cfg.probationGens });
  const small = pooledHold(mainRows, region, ids, { last: cfg.probationGens, fromGen: baseGen - cfg.probationGens });
  const mainAfter = pooledHold(mainRows.filter((r) => r.gen <= baseGen + cfg.probationGens), region, ids, { last: cfg.probationGens, fromGen: baseGen }); // small lineage over the same gens, if it ran them
  const ref = mainAfter.n ? mainAfter : small;
  const out = { region, baseGen, shared: ids.size, big: { gens: big.gens, n: Math.round(big.n), hold: big.n ? big.wins / big.n : null }, small: { gens: ref.gens, n: Math.round(ref.n), hold: ref.n ? ref.wins / ref.n : null } };
  if (!big.n || !ref.n || big.gens < cfg.probationGens) return { ...out, verdict: "rollback", why: `not enough probation data (big gens ${big.gens}/${cfg.probationGens})` };
  // Games across consecutive gens re-measure nearly the same champions: count each gen's games once (n/gens), not all of them.
  const eff = (x) => ({ n: x.n / Math.max(1, x.gens), wins: x.wins / Math.max(1, x.gens) });
  const d = diffBound(eff(big), eff(ref), cfg.zKeep);
  const vb = lastVal(bigRows, region, baseGen), vs = lastVal(mainRows, region, baseGen - cfg.probationGens);
  let valOk = true, valNote = "no val yet";
  if (vb != null && vs != null) {
    const se = Math.sqrt((vb * (1 - vb)) / cfg.valN + (vs * (1 - vs)) / cfg.valN);
    valOk = !(vb - vs + cfg.zVal * se < -cfg.valMargin);
    valNote = `val big ${(vb * 100).toFixed(1)}% vs small ${(vs * 100).toFixed(1)}%`;
  }
  const keep = d.bound > 0 && d.diff >= cfg.minGain && valOk;
  return { ...out, diff: d.diff, bound: d.bound, valNote, verdict: keep ? "keep" : "rollback", why: keep ? `holds +${(d.diff * 100).toFixed(1)}pp (90% bound ${(d.bound * 100).toFixed(1)}pp > 0); ${valNote}` : (d.bound > 0 && d.diff >= cfg.minGain ? `val regression: ${valNote}` : `holds ${(d.diff * 100).toFixed(1)}pp, 90% bound ${(d.bound * 100).toFixed(1)}pp (need > 0 and gain >= ${cfg.minGain * 100}pp)`) };
}
