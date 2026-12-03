/**
 * Adaptive capacity growth: state helpers (training-only; fitness stays match wins).
 * growState() turns a checkpoint into a "big lineage" state: every trained genome (island
 * populations + island champions) is grown function-preservingly to the target layout;
 * opponents (counters, exploiters, clones, HOF) keep their own size, since every net is
 * dispatched by its genome length. The small lineage (the source checkpoint) is untouched.
 */
import { unpackGenome, packGenome, growGenome, layoutOf, layoutByVersion } from "./gru.js";
import { GROWTH, growthTrigger, growthVerdict } from "./growthJudge.js";

const asG = (g) => (typeof g === "string" ? unpackGenome(g) : Float64Array.from(g));

export function growState(st, destVersion, regions, islands, { mark = true } = {}) {
  const D = layoutByVersion(destVersion);
  if (!D) throw new Error(`growState: unknown layout ${destVersion}`);
  let pop = 0, champs = 0, already = 0;
  for (const region of regions) for (const island of islands) {
    const isle = st.regions[region].islands[island];
    for (const ind of isle.pop) {
      const g = asG(ind.genome);
      if (layoutOf(g).version === D.version) { already += 1; continue; }
      ind.genome = growGenome(g, D); pop += 1;
    }
    if (isle.champion && isle.champion.genome) {
      const g = asG(isle.champion.genome);
      if (layoutOf(g).version !== D.version) { isle.champion.genome = packGenome(growGenome(g, D)); champs += 1; }
    }
  }
  st.config = st.config || {};
  if (mark) st.config.growLayout = { version: D.version, H: D.H, HEAD_H: D.HEAD_H, grownPop: pop, grownChamps: champs };
  return { pop, champs, already, layout: D.version };
}

/** Next size up, or null at the cap (v7: H 192). */
export const nextLayoutVersion = (v) => (v <= 5 ? 6 : v === 6 ? 7 : null);

/* ---------------------------------------------------------------------------------------------
 * Live adaptive growth on the main line (same lineage, same gen numbering, same release/loop).
 * Per region: grow v5 -> v6 -> v7 when holds are stuck (or on the owner's one-time request), keep a
 * snapshot of the smaller size, judge after `probationGens` gens, keep (90% bound > 0, >= +2pp,
 * handmade val not >2pp lower) or roll back to the snapshot and continue. Same rule in both regions.
 * Fitness stays match wins; ACTIVE layout is never changed, so exploiters/clones stay small.
 * ------------------------------------------------------------------------------------------- */
export const GROWTH_LIVE = { maxVersion: 7, probationGens: GROWTH.probationGens, cooldownGens: GROWTH.minGensSinceGrowth };

const snapKey = (region, island) => `${region}/${island}`;
const verOf = (st, region, islands) => {
  const isle = st.regions[region].islands[islands[0]];
  return isle.pop.length ? layoutOf(asG(isle.pop[0].genome)).version : 5;
};

export function growthRegion(st, region, islands) {
  st.config = st.config || {};
  const G = (st.config.growth = st.config.growth || { regions: {}, history: [] });
  return (G.regions[region] = G.regions[region] || { version: verOf(st, region, islands), probation: null, lastGrowthGen: null, initialToken: null });
}

export function snapshotRegion(st, region, islands) {
  st.growthBase = st.growthBase || {};
  for (const island of islands) {
    const isle = st.regions[region].islands[island];
    st.growthBase[snapKey(region, island)] = {
      pop: isle.pop.map((ind) => ({ ...ind, genome: packGenome(asG(ind.genome)) })),
      champion: isle.champion ? { ...isle.champion, genome: typeof isle.champion.genome === "string" ? isle.champion.genome : packGenome(asG(isle.champion.genome)) } : null,
    };
  }
}
export function restoreRegion(st, region, islands) {
  for (const island of islands) {
    const snap = (st.growthBase || {})[snapKey(region, island)];
    if (!snap) throw new Error(`no growth snapshot for ${region}/${island}`);
    const isle = st.regions[region].islands[island];
    isle.pop = snap.pop.map((x) => ({ ...x, genome: unpackGenome(x.genome) }));
    isle.champion = snap.champion ? { ...snap.champion } : null;
  }
}
export function dropSnapshot(st, region, islands) {
  for (const island of islands) if (st.growthBase) delete st.growthBase[snapKey(region, island)];
}

/** Cost of the current sizes vs v5 (compute ~ H^2), averaged over regions. */
export function costFactor(st, regions) {
  const G = (st.config && st.config.growth) || { regions: {} };
  const xs = regions.map((r) => { const v = (G.regions[r] || {}).version || 5; const L = layoutByVersion(v) || layoutByVersion(5); return (L.H / 128) ** 2; });
  return xs.reduce((a, b) => a + b, 0) / (xs.length || 1);
}

/**
 * One gen boundary. rows = parsed holds log (readJsonl). req = logs/ga2-growth.json or null.
 * Returns events (also appended to st.config.growth.history). Mutates st.
 */
export function growthStep(st, rows, req, { regions, islands, gen, lastPromoGen = () => null }) {
  const events = [];
  if (!req || req.enabled === false) return events;
  const maxV = Math.min(GROWTH_LIVE.maxVersion, req.maxVersion || GROWTH_LIVE.maxVersion);
  for (const region of regions) {
    const gs = growthRegion(st, region, islands);
    const ev = (e) => { const x = { gen, region, ...e }; st.config.growth.history.push(x); events.push(x); };
    if (gs.probation) {
      const pr = gs.probation;
      if (gen >= pr.baseGen + GROWTH_LIVE.probationGens) {
        const v = growthVerdict(rows.filter((r) => r.gen <= pr.baseGen), rows.filter((r) => r.gen > pr.baseGen), region, pr.baseGen);
        if (v.verdict === "keep") {
          gs.probation = null; gs.lastGrowthGen = gen; dropSnapshot(st, region, islands);
          ev({ action: "keep", from: pr.from, to: pr.to, why: v.why, big: v.big, small: v.small, diff: v.diff, bound: v.bound });
        } else {
          restoreRegion(st, region, islands); dropSnapshot(st, region, islands);
          gs.version = pr.from; gs.probation = null; gs.lastGrowthGen = gen;
          ev({ action: "rollback", from: pr.to, to: pr.from, why: v.why, big: v.big, small: v.small, diff: v.diff, bound: v.bound });
        }
      }
      continue;
    }
    let target = null, why = null;
    const wantInit = req.initial && req.initial.token && gs.initialToken !== req.initial.token;
    if (wantInit) { gs.initialToken = req.initial.token; if (gs.version < Math.min(maxV, req.initial.layout || 6)) { target = Math.min(maxV, req.initial.layout || 6); why = "owner request"; } }
    if (!target && req.auto !== false && gs.version < maxV) {
      const t = growthTrigger(rows, region, { gen, lastGrowthGen: gs.lastGrowthGen, lastPromoGen: lastPromoGen(region) });
      if (t.stuck) { target = nextLayoutVersion(gs.version); why = `holds ${t.reason} (slope ${(t.slope * 100).toFixed(2)}pp/gen, ${t.flips} flips, range ${(t.range * 100).toFixed(0)}pp)`; }
    }
    if (target && target <= maxV) {
      snapshotRegion(st, region, islands);
      const r = growState(st, target, [region], islands, { mark: false });
      const from = gs.version; gs.version = target; gs.lastGrowthGen = gen;
      gs.probation = { baseGen: gen, from, to: target };
      ev({ action: "grow", from, to: target, why, grown: r.pop + r.champs });
    }
  }
  return events;
}
