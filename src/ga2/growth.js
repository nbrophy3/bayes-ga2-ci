/**
 * Adaptive capacity growth: state helpers (training-only; fitness stays match wins).
 * growState() turns a checkpoint into a "big lineage" state: every trained genome (island
 * populations + island champions) is grown function-preservingly to the target layout;
 * opponents (counters, exploiters, clones, HOF) keep their own size, since every net is
 * dispatched by its genome length. The small lineage (the source checkpoint) is untouched.
 */
import { unpackGenome, packGenome, growGenome, layoutOf, layoutByVersion } from "./gru.js";

const asG = (g) => (typeof g === "string" ? unpackGenome(g) : Float64Array.from(g));

export function growState(st, destVersion, regions, islands) {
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
  st.config.growLayout = { version: D.version, H: D.H, HEAD_H: D.HEAD_H, grownPop: pop, grownChamps: champs };
  return { pop, champs, already, layout: D.version };
}

/** Next size up, or null at the cap (v7: H 192). */
export const nextLayoutVersion = (v) => (v <= 5 ? 6 : v === 6 ? 7 : null);
