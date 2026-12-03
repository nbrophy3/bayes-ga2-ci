/**
 * Run-level plumbing for the opponent model (BAY-28): v4 -> v5 migration of
 * the live populations, heuristic-seeded copies, liar opponents, per-gen
 * monitoring numbers, and the feature-off fallback. Pure functions on the
 * checkpoint object; evolve2.js decides when to call them.
 */
import { unpackGenome, packGenome, mapV4toV5, layoutOf, LAYOUT_V4, LAYOUT_V5 } from "./gru.js";
import { readOf } from "./players.js";
import { mutate } from "./search.js";
import { makeRng } from "../rng.js";

export const OPP_INFER_VERSION = 3; // v3: liar spread (subtle/moderate/heavy + honest readers), open lie range // v2: one jittered seed per island (v1 put two exact champion copies in each island)
/** Seed gene values (gene units; see readParamsFromGenes). */
export const SEED_READER = [0.5, 0.25, 0.25, 0]; // betaName 2, betaPlay 1, l2 0.25, no lie
export const SEED_LIAR = [0.5, 0.25, 0.25, 0.6]; // reader that also lies a little (lie 0.3)
export const SEED_MODERATE = [0.5, 0.25, 0.25, 2.0]; // reader + moderate liar (lie 1.0 = top of the old range)
export const SEED_HEAVY = [0.5, 0.25, 0.25, 4.0]; // reader + heavy liar (lie e^2 = 7.4: card bluffs ~30% of eligible moments, pot baits 100%)
export const LIAR_HEAVY = [0, 0, 0, 4.5]; // opponent-pool heavy liar (lie 12.2)
export const LIAR_OPP = [0, 0, 0, 2]; // opponent-pool moderate liar: champion weights, lie 1.0 (was the max))

const asG = (g) => (typeof g === "string" ? unpackGenome(g) : g);

export function withGenes(genome, genes) {
  const src = asG(genome);
  const L = layoutOf(src);
  // Grown layouts (v6/v7) already carry the read genes: set them in place, never remap.
  const g = L.N_READ ? Float64Array.from(src) : mapV4toV5(src);
  const o = (L.N_READ ? L : LAYOUT_V5).OFF.read;
  for (let k = 0; k < 4; k++) g[o + k] = genes[k] ?? 0;
  return g;
}

/** Migrate every pop genome and island champion of `regions` to v5 (genes off). */
export function migratePopsToV5(st, regions, islands) {
  let mapped = 0, already = 0;
  for (const region of regions) for (const island of islands) {
    const isle = st.regions[region].islands[island];
    for (const ind of isle.pop) {
      const g = asG(ind.genome);
      if (g.length === LAYOUT_V5.GENOME_LEN) { already += 1; continue; }
      if (g.length !== LAYOUT_V4.GENOME_LEN) continue;
      ind.genome = mapV4toV5(g);
      mapped += 1;
    }
    if (isle.champion && isle.champion.genome) {
      const g = asG(isle.champion.genome);
      if (g.length === LAYOUT_V4.GENOME_LEN) isle.champion.genome = packGenome(mapV4toV5(g));
    }
  }
  return { mapped, already };
}

/**
 * Weight jitter for a seeded copy: one normal mutation step at the champion's own
 * sigma (same operator evolution uses), read genes then set to the seed values. An
 * exact champion copy that scores well would otherwise fill the rank-selection
 * parent set with clones (BAY-28 gen 113: perfect/hard diversity fell to 27% of base).
 */
export function jitterSeed(champ, genes, rng) {
  const g5 = withGenes(champ, genes);
  const L = layoutOf(g5);
  const sigma = Math.exp(g5[L.OFF.logSigma]);
  const m = mutate(g5, rng, { sigma, rate: 0.08 });
  for (let k = 0; k < 4; k++) m[L.OFF.read + k] = genes[k] ?? 0;
  return m;
}

/**
 * Replace the lowest-fit non-champion members of each island with jittered copies
 * of the island champion carrying seed genes: honest reader + heavy liar on even
 * island indexes, subtle liar + moderate liar on odd ones (v3 spread). Evolution
 * keeps, tunes, or drops them on match wins.
 */
export function seedIslands(st, regions, islands, fitFn, nextId, opts = {}) {
  let id = nextId, placed = 0;
  const rng = makeRng(opts.seed ?? (1009 + (st.gen ?? 0)));
  for (const region of regions) islands.forEach((island, ii) => {
    const isle = st.regions[region].islands[island];
    if (!isle.champion || isle.pop.length < 4) return;
    const champ = asG(isle.champion.genome);
    const order = isle.pop.map((ind, i) => ({ i, f: fitFn(ind), id: ind.id })).filter((x) => x.id !== isle.champion.id).sort((a, b) => a.f - b.f);
    if (!order.length) return;
    const picks = ii % 2 === 0 ? [["reader", SEED_READER], ["heavy", SEED_HEAVY]] : [["liar", SEED_LIAR], ["moderate", SEED_MODERATE]];
    picks.slice(0, opts.perIsland ?? 2).forEach(([tag, genes], k) => {
      if (k >= order.length) return;
      isle.pop[order[k].i] = { id: `${region.slice(0, 2)}-${island}-oi${tag}-${id++}`, genome: jitterSeed(champ, genes, rng), evals: [], age: 0, origin: `oppinfer-seed:${tag}`, ancestry: `oppinfer:${tag}<${isle.champion.id}` };
      placed += 1;
    });
  });
  return { placed, nextId: id };
}

/**
 * One-time repair of a v1 seeding (two exact champion copies per island): keep one
 * seed per island (reader on even islands, liar on odd), jitter its weights, and put
 * the original member that the other seed replaced back (from the pre-deploy backup,
 * mapped to v5 with genes off). Pure function of (st, backup).
 */
export function repairSeedCollapse(st, backup, regions, islands, opts = {}) {
  const rng = makeRng(opts.seed ?? 7331);
  let restored = 0, jittered = 0;
  for (const region of regions) islands.forEach((island, ii) => {
    const isle = st.regions[region].islands[island];
    const old = backup.regions[region] && backup.regions[region].islands[island];
    if (!isle || !old) return;
    const keepTag = ii % 2 === 0 ? "reader" : "liar";
    const champ = asG(isle.champion.genome);
    isle.pop.forEach((ind, i) => {
      if (!String(ind.origin || "").startsWith("oppinfer-seed:")) return;
      const tag = ind.origin.split(":")[1];
      if (tag === keepTag) {
        if ((ind.evals || []).length === 0 || opts.forceJitter) { ind.genome = jitterSeed(champ, tag === "reader" ? SEED_READER : SEED_LIAR, rng); jittered += 1; }
      } else if (old.pop[i] && !String(old.pop[i].origin || "").startsWith("oppinfer-seed:")) {
        isle.pop[i] = { ...old.pop[i], genome: mapV4toV5(asG(old.pop[i].genome)) };
        restored += 1;
      }
    });
  });
  return { restored, jittered };
}

/**
 * v2 -> v3 upgrade of a migrated run: add the missing liar tiers, one jittered copy
 * per island (heavy on even islands, which already hold an honest reader; moderate
 * on odd islands, which already hold a subtle liar). Replaces the lowest-fit
 * non-champion member.
 */
export function seedSpread(st, regions, islands, fitFn, nextId, opts = {}) {
  let id = nextId, placed = 0;
  const rng = makeRng(opts.seed ?? (2027 + (st.gen ?? 0)));
  for (const region of regions) islands.forEach((island, ii) => {
    const isle = st.regions[region].islands[island];
    if (!isle || !isle.champion || isle.pop.length < 4) return;
    const champ = asG(isle.champion.genome);
    const order = isle.pop.map((ind, i) => ({ i, f: fitFn(ind), id: ind.id, seed: String(ind.origin || "").startsWith("oppinfer-seed:") }))
      // Origins are inherited by offspring (readers took over whole islands), so only the
      // champion is protected; prefer non-seed members on ties of fitness.
      .filter((x) => x.id !== isle.champion.id).sort((a, b) => a.f - b.f || a.seed - b.seed);
    if (!order.length) return;
    const [tag, genes] = ii % 2 === 0 ? ["heavy", SEED_HEAVY] : ["moderate", SEED_MODERATE];
    isle.pop[order[0].i] = { id: `${region.slice(0, 2)}-${island}-oi${tag}-${id++}`, genome: jitterSeed(champ, genes, rng), evals: [], age: 0, origin: `oppinfer-seed:${tag}`, ancestry: `oppinfer:${tag}<${isle.champion.id}` };
    placed += 1;
  });
  return { placed, nextId: id };
}

/** Lie tiers of a population: honest (0), subtle (<=0.5), moderate (<=1), heavy (>1). */
export function lieTier(lie) { return !(lie > 0) ? "honest" : lie <= 0.5 ? "subtle" : lie <= 1 ? "moderate" : "heavy"; }

/** Feature-off fallback: zero all four genes everywhere (=> plays exactly like the v4 weights). */
export function zeroReadGenes(st, regions, islands) {
  let n = 0;
  const z = (g) => {
    const L = layoutOf(g);
    if (!L.N_READ) return false;
    let ch = false;
    for (let k = 0; k < L.N_READ; k++) if (g[L.OFF.read + k] !== 0) { g[L.OFF.read + k] = 0; ch = true; }
    return ch;
  };
  for (const region of regions) for (const island of islands) {
    const isle = st.regions[region].islands[island];
    for (const ind of isle.pop) { const g = asG(ind.genome); if (z(g)) n += 1; ind.genome = g; }
    if (isle.champion && isle.champion.genome) { const g = asG(isle.champion.genome); if (z(g)) n += 1; isle.champion.genome = packGenome(g); }
  }
  return n;
}

function q(arr, p) {
  if (!arr.length) return 0;
  const s = arr.slice().sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(p * (s.length - 1) + 0.5))];
}

/** Gene distribution (mapped params) and behavior rates from last gen's training traces. */
export function popSummary(st, regions, islands) {
  const vals = { betaName: [], betaPlay: [], l2: [], lie: [] };
  const tr = { decisions: 0, cardGuesses: 0, cardBluffs: 0, riskyGuesses: 0, firstPots: 0, potBaits: 0, potBluffs: 0, liarFires: 0, readErrors: 0 };
  let n = 0, on = 0;
  const tiers = { honest: 0, subtle: 0, moderate: 0, heavy: 0 };
  for (const region of regions) for (const island of islands) {
    for (const ind of st.regions[region].islands[island].pop) {
      const g = asG(ind.genome);
      n += 1;
      const r = readOf(g) || { betaName: 0, betaPlay: 0, l2: 0, lie: 0 };
      if (r.betaName || r.betaPlay || r.l2 || r.lie) on += 1;
      tiers[lieTier(r.lie)] += 1;
      for (const k of Object.keys(vals)) vals[k].push(r[k]);
      const t = (ind.last && ind.last.trace) || {};
      for (const k of Object.keys(tr)) tr[k] += t[k] || 0;
    }
  }
  const dist = {};
  for (const [k, a] of Object.entries(vals)) dist[k] = { p10: +q(a, 0.1).toFixed(2), p50: +q(a, 0.5).toFixed(2), p90: +q(a, 0.9).toFixed(2), mean: +(a.reduce((x, y) => x + y, 0) / Math.max(1, a.length)).toFixed(3) };
  const rate = (a, b) => (tr[b] ? tr[a] / tr[b] : 0);
  return {
    n, readersOn: on, dist, trace: tr, tiers,
    bluffRate: rate("cardBluffs", "cardGuesses"),
    riskyRate: rate("riskyGuesses", "cardGuesses"),
    potBaitRate: rate("potBaits", "firstPots"),
    liarFireRate: rate("liarFires", "decisions"),
  };
}

export function summaryLine(gen, s, probe) {
  const d = (k) => `${s.dist[k].p10}/${s.dist[k].p50}/${s.dist[k].p90}`;
  const pr = probe && probe.length ? " | liar vs champs " + probe.map((p) => `${p.region}${p.tier ? "/" + p.tier : ""} ${(p.liarWin * 100).toFixed(0)}% (n=${p.n}${p.liarFires != null && p.decisions ? `, lies ${((100 * p.liarFires) / p.decisions).toFixed(1)}%/dec` : ""})`).join(" ") : "";
  return `oppinfer gen ${gen}: bluff ${(s.bluffRate * 100).toFixed(1)}% risky ${(s.riskyRate * 100).toFixed(1)}% potbait ${(s.potBaitRate * 100).toFixed(1)}% liarFire ${(s.liarFireRate * 100).toFixed(2)}%/dec | genes on ${s.readersOn}/${s.n} betaName ${d("betaName")} betaPlay ${d("betaPlay")} l2 ${d("l2")} lie ${d("lie")}${s.tiers ? ` (honest/subtle/moderate/heavy ${s.tiers.honest}/${s.tiers.subtle}/${s.tiers.moderate}/${s.tiers.heavy})` : ""}${pr}`;
}
