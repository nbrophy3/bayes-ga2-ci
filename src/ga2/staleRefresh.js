/**
 * One-shot stale-island refresh (training-only, same rule in every region).
 * Driven by logs/ga2-stale-refresh.json (absent or enabled:false = off).
 * Fitness stays match wins; validation, guards, and game rules are untouched.
 *
 * Per region: take the most-recently-promoted island plus the highest-scoring
 * island as donors; re-seed the bottom third (never elites or the champion) of
 * every island from mutated donor individuals; on islands stale for `staleGens`,
 * also fill from mutated past champs (grown to the island's layout if needed).
 * Optionally raise sigmaAdaptCap and bump lineage sigma (modest, reversible).
 */
import { unpackGenome, packGenome, growGenome, layoutOf } from "./gru.js";
import { mutate, runningFit, currentFit } from "./search.js";
import { genomeDiversity, parentSet } from "./diversity.js";
import { lineageKey, ensureLineageState } from "./trainBoost.js";

export const STALE_REFRESH = {
  staleGens: 40,
  replaceFrac: 1 / 3,
  bestIslands: 2,
  elites: 3,
  sigmaAdaptCap: 0.30,
  sigmaBump: 1.2,
  mutateSigma: 0.12,
  mutateRate: 0.10,
  /** Islands at or below this parent-set diversity are treated as stale (same rule both regions). */
  lowDiv: 0.13,
};

const asG = (g) => (g instanceof Float64Array ? g : unpackGenome(g));

function lastPromo(st, region, island) {
  const la = (st.lineageAdapt || {})[lineageKey(region, island)] || {};
  const ch = st.regions?.[region]?.islands?.[island]?.champion;
  const a = la.lastPromoGen, b = ch && ch.sinceGen;
  const xs = [a, b].filter((x) => x != null && Number.isFinite(x));
  return xs.length ? Math.max(...xs) : -1;
}

function islandScore(isle) {
  if (!isle) return -Infinity;
  const pop = isle.pop || [];
  const best = pop.length ? Math.max(...pop.map((p) => runningFit(p) || 0)) : 0;
  return best;
}

function protectedIds(isle, nElites) {
  const pop = isle.pop || [];
  const ranked = pop.slice().sort((a, b) => runningFit(b) - runningFit(a));
  const ids = new Set(ranked.slice(0, nElites).map((p) => p.id));
  if (isle.champion?.id) ids.add(isle.champion.id);
  return ids;
}

function destLayout(isle) {
  const g = isle?.champion?.genome || isle?.pop?.[0]?.genome;
  return g ? layoutOf(asG(g)) : null;
}

function fitLayout(g, dest, pack) {
  const src = asG(g);
  const L = layoutOf(src);
  if (!dest || L.version === dest.version) return pack ? packGenome(src) : src;
  if (L.version < dest.version) {
    try { const grown = growGenome(src, dest); return pack ? packGenome(grown) : grown; } catch { return null; }
  }
  return null;
}

function pickDonors(st, region, islands, k) {
  const scored = islands.map((island) => {
    const isle = st.regions[region].islands[island];
    return { island, score: islandScore(isle), promo: lastPromo(st, region, island) };
  }).sort((a, b) => b.score - a.score);
  const recent = islands.slice().sort((a, b) => lastPromo(st, region, b) - lastPromo(st, region, a))[0];
  const names = [];
  if (recent) names.push(recent);
  for (const s of scored) if (!names.includes(s.island)) names.push(s.island);
  return names.slice(0, Math.max(1, k));
}

function donorInds(st, region, donorIslands, nElites) {
  const out = [];
  for (const island of donorIslands) {
    const isle = st.regions[region].islands[island];
    if (!isle) continue;
    const ranked = (isle.pop || []).slice().sort((a, b) => runningFit(b) - runningFit(a));
    const take = ranked.slice(0, nElites);
    if (isle.champion && !take.some((p) => p.id === isle.champion.id)) take.unshift({ id: isle.champion.id, genome: isle.champion.genome });
    for (const p of take) if (p?.genome) out.push({ island, id: p.id, genome: p.genome });
  }
  return out;
}

function pastChampDonors(st, region, dest, pack) {
  const arc = (st.champArchive || {})[region] || [];
  const live = new Set();
  for (const I of Object.values(st.regions?.[region]?.islands || {})) if (I.champion?.id) live.add(I.champion.id);
  const out = [];
  for (const e of arc) {
    if (!e?.genome || live.has(e.id)) continue;
    const g = fitLayout(e.genome, dest, pack);
    if (g) out.push({ island: e.island || "archive", id: e.id, genome: g });
  }
  return out;
}

function replaceBottom(isle, nElites, frac, makers, prefix, nid) {
  const pop = isle.pop || [];
  if (pop.length < nElites + 1 || !makers.length) return { replaced: 0, ids: [], nextId: nid };
  const ids = protectedIds(isle, nElites);
  const weak = pop.slice().sort((a, b) => runningFit(a) - runningFit(b)).filter((p) => !ids.has(p.id));
  const n = Math.max(1, Math.min(weak.length, Math.floor(pop.length * frac)));
  const targets = weak.slice(0, n);
  const replacedIds = [];
  for (const p of targets) {
    const made = makers[replacedIds.length % makers.length](nid);
    nid += 1;
    p.id = made.id;
    p.genome = made.genome;
    p.evals = [];
    p.age = 0;
    p.origin = made.origin;
    p.ancestry = made.ancestry;
    replacedIds.push(p.id);
  }
  return { replaced: replacedIds.length, ids: replacedIds, nextId: nid };
}

/**
 * Apply or revert a stale-refresh request. Mutates st. Returns a report or null if nothing ran.
 */
export function staleRefresh(st, req, { regions, islands, gen, rng } = {}) {
  if (!st || !req || !regions?.length || !islands?.length) return null;
  st.config = st.config || {};
  const rec = (st.config.staleRefresh = st.config.staleRefresh || {});

  if (req.revert === true) { // strict: a descriptive string must never trigger a revert
    if (rec.reverted || !rec.token) return { action: "revert", skipped: "nothing to revert" };
    const cap = Number(req.sigmaAdaptCap);
    if (Number.isFinite(cap) && cap > 0) st.config.sigmaAdaptCap = cap;
    let removed = 0;
    const drop = new Set(rec.injectedIds || []);
    for (const region of regions) for (const island of islands) {
      const isle = st.regions?.[region]?.islands?.[island];
      if (!isle?.pop) continue;
      const keep = protectedIds(isle, STALE_REFRESH.elites);
      const before = isle.pop.length;
      isle.pop = isle.pop.filter((p) => keep.has(p.id) || !drop.has(p.id));
      removed += before - isle.pop.length;
    }
    rec.reverted = true;
    rec.revertedAt = gen;
    return { action: "revert", gen, removed, sigmaAdaptCap: st.config.sigmaAdaptCap };
  }

  if (req.enabled === false) return null;
  const token = req.token;
  if (!token) return null;
  if (rec.token === token) return { action: "skip", token };

  const cfg = {
    staleGens: Number(req.staleGens) || STALE_REFRESH.staleGens,
    replaceFrac: Number(req.replaceFrac) || STALE_REFRESH.replaceFrac,
    bestIslands: Math.round(Number(req.bestIslands) || STALE_REFRESH.bestIslands),
    elites: STALE_REFRESH.elites,
    sigmaAdaptCap: Number(req.sigmaAdaptCap) || STALE_REFRESH.sigmaAdaptCap,
    sigmaBump: Number(req.sigmaBump) || STALE_REFRESH.sigmaBump,
    mutateSigma: Number(req.mutateSigma) || STALE_REFRESH.mutateSigma,
    lowDiv: req.lowDiv != null ? Number(req.lowDiv) : STALE_REFRESH.lowDiv,
  };

  ensureLineageState(st, regions, islands);
  const wasCap = st.config.sigmaAdaptCap;
  if (cfg.sigmaAdaptCap > (wasCap || 0)) st.config.sigmaAdaptCap = cfg.sigmaAdaptCap;
  const cap = st.config.sigmaAdaptCap;
  const injectedIds = [];
  const per = {};
  let nextId = st.nextId || 0;

  const mkChild = (donor, dest, nid, origin) => {
    const src = fitLayout(donor.genome, dest, false);
    if (!src) return null;
    const g = mutate(src, rng, { sigma: cfg.mutateSigma, rate: STALE_REFRESH.mutateRate, sigmaFloor: st.config.sigmaFloor ?? 0.04, sigmaCap: st.config.sigmaMutateCap ?? 0.4 });
    return { id: `sr${nid}`, genome: packGenome(g), origin, ancestry: donor.id };
  };

  for (const region of regions) {
    const donorsN = pickDonors(st, region, islands, cfg.bestIslands);
    const donors = donorInds(st, region, donorsN, cfg.elites);
    per[region] = { donors: donorsN, islands: {}, sigmaBumped: 0, replaced: 0 };
    if (!donors.length) continue;
    for (const island of islands) {
      const isle = st.regions?.[region]?.islands?.[island];
      if (!isle?.pop?.length) continue;
      const dest = destLayout(isle);
      const promo = lastPromo(st, region, island);
      const since = promo < 0 ? Infinity : gen - promo;
      const parents = parentSet(isle.pop, { fit: currentFit, parentPool: 6, keepId: isle.champion && isle.champion.id });
      const div = genomeDiversity(parents.map((p) => p.genome)).diversity;
      const stale = since >= cfg.staleGens || (div != null && div <= cfg.lowDiv);
      const past = stale ? pastChampDonors(st, region, dest, false) : [];
      // Prefer past champs on stale islands, then same-region best-island migrants.
      const pool = stale && past.length ? [...past, ...donors] : donors;
      let i = 0;
      const makers = pool.map((d, idx) => (nid) => {
        const c = mkChild(d, dest, nid, stale && idx < past.length ? `stale-archive:${d.id}` : `stale-migrant:${d.island}/${d.id}`);
        return c || mkChild(donors[0], dest, nid, `stale-migrant:${donors[0].island}`);
      });
      const r = replaceBottom(isle, cfg.elites, cfg.replaceFrac, makers.filter(Boolean), "sr", nextId);
      nextId = r.nextId;
      injectedIds.push(...r.ids);
      per[region].replaced += r.replaced;
      per[region].islands[island] = { since, stale, div, replaced: r.replaced };

      const k = lineageKey(region, island);
      const la = st.lineageAdapt[k];
      if (la && cfg.sigmaBump > 1) {
        const before = la.sigma ?? 0;
        la.sigma = Math.min(cap, (la.sigma ?? cap) * cfg.sigmaBump);
        if (la.sigma > before + 1e-9) per[region].sigmaBumped += 1;
      }
    }
  }
  st.nextId = nextId;
  rec.token = token;
  rec.appliedAt = gen;
  rec.injectedIds = injectedIds;
  rec.wasSigmaAdaptCap = wasCap;
  rec.sigmaAdaptCap = st.config.sigmaAdaptCap;
  rec.reverted = false;
  rec.donors = Object.fromEntries(regions.map((r) => [r, per[r].donors]));
  return { action: "apply", gen, token, sigmaAdaptCap: { from: wasCap, to: st.config.sigmaAdaptCap }, injected: injectedIds.length, per };
}
