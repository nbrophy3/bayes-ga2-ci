/**
 * Long past-champion archive (training opponents only). sampled across history,
 * PFSP-weighted toward entries the current population wins least against.
 * Fitness stays match wins; this does not change validation or promo guards.
 */
export const CHAMP_ARCHIVE = { cap: 48, minAgeGens: 2, pfspPow: 2, pfspFloor: 0.05, minN: 4 };

const pack = (g) => (typeof g === "string" ? g : null);
const asPacked = (g, packGenome) => (typeof g === "string" ? g : packGenome(g));

function thinEven(arc, cap) {
  while (arc.length > cap) {
    // Never drop the oldest or newest; drop the most redundant (smallest gen-gap to a neighbor).
    let drop = 1, best = Infinity;
    for (let i = 1; i < arc.length - 1; i++) {
      const gap = Math.min(arc[i].gen - arc[i - 1].gen, arc[i + 1].gen - arc[i].gen);
      if (gap < best || (gap === best && (arc[i].n || 0) < (arc[drop].n || 0))) { best = gap; drop = i; }
    }
    arc.splice(drop, 1);
  }
}

/** Append a champion if new; thin to `cap` with even gen spacing. Returns whether it was added. */
export function upsertChampArchive(st, region, entry, cfg = CHAMP_ARCHIVE) {
  if (!st || !region || !entry || !entry.id || !entry.genome) return false;
  st.champArchive = st.champArchive || {};
  const arc = (st.champArchive[region] = st.champArchive[region] || []);
  if (arc.some((e) => e.id === entry.id)) return false;
  arc.push({ id: entry.id, island: entry.island || null, gen: entry.gen ?? st.gen ?? 0, genome: entry.genome, wins: 0, n: 0 });
  arc.sort((a, b) => (a.gen - b.gen) || String(a.id).localeCompare(String(b.id)));
  thinEven(arc, cfg.cap);
  return true;
}

/** Seed from island HOF + shared HOF + current champions (id-unique). */
export function seedChampArchiveFromHof(st, regions, islands, packGenome) {
  if (!st) return 0;
  let n = 0;
  const add = (region, e) => {
    if (!e || !e.genome) return;
    const genome = typeof e.genome === "string" ? e.genome : packGenome(e.genome);
    if (upsertChampArchive(st, region, { id: e.id, island: e.island, gen: e.gen, genome })) n += 1;
  };
  for (const region of regions || []) {
    for (const island of islands || []) {
      const I = st.regions?.[region]?.islands?.[island];
      if (!I) continue;
      for (const h of I.hof || []) add(region, { ...h, island });
      if (I.champion) add(region, { id: I.champion.id, island, gen: I.champion.sinceGen ?? st.gen, genome: I.champion.genome });
    }
    for (const h of st.sharedHof || []) if (h.region === region) add(region, h);
  }
  return n;
}

/** Snapshot every current island champion (both regions). */
export function snapshotCurrentChamps(st, regions, islands) {
  let n = 0;
  for (const region of regions || []) for (const island of islands || []) {
    const ch = st.regions?.[region]?.islands?.[island]?.champion;
    if (ch && upsertChampArchive(st, region, { id: ch.id, island, gen: ch.sinceGen ?? st.gen, genome: ch.genome })) n += 1;
  }
  return n;
}

function weightedPick(xs, weights, rng) {
  let s = 0; for (const w of weights) s += w;
  if (!(s > 0)) return xs[Math.floor(rng() * xs.length)];
  let u = rng() * s;
  for (let i = 0; i < xs.length; i++) { u -= weights[i]; if (u <= 0) return xs[i]; }
  return xs[xs.length - 1];
}

/**
 * PFSP pick from the region's archive, excluding current island champions and very recent entries.
 * Weight ~ (1 - hold)^pfspPow, hold = wins/n once n >= minN, else 0.5.
 * Returns { kind:"net", genome, archiveId } or null.
 */
export function pickPastChamp(st, region, rng, cfg = CHAMP_ARCHIVE) {
  const arc = (st.champArchive || {})[region] || [];
  if (!arc.length) return null;
  const live = new Set();
  const islands = st.regions?.[region]?.islands || {};
  for (const I of Object.values(islands)) if (I.champion?.id) live.add(I.champion.id);
  const gen = st.gen ?? 0;
  const pool = arc.filter((e) => e.genome && !live.has(e.id) && (e.gen == null || gen - e.gen >= cfg.minAgeGens));
  const xs = pool.length ? pool : arc.filter((e) => e.genome && !live.has(e.id));
  if (!xs.length) return null;
  const w = xs.map((e) => {
    const hold = e.n >= cfg.minN && e.n ? e.wins / e.n : 0.5;
    return Math.max(cfg.pfspFloor, Math.pow(1 - hold, cfg.pfspPow));
  });
  const e = weightedPick(xs, w, rng);
  return { kind: "net", genome: e.genome, archiveId: e.id };
}

/** Merge per-archive win counts from an eval result's vsArchive map. */
export function recordPastChampResults(st, region, vsArchive) {
  if (!vsArchive || !st) return;
  const arc = (st.champArchive || {})[region] || [];
  const byId = new Map(arc.map((e) => [e.id, e]));
  for (const [id, s] of Object.entries(vsArchive)) {
    const e = byId.get(id);
    if (!e || !s || !s.n) continue;
    e.n = (e.n || 0) + s.n;
    e.wins = (e.wins || 0) + (s.wins || 0);
  }
}
