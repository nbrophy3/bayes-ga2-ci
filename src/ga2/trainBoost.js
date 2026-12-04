/**
 * Training-only boost: mutation sigma floor + 1/5th-success adaptation,
 * brood sigma diversity, a promotion gate for island champions, a stronger
 * training-opponent mix, and more points/perfect training matches.
 *
 * Does not change game rules or the official validation metric (88 series,
 * same val seed mix). Settings live on st.config so they survive --resume.
 */
import { unpackGenome, packGenome, clamp, layoutOf } from "./gru.js";

export const DEFAULT_TRAIN_BOOST = {
  sigmaFloor: 0.04,
  sigmaAdaptCap: 0.15,
  sigmaMutateCap: 0.4,
  sigmaFailGens: 3,
  sigmaAdaptUp: 1.5,
  sigmaAdaptDown: 0.9,
  broodSigmaMultipliers: [0.5, 1, 2, 4],
  // Promotion gate (sequential, significance based). A challenger is promoted only
  // if, after the full gate, the one-sided Wilson lower bound of its decisive win
  // rate vs the champion is > promoGateThreshold (z=1.645 ≈ 95%). The gate is played in
  // promoGateRounds equal blocks; after each interim block a clearly losing challenger
  // (Wilson upper bound at promoGateStopZ below promoGateFutility) is stopped early.
  promoGateThreshold: 0.5,
  promoGateMinDecided: 30,
  promoGateWlDeals: 125, // × 2 seats = 250 single games per pairing (was 40)
  promoGateMatchSeries: 160, // 80 deals × 2 starting seats per pairing (was 16)
  promoGateZ: 1.645,
  promoGateRounds: 4,
  promoGateStopZ: 1.28,
  promoGateFutility: 0.54,
  promoGateChunkMatch: 10, // series per worker task (load balance)
  promoGateChunkWl: 50,
  pointsMatches: 16,
  perfectMatches: 20,
  wlSeries: 25, // × 2 seats; unchanged
  exploitGens: 8, // was 4
  oppMix: {
    clone: 0.12, // was 0.06
    islandmate: 0.25, // was 0.34
    elite: 0.20, // was 0.30
    hof: 0.28, // was 0.18
    nashOrExploiter: 0.15, // was 0.12
  },
};

export const PROMO_GATE_KEYS = [
  "promoGateThreshold", "promoGateMinDecided", "promoGateWlDeals", "promoGateMatchSeries",
  "promoGateZ", "promoGateRounds", "promoGateStopZ", "promoGateFutility",
  "promoGateChunkMatch", "promoGateChunkWl",
];

function stamp(gen) {
  return {
    gen: gen ?? 0,
    at: new Date().toLocaleString("en-US", { timeZone: "America/Los_Angeles" }) + " PT",
  };
}

function fillDefault(config, key, value) {
  if (config[key] === undefined) config[key] = value;
}

/** Fill missing train-boost keys on st.config. Does not overwrite recorded values. */
export function applyTrainBoostConfig(st) {
  st.config = st.config || {};
  const d = DEFAULT_TRAIN_BOOST;
  const first = st.config.trainBoostSetAt === undefined;
  fillDefault(st.config, "sigmaFloor", d.sigmaFloor);
  fillDefault(st.config, "sigmaAdaptCap", d.sigmaAdaptCap);
  fillDefault(st.config, "sigmaMutateCap", d.sigmaMutateCap);
  fillDefault(st.config, "sigmaFailGens", d.sigmaFailGens);
  fillDefault(st.config, "sigmaAdaptUp", d.sigmaAdaptUp);
  fillDefault(st.config, "sigmaAdaptDown", d.sigmaAdaptDown);
  fillDefault(st.config, "broodSigmaMultipliers", d.broodSigmaMultipliers.slice());
  // One-time upgrade to the significance-based sequential gate. Older checkpoints
  // recorded the small noisy gate (0.52 / 20 wl deals / 16 match series), so force the
  // new values once, stamp it, and let later resumes keep any manual override.
  if (st.config.promoGateSeqSetAt === undefined) {
    for (const k of PROMO_GATE_KEYS) st.config[k] = d[k];
    st.config.promoGateSeqSetAt = stamp(st.gen);
  }
  for (const k of PROMO_GATE_KEYS) fillDefault(st.config, k, d[k]);
  fillDefault(st.config, "pointsMatches", d.pointsMatches);
  fillDefault(st.config, "perfectMatches", d.perfectMatches);
  fillDefault(st.config, "wlSeries", d.wlSeries);
  fillDefault(st.config, "exploitGens", d.exploitGens);
  if (st.config.oppMix === undefined) st.config.oppMix = { ...d.oppMix };
  else {
    const mix = st.config.oppMix;
    for (const k of Object.keys(d.oppMix)) if (mix[k] === undefined) mix[k] = d.oppMix[k];
  }
  if (first) st.config.trainBoostSetAt = stamp(st.gen);
  return st.config;
}

export function trainBoostLogLine(st, extra = "") {
  const c = st.config || {};
  const m = c.oppMix || {};
  return (
    `run config: train-boost at gen ${st.gen}: ` +
    `sigmaFloor=${c.sigmaFloor} sigmaAdaptCap=${c.sigmaAdaptCap} sigmaFailGens=${c.sigmaFailGens} ` +
    `sigmaAdaptUp=${c.sigmaAdaptUp} sigmaAdaptDown=${c.sigmaAdaptDown} ` +
    `brood=${(c.broodSigmaMultipliers || []).join(",")} ` +
    `promoGate=lowerWilson(z=${c.promoGateZ})>${c.promoGateThreshold}/${c.promoGateWlDeals}wl×2/${c.promoGateMatchSeries}match` +
    `/${c.promoGateRounds}rounds/futility<${c.promoGateFutility}@z${c.promoGateStopZ} ` +
    `pointsMatches=${c.pointsMatches} perfectMatches=${c.perfectMatches} wlSeries=${c.wlSeries} ` +
    `exploitGens=${c.exploitGens} ` +
    `oppMix=` + (m.handmade ? `handmade:${m.handmade},` : "") + `clone:${m.clone},islandmate:${m.islandmate},elite:${m.elite},hof:${m.hof},nash:${m.nashOrExploiter}` +
    (extra ? ` ${extra}` : "")
  );
}

export function sigmaOfGenome(g) {
  if (!g) return null;
  const u = typeof g === "string" ? unpackGenome(g) : g;
  return Math.exp(u[layoutOf(u).OFF.logSigma]);
}

/** Raise a genome's mutation sigma to at least `floor`. Returns whether it changed. */
export function clampGenomeSigma(g, floor = DEFAULT_TRAIN_BOOST.sigmaFloor, cap = DEFAULT_TRAIN_BOOST.sigmaMutateCap) {
  const arr = typeof g === "string" ? unpackGenome(g) : (g instanceof Float64Array ? g : Float64Array.from(g));
  const OFF = layoutOf(arr).OFF;
  const lo = Math.log(floor);
  const hi = Math.log(cap);
  const before = arr[OFF.logSigma];
  arr[OFF.logSigma] = clamp(arr[OFF.logSigma], lo, hi);
  const packed = typeof g === "string";
  return { genome: packed ? packGenome(arr) : arr, changed: arr[OFF.logSigma] !== before, sigma: Math.exp(arr[OFF.logSigma]) };
}

function visitGenome(holder, key, floor, cap, acc) {
  if (!holder || holder[key] == null) return;
  acc.n += 1;
  const r = clampGenomeSigma(holder[key], floor, cap);
  if (r.changed) {
    holder[key] = r.genome;
    acc.raised += 1;
  }
}

/** Clamp every live training genome in the state (pops, exploiters, champions). */
export function clampStateSigmas(st, floor, cap) {
  const acc = { n: 0, raised: 0 };
  const regions = st.regions || {};
  for (const region of Object.keys(regions)) {
    const islands = regions[region].islands || {};
    for (const island of Object.keys(islands)) {
      const isle = islands[island];
      for (const ind of isle.pop || []) visitGenome(ind, "genome", floor, cap, acc);
      if (isle.champion) visitGenome(isle.champion, "genome", floor, cap, acc);
    }
  }
  for (const e of st.exploiters || []) visitGenome(e, "genome", floor, cap, acc);
  return acc;
}

/**
 * 1/5th-success adaptation: 3 consecutive failed promotions multiply sigma
 * by 1.5 (cap 0.15). A promotion decays sigma by 0.9 toward the 0.04 floor.
 */
export function adaptLineageSigma(state, improved, cfg = DEFAULT_TRAIN_BOOST) {
  const floor = cfg.sigmaFloor ?? 0.04;
  const cap = cfg.sigmaAdaptCap ?? 0.15;
  const up = cfg.sigmaAdaptUp ?? 1.5;
  const down = cfg.sigmaAdaptDown ?? 0.9;
  const failN = cfg.sigmaFailGens ?? 3;
  let sigma = state.sigma ?? floor;
  let failStreak = state.failStreak ?? 0;
  let bumped = false;
  if (improved) {
    sigma = Math.max(floor, sigma * down);
    failStreak = 0;
  } else {
    failStreak += 1;
    if (failStreak >= failN) {
      sigma = Math.min(cap, sigma * up);
      failStreak = 0;
      bumped = true;
    }
  }
  return { ...state, sigma, failStreak, bumped, improved: Boolean(improved) };
}

/**
 * Brood trial sigma. 0.5× at the floor may step at half the floor, but the
 * value written onto the child genome is never below the floor.
 */
export function broodSigma(lineageSigma, mult, cfg = DEFAULT_TRAIN_BOOST) {
  const floor = cfg.sigmaFloor ?? 0.04;
  const cap = cfg.sigmaMutateCap ?? 0.4;
  const step = clamp((lineageSigma ?? floor) * mult, floor * 0.5, cap);
  const recorded = clamp(step, floor, cap);
  return { step, recorded };
}

/** Promote only on a decisive win rate strictly above the threshold, with enough decided series. */
/** Wilson score bounds for wins out of n at normal quantile z. */
export function wilsonBounds(wins, n, z = 1.645) {
  if (!n) return { lower: 0, upper: 1 };
  const p = wins / n;
  const z2 = z * z;
  const denom = 1 + z2 / n;
  const centre = (p + z2 / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n))) / denom;
  return { lower: Math.max(0, centre - half), upper: Math.min(1, centre + half) };
}

/**
 * Final gate verdict: promote only if enough decisive series were played and the
 * Wilson lower bound (z, default 1.645) of wins/decided is above the threshold.
 */
export function promoGateResult(wins, losses, opts = {}) {
  const d = DEFAULT_TRAIN_BOOST;
  const threshold = opts.threshold ?? d.promoGateThreshold;
  const minDecided = opts.minDecided ?? d.promoGateMinDecided;
  const z = opts.z ?? d.promoGateZ;
  const decided = (wins || 0) + (losses || 0);
  const decisive = decided ? wins / decided : 0;
  const { lower, upper } = wilsonBounds(wins || 0, decided, z);
  const promo = decided >= minDecided && decisive > threshold && lower > threshold;
  return { promo, decisive, decided, wins: wins || 0, losses: losses || 0, threshold, minDecided, z, lower, upper };
}

/** Interim look: true when a challenger is clearly not going to beat the champion. */
export function promoGateFutile(wins, losses, opts = {}) {
  const d = DEFAULT_TRAIN_BOOST;
  const decided = (wins || 0) + (losses || 0);
  if (decided < (opts.minLook ?? 10)) return false;
  const { upper } = wilsonBounds(wins || 0, decided, opts.stopZ ?? d.promoGateStopZ);
  return upper < (opts.futility ?? d.promoGateFutility);
}

/** Cumulative series counts at which the gate is evaluated (even, ends at total). */
export function promoGateCheckpoints(total, rounds = DEFAULT_TRAIN_BOOST.promoGateRounds) {
  const r = Math.max(1, Math.floor(rounds));
  const out = [];
  for (let i = 1; i <= r; i++) {
    const c = i === r ? total : Math.min(total, Math.round((total * i) / r / 2) * 2);
    if (!out.length || c > out[out.length - 1]) out.push(c);
  }
  return out;
}

/** Split [start,end) into worker-task ranges of at most `chunk` series. */
export function promoGateChunks(start, end, chunk) {
  const out = [];
  const c = Math.max(2, chunk || 10);
  for (let a = start; a < end; a += c) out.push([a, Math.min(end, a + c)]);
  return out;
}


/** Island whose champion the exploiter beat most often (held-out rate). */
export function mostExploitedTarget(per) {
  if (!per || !per.length) return null;
  return per.slice().sort((a, b) => (b.rate || 0) - (a.rate || 0) || (b.wins || 0) - (a.wins || 0))[0];
}

/**
 * Replace the weakest non-elite member of an island pop with `member`.
 * Returns the index written, or -1 if the member is already in the pop.
 */
export function replaceWeakestNonElite(pop, member, elites = 3, fit = (ind) => {
  const e = ind.evals && ind.evals.length ? ind.evals[ind.evals.length - 1] : 0;
  return e;
}) {
  const live = pop.findIndex((p) => p.id === member.id);
  if (live >= 0) {
    pop[live] = member;
    return live;
  }
  const ranked = pop.slice().sort((a, b) => fit(b) - fit(a));
  const protectedIds = new Set(ranked.slice(0, elites).map((p) => p.id));
  let wi = pop.findIndex((p) => !protectedIds.has(p.id));
  if (wi < 0) wi = pop.reduce((w, p, i) => (fit(p) < fit(pop[w]) ? i : w), 0);
  pop[wi] = member;
  return wi;
}

export function lineageKey(region, island) {
  return `${region}/${island}`;
}

export function ensureLineageState(st, regions, islands) {
  st.lineageAdapt = st.lineageAdapt || {};
  const floor = (st.config && st.config.sigmaFloor) || DEFAULT_TRAIN_BOOST.sigmaFloor;
  const cap = (st.config && st.config.sigmaAdaptCap) || DEFAULT_TRAIN_BOOST.sigmaAdaptCap;
  for (const region of regions) for (const island of islands) {
    const k = lineageKey(region, island);
    if (!st.lineageAdapt[k]) st.lineageAdapt[k] = { sigma: floor, failStreak: 0, lastPromoGen: null };
    st.lineageAdapt[k].sigma = clamp(st.lineageAdapt[k].sigma ?? floor, floor, cap);
  }
  return st.lineageAdapt;
}

/** Training series count for one bot in this region (not validation). */
export function trainingSeriesCount(region, config = {}, regionCfg) {
  const c = regionCfg || {};
  if (c.points) return config.pointsMatches ?? DEFAULT_TRAIN_BOOST.pointsMatches;
  if (c.perfect) return config.perfectMatches ?? DEFAULT_TRAIN_BOOST.perfectMatches;
  return (config.wlSeries ?? DEFAULT_TRAIN_BOOST.wlSeries) * 2;
}

export function promoSeriesCount(region, config = {}, regionCfg) {
  const c = regionCfg || {};
  if (c.points || c.perfect) return config.promoGateMatchSeries ?? DEFAULT_TRAIN_BOOST.promoGateMatchSeries;
  return (config.promoGateWlDeals ?? DEFAULT_TRAIN_BOOST.promoGateWlDeals) * 2;
}

/**
 * Cumulative mix bands. Shares: clone, islandmate, elite, hof, nashOrExploiter.
 * Caller falls through a band when that source is empty.
 */
export function oppMixThresholds(mix = DEFAULT_TRAIN_BOOST.oppMix) {
  const hm = mix.handmade ?? 0;
  const p = hm + (mix.pastChamp ?? 0);
  const c = p + (mix.clone ?? 0);
  const i = c + (mix.islandmate ?? 0);
  const e = i + (mix.elite ?? 0);
  const h = e + (mix.hof ?? 0);
  return { handmade: hm, pastChamp: p, clone: c, islandmate: i, elite: e, hof: h, nash: 1 };
}

export function pickOppBand(u, mix = DEFAULT_TRAIN_BOOST.oppMix) {
  const t = oppMixThresholds(mix);
  if (u < t.handmade) return "handmade";
  if (u < t.pastChamp) return "pastChamp";
  if (u < t.clone) return "clone";
  if (u < t.islandmate) return "islandmate";
  if (u < t.elite) return "elite";
  if (u < t.hof) return "hof";
  return "nashOrExploiter";
}

export function initLineageSigmaFromChamp(sigma, cfg = DEFAULT_TRAIN_BOOST) {
  const floor = cfg.sigmaFloor ?? 0.04;
  const cap = cfg.sigmaAdaptCap ?? 0.15;
  if (sigma == null || Number.isNaN(sigma)) return floor;
  return clamp(sigma, floor, cap);
}

export function compactTrainBoostLine(gen, rows) {
  const byR = new Map();
  const promos = [];
  for (const r of rows || []) {
    if (!byR.has(r.region)) byR.set(r.region, []);
    byR.get(r.region).push(r);
    if (r.action === "promo") promos.push(`${r.region}/${r.island} ${r.decisive.toFixed(2)} n=${r.decided}${r.lower != null ? ` lo=${r.lower.toFixed(2)}` : ""}`);
  }
  const short = (region) => {
    const xs = (byR.get(region) || []).filter((x) => x.kind == null || x.kind === "island");
    if (!xs.length) return "";
    const sig = xs.filter((x) => x.sigma != null).map((x) => Number(x.sigma).toFixed(3)).join(",");
    return sig ? `${region.split("-")[0]}=${sig}` : "";
  };
  const nPromo = (rows || []).filter((r) => r.action === "promo").length;
  const nKeep = (rows || []).filter((r) => r.action === "keep").length;
  const nInit = (rows || []).filter((r) => r.action === "init").length;
  const nEarly = (rows || []).filter((r) => r.stoppedEarly).length;
  const played = (rows || []).reduce((a, r) => a + (r.decided || 0), 0);
  const bits = ["winloss", "points", "perfect"].map(short).filter(Boolean).join(" ");
  const promoBit = promos.length ? ` promo ${promos.join("; ")}` : "";
  return `train-boost gen ${gen}: σ ${bits} | promo ${nPromo} keep ${nKeep}${nInit ? ` init ${nInit}` : ""} | gate decided ${played}, early-stop ${nEarly}${promoBit}`;
}
