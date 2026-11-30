/**
 * Cheap per-generation diversity / stagnation metrics for GA2.
 *
 * These only observe already-held state (parent genomes, currentFit, lastPromoGen).
 * They never change training parameters; they may log a line and write a warning
 * file so a human (or the watchdog) can decide to widen parents or mutation.
 *
 * Champ-vs-champ decision agreement is skipped: it would require running nets.
 */
import { unpackGenome } from "./gru.js";
import { currentFit } from "./search.js";

export const DIVERSITY = {
  parentPool: 6,
  slopeWindow: 10,
  noPromoGens: 10,
  /** Train-score change over the window, in percentage points. Flat if below this. */
  slopeFlatPp: 0.5,
  /** Warn when an island's parent-set diversity falls below this fraction of its first post-v4 baseline. */
  diversityFloorFrac: 0.35,
  historyKeep: 24,
  /** Watchdog: do not re-alert the same region more often than this many gens. */
  warnCooldownGens: 10,
  /** Watchdog: max diversity-warning webhook POSTs per calendar day. */
  warnDailyCap: 3,
};

export function asWeights(g) {
  if (g == null) return null;
  let a = g;
  if (typeof g === "string") {
    try { a = unpackGenome(g); } catch { return null; }
  }
  if (!(a instanceof Float64Array) && !Array.isArray(a)) return null;
  const n = a.length > 2 ? a.length - 2 : a.length;
  if (n < 1) return null;
  return { a, n };
}

/** Top `parentPool` members by fit (the rank-selection parent set), plus keepId if missing. */
export function parentSet(pop, opts = {}) {
  const fit = opts.fit || currentFit;
  const pool = opts.parentPool ?? DIVERSITY.parentPool;
  const list = (pop || []).filter(Boolean);
  const sorted = list.slice().sort((x, y) => fit(y) - fit(x));
  const n = Math.max(0, Math.min(pool, sorted.length));
  const out = sorted.slice(0, n);
  if (opts.keepId && !out.some((i) => i.id === opts.keepId)) {
    const c = sorted.find((i) => i.id === opts.keepId);
    if (c) out.push(c);
  }
  return out;
}

/**
 * Mean pairwise RMS (L2 / sqrt(D)) among genomes, using the overlapping weight
 * prefix and skipping the trailing log-sigma / log-temp genes.
 */
export function genomeDiversity(genomes) {
  const ws = [];
  for (const g of genomes || []) {
    const w = asWeights(g);
    if (w) ws.push(w);
  }
  if (ws.length < 2) return { diversity: null, pairs: 0, dim: ws[0]?.n ?? 0 };
  const dim = Math.min(...ws.map((w) => w.n));
  let sum = 0, pairs = 0;
  for (let i = 0; i < ws.length; i++) {
    for (let j = i + 1; j < ws.length; j++) {
      let acc = 0;
      const a = ws[i].a, b = ws[j].a;
      for (let k = 0; k < dim; k++) {
        const d = a[k] - b[k];
        acc += d * d;
      }
      sum += Math.sqrt(acc / dim);
      pairs++;
    }
  }
  return { diversity: pairs ? sum / pairs : null, pairs, dim };
}

export function islandScores(pop, fit = currentFit) {
  const vals = (pop || []).map((p) => fit(p)).filter((x) => Number.isFinite(x));
  if (!vals.length) return { best: null, mean: null, n: 0 };
  let s = 0, best = vals[0];
  for (const v of vals) { s += v; if (v > best) best = v; }
  return { best, mean: s / vals.length, n: vals.length };
}

/** OLS change in y from first to last of the series (y in 0–1). deltaPp is that change × 100. */
export function slopeDelta(values) {
  const pts = (values || []).filter((p) => p && Number.isFinite(p.y));
  if (pts.length < 2) return { delta: null, deltaPp: null, n: pts.length };
  const k = pts.length;
  let sx = 0, sy = 0, sxy = 0, sx2 = 0;
  for (let i = 0; i < k; i++) {
    const x = i, y = pts[i].y;
    sx += x; sy += y; sxy += x * y; sx2 += x * x;
  }
  const den = k * sx2 - sx * sx;
  if (den === 0) return { delta: 0, deltaPp: 0, n: k };
  const slope = (k * sxy - sx * sy) / den;
  const delta = slope * (k - 1);
  return { delta, deltaPp: delta * 100, n: k };
}

export function gensSincePromo(st, region, island, gen = st.gen) {
  const la = ((st.lineageAdapt || {})[`${region}/${island}`]) || {};
  const champ = st.regions && st.regions[region] && st.regions[region].islands
    && st.regions[region].islands[island] && st.regions[region].islands[island].champion;
  const last = Number.isFinite(la.lastPromoGen) ? la.lastPromoGen
    : (champ && Number.isFinite(champ.sinceGen) ? champ.sinceGen : null);
  if (last == null) return { lastPromoGen: null, since: null };
  const g = Number(gen ?? st.gen) || 0;
  return { lastPromoGen: last, since: Math.max(0, g - last) };
}

export function computeIslandMetrics(st, region, island, opts = {}) {
  const isle = st.regions[region].islands[island];
  const fit = opts.fit || currentFit;
  const parents = parentSet(isle.pop, {
    fit,
    parentPool: opts.parentPool ?? DIVERSITY.parentPool,
    keepId: isle.champion && isle.champion.id,
  });
  const div = genomeDiversity(parents.map((p) => p.genome));
  const scores = islandScores(isle.pop, fit);
  const promo = gensSincePromo(st, region, island, opts.gen ?? st.gen);
  return {
    region, island,
    nParents: parents.length,
    diversity: div.diversity, pairs: div.pairs, dim: div.dim,
    best: scores.best, mean: scores.mean, nScored: scores.n,
    lastPromoGen: promo.lastPromoGen, sincePromo: promo.since,
  };
}

function regionSincePromo(islands) {
  let latest = null;
  for (const m of islands) {
    if (!Number.isFinite(m.lastPromoGen)) continue;
    if (latest == null || m.lastPromoGen > latest) latest = m.lastPromoGen;
  }
  return latest;
}

function fmtNum(x, d = 3) {
  return x == null || !Number.isFinite(x) ? "—" : x.toFixed(d);
}

function fmtPp(x) {
  if (x == null || !Number.isFinite(x)) return "—";
  const s = (x >= 0 ? "+" : "") + x.toFixed(2);
  return `${s}pp`;
}

export function evaluateWarnings(regionName, islands, regionSlope, baseline, opts = {}) {
  const floorFrac = opts.diversityFloorFrac ?? DIVERSITY.diversityFloorFrac;
  const noPromo = opts.noPromoGens ?? DIVERSITY.noPromoGens;
  const flatPp = opts.slopeFlatPp ?? DIVERSITY.slopeFlatPp;
  const window = opts.slopeWindow ?? DIVERSITY.slopeWindow;
  const gen = opts.gen;
  const reasons = [];
  const latest = regionSincePromo(islands);
  const sincePromo = latest == null || !Number.isFinite(gen) ? null : Math.max(0, gen - latest);
  const slopePp = regionSlope && regionSlope.deltaPp;
  const slopeReady = regionSlope && regionSlope.n >= window;
  if (slopeReady && sincePromo != null && sincePromo >= noPromo && slopePp < flatPp) {
    reasons.push({
      code: "no_promo_flat_slope",
      sincePromo, slopePp,
      detail: `no promotion in ${regionName} for ${sincePromo} gens and train-score slope ${fmtPp(slopePp)} over ${regionSlope.n} gens`,
    });
  }
  const low = [];
  for (const m of islands) {
    const key = `${m.region}/${m.island}`;
    const base = baseline && baseline[key] && baseline[key].diversity;
    if (!Number.isFinite(m.diversity) || !Number.isFinite(base) || base <= 0) continue;
    const frac = m.diversity / base;
    if (frac < floorFrac) {
      low.push({ island: m.island, diversity: m.diversity, baseline: base, frac });
    }
  }
  if (low.length) {
    const bits = low.map((x) => `${x.island} ${(x.frac * 100).toFixed(0)}% of base`).join(", ");
    reasons.push({
      code: "low_diversity",
      islands: low,
      detail: `genome diversity below ${(floorFrac * 100).toFixed(0)}% of post-v4 baseline in ${regionName}: ${bits}`,
    });
  }
  return { region: regionName, sincePromo, slopePp, slopeN: regionSlope ? regionSlope.n : 0, reasons, low };
}

function defaultTrainingRegions(st) {
  const tv3 = (st.config && st.config.trainV3) || {};
  const fr = tv3.frozenRegions || ["winloss"];
  const all = Object.keys(st.regions || {});
  return all.filter((r) => !fr.includes(r));
}

/**
 * Compute metrics, update st.diversity (history + frozen baselines), and optionally
 * write ga2-state/diversity-warning.json. Does not modify training config or genomes.
 * Throws only if the caller wants to see it; evolve2 should wrap this in try/catch.
 */
export function recordDiversity(st, opts = {}) {
  const cfg = { ...DIVERSITY, ...opts };
  const regions = opts.regions || defaultTrainingRegions(st);
  const islands = opts.islands || ["v1", "hard", "rusher", "champs", "mixed", "random"];
  const fit = opts.fit || currentFit;
  const gen = opts.gen ?? st.gen;

  st.diversity = st.diversity || { version: 1, baseline: {}, history: [] };
  const baseline = st.diversity.baseline || (st.diversity.baseline = {});
  const byRegion = {};
  const islandRows = {};

  for (const region of regions) {
    if (!st.regions || !st.regions[region]) continue;
    const rows = [];
    for (const island of islands) {
      if (!st.regions[region].islands || !st.regions[region].islands[island]) continue;
      const m = computeIslandMetrics(st, region, island, { fit, parentPool: cfg.parentPool, gen });
      rows.push(m);
      const key = `${region}/${island}`;
      islandRows[key] = {
        d: m.diversity, best: m.best, mean: m.mean,
        since: m.sincePromo, lastPromo: m.lastPromoGen, n: m.nParents,
      };
      if (!baseline[key] && Number.isFinite(m.diversity) && m.diversity > 0) {
        baseline[key] = { diversity: m.diversity, gen, dim: m.dim, pairs: m.pairs };
      }
    }
    byRegion[region] = rows;
  }

  const hist = st.diversity.history || (st.diversity.history = []);
  const snap = { gen, regions: {}, islands: islandRows };
  for (const region of Object.keys(byRegion)) {
    const rows = byRegion[region];
    const bests = rows.map((r) => r.best).filter(Number.isFinite);
    const means = rows.map((r) => r.mean).filter(Number.isFinite);
    const divs = rows.map((r) => r.diversity).filter(Number.isFinite);
    const latest = regionSincePromo(rows);
    snap.regions[region] = {
      best: bests.length ? Math.max(...bests) : null,
      mean: means.length ? means.reduce((a, b) => a + b, 0) / means.length : null,
      meanDiv: divs.length ? divs.reduce((a, b) => a + b, 0) / divs.length : null,
      lastPromoGen: latest,
      sincePromo: latest == null ? null : Math.max(0, gen - latest),
    };
  }
  hist.push(snap);
  if (hist.length > cfg.historyKeep) st.diversity.history = hist.slice(-cfg.historyKeep);

  const warnings = [];
  const regionNotes = [];
  for (const region of Object.keys(byRegion)) {
    const series = (st.diversity.history || [])
      .filter((h) => h.regions && h.regions[region] && Number.isFinite(h.regions[region].best))
      .slice(-cfg.slopeWindow)
      .map((h) => ({ gen: h.gen, y: h.regions[region].best }));
    const slope = slopeDelta(series);
    const ev = evaluateWarnings(region, byRegion[region], slope, baseline, { ...cfg, gen });
    snap.regions[region].slopePp = slope.deltaPp;
    snap.regions[region].slopeN = slope.n;
    const baseVals = byRegion[region]
      .map((m) => {
        const b = baseline[`${region}/${m.island}`];
        return b && Number.isFinite(m.diversity) && b.diversity > 0 ? m.diversity / b.diversity : null;
      })
      .filter(Number.isFinite);
    const meanFrac = baseVals.length ? baseVals.reduce((a, b) => a + b, 0) / baseVals.length : null;
    const meanDiv = snap.regions[region].meanDiv;
    regionNotes.push(
      `${region} meanDiv=${fmtNum(meanDiv, 4)}` +
      (meanFrac != null ? ` (${(meanFrac * 100).toFixed(0)}% base)` : "") +
      ` sincePromo=${ev.sincePromo == null ? "—" : ev.sincePromo}` +
      ` slope=${fmtPp(slope.deltaPp)}`
    );
    if (ev.reasons.length) {
      warnings.push({
        region,
        sincePromo: ev.sincePromo,
        slopePp: ev.slopePp,
        reasons: ev.reasons.map((r) => r.code),
        detail: ev.reasons.map((r) => r.detail).join("; "),
        lowDiversity: ev.low,
      });
    }
  }

  st.diversity.last = { gen, warnings, regions: snap.regions };
  const warnBits = warnings.map((w) => `${w.region}: ${w.reasons.join("+")} (${w.detail})`);
  const line = `diversity gen ${gen} | ${regionNotes.join(" | ")}` +
    (warnBits.length ? ` | warn ${warnBits.join("; ")}` : "");

  const file = {
    gen,
    at: new Date().toISOString(),
    at_epoch: Date.now() / 1000,
    active: warnings.length > 0,
    warnings,
    thresholds: {
      noPromoGens: cfg.noPromoGens,
      slopeWindow: cfg.slopeWindow,
      slopeFlatPp: cfg.slopeFlatPp,
      diversityFloorFrac: cfg.diversityFloorFrac,
      parentPool: cfg.parentPool,
    },
    regions: snap.regions,
    islands: islandRows,
    baseline,
  };
  return { line, file, warnings, snapshot: snap };
}
