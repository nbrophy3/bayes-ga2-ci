import { LIE_GENE_MAX } from "../strategy/oppread.js";
import { gauss, clamp, genesOf, layoutOf } from "./gru.js";
import { DEFAULT_TRAIN_BOOST, broodSigma } from "./trainBoost.js";

// Feature-off fallback for the v5 opponent-model genes: when false, mutate/crossover
// leave them exactly as they are (zeroed by the fallback), so they stay off.
let READ_MUT = true;
export function setReadMutation(on) {
  READ_MUT = Boolean(on);
}

export function mutate(genome, rng, opts = {}) {
  const g = genome instanceof Float64Array ? Float64Array.from(genome) : Float64Array.from(genome);
  const L = layoutOf(g);
  const OFF = L.OFF;
  const floor = opts.sigmaFloor ?? DEFAULT_TRAIN_BOOST.sigmaFloor;
  const cap = opts.sigmaCap ?? DEFAULT_TRAIN_BOOST.sigmaMutateCap;
  const logLo = Math.log(floor);
  const logHi = Math.log(cap);
  const rate = opts.rate ?? 0.08;
  let sigma;
  if (opts.sigma != null) {
    // Intended step (lineage × brood multiplier). May be 0.5× the floor
    // for a small-step trial; the gene itself is never stored below the floor.
    sigma = clamp(opts.sigma, floor * 0.5, cap);
    g[OFF.logSigma] = clamp(Math.log(Math.max(sigma, floor)), logLo, logHi);
  } else {
    const tau = opts.tau ?? 0.15;
    g[OFF.logSigma] = clamp(g[OFF.logSigma] + tau * gauss(rng), logLo, logHi);
    sigma = Math.exp(g[OFF.logSigma]);
  }
  const keepRead = L.N_READ && !READ_MUT ? Array.from(g.subarray(OFF.read, OFF.read + L.N_READ)) : null;
  for (let i = 0; i < g.length - 2; i++) if (rng() < rate) g[i] += sigma * gauss(rng);
  if (keepRead) for (let k = 0; k < L.N_READ; k++) g[OFF.read + k] = keepRead[k];
  g[OFF.logTemp] = clamp(g[OFF.logTemp] + 0.12 * gauss(rng), Math.log(0.02), Math.log(2));
  // v5 opponent-read genes: their own step (the weight step is too small to
  // move them), clamped to the mapped range. v3/v4 genomes draw no extra rng.
  if (L.N_READ && READ_MUT) {
    for (let k = 0; k < L.N_READ; k++) {
      if (rng() < (opts.readRate ?? 0.3)) g[OFF.read + k] = k === 3 ? clamp(g[OFF.read + k] + (opts.lieStep ?? 0.3) * gauss(rng), -1, LIE_GENE_MAX) : clamp(g[OFF.read + k] + (opts.readStep ?? 0.15) * gauss(rng), -1, 2);
    }
  }
  return g;
}

export function crossover(a, b, rng) {
  const g = Float64Array.from(a);
  const OFF = layoutOf(g).OFF;
  const nW = Math.min(g.length, b.length) - 2;
  // Uniform blocks of 64 weights from B.
  for (let i = 0; i < nW; i += 64) {
    if (rng() < 0.5) continue;
    const end = Math.min(i + 64, nW);
    for (let j = i; j < end; j++) g[j] = b[j];
  }
  if (rng() < 0.5) g[OFF.logTemp] = b[OFF.logTemp];
  if (rng() < 0.5) g[OFF.logSigma] = b[OFF.logSigma];
  const L = layoutOf(g);
  if (L.N_READ && b.length === g.length) for (let k = 0; k < L.N_READ; k++) if (rng() < 0.5) g[OFF.read + k] = b[OFF.read + k];
  return g;
}

export function runningFit(ind) {
  const e = ind.evals.slice(-4);
  return e.length ? e.reduce((a, b) => a + b, 0) / e.length : 0;
}

export function tournament(pop, rng, k = 3) {
  let best = null;
  for (let i = 0; i < k; i++) {
    const c = pop[Math.floor(rng() * pop.length)];
    if (!best || runningFit(c) > runningFit(best)) best = c;
  }
  return best;
}

/** Fitness from the latest evaluation only (train v3: every member of an island is scored on
 * the same opponents and deals each gen, so the latest eval is a paired, comparable score and
 * old lucky evals cannot keep an elite alive). Unevaluated members fall back to runningFit. */
export function currentFit(ind) {
  return ind.evals && ind.evals.length ? ind.evals[ind.evals.length - 1] : runningFit(ind);
}

/** Linear rank selection among the top `pool` members: weight pool, pool-1, ..., 1. */
export function rankPick(sorted, rng, pool = 6) {
  const n = Math.max(1, Math.min(pool, sorted.length));
  const tot = (n * (n + 1)) / 2;
  let u = rng() * tot;
  for (let i = 0; i < n; i++) {
    u -= n - i;
    if (u <= 0) return sorted[i];
  }
  return sorted[n - 1];
}

export function nextGeneration(pop, rng, opts = {}) {
  const elites = opts.elites ?? 3;
  const pxo = opts.crossover ?? 0.5;
  const fit = opts.fit || runningFit;
  const rank = opts.selection === "rank";
  const sorted = pop.slice().sort((x, y) => fit(y) - fit(x));
  const keep = sorted.slice(0, elites);
  // Train v3: the island champion always survives (it is the gate's reference).
  if (opts.keepId && !keep.some((i) => i.id === opts.keepId)) {
    const c = sorted.find((i) => i.id === opts.keepId);
    if (c) keep.push(c);
  }
  const out = keep.map((i) => ({ ...i, age: (i.age || 0) + 1, genome: i.genome }));
  let nid = opts.nextId ?? 0;
  const lineageSigma = opts.lineageSigma ?? opts.sigmaFloor ?? DEFAULT_TRAIN_BOOST.sigmaFloor;
  const mults = opts.broodSigmaMultipliers ?? DEFAULT_TRAIN_BOOST.broodSigmaMultipliers;
  const sigmaFloor = opts.sigmaFloor ?? DEFAULT_TRAIN_BOOST.sigmaFloor;
  const sigmaCap = opts.sigmaCap ?? DEFAULT_TRAIN_BOOST.sigmaMutateCap;
  const useBrood = opts.brood !== false;
  let k = 0;
  while (out.length < pop.length) {
    const p1 = rank
      ? rankPick(sorted, rng, opts.parentPool ?? 6)
      : useBrood && sorted.length ? sorted[k % Math.max(1, Math.min(elites, sorted.length))] : tournament(sorted, rng);
    let g = p1.genome;
    if (pxo > 0 && rng() < pxo) g = crossover(g, tournament(sorted, rng).genome, rng);
    const mult = useBrood ? mults[k % mults.length] : 1;
    const { step, recorded } = broodSigma(lineageSigma, mult, { sigmaFloor, sigmaMutateCap: sigmaCap });
    g = mutate(g, rng, {
      sigma: step,
      broodMult: mult,
      sigmaFloor,
      sigmaCap,
      rate: opts.rate,
    });
    // mutate already writes recorded (>= floor) onto logSigma when sigma is set.
    void recorded;
    out.push({
      id: `${opts.prefix || "x"}${nid++}`,
      genome: g,
      evals: [],
      age: 0,
      origin: p1.origin,
      ancestry: p1.ancestry,
      broodMult: useBrood ? mult : undefined,
    });
    k++;
  }
  return { pop: out, nextId: nid };
}

export { genesOf };
