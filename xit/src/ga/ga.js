/** Pure GA helpers (testable): variation, selection, stats, clustering, equilibrium. */
import { GENOME_LEN, H, OFF, N_WEIGHTS, gauss, clamp } from "./net.js";
import { N_IN } from "./features.js";

export function mutate(genome, rng, opts = {}) {
  const g = genome.slice();
  const tau = opts.tau ?? 0.2;
  g[OFF.logSigma] = clamp(g[OFF.logSigma] + tau * gauss(rng), Math.log(0.005), Math.log(0.5));
  const sigma = Math.exp(g[OFF.logSigma]);
  const rate = opts.rate ?? 0.3;
  for (let i = 0; i < N_WEIGHTS; i++) if (rng() < rate) g[i] += sigma * gauss(rng);
  g[OFF.trust] = clamp(g[OFF.trust] + 0.15 * gauss(rng), -2, 2);
  g[OFF.logTemp] = clamp(g[OFF.logTemp] + 0.15 * gauss(rng), Math.log(0.02), Math.log(2));
  return g;
}

/** Crossover by hidden unit (each unit's W1 row, b1, w2 from one parent) + scalar genes. */
export function crossover(a, b, rng) {
  const g = a.slice();
  for (let h = 0; h < H; h++) {
    if (rng() < 0.5) continue;
    const row = OFF.W1 + h * N_IN;
    for (let i = 0; i < N_IN; i++) g[row + i] = b[row + i];
    g[OFF.b1 + h] = b[OFF.b1 + h];
    g[OFF.w2 + h] = b[OFF.w2 + h];
  }
  for (const k of [OFF.b2, OFF.trust, OFF.logTemp, OFF.logSigma]) if (rng() < 0.5) g[k] = b[k];
  return g;
}

export function tournament(pop, rng, k = 3) {
  let best = null;
  for (let i = 0; i < k; i++) {
    const c = pop[Math.floor(rng() * pop.length)];
    if (!best || c.fit > best.fit) best = c;
  }
  return best;
}

/** Running fitness: mean of the last 4 evaluations. */
export function runningFit(ind) {
  const e = ind.evals.slice(-4);
  return e.length ? e.reduce((a, b) => a + b, 0) / e.length : 0;
}

/** Next generation: elites survive (keeping their eval history), rest bred. */
export function nextGeneration(pop, rng, opts = {}) {
  const elites = opts.elites ?? 3;
  const pxo = opts.crossover ?? 0.5;
  for (const ind of pop) ind.fit = runningFit(ind);
  const sorted = pop.slice().sort((x, y) => y.fit - x.fit);
  const out = sorted.slice(0, elites).map((i) => ({ ...i, age: (i.age || 0) + 1 }));
  let nid = opts.nextId ?? 0;
  while (out.length < pop.length) {
    const p1 = tournament(sorted, rng);
    let g = p1.genome;
    if (rng() < pxo) g = crossover(g, tournament(sorted, rng).genome, rng);
    g = mutate(g, rng);
    out.push({ id: `${opts.prefix || "x"}${nid++}`, genome: g, evals: [], age: 0, parent: p1.id });
  }
  return { pop: out, nextId: nid };
}

export function wilson(k, n, z = 1.96) {
  if (!n) return { p: 0, lo: 0, hi: 0 };
  const p = k / n, z2 = z * z, den = 1 + z2 / n;
  const c = (p + z2 / (2 * n)) / den;
  const h = (z * Math.sqrt((p * (1 - p) + z2 / (4 * n)) / n)) / den;
  return { p, lo: Math.max(0, c - h), hi: Math.min(1, c + h) };
}

/** k-means on z-scored rows; returns best k by silhouette in [2, kMax]. */
export function cluster(rows, rng, kMax = 5) {
  const n = rows.length;
  if (n < 3) return { k: 1, labels: rows.map(() => 0), silhouette: 0, centroids: [rows[0] || []] };
  const d = rows[0].length;
  const mu = new Array(d).fill(0), sd = new Array(d).fill(0);
  for (const r of rows) r.forEach((v, j) => (mu[j] += v / n));
  for (const r of rows) r.forEach((v, j) => (sd[j] += (v - mu[j]) ** 2 / n));
  const Z = rows.map((r) => r.map((v, j) => (sd[j] > 1e-12 ? (v - mu[j]) / Math.sqrt(sd[j]) : 0)));
  const dist = (a, b) => Math.sqrt(a.reduce((s, v, j) => s + (v - b[j]) ** 2, 0));
  let best = null;
  for (let k = 2; k <= Math.min(kMax, n - 1); k++) {
    for (let rep = 0; rep < 8; rep++) {
      let cents = [];
      const idx = [...Array(n).keys()];
      for (let i = 0; i < k; i++) cents.push(Z[idx.splice(Math.floor(rng() * idx.length), 1)[0]].slice());
      let labels = new Array(n).fill(0);
      for (let it = 0; it < 50; it++) {
        labels = Z.map((z) => {
          let bi = 0, bd = Infinity;
          cents.forEach((c, i) => {
            const dd = dist(z, c);
            if (dd < bd) { bd = dd; bi = i; }
          });
          return bi;
        });
        cents = cents.map((c, i) => {
          const m = Z.filter((_, r) => labels[r] === i);
          if (!m.length) return c;
          return c.map((_, j) => m.reduce((s, z) => s + z[j], 0) / m.length);
        });
      }
      const sil = silhouette(Z, labels, k, dist);
      if (!best || sil > best.silhouette) best = { k, labels, silhouette: sil, centroids: cents, Z };
    }
  }
  return best;
}

function silhouette(Z, labels, k, dist) {
  let s = 0;
  for (let i = 0; i < Z.length; i++) {
    const same = [], others = Array.from({ length: k }, () => []);
    for (let j = 0; j < Z.length; j++) {
      if (i === j) continue;
      (labels[j] === labels[i] ? same : others[labels[j]]).push(dist(Z[i], Z[j]));
    }
    if (!same.length) continue;
    const a = same.reduce((x, y) => x + y, 0) / same.length;
    let b = Infinity;
    others.forEach((o, c) => {
      if (c !== labels[i] && o.length) b = Math.min(b, o.reduce((x, y) => x + y, 0) / o.length);
    });
    if (b === Infinity) continue;
    s += (b - a) / Math.max(a, b);
  }
  return s / Z.length;
}

/** Fictitious play on a zero-sum payoff matrix M (row player's payoff). */
export function equilibrium(M, iters = 20000) {
  const n = M.length;
  const rowCount = new Array(n).fill(0), colCount = new Array(n).fill(0);
  let r = 0, c = 0;
  for (let t = 0; t < iters; t++) {
    rowCount[r] += 1;
    colCount[c] += 1;
    let bv = -Infinity;
    for (let i = 0; i < n; i++) {
      let v = 0;
      for (let j = 0; j < n; j++) v += M[i][j] * colCount[j];
      if (v > bv) { bv = v; r = i; }
    }
    bv = Infinity;
    for (let j = 0; j < n; j++) {
      let v = 0;
      for (let i = 0; i < n; i++) v += M[i][j] * rowCount[i];
      if (v < bv) { bv = v; c = j; }
    }
  }
  const tot = rowCount.reduce((a, b) => a + b, 0);
  const mix = rowCount.map((x) => x / tot);
  let value = Infinity;
  for (let j = 0; j < n; j++) {
    let v = 0;
    for (let i = 0; i < n; i++) v += mix[i] * M[i][j];
    value = Math.min(value, v);
  }
  return { mix, value };
}

/** True if the matchup matrix has a cycle (i beats j beats k beats i). */
export function hasCycle(M, eps = 0.03) {
  const n = M.length;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) for (let k = 0; k < n; k++) {
    if (i !== j && j !== k && i !== k && M[i][j] > eps && M[j][k] > eps && M[k][i] > eps) return true;
  }
  return false;
}

export { GENOME_LEN };
