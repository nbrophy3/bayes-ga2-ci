/**
 * Tiny MLP policy: score(x) = w2 · tanh(W1 x + b1) + b2, softmax over a
 * decision's candidates with an evolvable temperature.
 * Genome = flat array: [W1 (H×N_IN) | b1 (H) | w2 (H) | b2 | trust | logTemp | logSigma].
 */
import { N_IN } from "./features.js";

export const H = 16;
export const OFF = {
  W1: 0,
  b1: H * N_IN,
  w2: H * N_IN + H,
  b2: H * N_IN + 2 * H,
  trust: H * N_IN + 2 * H + 1,
  logTemp: H * N_IN + 2 * H + 2,
  logSigma: H * N_IN + 2 * H + 3,
};
export const GENOME_LEN = OFF.logSigma + 1;
export const N_WEIGHTS = OFF.trust; // evolvable net weights (genes after are scalars)

export function genesOf(genome) {
  return {
    trust: clamp(genome[OFF.trust], -2, 2),
    temp: Math.exp(clamp(genome[OFF.logTemp], Math.log(0.02), Math.log(2))),
    sigma: Math.exp(clamp(genome[OFF.logSigma], Math.log(0.005), Math.log(0.5))),
  };
}
export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function randomGenome(rng, scale = 1) {
  const g = new Array(GENOME_LEN).fill(0);
  const s1 = scale / Math.sqrt(N_IN);
  const s2 = scale / Math.sqrt(H);
  for (let i = 0; i < H * N_IN; i++) g[OFF.W1 + i] = gauss(rng) * s1;
  for (let i = 0; i < H; i++) g[OFF.w2 + i] = gauss(rng) * s2;
  g[OFF.trust] = (rng() * 2 - 1) * 0.5;
  g[OFF.logTemp] = Math.log(0.1 + rng() * 0.4);
  g[OFF.logSigma] = Math.log(0.05);
  return g;
}

export function gauss(rng) {
  let u = 0;
  while (u === 0) u = rng();
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export function score(genome, x) {
  let s = genome[OFF.b2];
  for (let h = 0; h < H; h++) {
    let a = genome[OFF.b1 + h];
    const row = OFF.W1 + h * N_IN;
    for (let i = 0; i < N_IN; i++) a += genome[row + i] * x[i];
    s += genome[OFF.w2 + h] * Math.tanh(a);
  }
  return s;
}

/** Pick an index: softmax(score / temp). */
export function pick(genome, xs, rng) {
  const { temp } = genesOf(genome);
  const s = xs.map((x) => score(genome, x) / temp);
  const m = Math.max(...s);
  const e = s.map((v) => Math.exp(v - m));
  const z = e.reduce((a, b) => a + b, 0);
  let r = rng() * z;
  for (let i = 0; i < e.length; i++) {
    r -= e[i];
    if (r <= 0) return i;
  }
  return e.length - 1;
}

/**
 * Behavior cloning: softmax cross-entropy over candidate sets, Adam.
 * data: [{ xs: Float64Array[], y: index }]
 */
export function trainClone(data, rng, opts = {}) {
  const epochs = opts.epochs ?? 25;
  const lr = opts.lr ?? 0.01;
  const g = opts.init ? opts.init.slice() : randomGenome(rng, 0.5);
  g[OFF.trust] = 0;
  const n = N_WEIGHTS;
  const m1 = new Float64Array(n), m2 = new Float64Array(n);
  let t = 0;
  const b1 = 0.9, b2 = 0.999;
  const idx = data.map((_, i) => i);
  const bs = 32;
  for (let ep = 0; ep < epochs; ep++) {
    for (let i = idx.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    for (let b0 = 0; b0 < idx.length; b0 += bs) {
      const grad = new Float64Array(n);
      const batch = idx.slice(b0, b0 + bs);
      for (const di of batch) accumulate(g, data[di], grad);
      t += 1;
      for (let k = 0; k < n; k++) {
        const gk = grad[k] / batch.length + 1e-5 * g[k];
        m1[k] = b1 * m1[k] + (1 - b1) * gk;
        m2[k] = b2 * m2[k] + (1 - b2) * gk * gk;
        const mh = m1[k] / (1 - b1 ** t);
        const vh = m2[k] / (1 - b2 ** t);
        g[k] -= (lr * mh) / (Math.sqrt(vh) + 1e-8);
      }
    }
  }
  return { genome: g, accuracy: cloneAccuracy(g, data) };
}

function accumulate(g, d, grad) {
  const nc = d.xs.length;
  const hs = [], ss = [];
  for (const x of d.xs) {
    const h = new Float64Array(H);
    let s = g[OFF.b2];
    for (let j = 0; j < H; j++) {
      let a = g[OFF.b1 + j];
      const row = OFF.W1 + j * N_IN;
      for (let i = 0; i < N_IN; i++) a += g[row + i] * x[i];
      h[j] = Math.tanh(a);
      s += g[OFF.w2 + j] * h[j];
    }
    hs.push(h);
    ss.push(s);
  }
  const m = Math.max(...ss);
  const e = ss.map((v) => Math.exp(v - m));
  const z = e.reduce((a, b) => a + b, 0);
  for (let c = 0; c < nc; c++) {
    const dS = e[c] / z - (c === d.y ? 1 : 0);
    if (Math.abs(dS) < 1e-6) continue;
    const h = hs[c], x = d.xs[c];
    for (let j = 0; j < H; j++) {
      grad[OFF.w2 + j] += dS * h[j];
      const dA = dS * g[OFF.w2 + j] * (1 - h[j] * h[j]);
      grad[OFF.b1 + j] += dA;
      const row = OFF.W1 + j * N_IN;
      for (let i = 0; i < N_IN; i++) if (x[i] !== 0) grad[row + i] += dA * x[i];
    }
  }
}

export function cloneAccuracy(g, data) {
  if (!data.length) return 0;
  let ok = 0;
  for (const d of data) {
    let bi = 0, bs = -Infinity;
    d.xs.forEach((x, i) => {
      const s = score(g, x);
      if (s > bs) { bs = s; bi = i; }
    });
    if (bi === d.y) ok += 1;
  }
  return ok / data.length;
}
