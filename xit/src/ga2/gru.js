/**
 * GRU + policy heads. Genome is a flat Float64Array.
 * h' = (1-z)⊙n + z⊙h, z/r = σ, n = tanh(Wx + r⊙(Uh) + b).
 *
 * Two layouts live in one codebase so a pre-v4 checkpoint can still run if
 * v4 is reverted. Dispatch is by genome length. New random genomes follow
 * the active layout (v4 after inject, v3 after a watchdog revert).
 */
import { E_IN } from "./encode.js";

export const HEAD = { ask: 0, respond: 1, guess: 2, pot: 3 };

export function makeLayout({ version, H, G_DIM, C_DIM, T_DIM, HEAD_H, N_HEADS, N_READ = 0 }) {
  const GRU_LEN = 3 * (H * E_IN + H * H + H);
  const TORSO_LEN = T_DIM * (H + G_DIM) + T_DIM;
  const VALUE_LEN = T_DIM + 1;
  const ONE_HEAD = HEAD_H * (T_DIM + C_DIM) + HEAD_H + HEAD_H + 1;
  const OFF = {
    gru: 0,
    torso: GRU_LEN,
    value: GRU_LEN + TORSO_LEN,
    heads: GRU_LEN + TORSO_LEN + VALUE_LEN,
    // Opponent-read genes (v5 only) sit before logTemp/logSigma so "last two
    // genes are temp/sigma" stays true for mutate/crossover.
    read: GRU_LEN + TORSO_LEN + VALUE_LEN + N_HEADS * ONE_HEAD,
    logTemp: GRU_LEN + TORSO_LEN + VALUE_LEN + N_HEADS * ONE_HEAD + N_READ,
    logSigma: GRU_LEN + TORSO_LEN + VALUE_LEN + N_HEADS * ONE_HEAD + N_READ + 1,
  };
  return {
    version,
    H,
    G_DIM,
    C_DIM,
    T_DIM,
    HEAD_H,
    N_HEADS,
    N_READ,
    E_IN,
    GRU_LEN,
    TORSO_LEN,
    VALUE_LEN,
    ONE_HEAD,
    OFF,
    GENOME_LEN: OFF.logSigma + 1,
  };
}

export const LAYOUT_V3 = makeLayout({
  version: 3, H: 64, G_DIM: 32, C_DIM: 28, T_DIM: 48, HEAD_H: 32, N_HEADS: 4,
});
export const LAYOUT_V4 = makeLayout({
  version: 4, H: 128, G_DIM: 64, C_DIM: 28, T_DIM: 48, HEAD_H: 48, N_HEADS: 4,
});
/** v4 + 4 opponent-model genes [betaName (guess/pot reads), betaPlay (ask/response reads), l2 (level-2 exposure gain), lie (liar seed rate)]. */
export const LAYOUT_V5 = makeLayout({
  version: 5, H: 128, G_DIM: 64, C_DIM: 28, T_DIM: 48, HEAD_H: 48, N_HEADS: 4, N_READ: 4,
});

/**
 * Adaptive-growth layouts (v5 + more hidden / head units; same inputs, same opponent-read genes).
 * v6 = H 160 / HEAD_H 56, v7 = H 192 / HEAD_H 64 (the cap). Cost ~ H^2: 1.56x / 2.25x of v4/v5.
 */
export const LAYOUT_V6 = makeLayout({
  version: 6, H: 160, G_DIM: 64, C_DIM: 28, T_DIM: 48, HEAD_H: 56, N_HEADS: 4, N_READ: 4,
});
export const LAYOUT_V7 = makeLayout({
  version: 7, H: 192, G_DIM: 64, C_DIM: 28, T_DIM: 48, HEAD_H: 64, N_HEADS: 4, N_READ: 4,
});
const LAYOUTS = [LAYOUT_V3, LAYOUT_V4, LAYOUT_V5, LAYOUT_V6, LAYOUT_V7];
export const layoutByVersion = (v) => LAYOUTS.find((l) => l.version === v) || null;

let ACTIVE = LAYOUT_V4;

export function setActiveLayout(lay) {
  ACTIVE = (lay && layoutByVersion(lay.version)) || LAYOUT_V4;
  return ACTIVE;
}
export function activeLayout() {
  return ACTIVE;
}

export function layoutOf(g) {
  const n = g && g.length;
  if (n === LAYOUT_V3.GENOME_LEN) return LAYOUT_V3;
  if (n === LAYOUT_V4.GENOME_LEN) return LAYOUT_V4;
  if (n === LAYOUT_V5.GENOME_LEN) return LAYOUT_V5;
  if (n === LAYOUT_V6.GENOME_LEN) return LAYOUT_V6;
  if (n === LAYOUT_V7.GENOME_LEN) return LAYOUT_V7;
  return ACTIVE;
}

export function isKnownGenomeLen(n) {
  return LAYOUTS.some((l) => l.GENOME_LEN === n);
}

// Default exports are the v4 layout so new genomes and tests use v4.
export const H = LAYOUT_V4.H;
export const G_DIM = LAYOUT_V4.G_DIM;
export const C_DIM = LAYOUT_V4.C_DIM;
export const T_DIM = LAYOUT_V4.T_DIM;
export const HEAD_H = LAYOUT_V4.HEAD_H;
export const N_HEADS = LAYOUT_V4.N_HEADS;
export const OFF = LAYOUT_V4.OFF;
export const GENOME_LEN = LAYOUT_V4.GENOME_LEN;
export const GRU_LEN = LAYOUT_V4.GRU_LEN;
export const TORSO_LEN = LAYOUT_V4.TORSO_LEN;
export const ONE_HEAD = LAYOUT_V4.ONE_HEAD;

export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function genesOf(g) {
  const L = layoutOf(g);
  const off = L.OFF;
  return {
    temp: Math.exp(clamp(g[off.logTemp], Math.log(0.02), Math.log(2))),
    sigma: Math.exp(clamp(g[off.logSigma], Math.log(0.002), Math.log(0.4))),
    readNameGene: L.N_READ ? g[off.read] : 0,
    readPlayGene: L.N_READ > 1 ? g[off.read + 1] : 0,
    readL2Gene: L.N_READ > 2 ? g[off.read + 2] : 0,
    lieGene: L.N_READ > 3 ? g[off.read + 3] : 0,
  };
}

/** Gradient-trained prefix: every weight, never temp/sigma or the v5 opponent-model genes. */
export function trainableLen(g) {
  const L = layoutOf(g);
  return L.N_READ ? L.OFF.read : g.length - 2;
}

/** v4 -> v5: copy every weight, read genes = 0 (off => identical play). */
export function mapV4toV5(src) {
  if (!src) return src;
  if (src.length === LAYOUT_V5.GENOME_LEN) return Float64Array.from(src);
  if (src.length !== LAYOUT_V4.GENOME_LEN) throw new Error(`mapV4toV5: bad length ${src.length}`);
  const S = LAYOUT_V4, D = LAYOUT_V5;
  const g = new Float64Array(D.GENOME_LEN);
  for (let i = 0; i < S.OFF.logTemp; i++) g[i] = src[i];
  g[D.OFF.logTemp] = src[S.OFF.logTemp];
  g[D.OFF.logSigma] = src[S.OFF.logSigma];
  return g;
}

/**
 * Function-preserving growth of any genome into a larger layout with the same inputs
 * (v4/v5 -> v6 -> v7, or v4/v5 -> v7 directly). Old weights are copied to their new
 * positions; every NEW hidden unit and head unit gets all-zero weights and bias in and
 * out. With h0 = 0 the new GRU units stay exactly 0 (z=.5, n=tanh(0)=0), they feed
 * nothing into the torso/heads, and new head units output tanh(0)*0, so the grown bot's
 * scores, hidden state (first H entries) and choices are identical to the small bot's.
 * Opponent-read genes, temp and sigma are copied (v4 sources get read genes = 0).
 */
export function growGenome(src, destLayout) {
  const S = layoutOf(src), D = destLayout;
  if (S.version === D.version) return Float64Array.from(src);
  if (S.E_IN !== D.E_IN || S.G_DIM !== D.G_DIM || S.C_DIM !== D.C_DIM || S.T_DIM !== D.T_DIM || S.N_HEADS !== D.N_HEADS) throw new Error("growGenome: layouts differ in more than H/HEAD_H");
  if (D.H < S.H || D.HEAD_H < S.HEAD_H) throw new Error("growGenome: cannot shrink");
  if (src.length !== S.GENOME_LEN) throw new Error(`growGenome: bad length ${src.length}`);
  const dst = new Float64Array(D.GENOME_LEN);
  const Ein = E_IN, Hs = S.H, Hd = D.H;
  const sW = Hs * Ein, sU = Hs * Hs, sGate = sW + sU + Hs;
  const dW = Hd * Ein, dU = Hd * Hd, dGate = dW + dU + Hd;
  for (let gate = 0; gate < 3; gate++) {
    const so = S.OFF.gru + gate * sGate, dgo = D.OFF.gru + gate * dGate;
    for (let i = 0; i < Hs; i++) {
      for (let c = 0; c < Ein; c++) dst[dgo + i * Ein + c] = src[so + i * Ein + c];
      for (let c = 0; c < Hs; c++) dst[dgo + dW + i * Hd + c] = src[so + sW + i * Hs + c];
      dst[dgo + dW + dU + i] = src[so + sW + sU + i];
    }
  }
  const sCols = Hs + S.G_DIM, dCols = Hd + D.G_DIM;
  for (let r = 0; r < S.T_DIM; r++) {
    const sr = S.OFF.torso + r * sCols, dr = D.OFF.torso + r * dCols;
    for (let c = 0; c < Hs; c++) dst[dr + c] = src[sr + c];
    for (let c = 0; c < S.G_DIM; c++) dst[dr + Hd + c] = src[sr + Hs + c];
    dst[D.OFF.torso + D.T_DIM * dCols + r] = src[S.OFF.torso + S.T_DIM * sCols + r];
  }
  for (let i = 0; i <= S.T_DIM; i++) dst[D.OFF.value + i] = src[S.OFF.value + i];
  const inC = S.T_DIM + S.C_DIM;
  for (let k = 0; k < S.N_HEADS; k++) {
    const so = S.OFF.heads + k * S.ONE_HEAD, dho = D.OFF.heads + k * D.ONE_HEAD;
    for (let r = 0; r < S.HEAD_H; r++) {
      for (let c = 0; c < inC; c++) dst[dho + r * inC + c] = src[so + r * inC + c];
      dst[dho + D.HEAD_H * inC + r] = src[so + S.HEAD_H * inC + r];
    }
    const sW2 = so + S.HEAD_H * inC + S.HEAD_H, dW2 = dho + D.HEAD_H * inC + D.HEAD_H;
    for (let r = 0; r < S.HEAD_H; r++) dst[dW2 + r] = src[sW2 + r];
    dst[dW2 + D.HEAD_H] = src[sW2 + S.HEAD_H];
  }
  for (let k = 0; k < Math.min(S.N_READ, D.N_READ); k++) dst[D.OFF.read + k] = src[S.OFF.read + k];
  dst[D.OFF.logTemp] = src[S.OFF.logTemp];
  dst[D.OFF.logSigma] = src[S.OFF.logSigma];
  return dst;
}

export function gauss(rng) {
  let u = 0;
  while (u === 0) u = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

export function randomGenome(rng, scale = 1, lay = ACTIVE) {
  const L = lay || ACTIVE;
  const g = new Float64Array(L.GENOME_LEN);
  const { H: h, G_DIM: gd, C_DIM: cd, T_DIM: td, HEAD_H: hh, N_HEADS: nh, OFF: off } = L;
  const fill = (start, n, s) => {
    for (let i = 0; i < n; i++) g[start + i] = gauss(rng) * s;
  };
  let p = off.gru;
  for (let gate = 0; gate < 3; gate++) {
    fill(p, h * E_IN, scale / Math.sqrt(E_IN));
    p += h * E_IN;
    fill(p, h * h, scale / Math.sqrt(h));
    p += h * h;
    p += h; // bias 0
  }
  fill(off.torso, td * (h + gd), scale / Math.sqrt(h + gd));
  for (let k = 0; k < nh; k++) {
    const o = off.heads + k * L.ONE_HEAD;
    fill(o, hh * (td + cd), scale / Math.sqrt(td + cd));
    fill(o + hh * (td + cd) + hh, hh, scale / Math.sqrt(hh));
  }
  g[off.logTemp] = Math.log(0.3);
  g[off.logSigma] = Math.log(0.05);
  return g;
}

const SIG = (z) => (z < -20 ? 0 : z > 20 ? 1 : 1 / (1 + Math.exp(-z)));

function gruStep(g, hPrev, x, L) {
  const { H: Hh, OFF: off } = L;
  const Wsz = Hh * E_IN, Usz = Hh * Hh;
  const zOff = off.gru, rOff = off.gru + Wsz + Usz + Hh, nOff = rOff + Wsz + Usz + Hh;
  const z = new Float64Array(Hh), r = new Float64Array(Hh), n = new Float64Array(Hh), h2 = new Float64Array(Hh);
  const Uh = new Float64Array(Hh);
  // Event inputs are mostly zeros: visit only the nonzero entries, in ascending order. For finite
  // weights this is bit-identical (a zero input only ever added +/-0 to the accumulator).
  const nzIdx = new Int32Array(E_IN);
  let nnz = 0;
  for (let c = 0; c < E_IN; c++) if (x[c] !== 0) nzIdx[nnz++] = c;
  for (let i = 0; i < Hh; i++) {
    let xz = g[zOff + Wsz + Usz + i], xr = g[rOff + Wsz + Usz + i], xn = g[nOff + Wsz + Usz + i];
    const wzi = zOff + i * E_IN, wri = rOff + i * E_IN, wni = nOff + i * E_IN;
    const uzi = zOff + Wsz + i * Hh, uri = rOff + Wsz + i * Hh, uni = nOff + Wsz + i * Hh;
    for (let q = 0; q < nnz; q++) {
      const c = nzIdx[q];
      const xc = x[c];
      xz += g[wzi + c] * xc;
      xr += g[wri + c] * xc;
      xn += g[wni + c] * xc;
    }
    let uhz = 0, uhr = 0, uhn = 0;
    for (let c = 0; c < Hh; c++) {
      uhz += g[uzi + c] * hPrev[c];
      uhr += g[uri + c] * hPrev[c];
      uhn += g[uni + c] * hPrev[c];
    }
    Uh[i] = uhn;
    z[i] = SIG(xz + uhz);
    r[i] = SIG(xr + uhr);
    n[i] = Math.tanh(xn + r[i] * uhn);
    h2[i] = (1 - z[i]) * n[i] + z[i] * hPrev[i];
  }
  return { x, hPrev, z, r, n, Uh, h: h2 };
}

export function gruForward(g, events, h0) {
  const L = layoutOf(g);
  let h = new Float64Array(L.H);
  if (h0 && h0.length) {
    const n = Math.min(h0.length, L.H);
    for (let i = 0; i < n; i++) h[i] = h0[i];
  }
  const cache = [];
  for (const x of events) {
    const step = gruStep(g, h, x, L);
    cache.push(step);
    h = step.h;
  }
  return { h, cache };
}

export function torsoOf(g, h, glob) {
  const L = layoutOf(g);
  const { H: Hh, G_DIM: gd, T_DIM: td, OFF: off } = L;
  const ing = new Float64Array(Hh + gd);
  ing.set(h.subarray(0, Hh), 0);
  if (glob) {
    const n = Math.min(glob.length, gd);
    for (let i = 0; i < n; i++) ing[Hh + i] = glob[i];
  }
  const t = new Float64Array(td);
  const cols = Hh + gd;
  for (let r = 0; r < td; r++) {
    let a = g[off.torso + td * cols + r];
    const row = off.torso + r * cols;
    for (let c = 0; c < cols; c++) a += g[row + c] * ing[c];
    t[r] = Math.tanh(a);
  }
  return { t, ing };
}

export function valueOf(g, t) {
  const L = layoutOf(g);
  const { T_DIM: td, OFF: off } = L;
  let v = g[off.value + td];
  for (let i = 0; i < td; i++) v += g[off.value + i] * t[i];
  return v;
}

export function headScore(g, t, x, head) {
  const L = layoutOf(g);
  const { T_DIM: td, C_DIM: cd, HEAD_H: hh, OFF: off, ONE_HEAD: one } = L;
  const o = off.heads + head * one;
  const inC = td + cd;
  const hid = new Float64Array(hh);
  for (let r = 0; r < hh; r++) {
    let a = g[o + hh * inC + r];
    const row = o + r * inC;
    for (let c = 0; c < td; c++) a += g[row + c] * t[c];
    for (let c = 0; c < cd; c++) if (x[c]) a += g[row + td + c] * x[c];
    hid[r] = Math.tanh(a);
  }
  const w2 = o + hh * inC + hh;
  let s = g[w2 + hh];
  for (let r = 0; r < hh; r++) s += g[w2 + r] * hid[r];
  return { s, hid };
}

export function scoreAll(g, t, cands) {
  return cands.map((c) => headScore(g, t, c.x, c.head).s);
}

export function pickIndex(g, t, cands, rng) {
  if (cands.length <= 1) return 0;
  const { temp } = genesOf(g);
  const s = scoreAll(g, t, cands).map((v) => v / temp);
  const m = Math.max(...s);
  const e = s.map((v) => Math.exp(v - m));
  let z = 0;
  for (const v of e) z += v;
  let r = rng() * z;
  for (let i = 0; i < e.length; i++) {
    r -= e[i];
    if (r <= 0) return i;
  }
  return e.length - 1;
}

export function argmaxScores(g, t, cands) {
  const s = scoreAll(g, t, cands);
  let bi = 0;
  for (let i = 1; i < s.length; i++) if (s[i] > s[bi]) bi = i;
  return bi;
}

/** Packed Float32 base64 for checkpoints. Works in Node and in the browser. */
export function bytesFromBase64(s, forceBrowser = false) {
  if (!forceBrowser && typeof Buffer !== "undefined") {
    const buf = Buffer.from(s, "base64");
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  const bin = atob(s);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return u8;
}

export function packGenome(g) {
  const f = new Float32Array(g.length);
  for (let i = 0; i < g.length; i++) f[i] = g[i];
  if (typeof Buffer !== "undefined") return Buffer.from(f.buffer).toString("base64");
  const u8 = new Uint8Array(f.buffer);
  let bin = "";
  for (let i = 0; i < u8.length; i++) bin += String.fromCharCode(u8[i]);
  return btoa(bin);
}

export function unpackGenome(s, opts = {}) {
  if (s instanceof Float64Array) return s;
  if (Array.isArray(s)) return Float64Array.from(s);
  const u8 = bytesFromBase64(s, Boolean(opts.forceBrowser));
  const f = new Float32Array(u8.buffer, u8.byteOffset, Math.floor(u8.byteLength / 4));
  return Float64Array.from(f);
}

export function copyGenome(g) {
  return Float64Array.from(g);
}

/**
 * Function-preserving expand of a v3 genome into v4. Copies old rows/cols,
 * zeros new hidden units and new input columns so day-one outputs match
 * when the new features are anything (their weights start at 0) and h0 is 0
 * (new hidden units stay 0).
 */
export function mapV3toV4(src) {
  if (!src || src.length === LAYOUT_V4.GENOME_LEN) return src instanceof Float64Array ? Float64Array.from(src) : Float64Array.from(src);
  if (src.length !== LAYOUT_V3.GENOME_LEN) {
    throw new Error(`mapV3toV4: unexpected length ${src.length}`);
  }
  const S = LAYOUT_V3, D = LAYOUT_V4;
  const dst = new Float64Array(D.GENOME_LEN);
  const Hs = S.H, Hd = D.H, Ein = E_IN;
  const sOff = S.OFF.gru, dOff = D.OFF.gru;
  const sW = Hs * Ein, sU = Hs * Hs, sGate = sW + sU + Hs;
  const dW = Hd * Ein, dU = Hd * Hd, dGate = dW + dU + Hd;
  for (let gate = 0; gate < 3; gate++) {
    const so = sOff + gate * sGate, dgo = dOff + gate * dGate;
    for (let i = 0; i < Hs; i++) {
      for (let c = 0; c < Ein; c++) dst[dgo + i * Ein + c] = src[so + i * Ein + c];
    }
    const sUoff = so + sW, dUoff = dgo + dW;
    for (let i = 0; i < Hs; i++) {
      for (let c = 0; c < Hs; c++) dst[dUoff + i * Hd + c] = src[sUoff + i * Hs + c];
    }
    const sB = so + sW + sU, dB = dgo + dW + dU;
    for (let i = 0; i < Hs; i++) dst[dB + i] = src[sB + i];
  }
  const sCols = S.H + S.G_DIM, dCols = D.H + D.G_DIM;
  for (let r = 0; r < S.T_DIM; r++) {
    const sr = S.OFF.torso + r * sCols;
    const dr = D.OFF.torso + r * dCols;
    for (let c = 0; c < S.H; c++) dst[dr + c] = src[sr + c];
    for (let c = 0; c < S.G_DIM; c++) dst[dr + D.H + c] = src[sr + S.H + c];
    dst[D.OFF.torso + D.T_DIM * dCols + r] = src[S.OFF.torso + S.T_DIM * sCols + r];
  }
  for (let i = 0; i <= S.T_DIM; i++) dst[D.OFF.value + i] = src[S.OFF.value + i];
  const sIn = S.T_DIM + S.C_DIM, dIn = D.T_DIM + D.C_DIM;
  for (let k = 0; k < S.N_HEADS; k++) {
    const so = S.OFF.heads + k * S.ONE_HEAD;
    const dho = D.OFF.heads + k * D.ONE_HEAD;
    for (let r = 0; r < S.HEAD_H; r++) {
      const sr = so + r * sIn, dr = dho + r * dIn;
      for (let c = 0; c < sIn; c++) dst[dr + c] = src[sr + c];
      dst[dho + D.HEAD_H * dIn + r] = src[so + S.HEAD_H * sIn + r];
    }
    const sW2 = so + S.HEAD_H * sIn + S.HEAD_H;
    const dW2 = dho + D.HEAD_H * dIn + D.HEAD_H;
    for (let r = 0; r < S.HEAD_H; r++) dst[dW2 + r] = src[sW2 + r];
    dst[dW2 + D.HEAD_H] = src[sW2 + S.HEAD_H];
  }
  dst[D.OFF.logTemp] = src[S.OFF.logTemp];
  dst[D.OFF.logSigma] = src[S.OFF.logSigma];
  return dst;
}

export function trainStep(g, batch, opts = {}) {
  const lr = opts.lr ?? 0.002;
  const grad = new Float64Array(g.length);
  for (const d of batch) accumulate(g, d, grad, opts);
  const n = batch.length || 1;
  for (let i = 0, nW = trainableLen(g); i < nW; i++) g[i] -= (lr * grad[i]) / n + (opts.l2 ?? 1e-6) * g[i];
  return g;
}

export function adamTrain(g, data, rng, opts = {}) {
  const epochs = opts.epochs ?? 8;
  const lr = opts.lr ?? 0.002;
  const bs = opts.bs ?? 16;
  const nW = trainableLen(g);
  const m1 = new Float64Array(nW), m2 = new Float64Array(nW);
  let t = 0;
  const idx = data.map((_, i) => i);
  for (let ep = 0; ep < epochs; ep++) {
    for (let i = idx.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    for (let b0 = 0; b0 < idx.length; b0 += bs) {
      const batch = idx.slice(b0, b0 + bs).map((i) => data[i]);
      const grad = new Float64Array(g.length);
      for (const d of batch) accumulate(g, d, grad, opts);
      t += 1;
      for (let k = 0; k < nW; k++) {
        const gk = grad[k] / batch.length + 1e-6 * g[k];
        m1[k] = 0.9 * m1[k] + 0.1 * gk;
        m2[k] = 0.999 * m2[k] + 0.001 * gk * gk;
        const mh = m1[k] / (1 - 0.9 ** t);
        const vh = m2[k] / (1 - 0.999 ** t);
        g[k] -= (lr * mh) / (Math.sqrt(vh) + 1e-8);
      }
    }
  }
  return g;
}

function accumulate(g, d, grad, opts) {
  const L = layoutOf(g);
  const { H: Hh, G_DIM: gd, T_DIM: td, C_DIM: cd, HEAD_H: hh, OFF: off, ONE_HEAD: one } = L;
  const { h, cache } = gruForward(g, d.events, d.h0);
  const { t, ing } = torsoOf(g, h, d.glob);
  const cands = d.cands;
  const bits = cands.map((c) => headScore(g, t, c.x, c.head));
  const scores = bits.map((b) => b.s);
  const m = Math.max(...scores);
  const e = scores.map((v) => Math.exp(v - m));
  let Z = 0;
  for (const v of e) Z += v;
  const p = e.map((v) => v / Z);
  const dS = new Float64Array(cands.length);
  if (d.adv != null) {
    for (let i = 0; i < cands.length; i++) dS[i] = d.adv * (p[i] - (i === d.y ? 1 : 0));
  } else {
    for (let i = 0; i < cands.length; i++) dS[i] = p[i] - (i === d.y ? 1 : 0);
  }
  const dT = new Float64Array(td);
  if (d.ret != null) {
    const v = valueOf(g, t);
    const dv = v - d.ret;
    for (let i = 0; i < td; i++) {
      grad[off.value + i] += dv * t[i];
      dT[i] += dv * g[off.value + i];
    }
    grad[off.value + td] += dv;
  }
  for (let i = 0; i < cands.length; i++) {
    if (Math.abs(dS[i]) < 1e-8) continue;
    backHead(g, grad, t, cands[i], bits[i], dS[i], dT, L);
  }
  const dIng = new Float64Array(Hh + gd);
  const cols = Hh + gd;
  for (let r = 0; r < td; r++) {
    const dA = dT[r] * (1 - t[r] * t[r]);
    if (!dA) continue;
    grad[off.torso + td * cols + r] += dA;
    const row = off.torso + r * cols;
    for (let c = 0; c < cols; c++) {
      grad[row + c] += dA * ing[c];
      dIng[c] += dA * g[row + c];
    }
  }
  const dH = dIng.subarray(0, Hh);
  backGRU(g, grad, cache, dH, L);
}

function backHead(g, grad, t, cand, bit, dS, dT, L) {
  const { T_DIM: td, C_DIM: cd, HEAD_H: hh, OFF: off, ONE_HEAD: one } = L;
  const o = off.heads + cand.head * one;
  const inC = td + cd;
  const w2 = o + hh * inC + hh;
  for (let r = 0; r < hh; r++) {
    grad[w2 + r] += dS * bit.hid[r];
    const dA = dS * g[w2 + r] * (1 - bit.hid[r] * bit.hid[r]);
    if (!dA) continue;
    grad[o + hh * inC + r] += dA;
    const row = o + r * inC;
    for (let c = 0; c < td; c++) {
      grad[row + c] += dA * t[c];
      dT[c] += dA * g[row + c];
    }
    for (let c = 0; c < cd; c++) if (cand.x[c]) grad[row + td + c] += dA * cand.x[c];
  }
  grad[w2 + hh] += dS;
}

function backGRU(g, grad, cache, dHlast, L) {
  const { H: Hh, OFF: off } = L;
  const dh = Float64Array.from(dHlast);
  const Wsz = Hh * E_IN, Usz = Hh * Hh;
  const zOff = off.gru, rOff = off.gru + Wsz + Usz + Hh, nOff = rOff + Wsz + Usz + Hh;
  for (let t = cache.length - 1; t >= 0; t--) {
    const { x, hPrev, z, r, n, Uh, h } = cache[t];
    const dhPrev = new Float64Array(Hh);
    const dz = new Float64Array(Hh), dr = new Float64Array(Hh), dn = new Float64Array(Hh);
    for (let i = 0; i < Hh; i++) {
      dz[i] = dh[i] * (hPrev[i] - n[i]);
      dn[i] = dh[i] * (1 - z[i]);
      dhPrev[i] += dh[i] * z[i];
      const dNraw = dn[i] * (1 - n[i] * n[i]);
      const dUh = dNraw * r[i];
      dr[i] = dNraw * Uh[i];
      const dZraw = dz[i] * z[i] * (1 - z[i]);
      const dRraw = dr[i] * r[i] * (1 - r[i]);
      grad[zOff + Wsz + Usz + i] += dZraw;
      grad[rOff + Wsz + Usz + i] += dRraw;
      grad[nOff + Wsz + Usz + i] += dNraw;
      const wzi = zOff + i * E_IN, wri = rOff + i * E_IN, wni = nOff + i * E_IN;
      const uzi = zOff + Wsz + i * Hh, uri = rOff + Wsz + i * Hh, uni = nOff + Wsz + i * Hh;
      for (let c = 0; c < E_IN; c++) {
        if (!x[c]) continue;
        grad[wzi + c] += dZraw * x[c];
        grad[wri + c] += dRraw * x[c];
        grad[wni + c] += dNraw * x[c];
      }
      for (let c = 0; c < Hh; c++) {
        grad[uzi + c] += dZraw * hPrev[c];
        dhPrev[c] += dZraw * g[uzi + c];
        grad[uri + c] += dRraw * hPrev[c];
        dhPrev[c] += dRraw * g[uri + c];
        grad[uni + c] += dUh * hPrev[c];
        dhPrev[c] += dUh * g[uni + c];
      }
    }
    for (let i = 0; i < Hh; i++) dh[i] = dhPrev[i];
  }
}

export function cloneAccuracy(g, data) {
  if (!data.length) return 0;
  let ok = 0;
  for (const d of data) {
    const { h } = gruForward(g, d.events, d.h0);
    const { t } = torsoOf(g, h, d.glob);
    if (argmaxScores(g, t, d.cands) === d.y) ok += 1;
  }
  return ok / data.length;
}
