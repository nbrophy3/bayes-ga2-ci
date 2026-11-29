/**
 * Groups v4: v1 pot policy (timing + honest MAP guess) plus v3 sampled
 * look-ahead on asks, responses, and card guesses only. No deceptive pot
 * candidates. Optional useLookaheadPotVeto lets look-ahead delay a voluntary
 * v1 initiate when waiting clearly scores higher (ablation, off by default).
 * With useLookahead false, v4 is exactly v1.
 */
import { PHASE } from "../engine.js";
import { makeRng, seedToInt } from "../rng.js";
import { DEFAULT_PRIOR_MIX } from "./prior.js";
import { CALIB_CAP } from "./calibrate.js";
import {
  GROUPS_V3_SPEC,
  beliefForV3,
  cheapActionScore,
  sampleWeightedWorlds,
  realizeWorld,
  rollout,
  actionKey,
} from "./v3.js";

export const GROUPS_V4_SPEC = {
  kind: "groups",
  version: 4,
  label: "groups-v4",
  objective: "win",
  // Look-ahead (non-pot) uses counts + calibrated prior when available.
  useLiveCounts: true,
  useCalibration: true,
  useLookahead: true,
  useResponsePrior: true,
  useLookaheadPotVeto: false,
  // v1 pot timing / MAP (must stay aligned with GROUPS_V1_SPEC).
  guessThreshold: 0.72,
  potEvThreshold: 0.35,
  minTurnToPot: 5,
  exactMax: 80_000,
  samples: 2500,
  priorMix: DEFAULT_PRIOR_MIX,
  calibCap: CALIB_CAP,
  lookaheadK: 16,
  pruneN: 8,
  thinkMs: 800,
  rolloutMinTurn: 10,
  rolloutMaxSteps: 80,
};

const NON_POT = new Set(["ask", "respond", "guess_card"]);

export function nonPotCandidates(obs, belief, spec) {
  const legal = (obs.legalActions || []).filter((a) => NON_POT.has(a.type));
  const n = spec.pruneN ?? 8;
  const ranked = legal
    .map((a) => ({ a, s: cheapActionScore(obs, a, belief, spec) }))
    .sort((x, y) => y.s - x.s);
  const out = [];
  const seen = new Set();
  for (const { a } of ranked) {
    const k = actionKey(a);
    if (seen.has(k)) continue;
    seen.add(k);
    out.push(a);
    if (out.length >= n) break;
  }
  return out;
}

/**
 * Score non-pot legal actions by sampled-world rollouts. Returns the best
 * action, or null if look-ahead cannot run (caller should fall back).
 */
export function lookaheadNonPot(obs, rng, spec = GROUPS_V4_SPEC) {
  const t0 =
    typeof performance !== "undefined" && performance.now ? performance.now() : Date.now();
  const thinkMs = spec.thinkMs ?? 800;
  const belief = beliefForV3(obs, rng, { ...GROUPS_V3_SPEC, ...spec });
  if (!belief || !belief.ok) return null;
  const candidates = nonPotCandidates(obs, belief, spec);
  if (!candidates.length) return null;
  if (candidates.length === 1) return candidates[0];

  const worlds = sampleWeightedWorlds(belief, spec.lookaheadK ?? 16, rng);
  const realized = [];
  for (const w of worlds) {
    const st = realizeWorld(obs, w);
    if (st) realized.push(st);
  }
  if (realized.length < 2) return candidates[0];

  const worldSeeds = realized.map((_, i) =>
    seedToInt(rng.int(0xffffffff) ^ Math.imul(i + 1, 0x9e3779b9)),
  );
  const scores = candidates.map((a) => ({ a, sum: 0, n: 0 }));
  for (let ci = 0; ci < scores.length; ci++) {
    for (let wi = 0; wi < realized.length; wi++) {
      const now =
        (typeof performance !== "undefined" && performance.now ? performance.now() : Date.now()) - t0;
      if (now > thinkMs && ci > 0 && scores[0].n > 0) break;
      const wrng = makeRng(worldSeeds[wi]);
      const r = rollout(realized[wi], obs.viewer, wrng, { ...GROUPS_V3_SPEC, ...spec }, scores[ci].a);
      scores[ci].sum += r.value;
      scores[ci].n += 1;
    }
  }
  let best = scores[0];
  for (const s of scores) {
    const ev = s.n ? s.sum / s.n : -Infinity;
    const bestEv = best.n ? best.sum / best.n : -Infinity;
    if (ev > bestEv) best = s;
  }
  if (spec.trace) {
    spec.trace.lookahead = {
      worlds: realized.length,
      candidates: scores.map((s) => ({ key: actionKey(s.a), ev: s.n ? s.sum / s.n : null, n: s.n })),
      picked: best && best.n ? actionKey(best.a) : null,
    };
  }
  return best && best.n ? best.a : candidates[0];
}

/**
 * Cheap veto: if a voluntary v1 initiate is clearly worse than waiting
 * (best ask/response/guess), return true to delay. Uses a short rollout.
 */
export function maybeVetoInitiate(obs, rng, spec = GROUPS_V4_SPEC) {
  const init = { type: "initiate_pot_guess", forced: false };
  const legal = (obs.legalActions || []).filter((a) => a.type === "initiate_pot_guess");
  if (!legal.length) return false;
  const short = {
    ...spec,
    lookaheadK: Math.min(8, spec.lookaheadK ?? 8),
    pruneN: 4,
    thinkMs: Math.min(200, spec.thinkMs ?? 200),
  };
  const t0 =
    typeof performance !== "undefined" && performance.now ? performance.now() : Date.now();
  const belief = beliefForV3(obs, rng, { ...GROUPS_V3_SPEC, ...short });
  if (!belief || !belief.ok) return false;
  const waits = nonPotCandidates(obs, belief, short);
  if (!waits.length) return false;
  const worlds = sampleWeightedWorlds(belief, short.lookaheadK, rng);
  const realized = [];
  for (const w of worlds) {
    const st = realizeWorld(obs, w);
    if (st) realized.push(st);
  }
  if (realized.length < 2) return false;
  const worldSeeds = realized.map((_, i) =>
    seedToInt(rng.int(0xffffffff) ^ Math.imul(i + 1, 0x9e3779b9)),
  );
  const score = (action) => {
    let sum = 0;
    let n = 0;
    for (let wi = 0; wi < realized.length; wi++) {
      const now =
        (typeof performance !== "undefined" && performance.now ? performance.now() : Date.now()) - t0;
      if (now > short.thinkMs && n > 0) break;
      const wrng = makeRng(worldSeeds[wi]);
      const r = rollout(realized[wi], obs.viewer, wrng, { ...GROUPS_V3_SPEC, ...short }, action);
      sum += r.value;
      n += 1;
    }
    return n ? sum / n : -Infinity;
  };
  const evInit = score(init);
  let evWait = -Infinity;
  for (const a of waits.slice(0, 4)) {
    const ev = score(a);
    if (ev > evWait) evWait = ev;
  }
  if (spec.trace) spec.trace.potVeto = { evInit, evWait, delay: evWait > evInit + 0.02 };
  return evWait > evInit + 0.02;
}
