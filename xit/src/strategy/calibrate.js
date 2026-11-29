/**
 * Calibrate the opponent response-choice prior.
 *
 * When we later learn that the opponent had two or more legal responses, we
 * score the mix-model's predicted choice against the card they actually
 * played (Brier and log score). If the model is no better than uniform, we
 * shrink the dump-hubs mix toward 0 (uniform). Confidence is capped.
 */
import { parseCardId, validResponseRanks } from "../cards.js";
import { DEFAULT_PRIOR_MIX, responseLikelihood } from "./prior.js";

export { DEFAULT_PRIOR_MIX };

/** Hard cap on how much weight the dump-hubs component may receive. */
export const CALIB_CAP = 0.7;

function predictedDistribution(legalIds, playedId, handIds, mix) {
  const mass = new Map();
  let total = 0;
  for (const id of legalIds) {
    const p = responseLikelihood(id, legalIds, handIds, mix);
    mass.set(id, p);
    total += p;
  }
  if (total <= 0) {
    const u = 1 / legalIds.length;
    return { pPlayed: legalIds.includes(playedId) ? u : 0, uniform: u };
  }
  return {
    pPlayed: (mass.get(playedId) || 0) / total,
    uniform: 1 / legalIds.length,
  };
}

/**
 * Collect revealed opponent responses where we can recover at least two
 * legal options they held at the time (same evidence window as estimateResponseMix).
 */
export function revealedChoiceEvents(obs) {
  const opp = obs.viewer === 0 ? 1 : 0;
  const events = [];
  const revealed = [];
  let knownOpp = new Set();
  for (const ev of obs.history || []) {
    if (ev.type === "respond" && ev.player === opp && ev.cardId) {
      revealed.push({
        cardId: ev.cardId,
        questionCard: ev.questionCard,
        knownThen: new Set(knownOpp),
        stackId: ev.stackId,
      });
      knownOpp.delete(ev.cardId);
    }
    if (ev.type === "guess_card" && ev.stolenCardId) {
      if (ev.player === opp) knownOpp.delete(ev.stolenCardId);
      else knownOpp.add(ev.stolenCardId);
    }
    if (ev.type === "ask" && ev.player === opp && ev.cardId) knownOpp.delete(ev.cardId);
  }
  for (const r of revealed) {
    if (!r.questionCard || !r.cardId) continue;
    const qRank = parseCardId(r.questionCard).rank;
    const valid = validResponseRanks(qRank);
    const heldKnown = [r.cardId];
    for (const id of r.knownThen) {
      if (valid.includes(parseCardId(id).rank) && !heldKnown.includes(id)) heldKnown.push(id);
    }
    if (heldKnown.length < 2) continue;
    events.push({ playedId: r.cardId, legalIds: heldKnown, handIds: heldKnown });
  }
  return events;
}

/**
 * Brier / log score of the mix model on recoverable opponent choices.
 * Brier here is (1 - p_played)^2 for the observed card (one-vs-rest).
 */
export function scorePredictions(obs, mix = DEFAULT_PRIOR_MIX) {
  const events = revealedChoiceEvents(obs);
  let brier = 0;
  let uniformBrier = 0;
  let logScore = 0;
  let uniformLog = 0;
  const eps = 1e-6;
  for (const e of events) {
    const { pPlayed, uniform } = predictedDistribution(e.legalIds, e.playedId, e.handIds, mix);
    brier += (1 - pPlayed) * (1 - pPlayed);
    uniformBrier += (1 - uniform) * (1 - uniform);
    logScore += -Math.log(Math.max(eps, pPlayed));
    uniformLog += -Math.log(Math.max(eps, uniform));
  }
  const n = events.length;
  return {
    n,
    brier: n ? brier / n : 0,
    uniformBrier: n ? uniformBrier / n : 0,
    logScore: n ? logScore / n : 0,
    uniformLog: n ? uniformLog / n : 0,
    events,
  };
}

/**
 * Mix weight to feed inferBelief. Shrinks toward uniform (0) when the
 * dump-hubs model is miscalibrated, and never exceeds `cap`.
 */
export function calibratedMix(obs, base = DEFAULT_PRIOR_MIX, opts = {}) {
  const cap = opts.cap ?? CALIB_CAP;
  const shrinkK = opts.shrinkK ?? 4;
  const scored = scorePredictions(obs, base);
  const clampCap = (x) => Math.max(0, Math.min(cap, x));
  if (scored.n < 1) return clampCap(base);
  // Skill vs uniform: 1 = perfect relative to uniform, ≤0 = no better / worse.
  let skill = 0;
  if (scored.uniformBrier > 1e-9) {
    skill = (scored.uniformBrier - scored.brier) / scored.uniformBrier;
  }
  skill = Math.max(0, Math.min(1, skill));
  // Even with skill, a handful of observations should not pin the mix.
  const strength = scored.n / (scored.n + shrinkK);
  const mix = base * skill * strength;
  return clampCap(mix);
}

