/**
 * Opponent response-choice prior: a mixture of uniform and a
 * "keep hubs / dump duplicates" policy, optionally updated from
 * revealed opponent responses.
 */

import { parseCardId, validResponseRanks } from "../cards.js";
import { groupOfRank, isHubRank, tightnessOfRank } from "./groups.js";

export const DEFAULT_PRIOR_MIX = 0.55; // weight on the dump/keep-hubs policy
const MIX_LO = 0.15;
const MIX_HI = 0.85;

/**
 * Cost of spending `cardId` as a response from `handIds`. Lower = more
 * likely under the dump policy (spend non-hubs and duplicates first).
 */
export function dumpCost(cardId, handIds) {
  const hand = handIds || [];
  const rank = parseCardId(cardId).rank;
  const group = groupOfRank(rank);
  const copiesRank = hand.filter((id) => parseCardId(id).rank === rank).length;
  const copiesGroup = group
    ? hand.filter((id) => group.ranks.includes(parseCardId(id).rank)).length
    : copiesRank;
  let cost = 0;
  if (isHubRank(rank)) cost += 5;
  if (copiesGroup === 1) cost += 4;
  if (copiesRank === 1) cost += 1;
  cost -= copiesRank;
  cost -= tightnessOfRank(rank) * 0.1;
  return cost;
}

/**
 * P(play cardId | legalIds, hand, mix). mix is the weight on the dump
 * policy; 1-mix is uniform among legal cards.
 */
export function responseLikelihood(cardId, legalIds, handIds, mix = DEFAULT_PRIOR_MIX) {
  if (!legalIds.length) return 0;
  if (!legalIds.includes(cardId)) return 0;
  const uniform = 1 / legalIds.length;
  if (mix <= 0) return uniform;
  const weights = legalIds.map((id) => Math.exp(-dumpCost(id, handIds)));
  const sum = weights.reduce((a, b) => a + b, 0);
  const idx = legalIds.indexOf(cardId);
  const policy = sum > 0 ? weights[idx] / sum : uniform;
  if (mix >= 1) return policy;
  return (1 - mix) * uniform + mix * policy;
}

export function clampMix(x) {
  return Math.max(MIX_LO, Math.min(MIX_HI, x));
}

/**
 * Stateless estimate of the dump-policy mix from revealed opponent play.
 * Only updates when we later learn that the opponent had more than one
 * legal option at the time (via a later steal, ask, or revealed card).
 */
export function estimateResponseMix(obs, base = DEFAULT_PRIOR_MIX) {
  const opp = obs.viewer === 0 ? 1 : 0;
  let dumpEvidence = 0;
  let n = 0;

  // Reconstruct a timeline of known opp-hand cards, and collect revealed
  // responses (including cards flipped by a later guess).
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
    if (ev.type === "guess_card" && ev.actualCardId && ev.correct === false) {
      // A hidden response was just revealed; if it was the opponent's and
      // we did not already have cardId on the respond event, record it.
      const already = revealed.find((r) => r.stackId === ev.stackId && r.cardId);
      if (!already) {
        const stack = (obs.stacks || []).find((s) => s.id === ev.stackId);
        const q = stack ? stack.questionCard : ev.questionCard;
        const ownerIsOpp = stack && stack.response && stack.response.owner === opp;
        // guess_card.player is the guesser; the revealed card was played by the other seat if it's their response.
        if (ownerIsOpp || (!stack && ev.actualCardId)) {
          revealed.push({
            cardId: ev.actualCardId,
            questionCard: q,
            knownThen: new Set(), // filled poorly; skip if no question
            stackId: ev.stackId,
            late: true,
          });
        }
      }
    }
    if (ev.type === "guess_card" && ev.stolenCardId) {
      if (ev.player === opp) knownOpp.delete(ev.stolenCardId);
      else knownOpp.add(ev.stolenCardId);
    }
    if (ev.type === "ask" && ev.player === opp) knownOpp.delete(ev.cardId);
  }

  for (const r of revealed) {
    if (!r.questionCard || !r.cardId || r.late) continue;
    const qRank = parseCardId(r.questionCard).rank;
    const valid = validResponseRanks(qRank);
    // Cards we *now* know were in their hand at the time, plus the card they played.
    const heldKnown = [r.cardId];
    for (const id of r.knownThen) {
      if (valid.includes(parseCardId(id).rank) && !heldKnown.includes(id)) heldKnown.push(id);
    }
    // Also: cards they later played or that were stolen from them, of a valid rank,
    // if they were already in hand (they weren't received after). We only have
    // knownThen for cards that were already identified at the time (usually steals).
    if (heldKnown.length < 2) continue;
    const pDump = responseLikelihood(r.cardId, heldKnown, heldKnown, 1);
    dumpEvidence += pDump;
    n += 1;
  }

  if (!n) return clampMix(base);
  const observed = dumpEvidence / n;
  // Shrink toward the base; a handful of observations should not pin mix to 0/1.
  const strength = n / (n + 4);
  return clampMix(base * (1 - strength) + observed * strength);
}

/**
 * Weight of a hidden-slot assignment under the response-choice prior.
 * `thenHand` must include the card that was played into the slot.
 */
export function slotAssignmentWeight(cardId, thenHand, validRanks, mix) {
  const legal = thenHand.filter((id) => validRanks.includes(parseCardId(id).rank));
  return responseLikelihood(cardId, legal, thenHand, mix);
}

/**
 * Opponent's unknown+known hand at the moment they played `stackId`,
 * given a current assignment of hidden slots and current unknown hand.
 */
export function oppHandAtHidden(ctx, slots, handUnknown, stackId) {
  const slot = (ctx.hiddenSlots || []).find((s) => s.stackId === stackId);
  const then = [];
  for (const id of handUnknown) then.push(id);
  if (slot) {
    for (const sid of slot.atOrLaterSlotIds || [stackId, ...(slot.laterSlotIds || [])]) {
      const id = slots[sid];
      if (id && !then.includes(id)) then.push(id);
    }
  } else if (slots[stackId] && !then.includes(slots[stackId])) {
    then.push(slots[stackId]);
  }
  for (const id of (slot && slot.knownHand) || ctx.knownOppNow || []) {
    if (!then.includes(id)) then.push(id);
  }
  return then;
}

/**
 * Prior weight of a full hidden-slot assignment. 1 when there are no
 * hidden slots or mix is unused.
 */
export function assignmentPriorWeight(ctx, slots, handUnknown, mix) {
  if (!mix || !(ctx.hiddenSlots || []).length) return 1;
  let w = 1;
  for (const slot of ctx.hiddenSlots) {
    const card = slots[slot.stackId];
    if (!card) continue;
    const thenHand = oppHandAtHidden(ctx, slots, handUnknown, slot.stackId);
    w *= Math.max(slotAssignmentWeight(card, thenHand, slot.validRanks, mix), 1e-15);
  }
  return w;
}
