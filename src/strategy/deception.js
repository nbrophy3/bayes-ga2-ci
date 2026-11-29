/**
 * Level-1 deception: what the opponent can infer from our *public*
 * actions about our hand and the pot. Scoring is cheap (no nested
 * exact enumeration): we use remaining-responder counts, a dump/keep-hubs
 * policy they are assumed to attribute to us, and KL / probability
 * error against the truth of our hand.
 *
 * Hidden responses are not seen by them, so their current belief does
 * not depend on which legal card we actually play — until they guess.
 * Playing an unexpected card (a hub, under a dump-hubs model) therefore
 * lowers P(they guess the slot correctly) and leaves their picture of
 * our remaining hand wrong. Asks *are* public, so asking a looser card
 * than our tightest can mislead a "tight-first" model at the cost of a
 * weaker probe.
 */

import { parseCardId, validResponseRanks, allCardIds } from "../cards.js";
import { groupOfRank, isHubRank } from "./groups.js";
import { liveTightness, remainingResponders, seenIds } from "./counts.js";
import { dumpCost, responseLikelihood } from "./prior.js";

function klBernoulli(pTrue, pBel) {
  const e = 1e-9;
  const p = Math.min(1 - e, Math.max(e, pTrue));
  const q = Math.min(1 - e, Math.max(e, pBel));
  return p * Math.log(p / q) + (1 - p) * Math.log((1 - p) / (1 - q));
}

/** Public identities (visible to both players). Our remaining hand is not public. */
export function publicIds(obs) {
  const out = new Set();
  for (const id of Object.keys(obs.cards || {})) {
    const c = obs.cards[id];
    if (c.location === "TABLE_FACE_UP" || c.location === "TABLE_REVEALED") out.add(id);
    // Stolen cards are known even if they sit in a hand.
    if (c.location === "HAND" && c.owner !== obs.viewer && id) {
      // known opp-hand card (stolen into their hand) is public
      out.add(id);
    }
  }
  for (const ev of obs.history || []) {
    if (ev.stolenCardId) out.add(ev.stolenCardId);
    if (ev.type === "ask") out.add(ev.cardId);
  }
  return out;
}

/**
 * Under a dump-hubs policy, the probability they would assign to each
 * legal card being the one we put in a hidden slot, averaging over a
 * simple "we hold a subset of the unseen valid cards" model: any
 * non-empty subset of remaining-plus-our-valid cards that includes at
 * least one legal card, weighted uniformly by size is too heavy, so we
 * use a cheaper approximation — softmax over legal *identities they
 * still consider possible in our hand or already in the slot*, i.e. the
 * unseen valid cards plus the valid cards actually in our hand (which
 * they do not know are in our hand, but they do consider those
 * identities possible). That's just: possible = unseen-by-them valid
 * identities, with policy costs evaluated as if we held all of them
 * (an over-complete hand). To correct, policy costs use only copies
 * among the possible set.
 */
export function theirSlotDistribution(obs, questionCard, mix = 0.55) {
  const qRank = parseCardId(questionCard).rank;
  const valid = validResponseRanks(qRank);
  const pub = publicIds(obs);
  const possible = allCardIds().filter((id) => valid.includes(parseCardId(id).rank) && !pub.has(id));
  // Our true legal cards (for comparison, not given to "them").
  const ourLegal = (obs.hand || []).filter((id) => valid.includes(parseCardId(id).rank));
  const dist = {};
  let z = 0;
  for (const id of possible) {
    const p = responseLikelihood(id, possible, possible, mix);
    dist[id] = p;
    z += p;
  }
  if (z > 0) for (const id of Object.keys(dist)) dist[id] /= z;
  return { dist, possible, ourLegal, valid };
}

export function keepCost(cardId, hand) {
  return dumpCost(cardId, hand);
}

/**
 * Score a legal response. Higher is better.
 *   value-to-keep (negative cost) + λ * (how wrong their slot guess is
 *   if we play this card) + a small remaining-hand KL on "do we still
 *   hold a hub in this group".
 */
export function scoreResponse(obs, cardId, opts = {}) {
  const lambda = opts.lambda ?? 0.35;
  const mix = opts.mix ?? 0.55;
  const q = obs.pendingQuestion ? obs.pendingQuestion.questionCard : opts.questionCard;
  const hand = obs.hand || [];
  const keep = -keepCost(cardId, hand);
  let deceive = 0;
  let handKl = 0;
  if (q) {
    const { dist } = theirSlotDistribution(obs, q, mix);
    const pThem = dist[cardId] || 0;
    // Lower P_them(true card) is more misleading / harder to guess.
    deceive = 1 - pThem;
    const group = groupOfRank(parseCardId(cardId).rank);
    if (group && group.hub) {
      const truthKeepsHub =
        hand.some((id) => parseCardId(id).rank === group.hub && id !== cardId) ? 1 : 0;
      // Under dump-hubs they think we kept the hub if we had one and spent a spoke.
      // Approximate P_them(we still have the hub) ≈ 1 - P_them(slot is a hub)
      // after a response, plus the chance the hub was never in our hand.
      let pSlotHub = 0;
      for (const [id, p] of Object.entries(dist)) {
        if (parseCardId(id).rank === group.hub) pSlotHub += p;
      }
      // Crude: if they expect a spoke in the slot, they think we kept a hub.
      const pThemKeepsHub = 0.5 * (1 - pSlotHub) + 0.25;
      handKl = klBernoulli(truthKeepsHub, pThemKeepsHub);
    }
  }
  const cover = remainingResponders(obs, cardId).count; // more cover after we spend this? already excludes our hand
  const score = keep + lambda * deceive + 0.15 * lambda * handKl + 0.05 * Math.min(cover, 4);
  return { score, keep, deceive, handKl, cover };
}

/**
 * Score a legal ask. Higher is better (we will negate if the caller
 * sorts as a cost). Probe value from live tightness, keep-value, and
 * optional deception against a tight-first model of us.
 */
export function scoreAsk(obs, cardId, opts = {}) {
  const lambda = opts.lambda ?? 0.35;
  const useLive = opts.useLiveCounts !== false;
  const useDec = opts.useDeception !== false;
  const rank = parseCardId(cardId).rank;
  const live = liveTightness(obs, cardId);
  const staticT = (validResponseRanks(rank) || []).length;
  const tight = useLive ? live : staticT;
  const group = groupOfRank(rank);
  const hand = obs.hand || [];
  const heldInGroup = group
    ? hand.filter((id) => group.ranks.includes(parseCardId(id).rank)).length
    : 0;
  const holdsWhole = group && heldInGroup === group.size;
  const hub = isHubRank(rank);

  // Lower tightness is a better probe. remaining 0 = they cannot answer.
  let probe = -10 * tight;
  if (holdsWhole || tight === 0) probe -= 50;
  if (hub) probe -= 8;
  if (group && group.type === "self1" && live === 1) probe += 6;
  if (group && group.type === "clique2" && live <= 2 && !holdsWhole) probe += 3;

  const keep = hub ? -2.5 : 0;

  // Tight-first leak: they assume we ask a minimum-live-tightness card.
  // If we have a strictly tighter ask and we skip it, they infer we do
  // not hold that tighter rank — which is false, so we mislead.
  let deceive = 0;
  if (useDec) {
    const asks = (obs.hand || []).slice();
    let bestLive = Infinity;
    for (const id of asks) {
      const t = liveTightness(obs, id);
      const g = groupOfRank(parseCardId(id).rank);
      const whole = g && asks.filter((x) => g.ranks.includes(parseCardId(x).rank)).length === g.size;
      if (whole) continue;
      if (t < bestLive) bestLive = t;
    }
    if (live > bestLive && bestLive < Infinity) {
      // Misleading, but only "safe" if this ask is not much weaker.
      const gap = live - bestLive;
      deceive = Math.max(0, 1.2 - 0.35 * gap);
    }
  }
  const score = probe + keep + (useDec ? lambda * 2 * deceive : 0);
  return { score, probe, keep, deceive, live, tight };
}

/**
 * EV of a deliberate wrong card-guess that names a card in our hand
 * (always incorrect → random steal, but the true face-down is revealed).
 * Positive only when the reveal is worth more than the expected steal
 * and the name has some misleading value (they may treat the named card
 * as "not in our hand").
 */
export function bluffGuessEv(obs, belief, stack, namedCardId, opts = {}) {
  const hand = obs.hand || [];
  if (!hand.includes(namedCardId)) return { ev: -1, reason: "not-in-hand" };
  if (hand.length <= 2) return { ev: -1.2, reason: "hand-too-small" };
  const pSlot = [];
  let ent = 0;
  if (belief && belief.p) {
    for (const id of allCardIds()) {
      const p = (belief.p[id] && belief.p[id].hidden[stack.id]) || 0;
      if (p > 0) pSlot.push(p);
    }
    const z = pSlot.reduce((a, b) => a + b, 0);
    if (z > 0) {
      for (const p of pSlot) {
        const q = p / z;
        if (q > 0) ent -= q * Math.log(q);
      }
    }
  }
  // High entropy (or a flat slot) means a reveal is more valuable.
  const revealValue = Math.min(0.35, 0.08 * ent);
  // Expected steal cost: lose a random card, including hubs.
  const hubs = hand.filter((id) => isHubRank(parseCardId(id).rank)).length;
  const stealCost = 0.22 + 0.12 * (hubs / hand.length) + (hand.length <= 4 ? 0.15 : 0);
  // Mislead: they may place the named card in the pot.
  const mislead = 0.04;
  const ev = revealValue + mislead - stealCost;
  return { ev, revealValue, stealCost, ent };
}

export function bestBluff(obs, belief, stack, opts = {}) {
  let best = null;
  let bestEv = 0; // strictly positive required
  for (const id of obs.hand || []) {
    const r = bluffGuessEv(obs, belief, stack, id, opts);
    if (r.ev > bestEv) {
      bestEv = r.ev;
      best = { namedCardId: id, ...r };
    }
  }
  return best;
}

