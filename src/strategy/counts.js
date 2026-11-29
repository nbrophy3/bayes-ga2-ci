/**
 * Live remaining-responder counts. For a question rank, the official
 * response set is fixed, but the number of still-possible responder
 * identities shrinks as cards are seen. Used for ask selection and as
 * a cheap feature of the belief state.
 */

import { allCardIds, parseCardId, validResponseRanks, RANKS } from "../cards.js";

function isCardId(x) {
  return typeof x === "string" && /[SC]$/.test(x);
}

/** Card identities the viewer already knows (hand, face-up, revealed, stolen, own face-down). */
export function seenIds(obs) {
  return new Set(Object.keys(obs.cards || {}));
}

/**
 * Remaining possible responder identities for a question rank (or card id),
 * from the viewer's information. Seen cards are removed; cards still in
 * the viewer's hand are seen, so they do not count as "possible for the
 * opponent / pot / a hidden slot".
 */
export function remainingResponders(obs, questionRankOrCard) {
  const qRank = isCardId(questionRankOrCard) ? parseCardId(questionRankOrCard).rank : questionRankOrCard;
  const ranks = validResponseRanks(qRank);
  const seen = seenIds(obs);
  const ids = [];
  const inHand = [];
  const hand = new Set(obs.hand || []);
  for (const id of allCardIds()) {
    if (!ranks.includes(parseCardId(id).rank)) continue;
    if (hand.has(id)) inHand.push(id);
    if (!seen.has(id)) ids.push(id);
  }
  return { questionRank: qRank, ranks, ids, count: ids.length, inHand };
}

/** Live tightness: how many unseen identities could still answer this card. */
export function liveTightness(obs, cardId) {
  return remainingResponders(obs, cardId).count;
}

/** Map every rank to its current remaining-responder count. */
export function remainingByRank(obs) {
  const out = {};
  for (const r of RANKS) out[r] = remainingResponders(obs, r).count;
  return out;
}

/**
 * Official (static) tightness — number of valid response *ranks*, not
 * identities. Kept so v1 ask scoring can ignore live shrinking.
 */
export { remainingResponders as remainingRespondersFor };
