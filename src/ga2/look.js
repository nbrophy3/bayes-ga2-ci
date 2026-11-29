/**
 * Cheap 1–2 ply score on the exact public belief. No rollouts.
 * Uses rank/suit/group remaining-responder counts (symmetries of the rules
 * table) instead of enumerating worlds.
 */
import { parseCardId } from "../cards.js";
import { evFirstGuess, potEntries, potKey } from "../strategy/pot.js";
import { mostProbableTriple, locationProb } from "../strategy/belief.js";
import { remainingResponders, liveTightness } from "../strategy/counts.js";
import { scoreContest, countCorrect } from "../engine.js";
import { unknownIdsFromObs } from "../strategy/belief.js";

function hiddenP(belief, stackId, id) {
  const row = belief.p && belief.p[id];
  return row && row.hidden ? row.hidden[stackId] || 0 : 0;
}

function hypergeomCannot(U, V, handUnknown) {
  // P(no valid card in opp's unknown hand) ≈ C(U-V, h) / C(U, h) when U-V >= h.
  const h = handUnknown;
  if (h <= 0) return V === 0 ? 1 : 0;
  if (V <= 0) return 1;
  if (U - V < h) return 0;
  if (U < h) return 0;
  let p = 1;
  for (let i = 0; i < h; i++) p *= (U - V - i) / (U - i);
  return p < 0 ? 0 : p > 1 ? 1 : p;
}

function entropy2(p) {
  if (p <= 0 || p >= 1) return 0;
  return -p * Math.log2(p) - (1 - p) * Math.log2(1 - p);
}

function evMap(belief) {
  const map = mostProbableTriple(belief);
  const pots = potEntries(belief).slice(0, 80);
  if (!map || !pots.length) return { ev: -1, p3: 0, map };
  return { ...evFirstGuess(belief, map, { pots, maxCands: 8 }), map };
}

export function lookScore(obs, belief, action) {
  if (action.type === "guess_card") {
    const p = hiddenP(belief, action.stackId ?? action.targetId, action.namedCardId);
    const empty = (obs.hand || []).length <= 1 ? 1 : 0;
    return p * 0.9 - (1 - p) * (0.35 + 0.55 * empty);
  }
  if (action.type === "initiate_pot_guess") {
    return evMap(belief).ev;
  }
  if (action.type === "pot_guess") {
    const pots = potEntries(belief).slice(0, 80);
    if (!pots.length) return -1;
    if (obs.phase === "POT_GUESS_SECOND" && obs.firstPotGuess) {
      let ev = 0;
      for (const t of pots) {
        const sc = scoreContest(obs.firstPotGuess, action.cards, t.cards);
        ev += t.p * (sc.winner === "second" ? 1 : sc.winner === "first" ? -1 : 0);
      }
      return ev;
    }
    return evFirstGuess(belief, action.cards, { pots, maxCands: 8 }).ev;
  }
  if (action.type === "ask") {
    const rem = remainingResponders(obs, action.cardId);
    const unknown = unknownIdsFromObs(obs);
    const U = unknown.length;
    const knownOpp = Object.values(obs.cards || {}).filter((c) => c.location === "HAND" && c.owner !== obs.viewer).length;
    const handUnknown = Math.max(0, (obs.opponentHandSize || 0) - knownOpp);
    const pCannot = hypergeomCannot(U, rem.count, handUnknown);
    const info = entropy2(1 - pCannot); // 1-ply information
    // 2-ply: if they cannot answer, pot EV usually rises for ranks in the question group.
    const ev = evMap(belief).ev;
    const lift = pCannot * Math.max(0, 0.35 - ev);
    return info * 0.35 + lift;
  }
  if (action.type === "respond") {
    const n = Math.max(1, liveTightness(obs, action.cardId));
    // Prefer answers that are harder to guess (more live alternatives after this card leaves the hand).
    return -1 / n;
  }
  return 0;
}

export function evOfPot(obs, belief, cards) {
  const pots = potEntries(belief).slice(0, 80);
  if (!pots.length) return { ev: -1, p3: 0, eC: 0 };
  let p3 = 0, eC = 0;
  for (const t of pots) {
    const k = countCorrect(cards, t.cards);
    eC += t.p * k;
    if (k === 3) p3 += t.p;
  }
  const ev =
    obs.phase === "POT_GUESS_SECOND" && obs.firstPotGuess
      ? pots.reduce((s, t) => {
          const sc = scoreContest(obs.firstPotGuess, cards, t.cards);
          return s + t.p * (sc.winner === "second" ? 1 : sc.winner === "first" ? -1 : 0);
        }, 0)
      : evFirstGuess(belief, cards, { pots, maxCands: 8 }).ev;
  return { ev, p3, eC };
}

export { hiddenP, evMap, potKey };
