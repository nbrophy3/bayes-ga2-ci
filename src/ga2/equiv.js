/**
 * Suit- and symmetry-normalized action keys, plus ask/respond suit
 * canonicalization. Does not change engine rules: these are comparison
 * and post-choice helpers only.
 */
import { parseCardId, SUITS } from "../cards.js";
import { legalActions as legalActionsOf } from "../engine.js";
import { GROUP_TYPE, groupOfRank, isHubRank } from "../strategy/groups.js";

const SUIT_ORDER = Object.fromEntries(SUITS.map((s, i) => [s, i]));

export function rankToken(id) {
  return parseCardId(id).rank;
}

/**
 * Suit-insensitive role class: group + hub/spoke (or the whole group for
 * clique2 / self1, whose ranks are interchangeable under listed isomorphisms).
 * 7S and KS share a class; 7S and 3S do not (spoke vs hub).
 */
export function roleClass(id) {
  const { rank } = parseCardId(id);
  const g = groupOfRank(rank);
  if (!g) return rank;
  // Type-level class: A/2/3 are all hubs, 7/K/9/J/8/Q all spokes, 4/6 clique, 5/10 self.
  // This is only for the optional coarse metric; it is not a claim that two
  // such cards are interchangeable in an already-labeled position.
  if (g.type === GROUP_TYPE.HUB3) return `${g.type}:${isHubRank(rank) ? "hub" : "spoke"}`;
  return g.type;
}

function tokensOf(ids, tokenFn) {
  return (ids || []).map(tokenFn).slice().sort();
}

function potClassKey(cards, tokenFn) {
  return tokensOf(cards, tokenFn).join(",");
}

/** Exact action identity (same as features.actionKey, kept local to avoid cycles). */
export function actionRawKey(a) {
  if (!a) return "";
  if (a.type === "ask" || a.type === "respond") return `${a.type}:${a.cardId}`;
  if (a.type === "guess_card") return `g:${a.stackId ?? a.targetId}:${a.namedCardId}`;
  if (a.type === "initiate_pot_guess") return "init";
  if (a.type === "pot_guess") return `pot:${(a.cards || []).slice().sort().join(",")}`;
  return a.type;
}

function actionMappedKey(a, tokenFn) {
  if (!a) return "";
  if (a.type === "ask" || a.type === "respond") return `${a.type}:${tokenFn(a.cardId)}`;
  if (a.type === "guess_card") return `g:${a.stackId ?? a.targetId}:${tokenFn(a.namedCardId)}`;
  if (a.type === "initiate_pot_guess") return "init";
  if (a.type === "pot_guess") return `pot:${potClassKey(a.cards, tokenFn)}`;
  return a.type;
}

/** Suit-insensitive: 7S and 7C count as the same; pot guesses are rank multisets. */
export function actionRankKey(a) {
  return actionMappedKey(a, rankToken);
}

/** Full listed symmetry class (group role); still suit-insensitive. */
export function actionRoleKey(a) {
  return actionMappedKey(a, roleClass);
}

/**
 * Other legal ask/respond cards of the same rank and type (the other suit).
 * Naming a hidden card (guess_card / pot_guess) is not treated as equivalent:
 * the pot is scored by exact card id.
 */
export function suitEquivalents(action, legalActions) {
  if (!action || (action.type !== "ask" && action.type !== "respond")) return [];
  const rank = parseCardId(action.cardId).rank;
  return (legalActions || []).filter(
    (a) => a.type === action.type && a.cardId !== action.cardId && parseCardId(a.cardId).rank === rank,
  );
}

export function hasSuitChoice(action, legalActions) {
  return suitEquivalents(action, legalActions).length > 0;
}

export function canonicalCardId(ids) {
  const list = (ids || []).filter(Boolean);
  if (!list.length) return null;
  return list.slice().sort((a, b) => {
    const pa = parseCardId(a), pb = parseCardId(b);
    if (pa.rank !== pb.rank) return pa.rank < pb.rank ? -1 : 1;
    return (SUIT_ORDER[pa.suit] ?? 9) - (SUIT_ORDER[pb.suit] ?? 9);
  })[0];
}

/** Rewrite an ask/respond to the canonical suit among currently legal equivalents. */
export function canonicalizeAction(action, legalActions) {
  if (!action || (action.type !== "ask" && action.type !== "respond")) return action;
  const alts = suitEquivalents(action, legalActions);
  if (!alts.length) return action;
  const pick = canonicalCardId([action.cardId, ...alts.map((a) => a.cardId)]);
  if (pick === action.cardId) return action;
  return { ...action, cardId: pick };
}

/** Rewrite an ask/respond by picking uniformly among legal same-rank suits. */
export function randomizeSuitAction(action, legalActions, rng) {
  if (!action || (action.type !== "ask" && action.type !== "respond")) return action;
  const alts = suitEquivalents(action, legalActions);
  if (!alts.length) return action;
  const ids = [action.cardId, ...alts.map((a) => a.cardId)];
  return { ...action, cardId: ids[Math.floor(rng() * ids.length)] };
}

/**
 * Wrap a chooser so ask/respond suit ties are resolved after the policy picks.
 * mode: "natural" | "canonical" | "random"
 */
export function withSuitPolicy(chooser, mode, rng) {
  if (!mode || mode === "natural") return chooser;
  return (state, player, r) => {
    const action = chooser(state, player, r);
    const legal = legalActionsOf(state);
    if (mode === "canonical") return canonicalizeAction(action, legal);
    if (mode === "random") return randomizeSuitAction(action, legal, rng);
    return action;
  };
}

export function clusterByThreshold(ids, agree, threshold, minN = 0, counts = null) {
  const parent = new Map(ids.map((id) => [id, id]));
  const find = (x) => {
    while (parent.get(x) !== x) {
      parent.set(x, parent.get(parent.get(x)));
      x = parent.get(x);
    }
    return x;
  };
  const union = (a, b) => {
    const pa = find(a), pb = find(b);
    if (pa !== pb) parent.set(pa, pb);
  };
  for (let i = 0; i < ids.length; i++) {
    for (let j = i + 1; j < ids.length; j++) {
      const a = ids[i], b = ids[j];
      const n = counts ? (counts[a]?.[b] ?? counts[b]?.[a] ?? 0) : minN;
      if (n < minN) continue;
      const p = agree[a]?.[b] ?? agree[b]?.[a];
      if (p != null && p >= threshold) union(a, b);
    }
  }
  const groups = new Map();
  for (const id of ids) {
    const r = find(id);
    if (!groups.has(r)) groups.set(r, []);
    groups.get(r).push(id);
  }
  return [...groups.values()].filter((g) => g.length >= 2).sort((a, b) => b.length - a.length);
}

export { SUIT_ORDER };
