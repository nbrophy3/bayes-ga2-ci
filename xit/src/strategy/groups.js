/**
 * BAYES response-group structure and deck-relabeling isomorphisms.
 *
 * The 26-card deck splits into six response groups. Questions and answers
 * never cross groups, so a permutation that preserves each group's internal
 * response graph (and is a permutation of the whole deck) is a symmetry of
 * the rules: a relabeled deal + action sequence is another legal game with
 * the same outcome.
 */

import { allCardIds, cardId, isValidResponseRank, parseCardId, RANKS, RESPONSE_RANKS, SUITS } from "../cards.js";
import { applyAction, createGame, PHASE } from "../engine.js";

export const GROUP_TYPE = {
  HUB3: "hub3",     // hub answers all three ranks; the other two answer only hub + self
  CLIQUE2: "clique2", // every rank answers every rank in the group
  SELF1: "self1",   // a single rank, answers only itself
};

export const GROUPS = [
  { id: "A9J", type: GROUP_TYPE.HUB3, ranks: ["A", "9", "J"], hub: "A", size: 6 },
  { id: "28Q", type: GROUP_TYPE.HUB3, ranks: ["2", "8", "Q"], hub: "2", size: 6 },
  { id: "37K", type: GROUP_TYPE.HUB3, ranks: ["3", "7", "K"], hub: "3", size: 6 },
  { id: "46", type: GROUP_TYPE.CLIQUE2, ranks: ["4", "6"], hub: null, size: 4 },
  { id: "5", type: GROUP_TYPE.SELF1, ranks: ["5"], hub: null, size: 2 },
  { id: "10", type: GROUP_TYPE.SELF1, ranks: ["10"], hub: null, size: 2 },
];

const GROUP_BY_RANK = {};
for (const g of GROUPS) {
  for (const r of g.ranks) GROUP_BY_RANK[r] = g;
}

export function groupOfRank(rank) {
  return GROUP_BY_RANK[rank] ?? null;
}

export function groupOfCard(id) {
  return groupOfRank(parseCardId(id).rank);
}

export function isHubRank(rank) {
  const g = GROUP_BY_RANK[rank];
  return Boolean(g && g.hub === rank);
}

export function spokesOf(group) {
  if (!group || group.type !== GROUP_TYPE.HUB3) return [];
  return group.ranks.filter((r) => r !== group.hub);
}

/** Tightness: number of valid response ranks for a question of this rank. */
export function tightnessOfRank(rank) {
  return (RESPONSE_RANKS[rank] || []).length;
}

/**
 * Build a complete card-id permutation from rank and/or suit maps.
 * Missing keys are treated as identity. Throws if the result is not a
 * permutation of the 26-card deck.
 */
export function cardMapFromRankSuit(rankMap = {}, suitMap = {}) {
  const map = {};
  for (const id of allCardIds()) {
    const { rank, suit } = parseCardId(id);
    const r = rankMap[rank] ?? rank;
    const s = suitMap[suit] ?? suit;
    if (!RANKS.includes(r) || !SUITS.includes(s)) {
      throw new Error(`map sends ${id} to invalid card ${r}${s}`);
    }
    map[id] = cardId(r, s);
  }
  assertPermutation(map);
  return map;
}

export function swapSuitsMap() {
  return cardMapFromRankSuit({}, { S: "C", C: "S" });
}

export function swapRanksMap(a, b) {
  if (a === b) return cardMapFromRankSuit({});
  return cardMapFromRankSuit({ [a]: b, [b]: a });
}

/**
 * Relabel one group onto another of the same type.
 * For hub3, `spokePerm` is a 2-element array of the source spokes, mapped
 * onto the destination spokes in that order (default: listed order).
 * The two groups are swapped (a permutation of the deck).
 */
export function swapGroupsMap(srcId, dstId, spokePerm = null) {
  if (srcId === dstId) {
    const g = GROUPS.find((x) => x.id === srcId);
    if (!g) throw new Error(`unknown group ${srcId}`);
    if (g.type === GROUP_TYPE.HUB3 && spokePerm) {
      const srcSpokes = spokesOf(g);
      const dstSpokes = spokePerm;
      if (dstSpokes.length !== 2 || new Set(dstSpokes).size !== 2) {
        throw new Error("spokePerm must be a permutation of the two spokes");
      }
      if (!srcSpokes.every((s) => dstSpokes.includes(s))) {
        throw new Error("spokePerm must use this group's spokes");
      }
      const rm = { [srcSpokes[0]]: dstSpokes[0], [srcSpokes[1]]: dstSpokes[1] };
      return cardMapFromRankSuit(rm);
    }
    return cardMapFromRankSuit({});
  }
  const src = GROUPS.find((g) => g.id === srcId);
  const dst = GROUPS.find((g) => g.id === dstId);
  if (!src || !dst) throw new Error(`unknown group ${srcId} or ${dstId}`);
  if (src.type !== dst.type) throw new Error(`${srcId} and ${dstId} have different types`);
  const rm = {};
  if (src.type === GROUP_TYPE.HUB3) {
    rm[src.hub] = dst.hub;
    rm[dst.hub] = src.hub;
    const sSp = spokesOf(src);
    const dSp = spokesOf(dst);
    const srcOrder = spokePerm ?? sSp;
    if (srcOrder.length !== 2 || new Set(srcOrder).size !== 2 || !srcOrder.every((s) => sSp.includes(s))) {
      throw new Error("spokePerm must be a permutation of the source spokes");
    }
    rm[srcOrder[0]] = dSp[0];
    rm[srcOrder[1]] = dSp[1];
    rm[dSp[0]] = srcOrder[0];
    rm[dSp[1]] = srcOrder[1];
  } else {
    // clique2 / self1: zip ranks in listed order, swap.
    for (let i = 0; i < src.ranks.length; i++) {
      rm[src.ranks[i]] = dst.ranks[i];
      rm[dst.ranks[i]] = src.ranks[i];
    }
  }
  return cardMapFromRankSuit(rm);
}

export function composeCardMaps(...maps) {
  const ids = allCardIds();
  const out = {};
  for (const id of ids) {
    let x = id;
    for (const m of maps) x = m[x];
    out[id] = x;
  }
  assertPermutation(out);
  return out;
}

export function invertCardMap(map) {
  const inv = {};
  for (const [a, b] of Object.entries(map)) inv[b] = a;
  assertPermutation(inv);
  return inv;
}

export function applyCardMap(id, map) {
  const out = map[id];
  if (!out) throw new Error(`card map missing ${id}`);
  return out;
}

function assertPermutation(map) {
  const ids = allCardIds();
  const vals = ids.map((id) => map[id]);
  if (vals.some((v) => v == null) || new Set(vals).size !== ids.length) {
    throw new Error("card map is not a permutation of the deck");
  }
}

/**
 * Named candidate isomorphisms from the study notes, plus a few
 * within-group symmetries and one deliberate non-symmetry for tests.
 */
export function listedIsomorphisms() {
  return [
    { name: "suit swap S↔C", map: swapSuitsMap(), expected: true },
    { name: "A9J ↔ 28Q (hub-aligned, listed spokes)", map: swapGroupsMap("A9J", "28Q"), expected: true },
    { name: "A9J ↔ 28Q (hub-aligned, spokes swapped)", map: swapGroupsMap("A9J", "28Q", ["J", "9"]), expected: true },
    { name: "A9J ↔ 37K (hub-aligned, listed spokes)", map: swapGroupsMap("A9J", "37K"), expected: true },
    { name: "28Q ↔ 37K (hub-aligned, listed spokes)", map: swapGroupsMap("28Q", "37K"), expected: true },
    { name: "non-hub swap 9↔J", map: swapRanksMap("9", "J"), expected: true },
    { name: "non-hub swap 8↔Q", map: swapRanksMap("8", "Q"), expected: true },
    { name: "non-hub swap 7↔K", map: swapRanksMap("7", "K"), expected: true },
    { name: "clique swap 4↔6", map: swapRanksMap("4", "6"), expected: true },
    { name: "self-only 5↔10", map: swapRanksMap("5", "10"), expected: true },
    { name: "5↔10 then suit swap", map: composeCardMaps(swapRanksMap("5", "10"), swapSuitsMap()), expected: true },
    // Claimed not to be a symmetry: hub of A9J swapped with a spoke of 28Q.
    { name: "NON-SYM hub A↔ spoke 8", map: swapRanksMap("A", "8"), expected: false },
    { name: "NON-SYM hub A↔ spoke 9 (same group)", map: swapRanksMap("A", "9"), expected: false },
    { name: "NON-SYM 5↔4 (different types)", map: swapRanksMap("5", "4"), expected: false },
  ];
}

/**
 * A rank/suit card map is a response-table symmetry iff for every question
 * and response rank, legality is preserved under the induced rank map.
 */
export function responseTablePreserved(cardMap) {
  const rm = inducedRankMap(cardMap);
  if (!rm) return { ok: false, reason: "card map is not uniform on ranks" };
  const failures = [];
  for (const q of RANKS) {
    for (const r of RANKS) {
      const before = isValidResponseRank(q, r);
      const after = isValidResponseRank(rm[q], rm[r]);
      if (before !== after) failures.push(`${q}→${r} (${before}) vs ${rm[q]}→${rm[r]} (${after})`);
    }
  }
  return { ok: failures.length === 0, failures, rankMap: rm };
}

/** Induced rank map if every suit of a rank is sent to the same target rank. */
export function inducedRankMap(cardMap) {
  const rm = {};
  for (const id of allCardIds()) {
    const from = parseCardId(id);
    const to = parseCardId(cardMap[id]);
    if (rm[from.rank] && rm[from.rank] !== to.rank) return null;
    rm[from.rank] = to.rank;
  }
  return rm;
}

export function mapDeal(deal, cardMap) {
  return {
    pot: deal.pot.map((id) => applyCardMap(id, cardMap)),
    hands: [
      deal.hands[0].map((id) => applyCardMap(id, cardMap)),
      deal.hands[1].map((id) => applyCardMap(id, cardMap)),
    ],
  };
}

export function mapAction(action, cardMap) {
  const a = { ...action };
  if (a.cardId) a.cardId = applyCardMap(a.cardId, cardMap);
  if (a.namedCardId) a.namedCardId = applyCardMap(a.namedCardId, cardMap);
  if (a.stolenCardId) a.stolenCardId = applyCardMap(a.stolenCardId, cardMap);
  if (Array.isArray(a.cards)) a.cards = a.cards.map((id) => applyCardMap(id, cardMap));
  return a;
}

/** Pull a deterministic action list (including steal overrides) from history. */
export function actionsFromHistory(history) {
  const actions = [];
  for (const ev of history) {
    if (ev.type === "ask") actions.push({ type: "ask", cardId: ev.cardId });
    else if (ev.type === "respond") actions.push({ type: "respond", cardId: ev.cardId });
    else if (ev.type === "guess_card") {
      const a = { type: "guess_card", stackId: ev.stackId, namedCardId: ev.namedCardId };
      if (ev.stolenCardId) a.stolenCardId = ev.stolenCardId;
      actions.push(a);
    } else if (ev.type === "initiate_pot_guess") {
      // Forced initiations are logged by the engine when a hand empties;
      // beginPotGuess has already run as part of the previous action, so
      // replaying them as explicit actions is illegal. Voluntary initiations
      // (forced === false) are real player actions and must be kept.
      if (!ev.forced) actions.push({ type: "initiate_pot_guess", forced: false });
    } else if (ev.type === "pot_guess") {
      actions.push({ type: "pot_guess", cards: ev.cards.slice() });
    }
  }
  return actions;
}

export function dealFromState(state) {
  // Reconstruct the initial deal from current pot (unchanged) and the cards
  // that started in each hand. At game end this is still valid: pot never
  // moves; hands can be recovered from ownership + history. Prefer using a
  // deal snapshot taken at create time. This helper assumes `state._deal` or
  // falls back to pot + a reconstruction that is only correct at deal time.
  if (state._initialDeal) {
    return {
      pot: state._initialDeal.pot.slice(),
      hands: [state._initialDeal.hands[0].slice(), state._initialDeal.hands[1].slice()],
    };
  }
  return {
    pot: state.pot.slice(),
    hands: [state.hands[0].slice(), state.hands[1].slice()],
  };
}

/**
 * Replay `actions` on `deal`, and again after applying `cardMap` to the deal
 * and every action. Returns a comparison of legality and outcome.
 */
export function replayMappedGame(deal, actions, cardMap, opts = {}) {
  const mappedDeal = mapDeal(deal, cardMap);
  const mappedActions = actions.map((a) => mapAction(a, cardMap));
  let original;
  let mapped;
  try {
    original = playRecorded(deal, actions, opts);
  } catch (err) {
    return { ok: false, reason: `original replay failed: ${err.message}` };
  }
  let mappedError = null;
  try {
    mapped = playRecorded(mappedDeal, mappedActions, opts);
  } catch (err) {
    mappedError = err.message;
  }
  if (mappedError) {
    return {
      ok: false,
      reason: `mapped replay failed: ${mappedError}`,
      original,
      mapped: null,
      sameOutcome: false,
    };
  }
  const oWin = original.result?.winner ?? null;
  const mWin = mapped.result?.winner ?? null;
  const oScores = original.result?.scores ?? null;
  const mScores = mapped.result?.scores ?? null;
  const sameWinner = oWin === mWin;
  const sameScores = JSON.stringify(oScores) === JSON.stringify(mScores);
  const samePhase = original.phase === mapped.phase;
  const sameSteps = original.history.length === mapped.history.length;
  const mappedPot = mapped.pot.slice().sort().join(",");
  const expectedPot = deal.pot.map((id) => applyCardMap(id, cardMap)).slice().sort().join(",");
  const potOk = mappedPot === expectedPot;
  const ok = sameWinner && sameScores && samePhase && sameSteps && potOk && original.phase === PHASE.GAME_OVER;
  return {
    ok,
    sameOutcome: sameWinner && sameScores,
    sameWinner,
    sameScores,
    samePhase,
    sameSteps,
    potOk,
    originalResult: original.result,
    mappedResult: mapped.result,
    reason: ok
      ? null
      : [
          sameWinner ? null : `winner ${oWin} vs ${mWin}`,
          sameScores ? null : `scores ${JSON.stringify(oScores)} vs ${JSON.stringify(mScores)}`,
          samePhase ? null : `phase ${original.phase} vs ${mapped.phase}`,
          sameSteps ? null : `steps ${original.history.length} vs ${mapped.history.length}`,
          potOk ? null : `pot ${mappedPot} vs expected ${expectedPot}`,
        ]
          .filter(Boolean)
          .join("; "),
    original,
    mapped,
  };
}

export function playRecorded(deal, actions, opts = {}) {
  let g = createGame({ deal, seed: opts.seed ?? 1, gameId: opts.gameId ?? "mapped" });
  for (const action of actions) {
    g = applyAction(g, action, { check: opts.check !== false });
  }
  return g;
}

/**
 * Snapshot the initial deal from a just-created (or any) state. Only correct
 * if called immediately after createGame, or if you pass the deal in.
 */
export function snapshotDeal(state) {
  return {
    pot: state.pot.slice(),
    hands: [state.hands[0].slice(), state.hands[1].slice()],
  };
}
