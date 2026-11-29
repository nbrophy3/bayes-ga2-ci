/**
 * Observation-only event encoding for the GRU. Hidden identities (opponent
 * hand, unrevealed pot, hidden responses) are never written into the vector.
 */
import { parseCardId, validResponseRanks } from "../cards.js";
import { groupOfRank, tightnessOfRank, isHubRank, GROUPS } from "../strategy/groups.js";

export const E_IN = 56;
export const TYPE_INDEX = {
  deal: 0,
  ask: 1,
  cannot_respond: 2,
  respond: 3,
  guess_card: 4,
  initiate_pot_guess: 5,
  pot_guess: 6,
  await_second_pot_guess: 7,
  pot_revealed: 8,
  game_over: 9,
};
const GROUP_INDEX = Object.fromEntries(GROUPS.map((g, i) => [g.id, i]));

export function knownId(obs, id) {
  if (!id) return false;
  if (obs.cards && obs.cards[id]) return true;
  if ((obs.hand || []).includes(id)) return true;
  if ((obs.firstPotGuess || []).includes(id)) return true;
  return false;
}

/** 9 slots: present, 6 group, 2 suit. Unknown / hidden => all zeros. */
export function cardSlots(id, known) {
  const s = new Float64Array(9);
  if (!id || !known) return s;
  const { rank, suit } = parseCardId(id);
  const g = groupOfRank(rank);
  s[0] = 1;
  if (g) s[1 + (GROUP_INDEX[g.id] ?? 0)] = 1;
  s[7] = suit === "S" ? 1 : 0;
  s[8] = suit === "C" ? 1 : 0;
  return s;
}

export function encodeEvent(ev, obs) {
  const x = new Float64Array(E_IN);
  const ti = TYPE_INDEX[ev.type];
  if (ti != null) x[ti] = 1;
  const viewer = obs.viewer;
  if (ev.player === viewer) x[10] = 1;
  else if (ev.player != null) x[11] = 1;
  if (ev.player === obs.firstPlayer) x[12] = 1;
  if (ev.turnNumber) x[13] = ev.turnNumber / 20;
  const put = (off, id, ok) => {
    const s = cardSlots(id, ok);
    x.set(s, off);
  };
  if (ev.type === "ask") {
    put(14, ev.cardId, knownId(obs, ev.cardId));
    x[41] = Math.min(ev.validResponseCount ?? 0, 6) / 6;
  } else if (ev.type === "respond") {
    const visible = ev.hidden ? false : knownId(obs, ev.cardId) && ev.cardId != null;
    put(14, ev.cardId, visible);
    x[42] = ev.hidden ? 1 : 0;
  } else if (ev.type === "cannot_respond") {
    put(14, ev.questionCard, knownId(obs, ev.questionCard));
  } else if (ev.type === "guess_card") {
    put(14, ev.namedCardId, true);
    put(23, ev.actualCardId, knownId(obs, ev.actualCardId));
    put(32, ev.stolenCardId, knownId(obs, ev.stolenCardId));
    x[43] = ev.correct ? 1 : 0;
    x[44] = ev.correct ? 0 : 1;
  } else if (ev.type === "pot_guess" || ev.type === "await_second_pot_guess") {
    const cards = ev.cards || ev.heardGuess || [];
    put(14, cards[0], knownId(obs, cards[0]) || (ev.player === viewer));
    put(23, cards[1], knownId(obs, cards[1]) || (ev.player === viewer));
    put(32, cards[2], knownId(obs, cards[2]) || (ev.player === viewer));
    x[45] = ev.role === "first" ? 1 : 0;
    x[46] = ev.role === "second" ? 1 : 0;
  } else if (ev.type === "pot_revealed") {
    const pot = ev.pot || [];
    put(14, pot[0], true);
    put(23, pot[1], true);
    put(32, pot[2], true);
  } else if (ev.type === "initiate_pot_guess") {
    x[47] = ev.forced ? 1 : 0;
    if (ev.turnNumber) x[13] = ev.turnNumber / 20;
  }
  // Count-reveal: only if the observation itself exposes it (second guesser / after reveal).
  if (obs.firstPotCorrect != null) {
    x[48] = 1;
    x[49] = obs.firstPotCorrect / 3;
  }
  return x;
}

export function encodeHistory(obs) {
  return (obs.history || []).map((ev) => encodeEvent(ev, obs));
}

export function cardFeat(id) {
  if (!id) return { group: 0, tight: 0, hub: 0, suitS: 0 };
  const { rank, suit } = parseCardId(id);
  const g = groupOfRank(rank);
  return {
    group: g ? GROUP_INDEX[g.id] / 5 : 0,
    tight: tightnessOfRank(rank) / 3,
    hub: isHubRank(rank) ? 1 : 0,
    suitS: suit === "S" ? 1 : 0,
    rank,
    groupId: g ? g.id : null,
  };
}

export function validNamed(questionCard, id) {
  return validResponseRanks(parseCardId(questionCard).rank).includes(parseCardId(id).rank);
}

export { GROUP_INDEX, tightnessOfRank, isHubRank, GROUPS };
