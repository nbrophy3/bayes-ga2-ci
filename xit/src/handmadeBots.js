/**
 * Handmade training-style bots (rusher, slow, bluffer).
 * Specs and bluffer logic match src/ga2/players.js without importing ga2/.
 */
import { observe, PHASE } from "./engine.js";
import { parseCardId, validResponseRanks } from "./cards.js";
import { chooseAction as groupsChooseAction, v1Choose, GROUPS_V1_SPEC } from "./strategy/groupsBot.js";

export const RUSHER_SPEC = {
  ...GROUPS_V1_SPEC,
  potEvThreshold: 0.05,
  minTurnToPot: 2,
  label: "rusher",
};

export const SLOW_SPEC = {
  ...GROUPS_V1_SPEC,
  potEvThreshold: 0.7,
  minTurnToPot: 12,
  guessThreshold: 0.9,
  label: "slow",
};

export function blufferChooseAction(state, player, rng) {
  const obs = observe(state, player);
  if (obs.phase === PHASE.PLAYER_TURN && (obs.hand || []).length > 2 && rng() < 0.35) {
    for (const s of obs.stacks || []) {
      if (!s.response || !s.response.eligibleGuess) continue;
      const valid = validResponseRanks(parseCardId(s.questionCard).rank);
      const own = obs.hand.filter((id) => valid.includes(parseCardId(id).rank));
      if (own.length) return { type: "guess_card", stackId: s.id, namedCardId: own[rng.int(own.length)] };
    }
  }
  return groupsChooseAction(state, player, rng, GROUPS_V1_SPEC);
}

export function rusherChooseAction(state, player, rng) {
  return v1Choose(observe(state, player), rng, RUSHER_SPEC);
}

export function slowChooseAction(state, player, rng) {
  return v1Choose(observe(state, player), rng, SLOW_SPEC);
}
