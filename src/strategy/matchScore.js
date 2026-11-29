/**
 * Two-game match scoring.
 *
 * Official / match-margin objective
 * ---------------------------------
 * A match is two games with seats swapped. Each bot's official game score is
 * the number of pot cards they correctly named. An immediate 3/3 by the first
 * guesser awards 3 to that player and 0 to the second (they never guess).
 * The match objective is (own correct − opponent correct) *summed over the
 * two games* — equivalently, compare the two-game totals. Higher total wins;
 * equal totals are a drawn match.
 *
 * House scoring (third mode)
 * --------------------------
 * Players count together against the house. Across the two games there are
 * six pot cards. Combined correct is how many of those six were named
 * correctly by at least one player (equivalently, 6 minus the number missed
 * by both). If combined correct >= 3 the players beat the house; otherwise
 * the house wins and both players lose.
 *
 * Separately, the player with more official correct cards wins the match
 * (equal totals draw). The two verdicts are reported side by side. Bots
 * still optimize the official match margin unless a variant is tested.
 *
 * Spite / kingmaker
 * -----------------
 * After game 1, a strictly trailing player might deliberately guess badly
 * in game 2 to try to keep combined correct below 3, denying the leader a
 * match win (both then lose to the house). Rankings for the trailer:
 *   (a) naive: match win > match loss to rival = both lose to house
 *       utilities: win=1, draw=0.5, loss=0, house=0
 *   (b) ranked: match win > match loss to rival > both lose to house
 *       (house loss is worst for both)
 *       utilities: win=2, draw=1, loss=0, house=-1
 * Timing note: the first pot guess forces the other player to guess
 * immediately, so the only timing choice is when to initiate the first guess.
 */
import { countCorrect } from "../engine.js";

export const HOUSE_COMBINED_THRESHOLD = 3;
export const POT_CARDS_PER_MATCH = 6;

export function officialGameScores(state) {
  const scores = (state.result && state.result.scores) || [0, 0];
  return [scores[0] ?? 0, scores[1] ?? 0];
}

/**
 * Pot cards missed by both players. `secondCards` may be null when the first
 * guesser hit 3/3 and the second never guessed — then only the first guess
 * can cover pot cards (so a 3/3 yields house 0).
 */
export function housePoints(firstCards, secondCards, pot) {
  if (!pot || !pot.length) return 0;
  const named = new Set();
  for (const id of firstCards || []) {
    if (pot.includes(id)) named.add(id);
  }
  for (const id of secondCards || []) {
    if (pot.includes(id)) named.add(id);
  }
  let h = 0;
  for (const id of pot) if (!named.has(id)) h += 1;
  return h;
}

export function housePointsFromState(state) {
  const first = state.firstPotGuess && state.firstPotGuess.cards;
  const second = state.secondPotGuess && state.secondPotGuess.cards;
  return housePoints(first, second, state.pot);
}

/** Unique pot cards named correctly by at least one player. */
export function combinedUnique(firstCards, secondCards, pot) {
  if (!pot || !pot.length) return 0;
  return pot.length - housePoints(firstCards, secondCards, pot);
}

export function combinedUniqueFromState(state) {
  return combinedUnique(
    state.firstPotGuess && state.firstPotGuess.cards,
    state.secondPotGuess && state.secondPotGuess.cards,
    state.pot,
  );
}

export function playersBeatHouse(combinedCorrect, threshold = HOUSE_COMBINED_THRESHOLD) {
  return combinedCorrect >= threshold;
}

/**
 * Per-game leftover-card margin, used only by the experimental house-objective
 * bot: own − max(opp, house). The reported house rule is the combined-correct
 * threshold, not this unique-max margin.
 */
export function houseMargin(own, opp, house) {
  return own - Math.max(opp, house);
}

export function houseValueFromState(state, viewer) {
  const scores = officialGameScores(state);
  const other = viewer === 0 ? 1 : 0;
  const h = housePointsFromState(state);
  return houseMargin(scores[viewer], scores[other], h);
}

/**
 * Score one realized first-guess + reply against a pot under leftover-card
 * house margin. Immediate 3/3: own=3, opp=0, house=0.
 */
export function houseScoreTriple(ours, reply, pot) {
  const k = countCorrect(ours, pot);
  if (k === 3) return { own: 3, opp: 0, house: 0, margin: 3 };
  const m = countCorrect(reply || [], pot);
  const h = housePoints(ours, reply, pot);
  return { own: k, opp: m, house: h, margin: houseMargin(k, m, h) };
}

/**
 * Utilities for one player given official two-game totals and combined unique
 * correct across the match. See file header for the two rankings.
 */
export function matchUtilities(own, opp, combinedCorrect) {
  const houseWins = !playersBeatHouse(combinedCorrect);
  const win = own > opp;
  const draw = own === opp;
  const naive = houseWins ? 0 : win ? 1 : draw ? 0.5 : 0;
  const ranked = houseWins ? -1 : win ? 2 : draw ? 1 : 0;
  return { houseWins, win, draw, naive, ranked };
}

/**
 * Two-game official (match-margin) and house outcomes.
 * `g1` is A as P0, `g2` is B as P0 (seats swapped).
 */
export function scoreMatch(g1, g2) {
  const off1 = officialGameScores(g1);
  const off2 = officialGameScores(g2);
  const officialA = off1[0] + off2[1];
  const officialB = off1[1] + off2[0];
  const officialWinner = officialA > officialB ? "A" : officialB > officialA ? "B" : "draw";
  const officialMarginA = officialA - officialB;

  const h1 = housePointsFromState(g1);
  const h2 = housePointsFromState(g2);
  const house = h1 + h2;
  const pot1 = (g1.pot && g1.pot.length) || 3;
  const pot2 = (g2.pot && g2.pot.length) || 3;
  const combined1 = pot1 - h1;
  const combined2 = pot2 - h2;
  const combinedCorrect = combined1 + combined2;
  const houseWins = !playersBeatHouse(combinedCorrect);
  const houseWinner = houseWins ? "house" : "players";

  return {
    officialA,
    officialB,
    officialWinner,
    officialMarginA,
    houseA: officialA,
    houseB: officialB,
    house,
    house1: h1,
    house2: h2,
    combined1,
    combined2,
    combinedCorrect,
    houseWins,
    houseWinner,
  };
}

/** Rescore a stored match row that has official totals and missed-by-both `house`. */
export function rescoreHouseFromTotals(officialA, officialB, houseMissed, potCards = POT_CARDS_PER_MATCH) {
  const combinedCorrect = potCards - (houseMissed || 0);
  const houseWins = !playersBeatHouse(combinedCorrect);
  const officialWinner = officialA > officialB ? "A" : officialB > officialA ? "B" : "draw";
  return {
    officialA,
    officialB,
    officialWinner,
    officialMarginA: officialA - officialB,
    combinedCorrect,
    house: houseMissed || 0,
    houseWins,
    houseWinner: houseWins ? "house" : "players",
  };
}

/** Legacy helper: unique highest of three totals (no longer the house rule). */
export function uniqueMaxWinner(a, b, house) {
  if (a > b && a > house) return "A";
  if (b > a && b > house) return "B";
  if (house > a && house > b) return "house";
  return "draw";
}
