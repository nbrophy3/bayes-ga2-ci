/**
 * Simulation-only match rules (points, perfect, house-loss caps, first-move
 * rules). Default engine/app play is unchanged: callers opt in.
 *
 * Points: first to 10. A winning pot guess with 2 right = 2 pts, 3 right = 3
 * pts. A 1-card win = 0 pts and the winner keeps first move. If 30 games
 * pass with nobody at 10, everyone loses (a house win). A perfect 3/3 first
 * guess still ends that game immediately (default engine) but is only 3
 * points, not an auto-win of the match.
 *
 * Perfect:
 * - Standard single-game rules (no count reveal).
 * - A game (and the entire match) is only won by guessing all 3 pot cards
 *   correctly; first player to 3/3 wins the match immediately.
 * - Non-3/3 games have no winner. If BOTH players score 0 correct, that game
 *   counts as a loss for both players (bothLoseGames++); if only one scores 0
 *   and the other scores 1 or 2, it is simply a no-win game.
 * - Next game's first player after a non-3/3 game: the player with more pot
 *   cards correct plays first next game; ties (0-0, 1-1, 2-2) go to whoever
 *   guessed the pot first.
 * - Maximum 10 games per match. If nobody gets 3/3 within 10 games, the house
 *   wins (house = true, winner = null) and both players lose the match.
 */
import { applyAction, createGame, observe, PHASE } from "./engine.js";
import { makeRng, seedToInt } from "./rng.js";

export const REGION = {
  WINLOSS: "winloss",
  WINLOSS_REVEAL: "winloss-reveal",
  POINTS: "points",
  POINTS_REVEAL: "points-reveal", // retired; retained for legacy config/archive reads
  PERFECT: "perfect",
};
export const REGIONS = [REGION.WINLOSS, REGION.POINTS, REGION.PERFECT];
export const RETIRED_REGIONS = [REGION.WINLOSS_REVEAL, REGION.POINTS_REVEAL];
/** If a clone inject file still names a retired region, send it here. */
export const REGION_REDIRECT = {
  [REGION.WINLOSS_REVEAL]: REGION.WINLOSS,
  [REGION.POINTS_REVEAL]: REGION.PERFECT,
};

/** Map retired region names onto live ones and drop the rest. Dedupes. */
export function activeRegionsFrom(specRegions) {
  const raw = Array.isArray(specRegions) && specRegions.length ? specRegions : REGIONS;
  const out = [];
  for (const r of raw) {
    const mapped = REGIONS.includes(r) ? r : REGION_REDIRECT[r];
    if (mapped && REGIONS.includes(mapped) && !out.includes(mapped)) out.push(mapped);
  }
  return out;
}

export function regionConfig(region) {
  const points = region === REGION.POINTS || region === REGION.POINTS_REVEAL;
  const perfect = region === REGION.PERFECT;
  const countReveal = region === REGION.WINLOSS_REVEAL || region === REGION.POINTS_REVEAL;
  return {
    region,
    points,
    perfect,
    match: points || perfect,
    countReveal,
    target: points ? 10 : 1,
    maxGames: points ? 30 : perfect ? 10 : 1,
  };
}

/**
 * Training-only scale for a finished series / eval batch. Does not change
 * official game or match winners.
 *
 *   win = +1
 *   loss (or house / unpenalized both-lose) = 0
 *   both players scored 0 pot cards, and bothZeroPenalty is set = that value
 *
 * Applied only when the run config says so. Default: -1 in every
 * single-game region (winloss, and winloss-reveal if that region is ever
 * revived). Match regions (points, perfect) are never penalized.
 */
export const DEFAULT_SINGLE_GAME_BOTH_ZERO_PENALTY = -1;
/** @deprecated use DEFAULT_SINGLE_GAME_BOTH_ZERO_PENALTY */
export const DEFAULT_WINLOSS_BOTH_ZERO_PENALTY = DEFAULT_SINGLE_GAME_BOTH_ZERO_PENALTY;

export function applyRunConfig(st) {
  st.config = st.config || {};
  if (st.config.singleGameBothZeroPenalty === undefined) {
    st.config.singleGameBothZeroPenalty =
      st.config.winlossBothZeroPenalty !== undefined
        ? st.config.winlossBothZeroPenalty
        : DEFAULT_SINGLE_GAME_BOTH_ZERO_PENALTY;
    st.config.singleGameBothZeroPenaltySetAt = {
      gen: st.gen ?? 0,
      at: new Date().toLocaleString("en-US", { timeZone: "America/Los_Angeles" }) + " PT",
    };
  }
  // Keep the older key in sync so existing resumes keep the same value.
  if (st.config.winlossBothZeroPenalty === undefined) {
    st.config.winlossBothZeroPenalty = st.config.singleGameBothZeroPenalty;
  }
  return st.config;
}

/** Training penalty for a 0-0 pot in this region, or 0 if none (matches). */
export function bothZeroPenaltyFor(region, config) {
  if (regionConfig(region).match) return 0;
  if (config && config.singleGameBothZeroPenalty !== undefined) return config.singleGameBothZeroPenalty;
  if (config && config.winlossBothZeroPenalty !== undefined) return config.winlossBothZeroPenalty;
  return DEFAULT_SINGLE_GAME_BOTH_ZERO_PENALTY;
}

/** Both players named 0 pot cards (both actually guessed). */
export function isBothZeroScores(scores) {
  return Array.isArray(scores) && scores[0] === 0 && scores[1] === 0;
}

/**
 * True when a single-game series ended 0-0. Match series (points/perfect)
 * are never treated as a both-zero training event even if one game was 0-0.
 */
export function seriesIsBothZero(result) {
  if (!result) return false;
  if (result.points || result.perfect || result.matchScores) return false;
  if ((result.games || 1) !== 1) return false;
  if (result.game && isBothZeroScores(result.game.scores)) return true;
  if (isBothZeroScores(result.lastScores)) return true;
  const gs = result.gameStats;
  if (Array.isArray(gs) && gs.length === 1 && isBothZeroScores(gs[0].scores)) return true;
  return false;
}

/**
 * Training payoff for player 0 on one series. Official winner is unchanged.
 */
export function trainingPayoff(result, opts = {}) {
  const region = opts.region || result?.region;
  const isMatch = region ? regionConfig(region).match : Boolean(result && (result.points || result.perfect || result.matchScores));
  const penalty = isMatch ? 0 : opts.bothZeroPenalty;
  if (penalty != null && penalty !== 0 && seriesIsBothZero(result)) return penalty;
  return result && result.winner === 0 ? 1 : 0;
}

/**
 * Mean training fitness over an eval batch (evalBot output).
 * Official validation win rate remains wins/n.
 */
export function trainingFitness(evalOut, opts = {}) {
  const n = evalOut && evalOut.n ? evalOut.n : 0;
  if (!n) return 0;
  const penalty = opts.bothZeroPenalty ?? 0;
  const z = evalOut.bothZero || 0;
  return (evalOut.wins + penalty * z) / n;
}

export function pointsForWin(cardsCorrect) {
  if (cardsCorrect >= 2) return cardsCorrect;
  return 0;
}

/**
 * Next game's first player in a points match. A 1-card winner keeps first move;
 * otherwise first move rotates (including after a 0-0 both-lose).
 */
export function nextFirstPlayer(first, winner, winnerCorrect) {
  if (winner != null && winnerCorrect === 1) return winner;
  return first === 0 ? 1 : 0;
}

/**
 * Next game's first player in a perfect match after a non-3/3 game.
 * Since non-3/3 games have no winner, the player with more pot cards correct
 * plays first next game; ties (0-0, 1-1, 2-2) go to whoever guessed first.
 */
export function nextPerfectFirstPlayer(first, result) {
  const gf = result.potGuesserFirst ?? first;
  const gs = result.potGuesserSecond ?? (gf === 0 ? 1 : 0);
  const fc = result.firstCorrect ?? (result.scores ? result.scores[gf] : null);
  const sc = result.secondCorrect ?? (result.scores ? result.scores[gs] : null);
  if (fc == null && sc == null) return first === 0 ? 1 : 0;
  if (sc == null || fc >= sc) return gf;
  return gs;
}

/** Apply one finished game to a match state (points or perfect). Pure; used by tests and runner. */
export function applyGameToMatch(match, result) {
  const mode = match.mode || "points";
  const next = {
    mode,
    scores: match.scores.slice(),
    first: match.first,
    games: (match.games || 0) + 1,
    firstKept: match.firstKept || 0,
    bothLoseGames: match.bothLoseGames || 0,
    gameResults: (match.gameResults || []).concat([result]),
    house: false,
    winner: null,
    done: false,
    target: match.target ?? (mode === "perfect" ? 1 : 10),
    maxGames: match.maxGames ?? (mode === "perfect" ? 10 : 30),
  };
  if (mode === "perfect") {
    const gf = result.potGuesserFirst ?? match.first;
    const gs = result.potGuesserSecond ?? (gf === 0 ? 1 : 0);
    const fc = result.firstCorrect ?? (result.scores ? result.scores[gf] : null);
    const sc = result.secondCorrect ?? (result.scores ? result.scores[gs] : null);
    let perfectWinner = null;
    if (fc === 3) perfectWinner = gf;
    else if (sc === 3) perfectWinner = gs;
    else if (result.scores && (result.scores[0] === 3 || result.scores[1] === 3)) {
      perfectWinner = result.scores[0] === 3 ? 0 : 1;
    }
    if (perfectWinner != null) {
      next.scores[perfectWinner] = 1;
      next.winner = perfectWinner;
      next.done = true;
      return next;
    }
    // Only a 0-0 game (both players score 0) counts as a loss for both players.
    if (fc === 0 && sc === 0) next.bothLoseGames += 1;
    next.first = nextPerfectFirstPlayer(match.first, result);
    if (next.first === match.first) next.firstKept += 1;
    if (next.games >= next.maxGames) {
      next.done = true;
      next.house = true;
      next.winner = null;
    }
    return next;
  }
  const w = result.winner;
  const wCorrect = w == null || !result.scores ? 0 : result.scores[w] ?? 0;
  if (w != null) {
    const pts = pointsForWin(wCorrect);
    next.scores[w] += pts;
    if (wCorrect === 1) next.firstKept += 1;
  }
  next.first = nextFirstPlayer(match.first, w, wCorrect);
  const target = next.target;
  const maxGames = next.maxGames;
  if (next.scores[0] >= target || next.scores[1] >= target) {
    next.done = true;
    next.winner = next.scores[0] > next.scores[1] ? 0 : next.scores[1] > next.scores[0] ? 1 : null;
  } else if (next.games >= maxGames) {
    next.done = true;
    next.house = true;
    next.winner = null;
  }
  return next;
}

export function newMatch(opts = {}) {
  const mode = opts.mode || (opts.perfect ? "perfect" : "points");
  return {
    mode,
    scores: [0, 0],
    first: opts.firstPlayer ?? 0,
    games: 0,
    firstKept: 0,
    bothLoseGames: 0,
    gameResults: [],
    house: false,
    winner: null,
    done: false,
    target: opts.target ?? (mode === "perfect" ? 1 : 10),
    maxGames: opts.maxGames ?? (mode === "perfect" ? 10 : 30),
  };
}

function childSeed(seed, k) {
  return (seedToInt(seed) ^ Math.imul(k, 0x9e3779b9)) >>> 0;
}

/**
 * Play one engine game. choosers: (state, player, rng) => action.
 * opts: { firstPlayer, countReveal, maxSteps, check, onDecision, keepState }
 */
export function playGame(seed, choose0, choose1, opts = {}) {
  let g = createGame({
    seed,
    firstPlayer: opts.firstPlayer ?? 0,
    countReveal: Boolean(opts.countReveal),
  });
  const rngs = [makeRng(childSeed(seed, 11)), makeRng(childSeed(seed, 22))];
  const choosers = [choose0, choose1];
  let firstPotTurn = null;
  let firstCorrect = null;
  let secondCorrect = null;
  const maxSteps = opts.maxSteps ?? 200;
  for (let i = 0; i < maxSteps && g.phase !== PHASE.GAME_OVER; i++) {
    const p = g.currentPlayer;
    const action = choosers[p](g, p, rngs[p]);
    if (opts.onDecision) opts.onDecision(g, p, action, observe(g, p));
    if (firstPotTurn == null && action.type === "initiate_pot_guess") firstPotTurn = g.turnNumber;
    g = applyAction(g, action, { check: opts.check === true });
  }
  const res = g.result || {};
  if (res.scores) {
    if (res.firstPlayer != null) firstCorrect = res.scores[res.firstPlayer];
    if (res.secondPlayer != null) secondCorrect = res.scores[res.secondPlayer];
  }
  return {
    winner: g.phase === PHASE.GAME_OVER ? res.winner ?? null : null,
    turns: g.turnNumber,
    scores: res.scores || [null, null],
    firstPotTurn,
    firstCorrect,
    secondCorrect,
    immediate: Boolean(res.immediate),
    firstPlayer: g.firstPlayer,
    potGuesserFirst: res.firstPlayer,
    potGuesserSecond: res.secondPlayer ?? null,
    state: opts.keepState ? g : null,
  };
}

/**
 * Play a series under a region: one game (win/loss), a points match, or a perfect match.
 * startingFirst is who starts game 1 of the series.
 */
export function playSeries(seed, choose0, choose1, region, opts = {}) {
  const cfg = regionConfig(region);
  const startingFirst = opts.startingFirst ?? 0;
  if (!cfg.match) {
    const g = playGame(seed, choose0, choose1, { ...opts, firstPlayer: startingFirst, countReveal: cfg.countReveal });
    return {
      region,
      points: false,
      perfect: false,
      winner: g.winner,
      house: false,
      games: 1,
      matchScores: null,
      firstKept: 0,
      bothLoseGames: 0,
      startingFirst,
      game: g,
      gamesList: [g],
    };
  }
  let match = newMatch({
    mode: cfg.perfect ? "perfect" : "points",
    firstPlayer: startingFirst,
    target: cfg.target,
    maxGames: cfg.maxGames,
  });
  const gamesList = [];
  for (let i = 0; i < cfg.maxGames && !match.done; i++) {
    const g = playGame(childSeed(seed, 0x1000 + i), choose0, choose1, {
      ...opts,
      firstPlayer: match.first,
      countReveal: cfg.countReveal,
    });
    gamesList.push(g);
    match = applyGameToMatch(match, g);
  }
  return {
    region,
    points: cfg.points,
    perfect: cfg.perfect,
    winner: match.winner,
    house: match.house,
    games: match.games,
    matchScores: match.scores.slice(),
    firstKept: match.firstKept,
    bothLoseGames: match.bothLoseGames,
    startingFirst,
    game: gamesList[gamesList.length - 1],
    gamesList,
  };
}
