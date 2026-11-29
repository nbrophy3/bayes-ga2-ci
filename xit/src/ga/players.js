/**
 * Player descriptors -> (state, player, rng) choosers, plus a game loop that
 * records per-player behavior stats for fingerprints.
 *
 * Descriptors: { type: "net", genome } | { type: "v1"|"v2"|"v3"|"v4"|"hard"|
 *   "rusher"|"slow"|"bluffer"|"random" } | { type: "mix", members, weights }
 */
import { applyAction, createGame, observe, PHASE } from "../engine.js";
import { makeRng, seedToInt } from "../rng.js";
import { chooseAction as chooseExisting, DIFFICULTY } from "../ai.js";
import {
  chooseAction as chooseGroups,
  v1Choose,
  GROUPS_V1_SPEC,
  GROUPS_V2_SPEC,
  GROUPS_V3_SPEC,
  GROUPS_V4_SPEC,
} from "../strategy/groupsBot.js";
import { deceptivePotCandidates } from "../strategy/v3.js";
import { validResponseRanks, parseCardId } from "../cards.js";
import { candidates, featuresForAction, actionKey, beliefOf } from "./features.js";
import { genesOf, pick } from "./net.js";

const RUSHER = { ...GROUPS_V1_SPEC, potEvThreshold: 0.05, minTurnToPot: 2, label: "rusher" };
const SLOW = { ...GROUPS_V1_SPEC, potEvThreshold: 0.7, minTurnToPot: 12, guessThreshold: 0.9, label: "slow" };

function blufferChoose(obs, rng) {
  if (obs.phase === PHASE.PLAYER_TURN && (obs.hand || []).length > 2 && rng() < 0.35) {
    for (const s of obs.stacks || []) {
      if (!s.response || !s.response.eligibleGuess) continue;
      const valid = validResponseRanks(parseCardId(s.questionCard).rank);
      const own = obs.hand.filter((id) => valid.includes(parseCardId(id).rank));
      if (own.length) return { type: "guess_card", stackId: s.id, namedCardId: own[rng.int(own.length)] };
    }
  }
  if (obs.phase === PHASE.POT_GUESS_FIRST && rng() < 0.5) {
    const belief = beliefOf(obs, rng);
    const dec = deceptivePotCandidates(obs, belief, { topN: 4 }).filter((c) => c.kind !== "map");
    if (dec.length) return { type: "pot_guess", cards: dec[rng.int(dec.length)].cards };
  }
  return v1Choose(obs, rng, GROUPS_V1_SPEC);
}

/** A net-policy chooser. `trace` (optional) collects behavior stats. */
export function netChooser(genome, trace = null) {
  const genes = genesOf(genome);
  return (state, player, rng) => {
    const obs = observe(state, player);
    const { forced, cands, ctx } = candidates(obs, rng, genes);
    if (forced) return forced;
    if (!cands.length) return v1Choose(obs, rng, GROUPS_V1_SPEC);
    const i = cands.length === 1 ? 0 : pick(genome, cands.map((c) => c.x), rng);
    const c = cands[i];
    if (trace) record(trace, obs, c, ctx);
    return c.action;
  };
}

function record(trace, obs, c, ctx) {
  const k = c.kind;
  trace.decisions = (trace.decisions || 0) + 1;
  if (c.action.type === "guess_card") {
    trace.cardGuesses = (trace.cardGuesses || 0) + 1;
    if (k === "card-bluff") trace.cardBluffs = (trace.cardBluffs || 0) + 1;
    if (k === "card-risky") trace.riskyGuesses = (trace.riskyGuesses || 0) + 1;
  } else if (c.action.type === "initiate_pot_guess") {
    trace.potInits = (trace.potInits || 0) + 1;
    trace.potInitTurnSum = (trace.potInitTurnSum || 0) + (obs.turnNumber || 0);
    trace.potInitConfSum = (trace.potInitConfSum || 0) + (ctx ? ctx.pMap : 0);
  } else if (c.action.type === "pot_guess" && obs.phase === PHASE.POT_GUESS_FIRST) {
    trace.firstPots = (trace.firstPots || 0) + 1;
    if (k === "pot-split") trace.potSplits = (trace.potSplits || 0) + 1;
    if (k === "pot-hand-bait") trace.potBaits = (trace.potBaits || 0) + 1;
    if (k === "pot-bluff") trace.potBluffs = (trace.potBluffs || 0) + 1;
  } else if (c.action.type === "pot_guess") {
    trace.secondPots = (trace.secondPots || 0) + 1;
    if (k === "pot-copy") trace.copies = (trace.copies || 0) + 1;
  } else if (c.action.type === "respond") {
    trace.responds = (trace.responds || 0) + 1;
    if (k === "respond-alt") trace.altResponds = (trace.altResponds || 0) + 1;
  }
}

/** Chooser for a descriptor. For "mix", gameSeed picks the member. */
export function chooserFor(desc, gameSeed = 0, trace = null) {
  switch (desc.type) {
    case "net":
      return netChooser(desc.genome, trace);
    case "v1":
      return (s, p, r) => chooseGroups(s, p, r, GROUPS_V1_SPEC);
    case "v2":
      return (s, p, r) => chooseGroups(s, p, r, GROUPS_V2_SPEC);
    case "v3":
      return (s, p, r) => chooseGroups(s, p, r, GROUPS_V3_SPEC);
    case "v4":
      return (s, p, r) => chooseGroups(s, p, r, GROUPS_V4_SPEC);
    case "hard":
      return (s, p, r) => chooseExisting(s, p, r, DIFFICULTY.hard);
    case "random":
      return (s, p, r) => chooseExisting(s, p, r, DIFFICULTY.random);
    case "rusher":
      return (s, p, r) => v1Choose(observe(s, p), r, RUSHER);
    case "slow":
      return (s, p, r) => v1Choose(observe(s, p), r, SLOW);
    case "bluffer":
      return (s, p, r) => blufferChoose(observe(s, p), r);
    case "mix": {
      const r = makeRng(seedToInt(gameSeed) ^ 0x5bd1e995);
      let u = r() * desc.weights.reduce((a, b) => a + b, 0);
      let i = 0;
      for (; i < desc.members.length - 1; i++) {
        u -= desc.weights[i];
        if (u <= 0) break;
      }
      return chooserFor(desc.members[i], gameSeed, trace);
    }
    default:
      throw new Error(`unknown player type ${desc.type}`);
  }
}

function childSeed(seed, k) {
  return (seedToInt(seed) ^ Math.imul(k, 0x9e3779b9)) >>> 0;
}

/**
 * Play one game. Returns { winner, turns, scores, firstPotTurn }.
 * opts.trace = [trace0, trace1]; opts.onDecision(state, player, action) for cloning.
 */
export function playGame(seed, choose0, choose1, opts = {}) {
  let g = createGame({ seed });
  const rngs = [makeRng(childSeed(seed, 11)), makeRng(childSeed(seed, 22))];
  const choosers = [choose0, choose1];
  let firstPotTurn = null;
  for (let i = 0; i < (opts.maxSteps ?? 200) && g.phase !== PHASE.GAME_OVER; i++) {
    const p = g.currentPlayer;
    const action = choosers[p](g, p, rngs[p]);
    if (opts.onDecision) opts.onDecision(g, p, action);
    if (firstPotTurn == null && action.type === "initiate_pot_guess") firstPotTurn = g.turnNumber;
    g = applyAction(g, action, { check: opts.check === true });
  }
  const res = g.result || {};
  return {
    winner: g.phase === PHASE.GAME_OVER ? res.winner ?? null : null,
    turns: g.turnNumber,
    scores: res.scores || [null, null],
    firstPotTurn,
    history: opts.keepHistory ? g : null,
  };
}

/**
 * Play a set of seeds, both seats each, A vs B. Returns counts from A's view.
 */
export function playMatch(descA, descB, seeds, opts = {}) {
  const t0 = Date.now();
  const out = { n: 0, wins: 0, losses: 0, bothLose: 0, turns: 0, cardsCorrect: 0, ms: 0, trace: opts.trace ? {} : null };
  for (const seed of seeds) {
    for (const seatA of opts.oneSeat ? [seed % 2] : [0, 1]) {
      const tA = out.trace;
      const cA = chooserFor(descA, seed, tA);
      const cB = chooserFor(descB, seed + 7919, null);
      const r = seatA === 0 ? playGame(seed, cA, cB) : playGame(seed, cB, cA);
      out.n += 1;
      out.turns += r.turns;
      out.cardsCorrect += r.scores[seatA] ?? 0;
      if (r.winner === seatA) out.wins += 1;
      else if (r.winner == null) out.bothLose += 1;
      else out.losses += 1;
    }
  }
  out.ms = Date.now() - t0;
  return out;
}

/** Collect behavior-cloning samples of `base` (playing both seats) vs `opp`. */
export function collectClone(baseDesc, oppDesc, seeds) {
  const data = [];
  for (const seed of seeds) {
    for (const seat of [0, 1]) {
      const base = chooserFor(baseDesc, seed);
      const opp = chooserFor(oppDesc, seed + 7919);
      const featRng = makeRng(childSeed(seed, 33 + seat));
      const onDecision = (state, p, action) => {
        if (p !== seat) return;
        const obs = observe(state, p);
        const { forced, cands, ctx } = candidates(obs, featRng, {});
        if (forced || !cands || cands.length < 2) return;
        const key = actionKey(action);
        let y = cands.findIndex((c) => actionKey(c.action) === key);
        if (y < 0) {
          const extra = featuresForAction(obs, ctx, action);
          if (!extra) return;
          cands.push(extra);
          y = cands.length - 1;
        }
        data.push({ xs: cands.map((c) => Array.from(c.x)), y });
      };
      if (seat === 0) playGame(seed, base, opp, { onDecision });
      else playGame(seed, opp, base, { onDecision });
    }
  }
  return data;
}
