/**
 * Groups experimental AI for BAYES (v1 + v2).
 *
 * Decisions use only a player's observation (plus a belief inferred from it).
 * When the live-state signature is used, the state is immediately reduced
 * with observe() and never consulted again.
 *
 * v1: group-aware heuristics + MAP pot / simple EV.
 * v2 toggles (all on by default in GROUPS_V2_SPEC):
 *   useLiveCounts     — remaining possible responders shrink as cards are seen
 *   useDeception      — level-1 scoring of asks/responses + rare bluff guesses
 *   useResponsePrior  — mixture prior on how the opponent picks a response
 *   useSmartPot       — joint contest EV, hedges, wait-vs-now, second-guess update
 */

import { parseCardId, validResponseRanks, allCardIds } from "../cards.js";
import { applyAction, createGame, observe, PHASE, scoreContest } from "../engine.js";
import { makeRng, seedToInt } from "../rng.js";
import { inferBelief, mostProbableTriple } from "./belief.js";
import { groupOfRank, isHubRank, tightnessOfRank } from "./groups.js";
import { liveTightness } from "./counts.js";
import { DEFAULT_PRIOR_MIX, estimateResponseMix } from "./prior.js";
import {
  evFirstGuess as evFirstGuessInfo,
  bestFirstGuess,
  bestSecondGuess,
  evWait as evWaitEst,
  fallbackTriple,
  potEntries,
} from "./pot.js";
import { scoreAsk, scoreResponse, bestBluff } from "./deception.js";
import { v3Choose, GROUPS_V3_SPEC } from "./v3.js";
import { lookaheadNonPot, maybeVetoInitiate, GROUPS_V4_SPEC } from "./v4.js";
export { GROUPS_V3_SPEC, GROUPS_V4_SPEC };

export const GROUPS_V1_SPEC = {
  kind: "groups",
  version: 1,
  label: "groups-v1",
  useLiveCounts: false,
  useDeception: false,
  useResponsePrior: false,
  useSmartPot: false,
  guessThreshold: 0.72,
  potEvThreshold: 0.35,
  minTurnToPot: 5,
  exactMax: 80_000,
  samples: 2500,
};

export const GROUPS_V2_SPEC = {
  kind: "groups",
  version: 2,
  label: "groups-v2",
  useLiveCounts: true,
  useDeception: true,
  useResponsePrior: true,
  useSmartPot: true,
  guessThreshold: 0.72,
  potEvThreshold: 0.28,
  minTurnToPot: 5,
  exactMax: 60_000,
  samples: 1500,
  deceptionLambda: 0.35,
  priorMix: DEFAULT_PRIOR_MIX,
};

/** Default export used by older callers: the original v1 bot. */
export const GROUPS_SPEC = GROUPS_V1_SPEC;

/**
 * Spec the UI labels "Groups (strongest)". Starts as v1; flipped to v3 only
 * after head-to-head evidence (Wilson lower bound > 50% vs v1).
 */
export const GROUPS_UI_SPEC = GROUPS_V1_SPEC;

export const V2_FEATURES = ["useLiveCounts", "useDeception", "useResponsePrior", "useSmartPot"];

export function withAblation(spec, featureOff) {
  const s = { ...spec, [featureOff]: false };
  s.label = `${spec.label || "groups-v2"}-no-${featureOff.replace(/^use/, "")}`;
  return s;
}

function isLiveState(x) {
  return Boolean(
    x &&
      Array.isArray(x.hands) &&
      x.hands.length === 2 &&
      x.cards &&
      Array.isArray(x.history) &&
      x.phase &&
      !Object.prototype.hasOwnProperty.call(x, "viewer") &&
      !Object.prototype.hasOwnProperty.call(x, "opponentHandSize"),
  );
}

function isObs(x) {
  return Boolean(x && typeof x.viewer === "number" && Array.isArray(x.hand) && x.phase);
}

function normalizedSpec(spec) {
  if (!spec) return GROUPS_SPEC;
  if (spec.version === 4 || spec.kind === "groups-v4") {
    return { ...GROUPS_V4_SPEC, ...spec, kind: "groups", version: 4 };
  }
  if (spec.version === 3 || spec.kind === "groups-v3") {
    return { ...GROUPS_V3_SPEC, ...spec, kind: "groups", version: 3 };
  }
  if (spec.version === 2 || spec.kind === "groups-v2") {
    return { ...GROUPS_V2_SPEC, ...spec, kind: "groups", version: 2 };
  }
  // Explicit v1, or a v1-shaped spec (no version / version 1).
  if (spec.version === 1 || spec.kind === "groups" || spec.kind === "groups-v1") {
    // If any v2 flag is set, treat as a custom v2-ish spec on a v1 base? Only
    // when version is 2. Bare GROUPS_SPEC stays v1.
    return { ...GROUPS_V1_SPEC, ...spec, kind: "groups" };
  }
  return { ...GROUPS_V1_SPEC, ...spec };
}

/**
 * Drop-in compatible with src/ai.js chooseAction(liveState, player, rng, spec)
 * and also callable as chooseAction(obs, rng, spec) with no live state.
 */
export function chooseAction(a, b, c, d) {
  if (isLiveState(a)) {
    const liveState = a;
    const player = b;
    const rng = c;
    const spec = normalizedSpec(d ?? GROUPS_SPEC);
    const obs = observe(liveState, player);
    return groupsChoose(obs, rng, spec);
  }
  if (isObs(a)) {
    return groupsChoose(a, b, normalizedSpec(c ?? GROUPS_SPEC));
  }
  throw new Error("groups chooseAction: expected (liveState, player, rng, spec?) or (obs, rng, spec?)");
}

export function groupsChoose(obs, rng, spec = GROUPS_SPEC) {
  if (!rng) rng = makeRng(1);
  spec = normalizedSpec(spec);
  if (obs.currentPlayer !== obs.viewer) {
    throw new Error("groupsChoose called off-turn");
  }
  if (spec.version === 4) return v4Choose(obs, rng, spec);
  if (spec.version === 3) return v3Choose(obs, rng, spec);
  return v1Choose(obs, rng, spec);
}

/**
 * Original Groups policy (v1, or v2 when the v2 flags are on). Used as the
 * pot-timing / honest-MAP base for v4, and as v4 with look-ahead off.
 */
export function v1Choose(obs, rng, spec = GROUPS_V1_SPEC) {
  if (!rng) rng = makeRng(1);
  spec = normalizedSpec(spec);
  if (obs.phase === PHASE.POT_GUESS_FIRST || obs.phase === PHASE.POT_GUESS_SECOND) {
    return { type: "pot_guess", cards: choosePotTriple(obs, rng, spec) };
  }
  if (obs.phase === PHASE.AWAITING_RESPONSE) {
    const acts = (obs.legalActions || []).filter((a) => a.type === "respond");
    if (!acts.length) throw new Error("no legal responses");
    return pickResponse(obs, acts, rng, spec);
  }
  return chooseTurnAction(obs, rng, spec);
}

function priorMixFor(obs, spec) {
  if (!spec.useResponsePrior) return 0;
  const base = spec.priorMix ?? DEFAULT_PRIOR_MIX;
  return estimateResponseMix(obs, base);
}

function beliefFor(obs, rng, spec) {
  return inferBelief(obs, {
    exactMax: spec.exactMax ?? GROUPS_V2_SPEC.exactMax,
    samples: spec.samples ?? GROUPS_V2_SPEC.samples,
    rng,
    priorMix: priorMixFor(obs, spec),
  });
}

function choosePotTriple(obs, rng, spec) {
  const belief = beliefFor(obs, rng, spec);
  if (obs.phase === PHASE.POT_GUESS_SECOND && obs.firstPotGuess) {
    if (spec.useSmartPot) {
      const r = bestSecondGuess(belief, obs.firstPotGuess);
      if (r.cards && r.cards.length === 3) return r.cards;
    } else {
      const best = bestSecondTripleV1(belief, obs.firstPotGuess, obs, rng);
      if (best) return best;
    }
  }
  if (spec.useSmartPot) {
    const r = bestFirstGuess(belief);
    if (r.cards && r.cards.length === 3) return r.cards;
  }
  const map = mostProbableTriple(belief);
  if (map && map.length === 3) return map;
  return fallbackTriple(obs, rng);
}

function payoffAs(winnerRole, weAreFirst) {
  if (winnerRole === "first") return weAreFirst ? 1 : -1;
  if (winnerRole === "second") return weAreFirst ? -1 : 1;
  return 0;
}

/** v1 numeric EV, kept so ablations can turn smart-pot off. */
export function evFirstGuess(belief, ours) {
  const info = evFirstGuessInfo(belief, ours);
  return info.ev;
}

function bestSecondTripleV1(belief, firstHeard, obs, rng) {
  const pots = potEntries(belief);
  if (!pots.length) return fallbackTriple(obs, rng);
  const candidates = [];
  const seen = new Set();
  const heardKey = firstHeard.slice().sort().join(",");
  seen.add(heardKey);
  candidates.push(firstHeard.slice());
  for (const t of pots.slice(0, 40)) {
    const k = t.cards.slice().sort().join(",");
    if (seen.has(k)) continue;
    seen.add(k);
    candidates.push(t.cards);
  }
  let best = firstHeard.slice();
  let bestEv = -Infinity;
  for (const cards of candidates) {
    let ev = 0;
    for (const pot of pots) {
      const sc = scoreContest(firstHeard, cards, pot.cards);
      ev += pot.p * payoffAs(sc.winner, false);
    }
    if (ev > bestEv) {
      bestEv = ev;
      best = cards;
    }
  }
  return best;
}

function askScoreV1(obs, cardId) {
  const rank = (obs.cards[cardId] || parseCardId(cardId)).rank;
  const tight = tightnessOfRank(rank);
  const group = groupOfRank(rank);
  const hand = obs.hand || [];
  const heldInGroup = group
    ? hand.filter((id) => group.ranks.includes(parseCardId(id).rank)).length
    : 0;
  const heldThisRank = hand.filter((id) => parseCardId(id).rank === rank).length;
  const holdsWholeGroup = group && heldInGroup === group.size;
  const hub = isHubRank(rank);
  let score = tight * 10;
  if (holdsWholeGroup) score += 50;
  if (hub) score += 8;
  if (group && group.type === "self1" && heldThisRank === 1) score -= 3;
  if (group && group.type === "clique2" && heldInGroup >= 3) score -= 2;
  if (tight > 1 && heldThisRank === 1 && !hub) score += 1;
  return score;
}

function pickAsk(obs, asks, rng, spec) {
  if (spec.useLiveCounts || spec.useDeception) {
    const ranked = asks.map((a) => ({
      a,
      s: scoreAsk(obs, a.cardId, {
        lambda: spec.deceptionLambda ?? 0.35,
        useLiveCounts: Boolean(spec.useLiveCounts),
        useDeception: Boolean(spec.useDeception),
      }).score,
    }));
    // scoreAsk: higher is better
    ranked.sort((x, y) => y.s - x.s || x.a.cardId.localeCompare(y.a.cardId));
    const best = ranked[0].s;
    const top = ranked.filter((r) => r.s === best);
    return top[rng.int(top.length)].a;
  }
  const ranked = asks.slice().sort((a, b) => {
    const d = askScoreV1(obs, a.cardId) - askScoreV1(obs, b.cardId);
    if (d) return d;
    return a.cardId.localeCompare(b.cardId);
  });
  const best = askScoreV1(obs, ranked[0].cardId);
  const top = ranked.filter((a) => askScoreV1(obs, a.cardId) === best);
  return top[rng.int(top.length)];
}

function pickResponseV1(obs, acts, rng) {
  const hand = obs.hand || [];
  const scored = acts.map((a) => {
    const rank = parseCardId(a.cardId).rank;
    const group = groupOfRank(rank);
    const copiesRank = hand.filter((id) => parseCardId(id).rank === rank).length;
    const copiesGroup = group
      ? hand.filter((id) => group.ranks.includes(parseCardId(id).rank)).length
      : copiesRank;
    const hub = isHubRank(rank);
    const emptiesGroup = copiesGroup === 1;
    const emptiesRank = copiesRank === 1;
    let cost = 0;
    if (hub) cost += 5;
    if (emptiesGroup) cost += 4;
    if (emptiesRank) cost += 1;
    cost -= copiesRank;
    cost -= tightnessOfRank(rank) * 0.1;
    return { a, cost };
  });
  scored.sort((x, y) => x.cost - y.cost || x.a.cardId.localeCompare(y.a.cardId));
  const best = scored[0].cost;
  const top = scored.filter((s) => s.cost === best);
  return top[rng.int(top.length)].a;
}

function pickResponse(obs, acts, rng, spec = GROUPS_SPEC) {
  if (!spec.useDeception && !spec.useLiveCounts) return pickResponseV1(obs, acts, rng);
  if (!spec.useDeception) return pickResponseV1(obs, acts, rng);
  const mix = priorMixFor(obs, spec) || (spec.priorMix ?? DEFAULT_PRIOR_MIX);
  const scored = acts.map((a) => ({
    a,
    s: scoreResponse(obs, a.cardId, { lambda: spec.deceptionLambda ?? 0.35, mix }).score,
  }));
  scored.sort((x, y) => y.s - x.s || x.a.cardId.localeCompare(y.a.cardId));
  const best = scored[0].s;
  const top = scored.filter((r) => r.s === best);
  return top[rng.int(top.length)].a;
}

function eligibleStacks(obs) {
  return (obs.stacks || []).filter((s) => s.response && s.response.eligibleGuess);
}

function confidentGuesses(obs, belief, threshold) {
  const out = [];
  for (const stack of eligibleStacks(obs)) {
    const qRank = parseCardId(stack.questionCard).rank;
    const valid = validResponseRanks(qRank);
    let bestId = null;
    let bestP = 0;
    let second = 0;
    for (const id of allCardIds()) {
      if (!valid.includes(parseCardId(id).rank)) continue;
      const p = (belief.p && belief.p[id] && belief.p[id].hidden[stack.id]) || 0;
      if (p > bestP) {
        second = bestP;
        bestP = p;
        bestId = id;
      } else if (p > second) {
        second = p;
      }
    }
    if (bestId && bestP >= threshold && bestP - second >= 0.15) {
      out.push({ type: "guess_card", stackId: stack.id, namedCardId: bestId, p: bestP });
    }
  }
  out.sort((a, b) => b.p - a.p);
  return out;
}

function unknownCount(obs) {
  return 26 - Object.keys(obs.cards || {}).length;
}

function bestLiveTightAmongAsks(obs, asks) {
  let best = Infinity;
  for (const a of asks) {
    const t = liveTightness(obs, a.cardId);
    if (t < best) best = t;
  }
  return best === Infinity ? null : best;
}

function shouldInitiatePot(obs, belief, spec, asks) {
  if (spec.useSmartPot) {
    const best = bestFirstGuess(belief);
    if (!best.cards) return { go: false };
    const evNow = best.ev;
    const asSecond = bestSecondGuess(belief, best.cards).ev;
    const wait = evWaitEst(obs, evNow, asSecond, { bestLiveTight: bestLiveTightAmongAsks(obs, asks) });
    const turn = obs.turnNumber ?? 1;
    const handLen = (obs.hand || []).length;
    const unk = unknownCount(obs);
    const minTurn = spec.minTurnToPot ?? 5;
    const p3 = best.info ? best.info.p3 : 0;
    const go =
      evNow > wait.ev + 0.02 &&
      (turn >= minTurn || p3 >= 0.4 || handLen <= 2 || unk <= 5);
    if (handLen <= 2 && evNow >= 0) return { go: true, ev: evNow };
    if (unk <= 5 && evNow >= 0.05) return { go: evNow >= wait.ev, ev: evNow };
    return { go, ev: evNow, wait: wait.ev };
  }
  const map = mostProbableTriple(belief);
  if (!map || map.length !== 3) return { go: false };
  const ev = evFirstGuess(belief, map);
  const turn = obs.turnNumber ?? 1;
  const handLen = (obs.hand || []).length;
  const unk = unknownCount(obs);
  const evTh = spec.potEvThreshold ?? 0.35;
  const minTurn = spec.minTurnToPot ?? 5;
  const pExact = belief.totalWeight
    ? (belief.potCounts.get(map.slice().sort().join(",")) || 0) / belief.totalWeight
    : 0;
  const should =
    ev >= evTh ||
    (handLen <= 2 && ev >= 0) ||
    (unk <= 5 && ev >= 0.05) ||
    (pExact >= 0.3 && ev >= 0.1);
  if (should && (turn >= minTurn || pExact >= 0.4 || handLen <= 2)) return { go: true, ev };
  return { go: false, ev };
}

function chooseTurnAction(obs, rng, spec) {
  const asks = (obs.legalActions || []).filter((a) => a.type === "ask");
  const canPot = (obs.legalActions || []).some((a) => a.type === "initiate_pot_guess");
  const forced = obs.forcedPotGuess || (obs.hand && obs.hand.length === 0);
  if (forced && canPot) return { type: "initiate_pot_guess", forced: true };

  const belief = beliefFor(obs, rng, spec);
  const threshold = spec.guessThreshold ?? 0.72;
  const guesses = confidentGuesses(obs, belief, threshold);
  if (guesses.length) return { type: "guess_card", stackId: guesses[0].stackId, namedCardId: guesses[0].namedCardId };

  if (spec.useDeception) {
    // A bluff (name a card in our hand) only if EV is strictly positive.
    for (const stack of eligibleStacks(obs)) {
      const b = bestBluff(obs, belief, stack);
      if (b && b.ev > 0) {
        return { type: "guess_card", stackId: stack.id, namedCardId: b.namedCardId };
      }
    }
  }

  if (canPot) {
    const decision = shouldInitiatePot(obs, belief, spec, asks);
    if (decision.go) return { type: "initiate_pot_guess", forced: false };
  }

  if (asks.length) return pickAsk(obs, asks, rng, spec);

  const stacks = eligibleStacks(obs);
  if (stacks.length && belief.ok) {
    const soft = confidentGuesses(obs, belief, 0.55);
    if (soft.length) return { type: "guess_card", stackId: soft[0].stackId, namedCardId: soft[0].namedCardId };
  }

  if (canPot) return { type: "initiate_pot_guess", forced: false };
  const legal = (obs.legalActions || []).filter((a) => a.type !== "pot_guess_needed" && a.type !== "guess_card");
  if (legal.length) return legal[rng.int(legal.length)];
  return { type: "initiate_pot_guess", forced: true };
}

function seedToChild(seed, k) {
  return (seedToInt(seed) ^ Math.imul(k, 0x9e3779b9)) >>> 0;
}


function v4Choose(obs, rng, spec = GROUPS_V4_SPEC) {
  // Look-ahead off is exactly v1 (same pot timing, MAP, asks, and answers).
  if (!spec.useLookahead) return v1Choose(obs, rng, GROUPS_V1_SPEC);

  // Pot phases: v1 honest MAP (and v1 second-guess copy/hedge). No deceptive pots.
  if (obs.phase === PHASE.POT_GUESS_FIRST || obs.phase === PHASE.POT_GUESS_SECOND) {
    return v1Choose(obs, rng, GROUPS_V1_SPEC);
  }

  const canPot = (obs.legalActions || []).some((a) => a.type === "initiate_pot_guess");
  const forced = obs.forcedPotGuess || (obs.hand && obs.hand.length === 0);
  if (forced && canPot) return { type: "initiate_pot_guess", forced: true };

  // Peek at v1's turn decision with a forked RNG so we can honor its pot timing
  // without consuming the look-ahead stream.
  const peek = v1Choose(obs, makeRng(seedToInt(rng.int(0xffffffff))), GROUPS_V1_SPEC);
  if (peek.type === "initiate_pot_guess") {
    if (spec.useLookaheadPotVeto && !peek.forced) {
      const delay = maybeVetoInitiate(obs, rng, spec);
      if (!delay) return peek;
    } else {
      return peek;
    }
  }

  const picked = lookaheadNonPot(obs, rng, spec);
  return picked || peek;
}

/** Play a complete game between two (liveState, player, rng) => action choosers. */
export function playGroupsGame(seed, choose0, choose1, opts = {}) {
  let g = createGame({ seed });
  const rng0 = makeRng(seedToChild(seed, 11));
  const rng1 = makeRng(seedToChild(seed, 22));
  const maxSteps = opts.maxSteps ?? 200;
  let firstPotTurn = null;
  for (let i = 0; i < maxSteps && g.phase !== PHASE.GAME_OVER; i++) {
    const p = g.currentPlayer;
    const rng = p === 0 ? rng0 : rng1;
    const choose = p === 0 ? choose0 : choose1;
    const action = choose(g, p, rng);
    const turnBefore = g.turnNumber;
    g = applyAction(g, action, { check: opts.check !== false });
    if (
      firstPotTurn == null &&
      (g.phase === PHASE.POT_GUESS_FIRST ||
        g.phase === PHASE.POT_GUESS_SECOND ||
        g.firstPotGuess)
    ) {
      firstPotTurn = turnBefore;
    }
  }
  const res = g.result || {};
  const firstCorrect = res.firstPlayer != null && res.scores ? res.scores[res.firstPlayer] : null;
  const secondCorrect =
    res.secondPlayer != null && res.scores ? res.scores[res.secondPlayer] : null;
  g._firstPotTurn = firstPotTurn;
  g._stats = {
    firstPotTurn,
    turns: g.turnNumber,
    firstCorrect,
    secondCorrect,
    immediate: Boolean(res.immediate),
    winner: res.winner ?? null,
  };
  return g;
}
