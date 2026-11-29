/**
 * Groups v3: one decision engine.
 *
 * Every legal action (ask, response, card guess including bluffs, initiate,
 * and each candidate pot triple, including legal deceptive pots) is scored on the same objective — estimated
 * win probability, or (spec.objective === "match") expected own correct pot
 * cards minus the opponent's. Lookahead samples weighted belief worlds and
 * rolls them out with a fast Groups-v1-style policy. Pot-now values use
 * leave-one-out worlds so an in-sample MAP triple cannot invent a turn-1 pot.
 *
 * Decisions use only observe(); hypothesized worlds are used for rollouts,
 * never the live hidden fields.
 */
import { parseCardId, allCardIds, cardId } from "../cards.js";
import {
  applyAction,
  createStateFromSnapshot,
  observe,
  PHASE,
  countCorrect,
} from "../engine.js";
import { makeRng, seedToInt } from "../rng.js";
import { inferBelief, knownOppHandIds, mostProbableTriple } from "./belief.js";
import { tightnessOfRank } from "./groups.js";
import { liveTightness } from "./counts.js";
import { dumpCost, DEFAULT_PRIOR_MIX } from "./prior.js";
import {
  potEntries,
  guessCandidates,
  evFirstGuess,
  fallbackTriple,
  potKey,
  reweightForSecondGuess,
  oppReplyTo,
} from "./pot.js";
import { calibratedMix, CALIB_CAP } from "./calibrate.js";
import { housePoints, houseScoreTriple, houseValueFromState } from "./matchScore.js";

export const GROUPS_V3_SPEC = {
  kind: "groups",
  version: 3,
  label: "groups-v3",
  objective: "win", // or "match" or "house"
  useLiveCounts: true,
  useCalibration: true,
  useLookahead: true,
  useResponsePrior: true,
  guessThreshold: 0.72,
  minTurnToPot: 4,
  exactMax: 40_000,
  samples: 1200,
  priorMix: DEFAULT_PRIOR_MIX,
  calibCap: CALIB_CAP,
  lookaheadK: 16,
  pruneN: 8,
  potCands: 4,
  thinkMs: 800,
  rolloutMinTurn: 10,
  rolloutMaxSteps: 80,
};

function other(p) {
  return p === 0 ? 1 : 0;
}

export function potEntropy(belief) {
  const pots = potEntries(belief);
  let h = 0;
  for (const t of pots) {
    if (t.p > 0) h -= t.p * Math.log2(t.p);
  }
  return h;
}

export function priorMixForV3(obs, spec) {
  if (!spec.useResponsePrior) return 0;
  const base = spec.priorMix ?? DEFAULT_PRIOR_MIX;
  if (spec.useCalibration !== false) return calibratedMix(obs, base, { cap: spec.calibCap ?? CALIB_CAP });
  return base;
}

export function beliefForV3(obs, rng, spec) {
  return inferBelief(obs, {
    exactMax: spec.exactMax ?? GROUPS_V3_SPEC.exactMax,
    samples: spec.samples ?? GROUPS_V3_SPEC.samples,
    rng,
    priorMix: priorMixForV3(obs, spec),
  });
}


/** Suit-mate of a card (AS ↔ AC, 10S ↔ 10C). */
export function suitMate(id) {
  const { rank, suit } = parseCardId(id);
  return cardId(rank, suit === "S" ? "C" : "S");
}

/**
 * Win/match EV of a first pot guess after the opponent hears it and
 * reweights their pot posterior (reweightForSecondGuess), then replies
 * with oppReplyTo on that updated belief. Evaluated on OUR original pots.
 */
export function evFirstGuessWithUpdate(belief, ours, opts = {}) {
  const pots = opts.pots || potEntries(belief);
  if (!pots.length) return { ev: -1, p3: 0, reply: ours };
  const { pots: heardPots } = reweightForSecondGuess(belief, ours, opts);
  const reply = opts.reply || oppReplyTo(heardPots.length ? heardPots : pots, ours, opts.maxCands ?? 16);
  return evFirstGuess(belief, ours, { pots, reply, maxCands: opts.maxCands ?? 16 });
}

export function evMatchFirstWithUpdate(belief, ours, opts = {}) {
  const pots = opts.pots || potEntries(belief);
  if (!pots.length) return { ev: 0, evOwn: 0, evOpp: 0, reply: ours };
  const info = evFirstGuessWithUpdate(belief, ours, { ...opts, pots });
  const reply = info.reply || ours;
  let ev = 0, evOwn = 0, evOpp = 0;
  for (const pot of pots) {
    const k = countCorrect(ours, pot.cards);
    const m = countCorrect(reply, pot.cards);
    const own = k === 3 ? 3 : k;
    const opp = k === 3 ? 0 : m;
    ev += pot.p * (own - opp);
    evOwn += pot.p * own;
    evOpp += pot.p * opp;
  }
  return { ev, evOwn, evOpp, reply, p3: info.p3 };
}


export function evHouseFirstWithUpdate(belief, ours, opts = {}) {
  const pots = opts.pots || potEntries(belief);
  if (!pots.length) return { ev: 0, evOwn: 0, evOpp: 0, evHouse: 0, reply: ours };
  const info = evFirstGuessWithUpdate(belief, ours, { ...opts, pots });
  const reply = info.reply || ours;
  let ev = 0, evOwn = 0, evOpp = 0, evHouse = 0;
  for (const pot of pots) {
    const sc = houseScoreTriple(ours, reply, pot.cards);
    ev += pot.p * sc.margin;
    evOwn += pot.p * sc.own;
    evOpp += pot.p * sc.opp;
    evHouse += pot.p * sc.house;
  }
  return { ev, evOwn, evOpp, evHouse, reply, p3: info.p3 };
}

export function classifyPotGuess(cards, obs, mapCards) {
  if (!cards || cards.length !== 3) return "bluff";
  const mapKey = mapCards && mapCards.length === 3 ? potKey(mapCards) : null;
  if (mapKey && potKey(cards) === mapKey) return "map";
  const hand = new Set(obs.hand || []);
  if (cards.some((id) => hand.has(id))) return "hand-bait";
  const ranks = cards.map((id) => parseCardId(id).rank);
  if (new Set(ranks).size < ranks.length) return "split";
  return "bluff";
}

function nextBestCard(belief, exclude) {
  const ex = new Set(exclude);
  let best = null, bestP = -1;
  for (const id of Object.keys(belief.p || {})) {
    if (ex.has(id)) continue;
    const p = belief.p[id].pot || 0;
    if (p > bestP) {
      bestP = p;
      best = id;
    }
  }
  return best;
}

/**
 * Honest MAP / high-mass pots, plus legal deceptive first-guess triples:
 *   split     — name both suits of a near-certain (or suit-uncertain) rank
 *   hand-bait — include a card we hold so a copying second guesser wastes a slot
 *   bluff     — swap a low-P MAP card for a mid-P unseen card
 */
export function deceptivePotCandidates(obs, belief, opts = {}) {
  const out = [];
  const seen = new Set();
  const add = (cards, kind) => {
    if (!cards || cards.length !== 3 || new Set(cards).size !== 3) return;
    const key = potKey(cards);
    if (seen.has(key)) return;
    seen.add(key);
    out.push({ cards: cards.slice(), kind });
  };
  const map = mostProbableTriple(belief);
  if (map) add(map, "map");
  const { candidates } = guessCandidates(belief, { topN: opts.topN ?? 4, maxCands: 12 });
  for (const c of candidates) add(c, classifyPotGuess(c, obs, map));

  const hand = new Set(obs.hand || []);
  const pOf = (id) => (belief.p && belief.p[id] && belief.p[id].pot) || 0;

  // (a) Split: both suits of a rank when one card is near-certain, or when
  // the rank looks like it is in the pot but the suit is uncertain.
  const ranks = new Map();
  for (const id of allCardIds()) {
    const { rank } = parseCardId(id);
    if (!ranks.has(rank)) ranks.set(rank, []);
    ranks.get(rank).push(id);
  }
  const splitRanks = [];
  for (const [rank, ids] of ranks) {
    const ps = ids.map((id) => ({ id, p: pOf(id) }));
    ps.sort((a, b) => b.p - a.p);
    const top = ps[0];
    const mate = ps[1];
    if (!top || !mate) continue;
    const certain = top.p >= 0.45;
    const uncertainSuit = top.p >= 0.18 && mate.p >= 0.12 && Math.abs(top.p - mate.p) <= 0.2;
    if (certain || uncertainSuit) splitRanks.push({ rank, top, mate, score: top.p + mate.p });
  }
  splitRanks.sort((a, b) => b.score - a.score);
  for (const s of splitRanks.slice(0, 3)) {
    const filler = map
      ? map.find((id) => parseCardId(id).rank !== s.rank) || nextBestCard(belief, [s.top.id, s.mate.id])
      : nextBestCard(belief, [s.top.id, s.mate.id]);
    if (filler) add([s.top.id, s.mate.id, filler], "split");
  }

  // (b) Hand-bait: replace the lowest-P MAP card with a card we hold,
  // preferring the suit-mate of a likely pot card (they may copy it).
  if (map) {
    const mapByP = map.slice().sort((a, b) => pOf(a) - pOf(b));
    const held = (obs.hand || []).slice();
    held.sort((a, b) => {
      const mateA = pOf(suitMate(a));
      const mateB = pOf(suitMate(b));
      return mateB - mateA;
    });
    let baited = 0;
    for (const hid of held) {
      if (baited >= 2) break;
      const drop = mapByP[0];
      if (!drop || drop === hid) continue;
      const bait = map.map((id) => (id === drop ? hid : id));
      if (new Set(bait).size === 3) {
        add(bait, "hand-bait");
        baited += 1;
      }
      // Also: certain-or-likely card + our mate of it + next best (classic decoy).
      const mate = suitMate(hid);
      if (pOf(mate) >= 0.2 && !hand.has(mate)) {
        const third = nextBestCard(belief, [mate, hid]);
        if (third) add([mate, hid, third], "hand-bait");
      }
    }
  }

  // (c) General bluffs: swap the lowest-P MAP card for a mid-tier unseen card.
  if (map) {
    const drop = map.slice().sort((a, b) => pOf(a) - pOf(b))[0];
    const unseen = allCardIds()
      .filter((id) => !hand.has(id) && !map.includes(id))
      .map((id) => ({ id, p: pOf(id) }))
      .filter((x) => x.p > 0.04 && x.p < 0.35)
      .sort((a, b) => b.p - a.p);
    for (const u of unseen.slice(0, 3)) {
      const h = map.map((id) => (id === drop ? u.id : id));
      add(h, "bluff");
    }
  }
  return out;
}


function tightness(obs, cardId, spec) {
  if (spec.useLiveCounts !== false) return liveTightness(obs, cardId);
  return tightnessOfRank(parseCardId(cardId).rank);
}

function honestRespond(obs, acts, spec) {
  const scored = acts.map((a) => ({
    a,
    t: tightness(obs, a.cardId, spec),
    d: dumpCost(a.cardId, obs.hand || []),
  }));
  scored.sort((x, y) => x.t - y.t || x.d - y.d || (x.a.cardId < y.a.cardId ? -1 : 1));
  return scored[0].a;
}

function hiddenProb(belief, stackId, cardId) {
  const row = belief.p && belief.p[cardId];
  if (!row || !row.hidden) return 0;
  return row.hidden[stackId] || 0;
}

/** Cheap 0–1-ish score used only to prune candidates. */
export function cheapActionScore(obs, action, belief, spec) {
  if (action.type === "respond") {
    const t = tightness(obs, action.cardId, spec);
    const d = dumpCost(action.cardId, obs.hand || []);
    return 0.6 - 0.08 * t - 0.03 * d;
  }
  if (action.type === "ask") {
    const t = tightness(obs, action.cardId, spec);
    return 0.45 - 0.07 * t;
  }
  if (action.type === "guess_card") {
    const p = belief.ok ? hiddenProb(belief, action.stackId, action.namedCardId) : 0;
    const held = (obs.hand || []).includes(action.namedCardId);
    if (held) return -0.15; // known-wrong bluff; steal is a roll of the dice
    return p - 0.05;
  }
  if (action.type === "initiate_pot_guess") {
    if (!belief.ok) return 0.1;
    const ev = evFirstGuess(belief, mostProbableTriple(belief) || (obs.hand || []).slice(0, 3));
    return typeof ev === "number" ? ev : ev.ev ?? 0.2;
  }
  if (action.type === "pot_guess") {
    if (!belief.ok) return 0.1;
    if (obs.phase === PHASE.POT_GUESS_SECOND && obs.firstPotGuess) {
      const pots = potEntries(belief);
      let e = 0;
      for (const t of pots) e += t.p * countCorrect(action.cards, t.cards);
      return e / 3;
    }
    if (spec.objective === "house") return evHouseFirstWithUpdate(belief, action.cards).ev ?? 0;
    if (spec.objective === "match") return evMatchFirstWithUpdate(belief, action.cards).ev ?? 0;
    const ev = evFirstGuessWithUpdate(belief, action.cards);
    return ev.ev ?? 0;
  }
  return 0;
}

export function pruneActions(obs, belief, spec, rng) {
  const legal = (obs.legalActions || []).filter((a) => a.type !== "pot_guess_needed");
  const byType = { ask: [], respond: [], guess_card: [], initiate_pot_guess: [], pot_guess: [] };
  for (const a of legal) {
    if (byType[a.type]) byType[a.type].push(a);
    else (byType.ask).push(a);
  }
  const rank = (arr) =>
    arr
      .map((a) => ({ a, s: cheapActionScore(obs, a, belief, spec) }))
      .sort((x, y) => y.s - x.s);

  const picked = [];
  const take = (arr, n) => {
    for (const { a } of rank(arr).slice(0, n)) picked.push(a);
  };

  if (byType.respond.length) take(byType.respond, Math.min(4, byType.respond.length));
  take(byType.ask, 4);
  take(byType.guess_card, 3);
  if (byType.initiate_pot_guess.length) {
    const forced = byType.initiate_pot_guess.find((a) => a.forced) || byType.initiate_pot_guess[0];
    picked.push(forced);
  }
  if (obs.phase === PHASE.POT_GUESS_FIRST || obs.phase === PHASE.POT_GUESS_SECOND) {
    const map = mostProbableTriple(belief);
    const decoys = deceptivePotCandidates(obs, belief, { topN: spec.potCands ?? 4 });
    const triples = decoys.length ? decoys : [{ cards: fallbackTriple(obs, rng), kind: "map" }];
    // Score first-guess candidates with the opponent's post-hearing update.
    const scored = triples.map((t) => {
      const ev =
        obs.phase === PHASE.POT_GUESS_SECOND
          ? (belief.ok ? evFirstGuess(belief, t.cards).ev : 0)
          : evFirstGuessWithUpdate(belief, t.cards).ev;
      return { ...t, ev };
    });
    scored.sort((a, b) => b.ev - a.ev);
    // Always keep the honest MAP, then a mix of high-EV deceptive types.
    const keep = [];
    const kindsKept = new Set();
    const push = (t) => {
      if (!t || keep.some((k) => potKey(k.cards) === potKey(t.cards))) return;
      keep.push(t);
    };
    const mapT = scored.find((t) => t.kind === "map") || (map ? { cards: map, kind: "map", ev: 0 } : null);
    push(mapT);
    for (const t of scored) {
      if (keep.length >= (spec.potCands ?? 4) + 4) break;
      if (t.kind !== "map" && kindsKept.has(t.kind) && keep.length >= 4) {
        // keep at least one of each deceptive type, then fill by EV
        if ([...keep].filter((k) => k.kind === t.kind).length >= 2) continue;
      }
      kindsKept.add(t.kind);
      push(t);
    }
    for (const t of keep) {
      picked.push({ type: "pot_guess", cards: t.cards, _potKind: t.kind, _mapCards: map || null, _potEv: t.ev });
    }
    if (!picked.some((a) => a.type === "pot_guess") && byType.pot_guess.length) {
      picked.push(byType.pot_guess[0]);
    }
  }

  // Dedup by key, cap at pruneN but always keep initiate if present.
  const seen = new Set();
  const out = [];
  const init = picked.filter((a) => a.type === "initiate_pot_guess");
  const rest = picked.filter((a) => a.type !== "initiate_pot_guess");
  const rankedRest = rank(rest);
  const n = spec.pruneN ?? 8;
  const keepInit = init[0];
  const room = keepInit ? n - 1 : n;
  for (const { a } of rankedRest.slice(0, room)) {
    const k = actionKey(a);
    if (seen.has(k)) continue;
    seen.add(k);
    out.push(a);
  }
  if (keepInit) out.push(keepInit);
  if (!out.length && legal.length) out.push(legal[rng.int(legal.length)]);
  return out;
}

export function actionKey(a) {
  if (a.type === "pot_guess") return `pot:${potKey(a.cards || [])}`;
  if (a.type === "guess_card") return `guess:${a.stackId}:${a.namedCardId}`;
  if (a.type === "ask") return `ask:${a.cardId}`;
  if (a.type === "respond") return `respond:${a.cardId}`;
  if (a.type === "initiate_pot_guess") return `init:${a.forced ? 1 : 0}`;
  return JSON.stringify(a);
}

export function sampleWeightedWorlds(belief, K, rng) {
  const worlds = (belief.worlds || []).filter((w) => w && (w.weight ?? 1) > 0 && Array.isArray(w.pot) && w.pot.length === 3);
  if (!worlds.length) return [];
  const weights = worlds.map((w) => w.weight || 1);
  const total = weights.reduce((s, x) => s + x, 0);
  if (total <= 0) return worlds.slice(0, K);
  const picked = [];
  const used = new Set();
  // First take distinct high-weight worlds by weighted sampling without replacement (up to available).
  const pool = worlds.map((w, i) => ({ w, wt: weights[i], i }));
  const want = Math.min(K, pool.length);
  for (let n = 0; n < want; n++) {
    const rest = pool.filter((p) => !used.has(p.i));
    const sum = rest.reduce((s, p) => s + p.wt, 0);
    let r = rng() * sum;
    let choice = rest[rest.length - 1];
    for (const p of rest) {
      r -= p.wt;
      if (r <= 0) {
        choice = p;
        break;
      }
    }
    used.add(choice.i);
    picked.push(choice.w);
  }
  return picked;
}

/**
 * Build a legal mid-game state realizing a hypothesized assignment of
 * hidden cards. Public facts come only from `obs`.
 */
export function realizeWorld(obs, world) {
  const viewer = obs.viewer;
  const opp = other(viewer);
  const knownOpp = knownOppHandIds(obs);
  const handUnknown = world.handUnknown || [];
  const oppHand = [...knownOpp, ...handUnknown];
  const hands = [[], []];
  hands[viewer] = (obs.hand || []).slice();
  hands[opp] = oppHand;
  if (hands[0].length + hands[1].length + 3 + (obs.stacks || []).filter((s) => s.questionCard).length > 26) {
    // stacks also hold cards; length check is done by invariants
  }
  const stacks = [];
  for (const s of obs.stacks || []) {
    let responseCard = s.response && !s.response.hidden ? s.response.cardId : null;
    if (s.response && s.response.hidden) {
      responseCard = (world.slots && world.slots[s.id]) || null;
      if (!responseCard) return null;
    } else if (s.response && s.response.cardId) {
      responseCard = s.response.cardId;
    }
    stacks.push({
      id: s.id,
      asker: s.asker,
      questionCard: s.questionCard,
      responseCard,
      responseRevealed: Boolean(s.response && s.response.revealed),
      responseOwner: s.response ? s.response.owner : null,
    });
  }
  let firstPotGuess = null;
  if (obs.firstPotGuess && obs.firstPotGuess.length === 3) {
    const firstPlayer =
      obs.phase === PHASE.POT_GUESS_SECOND ? other(obs.currentPlayer) : obs.currentPlayer;
    firstPotGuess = {
      player: firstPlayer,
      cards: obs.firstPotGuess.slice(),
      correct: countCorrect(obs.firstPotGuess, world.pot),
    };
  }
  try {
    return createStateFromSnapshot({
      pot: world.pot.slice(),
      hands,
      stacks,
      phase: obs.phase,
      currentPlayer: obs.currentPlayer,
      turnNumber: obs.turnNumber ?? 1,
      firstPlayer: obs.firstPlayer ?? 0,
      pendingQuestion: obs.pendingQuestion
        ? {
            stackId: obs.pendingQuestion.stackId,
            asker: obs.pendingQuestion.asker,
            questionCard: obs.pendingQuestion.questionCard,
            responder: obs.pendingQuestion.responder,
          }
        : null,
      potGuessUsed: (obs.potGuessUsed || [false, false]).slice(),
      firstPotGuess,
      potRevealed: Boolean(obs.potRevealed),
      forcedPotGuess: Boolean(obs.forcedPotGuess),
      seed: 1,
      gameId: "v3-world",
    });
  } catch {
    return null;
  }
}

function heuristicTriple(obs, rng) {
  // Prefer unseen cards, first 3 of a stable order mixed with a little rng.
  const seen = new Set(obs.hand || []);
  for (const id of Object.keys(obs.cards || {})) {
    const loc = obs.cards[id].location;
    if (loc && loc !== "POT") seen.add(id);
  }
  const unknown = allCardIds().filter((id) => !seen.has(id));
  const pool = unknown.length >= 3 ? unknown : allCardIds();
  return pool.slice(0, 3);
}

/**
 * Fast observation-only rollout policy (no belief sampling).
 * Asks tight cards, answers honestly (tight then dump), pots late.
 */
export function fastPolicy(obs, rng, spec = GROUPS_V3_SPEC) {
  if (obs.phase === PHASE.POT_GUESS_FIRST || obs.phase === PHASE.POT_GUESS_SECOND) {
    const cards = heuristicTriple(obs, rng);
    return { type: "pot_guess", cards };
  }
  const legal = obs.legalActions || [];
  if (obs.phase === PHASE.AWAITING_RESPONSE) {
    const acts = legal.filter((a) => a.type === "respond");
    if (!acts.length) throw new Error("fastPolicy: no responses");
    return honestRespond(obs, acts, spec);
  }
  const forced = obs.forcedPotGuess || (obs.hand && obs.hand.length === 0);
  const canPot = legal.some((a) => a.type === "initiate_pot_guess");
  if (forced && canPot) return { type: "initiate_pot_guess", forced: true };
  const asks = legal.filter((a) => a.type === "ask");
  const guesses = legal.filter((a) => a.type === "guess_card" && !(obs.hand || []).includes(a.namedCardId));
  // Confident guess: a named card that is the only remaining responder for a singleton tightness.
  if (guesses.length) {
    const best = guesses
      .map((a) => ({ a, t: tightness(obs, a.namedCardId, spec) }))
      .sort((x, y) => x.t - y.t)[0];
    if (best && best.t <= 1) return best.a;
  }
  const turn = obs.turnNumber ?? 1;
  const unk = 26 - Object.keys(obs.cards || {}).length;
  const minTurn = spec.rolloutMinTurn ?? 10;
  if (canPot && (turn >= minTurn || (obs.hand || []).length <= 2 || unk <= 6) && !asks.length) {
    return { type: "initiate_pot_guess", forced: false };
  }
  if (asks.length) {
    const best = asks
      .map((a) => ({ a, t: tightness(obs, a.cardId, spec) }))
      .sort((x, y) => x.t - y.t || (x.a.cardId < y.a.cardId ? -1 : 1))[0];
    return best.a;
  }
  if (canPot && (turn >= minTurn || (obs.hand || []).length <= 2 || unk <= 6)) {
    return { type: "initiate_pot_guess", forced: false };
  }
  if (guesses.length) return guesses[0];
  if (canPot) return { type: "initiate_pot_guess", forced: false };
  if (legal.length) return legal[rng.int(legal.length)];
  return { type: "initiate_pot_guess", forced: true };
}

export function terminalObjective(state, viewer, objective) {
  const res = state.result || {};
  if (objective === "house") return houseValueFromState(state, viewer);
  if (objective === "match") {
    const scores = res.scores || [0, 0];
    const own = scores[viewer] ?? 0;
    const opp = scores[other(viewer)] ?? 0;
    return own - opp;
  }
  return res.winner === viewer ? 1 : 0;
}

function leafEstimate(state, viewer, objective) {
  // Game not over: small prior, slightly positive if we are first to pot next.
  if (objective === "match" || objective === "house") return 0;
  return 0.15;
}

/**
 * Roll a realized state to the end with fastPolicy, using `rng`.
 * `firstAction`, if given, is forced as the opening move (must be legal).
 */
export function rollout(state, viewer, rng, spec, firstAction) {
  const objective = spec.objective === "match" || spec.objective === "house" ? spec.objective : "win";
  const maxSteps = spec.rolloutMaxSteps ?? 80;
  let g = state;
  if (firstAction) {
    try {
      g = applyAction(g, firstAction, { check: false });
    } catch {
      return { value: objective === "match" ? 0 : 0, ok: false };
    }
  }
  for (let i = 0; i < maxSteps && g.phase !== PHASE.GAME_OVER; i++) {
    const obs = observe(g, g.currentPlayer);
    let action;
    try {
      action = fastPolicy(obs, rng, spec);
    } catch {
      return { value: leafEstimate(g, viewer, objective), ok: false };
    }
    try {
      g = applyAction(g, action, { check: false });
    } catch {
      return { value: leafEstimate(g, viewer, objective), ok: false };
    }
  }
  if (g.phase !== PHASE.GAME_OVER) return { value: leafEstimate(g, viewer, objective), ok: false };
  return { value: terminalObjective(g, viewer, objective), ok: true };
}

function pickLooTriple(worlds, heldOutIndex, objective) {
  // Choose the triple that maximizes mean objective on worlds ≠ heldOutIndex,
  // treating the current player as first guesser and the opponent as naming a
  // cheap heuristic reply (the world's own MAP is unknown to them; use a
  // frequency-based reply). For speed we score first-guess only: if k===3,
  // official match margin is 3 and win is 1; else assume opponent scores
  // the mode of remaining cards (approx: expected second = 1.0 baseline).
  const counts = new Map();
  for (let i = 0; i < worlds.length; i++) {
    if (i === heldOutIndex) continue;
    const key = potKey(worlds[i].pot);
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  let best = null;
  let bestScore = -Infinity;
  for (const [key, n] of counts) {
    const triple = key.split(",");
    let score = 0;
    let denom = 0;
    for (let i = 0; i < worlds.length; i++) {
      if (i === heldOutIndex) continue;
      denom += 1;
      const k = countCorrect(triple, worlds[i].pot);
      if (objective === "house") {
        // Conservative: if they copy us, union = our correct cards, house = 3-k,
        // opp ≈ k on a copy. Margin k - max(k, 3-k). A 3/3 still scores 3.
        score += k === 3 ? 3 : k - Math.max(k === 3 ? 0 : Math.min(k, 2), 3 - k);
      } else if (objective === "match") {
        score += k === 3 ? 3 : k - 1; // assume ~1 card for the second guesser
      } else {
        score += k === 3 || k >= 2 ? 1 : k >= 1 ? 0.4 : 0;
      }
    }
    const ev = denom ? score / denom : -1;
    if (ev > bestScore) {
      bestScore = ev;
      best = triple;
    }
  }
  return best;
}

function looInitiateValue(worlds, objective) {
  // Leave-one-out: for world i, pick a triple on the other worlds, score it on i.
  if (worlds.length < 2) return { ev: -1, p3: 0 };
  let ev = 0;
  let p3 = 0;
  for (let i = 0; i < worlds.length; i++) {
    const triple = pickLooTriple(worlds, i, objective);
    if (!triple) continue;
    const k = countCorrect(triple, worlds[i].pot);
    if (k === 3) p3 += 1;
    if (objective === "house") ev += k === 3 ? 3 : k - Math.max(k === 3 ? 0 : Math.min(k, 2), 3 - k);
    else if (objective === "match") ev += k === 3 ? 3 : k - 1;
    else ev += k === 3 || k >= 2 ? 1 : k >= 1 ? 0.4 : 0;
  }
  return { ev: ev / worlds.length, p3: p3 / worlds.length };
}

export function v3Choose(obs, rng, spec = GROUPS_V3_SPEC) {
  if (!rng) rng = makeRng(1);
  const t0 =
    typeof performance !== "undefined" && performance.now ? performance.now() : Date.now();
  const thinkMs = spec.thinkMs ?? 800;

  if (obs.currentPlayer !== obs.viewer) throw new Error("v3Choose called off-turn");

  const belief = beliefForV3(obs, rng, spec);
  const finish = (a) => {
    const tagged = tagPotGuess(a, obs, belief);
    if (spec.trace && tagged && tagged.type === "pot_guess") {
      spec.trace.potGuess = {
        kind: tagged._potKind || "map",
        cards: (tagged.cards || []).slice(),
        map: tagged._mapCards ? tagged._mapCards.slice() : null,
        ev: tagged._potEv ?? null,
        evMap: tagged._potEvMap ?? null,
        role: obs.phase === PHASE.POT_GUESS_SECOND ? "second" : "first",
      };
    }
    return tagged;
  };
  if (spec.trace && belief.ok) {
    spec.trace.entropy = potEntropy(belief);
    spec.trace.turn = obs.turnNumber;
    spec.trace.phase = obs.phase;
  }

  const legal = (obs.legalActions || []).filter((a) => a.type !== "pot_guess_needed");

  function potTriple() {
    const map = belief.ok ? mostProbableTriple(belief) : null;
    const cards = map && map.length === 3 ? map : fallbackTriple(obs, rng);
    return { type: "pot_guess", cards, _potKind: "map", _mapCards: map || null };
  }

  // legalActions() returns only a "pot_guess_needed" marker in pot phases.
  if (obs.phase === PHASE.POT_GUESS_FIRST || obs.phase === PHASE.POT_GUESS_SECOND) {
    // Still run lookahead over candidate triples when we can.
  } else if (!legal.length) {
    return finish(potTriple()); // should not happen on a real turn; never invent initiate
  }

  const forcedInit = legal.find((a) => a.type === "initiate_pot_guess" && (a.forced || (obs.hand && obs.hand.length === 0) || obs.forcedPotGuess));
  if (obs.phase === PHASE.PLAYER_TURN && forcedInit && (obs.forcedPotGuess || (obs.hand && obs.hand.length === 0))) {
    return { type: "initiate_pot_guess", forced: true };
  }

  // Always-legal fallback.
  const fallback = () => {
    if (obs.phase === PHASE.POT_GUESS_FIRST || obs.phase === PHASE.POT_GUESS_SECOND) return potTriple();
    if (obs.phase === PHASE.AWAITING_RESPONSE) {
      const acts = legal.filter((a) => a.type === "respond");
      if (!acts.length) throw new Error("v3: no legal responses");
      return honestRespond(obs, acts, spec);
    }
    const candidates = pruneActions(obs, belief, spec, rng);
    candidates.sort((a, b) => cheapActionScore(obs, b, belief, spec) - cheapActionScore(obs, a, belief, spec));
    const pick = candidates[0] || legal[0];
    if (pick) return pick;
    const init = legal.find((a) => a.type === "initiate_pot_guess");
    if (init) return init;
    throw new Error("v3: no legal fallback");
  };

  if (!spec.useLookahead || !belief.ok) return finish(fallback());

  const worlds = sampleWeightedWorlds(belief, spec.lookaheadK ?? 16, rng);
  const realized = [];
  for (const w of worlds) {
    const st = realizeWorld(obs, w);
    if (st) realized.push({ w, st });
  }
  if (realized.length < 2) return finish(fallback());

  const objective = spec.objective === "match" || spec.objective === "house" ? spec.objective : "win";
  let candidates = pruneActions(obs, belief, spec, rng);

  // Don't even consider unforced pots before minTurnToPot — leftover of the
  // in-sample overfit that caused turn-1 pots — unless lookahead is clearly
  // running on a late/forced position.
  const minTurn = spec.minTurnToPot ?? 4;
  if ((obs.turnNumber ?? 1) < minTurn && !obs.forcedPotGuess) {
    candidates = candidates.filter((a) => a.type !== "initiate_pot_guess" && a.type !== "pot_guess");
    if (!candidates.length) return finish(fallback());
  }

  // Common random numbers: one seed per realized world, reused for every action.
  const worldSeeds = realized.map((_, i) => seedToInt(rng.int(0xffffffff) ^ Math.imul(i + 1, 0x9e3779b9)));

  const scores = candidates.map((a) => ({ a, sum: 0, n: 0 }));

  // Special-case initiate: mix rollout value with a conservative LOO pot-now
  // estimate so a triple that only fits the sampled worlds cannot dominate.
  const loo = candidates.some((a) => a.type === "initiate_pot_guess" || a.type === "pot_guess")
    ? looInitiateValue(
        realized.map((r) => r.w),
        objective,
      )
    : null;

  for (let ci = 0; ci < scores.length; ci++) {
    const action = scores[ci].a;
    // For initiate, first play initiate, then (on POT_GUESS_FIRST) play the
    // LOO triple for that world so the opening guess is not in-sample.
    for (let wi = 0; wi < realized.length; wi++) {
      const now = (typeof performance !== "undefined" && performance.now ? performance.now() : Date.now()) - t0;
      if (now > thinkMs && ci > 0 && scores[ci].n === 0 && scores[0].n > 0) break;
      const wrng = makeRng(worldSeeds[wi]);
      let value;
      if (action.type === "initiate_pot_guess") {
        const r1 = rollout(realized[wi].st, obs.viewer, wrng, spec, action);
        value = r1.value;
        // Blend with conservative LOO (held-out) pot-now so overfit MAP can't win.
        if (loo && loo.ev > -1) {
          const scale = objective === "match" ? 1 : 1;
          value = 0.6 * value + 0.4 * loo.ev * (scale);
        }
      } else if (action.type === "pot_guess") {
        // Held-out: score this fixed triple on world wi (not used to pick it
        // if we also have other worlds). Just roll it out.
        const r1 = rollout(realized[wi].st, obs.viewer, wrng, spec, action);
        value = r1.value;
      } else {
        const r1 = rollout(realized[wi].st, obs.viewer, wrng, spec, action);
        value = r1.value;
      }
      scores[ci].sum += value;
      scores[ci].n += 1;
    }
  }

  let best = scores[0];
  for (const s of scores) {
    const ev = s.n ? s.sum / s.n : -Infinity;
    const bestEv = best.n ? best.sum / best.n : -Infinity;
    if (ev > bestEv) best = s;
  }
  if (spec.trace) {
    spec.trace.lookahead = {
      worlds: realized.length,
      candidates: scores.map((s) => ({ key: actionKey(s.a), ev: s.n ? s.sum / s.n : null, n: s.n })),
      picked: actionKey(best.a),
    };
  }
  const picked = best && best.n ? best.a : fallback();
  return finish(picked);
}

function tagPotGuess(action, obs, belief) {
  if (!action || action.type !== "pot_guess" || !action.cards) return action;
  const map = action._mapCards || (belief && belief.ok ? mostProbableTriple(belief) : null);
  const kind = action._potKind || classifyPotGuess(action.cards, obs, map);
  let ev = action._potEv, evMap = null;
  if (belief && belief.ok && obs.phase === PHASE.POT_GUESS_FIRST) {
    ev = evFirstGuessWithUpdate(belief, action.cards).ev;
    if (map && map.length === 3) evMap = evFirstGuessWithUpdate(belief, map).ev;
  }
  if (obs && obs._traceBag) {
    obs._traceBag.potGuess = { kind, cards: action.cards.slice(), map: map ? map.slice() : null, ev, evMap, role: obs.phase === PHASE.POT_GUESS_SECOND ? "second" : "first" };
  }
  return { ...action, _potKind: kind, _mapCards: map || null, _potEv: ev, _potEvMap: evMap };
}

export { honestRespond };
