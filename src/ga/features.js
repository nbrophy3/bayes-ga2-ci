/**
 * GA policy features. Observation-only: every input is computed from
 * observe(state, viewer) plus a belief inferred from that observation.
 *
 * candidates(obs, rng, genes) -> { cands: [{action, kind, x: Float64Array}], meta }
 * Each candidate's x = [global features | action features] (length N_IN).
 */
import { allCardIds, parseCardId, validResponseRanks } from "../cards.js";
import { PHASE, scoreContest, countCorrect } from "../engine.js";
import { inferBelief, mostProbableTriple, locationProb } from "../strategy/belief.js";
import { groupOfRank, isHubRank, tightnessOfRank } from "../strategy/groups.js";
import { liveTightness } from "../strategy/counts.js";
import { potEntries, evFirstGuess, potKey } from "../strategy/pot.js";
import { deceptivePotCandidates, classifyPotGuess } from "../strategy/v3.js";

export const N_GLOBAL = 22;
export const N_ACTION = 46;
export const N_IN = N_GLOBAL + N_ACTION;

export const BELIEF_OPTS = { exactMax: 40_000, samples: 1200 };
const POT_TRUNC = 150;
const ALL = allCardIds();

function other(p) {
  return p === 0 ? 1 : 0;
}
const rankOf = (id) => parseCardId(id).rank;

/** Cards the opponent can be sure are not hidden in their unknowns (public to both). */
function publicToBoth(obs) {
  const s = new Set();
  for (const id of Object.keys(obs.cards || {})) {
    const c = obs.cards[id];
    const mineHidden =
      (c.location === "HAND" && c.owner === obs.viewer) ||
      (c.location === "TABLE_FACE_DOWN" && c.owner === obs.viewer);
    if (!mineHidden) s.add(id);
  }
  for (const ev of obs.history || []) if (ev.stolenCardId) s.add(ev.stolenCardId);
  return s;
}

/**
 * Evidence from the opponent's card guesses.
 *  implied[c]: their correct guesses on my responses with few alternatives —
 *    "a 50-50 hit implies they hold the other card".
 *  namedWrong[c]: cards they named and missed — honest => not in their hand.
 */
export function opponentEvidence(obs) {
  const opp = other(obs.viewer);
  const implied = {};
  const namedWrong = {};
  let guesses = 0, wrong = 0, bluffsSeen = 0;
  const myHand = new Set(obs.hand || []);
  const pub = publicToBoth(obs);
  const stackById = new Map((obs.stacks || []).map((s) => [s.id, s]));
  for (const ev of obs.history || []) {
    if (ev.type !== "guess_card" || ev.player !== opp) continue;
    guesses += 1;
    const st = stackById.get(ev.stackId);
    if (!ev.correct) {
      wrong += 1;
      namedWrong[ev.namedCardId] = (namedWrong[ev.namedCardId] || 0) + 1;
      const c = obs.cards[ev.namedCardId];
      if (c && c.owner === opp) bluffsSeen += 1;
      continue;
    }
    if (!st) continue;
    const valid = validResponseRanks(rankOf(st.questionCard));
    const alts = ALL.filter(
      (id) => id !== ev.actualCardId && valid.includes(rankOf(id)) && !myHand.has(id) && !(pub.has(id) && obs.cards[id] && obs.cards[id].owner !== opp),
    );
    if (alts.length && alts.length <= 3) for (const a of alts) implied[a] = (implied[a] || 0) + 1 / alts.length;
  }
  return { implied, namedWrong, guesses, wrong, bluffsSeen };
}

function eligibleStacks(obs) {
  return (obs.stacks || []).filter((s) => s.response && s.response.eligibleGuess);
}
function myHiddenStacks(obs) {
  return (obs.stacks || []).filter((s) => s.response && !s.response.revealed && s.response.owner === obs.viewer);
}

function v1RespondCost(hand, cardId) {
  const rank = rankOf(cardId);
  const group = groupOfRank(rank);
  const copiesRank = hand.filter((id) => rankOf(id) === rank).length;
  const copiesGroup = group ? hand.filter((id) => group.ranks.includes(rankOf(id))).length : copiesRank;
  const hub = isHubRank(rank);
  let cost = 0;
  if (hub) cost += 5;
  if (copiesGroup === 1) cost += 4;
  if (copiesRank === 1) cost += 1;
  cost -= copiesRank;
  cost -= tightnessOfRank(rank) * 0.1;
  return { cost, hub, emptiesGroup: copiesGroup === 1, emptiesRank: copiesRank === 1, copiesRank };
}

function askScoreV1(hand, cardId) {
  const rank = rankOf(cardId);
  const tight = tightnessOfRank(rank);
  const group = groupOfRank(rank);
  const heldInGroup = group ? hand.filter((id) => group.ranks.includes(rankOf(id))).length : 0;
  const heldThisRank = hand.filter((id) => rankOf(id) === rank).length;
  const whole = group && heldInGroup === group.size;
  const hub = isHubRank(rank);
  let score = tight * 10;
  if (whole) score += 50;
  if (hub) score += 8;
  if (group && group.type === "self1" && heldThisRank === 1) score -= 3;
  if (group && group.type === "clique2" && heldInGroup >= 3) score -= 2;
  if (tight > 1 && heldThisRank === 1 && !hub) score += 1;
  return { score, heldInGroup, heldThisRank, whole, hub, group };
}

export function beliefOf(obs, rng) {
  return inferBelief(obs, { ...BELIEF_OPTS, rng });
}

/** Shared per-decision context. */
export function context(obs, rng, genes = {}) {
  const belief = beliefOf(obs, rng);
  const pots = potEntries(belief);
  const potsT = pots.slice(0, POT_TRUNC);
  let tot = 0;
  for (const t of potsT) tot += t.p;
  if (tot > 0) for (const t of potsT) t.p = t.p / tot;
  const map = mostProbableTriple(belief);
  const ev = opponentEvidence(obs);
  const trust = genes.trust ?? 0;
  const pPot = (id) => (belief.p && belief.p[id] ? belief.p[id].pot || 0 : obs.pot ? 0 : 0);
  const pAdj = (id) => {
    const base = pPot(id);
    const f = Math.exp(trust * (0.7 * (ev.namedWrong[id] || 0) - 1.0 * (ev.implied[id] || 0)));
    return Math.min(1, base * f);
  };
  let pMap = 0;
  if (map && belief.totalWeight) pMap = (belief.potCounts.get(map.slice().sort().join(",")) || 0) / belief.totalWeight;
  let ent = 0;
  for (const t of pots) if (t.p > 0) ent -= t.p * Math.log2(t.p);
  const unknown = 26 - Object.keys(obs.cards || {}).length;
  const pub = publicToBoth(obs);
  // Opponent's best chance to name one of my hidden responses.
  let oppMaxGuessP = 0;
  for (const s of myHiddenStacks(obs)) {
    const valid = validResponseRanks(rankOf(s.questionCard));
    const n = ALL.filter((id) => valid.includes(rankOf(id)) && !pub.has(id)).length;
    oppMaxGuessP = Math.max(oppMaxGuessP, n ? 1 / n : 1);
  }
  const g = new Float64Array(N_GLOBAL);
  const hand = obs.hand || [];
  g[0] = 1;
  g[1] = (obs.turnNumber || 1) / 20;
  g[2] = hand.length / 12;
  g[3] = (obs.opponentHandSize || 0) / 12;
  g[4] = unknown / 26;
  g[5] = obs.potGuessUsed && obs.potGuessUsed[obs.viewer] ? 1 : 0;
  g[6] = obs.viewer === 0 ? 1 : 0;
  g[7] = pMap;
  g[8] = map ? map.reduce((a, id) => a + pPot(id), 0) / 3 : 0;
  g[9] = ent / 10;
  g[10] = eligibleStacks(obs).length / 4;
  g[11] = myHiddenStacks(obs).length / 4;
  g[12] = oppMaxGuessP;
  g[13] = ev.guesses ? ev.wrong / ev.guesses : 0;
  g[14] = Math.min(ev.bluffsSeen, 3) / 3;
  g[15] = Math.min(Object.keys(ev.implied).length, 4) / 4;
  g[16] = obs.phase === PHASE.PLAYER_TURN ? 1 : 0;
  g[17] = obs.phase === PHASE.AWAITING_RESPONSE ? 1 : 0;
  g[18] = obs.phase === PHASE.POT_GUESS_FIRST ? 1 : 0;
  g[19] = obs.phase === PHASE.POT_GUESS_SECOND ? 1 : 0;
  g[20] = obs.forcedPotGuess ? 1 : 0;
  g[21] = Math.min(ev.guesses, 4) / 4;
  return { obs, belief, pots: potsT, map, ev, pPot, pAdj, pMap, g, pub, hand };
}

function vec(ctx) {
  const x = new Float64Array(N_IN);
  x.set(ctx.g, 0);
  return x;
}
const A = N_GLOBAL; // action offset

function askCand(ctx, cardId) {
  const x = vec(ctx);
  const { hand, obs, belief } = ctx;
  const s = askScoreV1(hand, cardId);
  const valid = validResponseRanks(rankOf(cardId));
  let expOpp = 0;
  for (const id of ALL) if (valid.includes(rankOf(id))) expOpp += locationProb(belief, id).oppHand || 0;
  x[A + 0] = 1;
  x[A + 6] = liveTightness(obs, cardId) / 6;
  x[A + 7] = tightnessOfRank(rankOf(cardId)) / 3;
  x[A + 8] = s.hub ? 1 : 0;
  x[A + 9] = s.group ? s.heldInGroup / s.group.size : 0;
  x[A + 10] = s.heldThisRank / 2;
  x[A + 11] = s.whole ? 1 : 0;
  x[A + 12] = Math.min(expOpp, 4) / 4;
  x[A + 13] = Math.exp(-expOpp);
  x[A + 14] = s.score / 70;
  return { action: { type: "ask", cardId }, kind: "ask", x };
}

function respondCands(ctx, acts) {
  const { hand, pub } = ctx;
  const costs = acts.map((a) => v1RespondCost(hand, a.cardId));
  const minCost = Math.min(...costs.map((c) => c.cost));
  return acts.map((a, i) => {
    const x = vec(ctx);
    const c = costs[i];
    const valid = validResponseRanks(rankOf(ctx.obs.pendingQuestion.questionCard));
    const n = ALL.filter((id) => valid.includes(rankOf(id)) && !pub.has(id)).length;
    x[A + 1] = 1;
    x[A + 15] = c.cost / 10;
    x[A + 16] = c.hub ? 1 : 0;
    x[A + 17] = c.emptiesGroup ? 1 : 0;
    x[A + 18] = c.emptiesRank ? 1 : 0;
    x[A + 19] = c.copiesRank / 2;
    x[A + 20] = n ? 1 / n : 1;
    x[A + 21] = c.cost === minCost ? 1 : 0;
    x[A + 45] = liveTightness(ctx.obs, a.cardId) / 6;
    return { action: { type: "respond", cardId: a.cardId }, kind: c.cost === minCost ? "respond-v1" : "respond-alt", x };
  });
}

function guessCands(ctx) {
  const out = [];
  const { obs, belief, hand, pub } = ctx;
  const handSet = new Set(hand);
  for (const s of eligibleStacks(obs)) {
    const valid = validResponseRanks(rankOf(s.questionCard));
    const probs = [];
    for (const id of ALL) {
      if (!valid.includes(rankOf(id))) continue;
      const p = (belief.p && belief.p[id] && belief.p[id].hidden[s.id]) || 0;
      if (p > 0) probs.push({ id, p });
    }
    probs.sort((a, b) => b.p - a.p);
    const best = probs[0] ? probs[0].p : 0;
    const second = probs[1] ? probs[1].p : 0;
    const pubAlts = ALL.filter((id) => valid.includes(rankOf(id)) && !pub.has(id)).length;
    const heldAlts = hand.filter((id) => valid.includes(rankOf(id))).length;
    const mk = (id, p, bluff, isBest) => {
      const x = vec(ctx);
      x[A + 2] = 1;
      x[A + 22] = p;
      x[A + 23] = isBest ? best - second : p - best;
      x[A + 24] = bluff ? 1 : 0;
      x[A + 25] = 1 - p;
      x[A + 26] = hand.length <= 1 ? 1 - p : 0;
      x[A + 27] = pubAlts > 1 ? heldAlts / (pubAlts - 1) : 0;
      x[A + 28] = isBest ? 1 : 0;
      x[A + 29] = Math.min(probs.length, 6) / 6;
      x[A + 44] = pubAlts > 1 ? p / (pubAlts - 1) : 0; // leak sharpness of a hit
      return {
        action: { type: "guess_card", stackId: s.id, namedCardId: id },
        kind: bluff ? "card-bluff" : p < 0.6 ? "card-risky" : "card-confident",
        p,
        x,
      };
    };
    probs.slice(0, 3).forEach((c, i) => out.push(mk(c.id, c.p, false, i === 0)));
    const own = hand.filter((id) => valid.includes(rankOf(id)) && handSet.has(id)).slice(0, 2);
    for (const id of own) out.push(mk(id, 0, true, false));
  }
  return out;
}

function potFeatures(ctx, cards, kind, role) {
  const x = vec(ctx);
  const { pots, obs, map } = ctx;
  let p3 = 0, p2 = 0, eC = 0;
  for (const t of pots) {
    const k = countCorrect(cards, t.cards);
    eC += t.p * k;
    if (k === 3) p3 += t.p;
    if (k >= 2) p2 += t.p;
  }
  let ev = 0;
  if (role === "second" && obs.firstPotGuess) {
    for (const t of pots) {
      const sc = scoreContest(obs.firstPotGuess, cards, t.cards);
      ev += t.p * (sc.winner === "second" ? 1 : sc.winner === "first" ? -1 : 0);
    }
  } else if (pots.length) {
    ev = evFirstGuess(null, cards, { pots, maxCands: 10 }).ev;
  }
  const hand = new Set(ctx.hand);
  const ranks = cards.map(rankOf);
  const heard = obs.firstPotGuess ? new Set(obs.firstPotGuess) : null;
  let adj = 0, impl = 0, nw = 0;
  for (const id of cards) {
    adj += ctx.pAdj(id);
    impl += ctx.ev.implied[id] || 0;
    nw += ctx.ev.namedWrong[id] || 0;
  }
  x[A + (role === "second" ? 5 : 4)] = 1;
  x[A + 34] = adj / 3;
  x[A + 35] = p3;
  x[A + 36] = p2;
  x[A + 37] = ev;
  x[A + 38] = map && potKey(map) === potKey(cards) ? 1 : 0;
  x[A + 39] = cards.filter((id) => hand.has(id)).length / 3;
  x[A + 40] = new Set(ranks).size < 3 ? 1 : 0;
  x[A + 41] = heard ? cards.filter((id) => heard.has(id)).length / 3 : 0;
  x[A + 42] = Math.min(impl, 3) / 3;
  x[A + 43] = Math.min(nw, 3) / 3;
  x[A + 32] = eC / 3;
  x[A + 33] = kind === "bluff" ? 1 : 0;
  return { action: { type: "pot_guess", cards: cards.slice() }, kind: `pot-${kind}`, x, ev };
}

function potCands(ctx, role) {
  const { obs, belief, map } = ctx;
  const out = [];
  const seen = new Set();
  const add = (cards, kind) => {
    if (!cards || cards.length !== 3 || new Set(cards).size !== 3) return;
    const k = potKey(cards);
    if (seen.has(k)) return;
    seen.add(k);
    out.push(potFeatures(ctx, cards, kind, role));
  };
  if (role === "second" && obs.firstPotGuess) {
    const heard = obs.firstPotGuess;
    add(heard, "copy");
    const marg = Object.keys(belief.p || {})
      .map((id) => ({ id, p: belief.p[id].pot || 0 }))
      .sort((a, b) => b.p - a.p)
      .slice(0, 6);
    for (let i = 0; i < 3; i++) for (const m of marg.slice(0, 3)) {
      if (heard.includes(m.id)) continue;
      const h = heard.slice();
      h[i] = m.id;
      add(h, "heard-swap");
    }
  }
  for (const c of deceptivePotCandidates(obs, belief, { topN: 4 })) add(c.cards, c.kind);
  if (!out.length) {
    // Degenerate belief: any three unknown-or-not-mine cards.
    const hand = new Set(ctx.hand);
    const pool = ALL.filter((id) => !hand.has(id));
    add(pool.slice(0, 3), "fallback");
  }
  return out;
}

function initPotCand(ctx) {
  const x = vec(ctx);
  const { pots, map } = ctx;
  let evMap = -1;
  if (map && pots.length) evMap = evFirstGuess(null, map, { pots, maxCands: 10 }).ev;
  x[A + 3] = 1;
  x[A + 30] = evMap;
  x[A + 31] = ctx.pMap;
  x[A + 32] = map ? map.reduce((a, id) => a + ctx.pAdj(id), 0) / 3 : 0;
  x[A + 33] = ctx.hand.length <= 2 ? 1 : 0;
  return { action: { type: "initiate_pot_guess", forced: false }, kind: "init-pot", x, evMap };
}

/** Build every scored candidate for the current decision. */
export function candidates(obs, rng, genes = {}) {
  const legal = obs.legalActions || [];
  if (obs.phase === PHASE.PLAYER_TURN) {
    const forced = legal.find((a) => a.type === "initiate_pot_guess" && a.forced);
    if (forced) return { forced: forced, cands: [] };
  }
  const ctx = context(obs, rng, genes);
  let cands = [];
  if (obs.phase === PHASE.AWAITING_RESPONSE) {
    cands = respondCands(ctx, legal.filter((a) => a.type === "respond"));
  } else if (obs.phase === PHASE.POT_GUESS_FIRST) {
    cands = potCands(ctx, "first");
  } else if (obs.phase === PHASE.POT_GUESS_SECOND) {
    cands = potCands(ctx, "second");
  } else {
    for (const a of legal) if (a.type === "ask") cands.push(askCand(ctx, a.cardId));
    cands.push(...guessCands(ctx));
    if (legal.some((a) => a.type === "initiate_pot_guess")) cands.push(initPotCand(ctx));
  }
  return { cands, ctx };
}

/** Feature vector for an arbitrary legal action (used to add a base bot's choice in cloning). */
export function featuresForAction(obs, ctx, action) {
  if (action.type === "ask") return askCand(ctx, action.cardId);
  if (action.type === "respond") {
    const acts = (obs.legalActions || []).filter((a) => a.type === "respond");
    return respondCands(ctx, acts).find((c) => c.action.cardId === action.cardId);
  }
  if (action.type === "initiate_pot_guess") return initPotCand(ctx);
  if (action.type === "pot_guess") {
    const role = obs.phase === PHASE.POT_GUESS_SECOND ? "second" : "first";
    return potFeatures(ctx, action.cards, classifyPotGuess(action.cards, obs, ctx.map), role);
  }
  if (action.type === "guess_card") {
    const s = (obs.stacks || []).find((st) => st.id === (action.stackId ?? action.targetId));
    const p = (ctx.belief.p && ctx.belief.p[action.namedCardId] && ctx.belief.p[action.namedCardId].hidden[s.id]) || 0;
    const bluff = (obs.hand || []).includes(action.namedCardId);
    const x = vec(ctx);
    x[A + 2] = 1;
    x[A + 22] = p;
    x[A + 24] = bluff ? 1 : 0;
    x[A + 25] = 1 - p;
    x[A + 26] = (obs.hand || []).length <= 1 ? 1 - p : 0;
    return { action: { type: "guess_card", stackId: s.id, namedCardId: action.namedCardId }, kind: bluff ? "card-bluff" : "card-risky", p, x };
  }
  return null;
}

export function actionKey(a) {
  if (!a) return "";
  if (a.type === "ask" || a.type === "respond") return `${a.type}:${a.cardId}`;
  if (a.type === "guess_card") return `g:${a.stackId ?? a.targetId}:${a.namedCardId}`;
  if (a.type === "initiate_pot_guess") return "init";
  if (a.type === "pot_guess") return `pot:${potKey(a.cards)}`;
  return a.type;
}
