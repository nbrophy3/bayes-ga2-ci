/**
 * Kept features: exact pot belief, hand sizes, seat, phase, match score /
 * first-move, plus a cheap lookahead scalar. No v1/v3 handmade scores,
 * no opponent-summary/trend inputs, no deception metric.
 */
import { allCardIds, parseCardId } from "../cards.js";
import { PHASE, countCorrect } from "../engine.js";
import { inferBelief, mostProbableTriple, locationProb, unknownIdsFromObs } from "../strategy/belief.js";
import { potEntries, guessCandidates, potKey } from "../strategy/pot.js";
import { liveTightness } from "../strategy/counts.js";
import { encodeHistory, cardFeat, cardSlots, validNamed } from "./encode.js";
import { G_DIM, C_DIM, HEAD, LAYOUT_V4 } from "./gru.js";
import { lookScore, evOfPot, hiddenP } from "./look.js";
import { exposure } from "../strategy/oppread.js";

export const BELIEF_OPTS = { exactMax: 30_000, samples: 800 };
const ALL = allCardIds();

let FEAT = { G: G_DIM, C: C_DIM, L: LAYOUT_V4 };
// Opponent-model params for the decision being built (v5 genomes only; null = off).
let READ = null;

function setFeatLayout(layout) {
  const L = layout || LAYOUT_V4;
  FEAT = { G: L.G_DIM, C: L.C_DIM, L };
}

/** `read` = { beta, respMix } from v5 genes; absent/zero => the old uniform belief. */
export function beliefOf(obs, rng, read = null) {
  if (read && (read.betaName || read.betaPlay)) {
    // Guarded: any error or non-finite posterior falls back to the plain belief for
    // this decision and is flagged (counted per gen; the watchdog check acts on it).
    let b = null;
    try {
      b = inferBelief(obs, { ...BELIEF_OPTS, rng, oppRead: read });
    } catch {
      b = null;
    }
    if (b && b.ok !== false && Number.isFinite(b.totalWeight) && b.totalWeight > 0) return b;
    const u = inferBelief(obs, { ...BELIEF_OPTS, rng });
    u.readError = true;
    return u;
  }
  return inferBelief(obs, { ...BELIEF_OPTS, rng });
}

export function matchGlob(match = {}) {
  return {
    myScore: match.myScore ?? 0,
    oppScore: match.oppScore ?? 0,
    games: match.games ?? 0,
    firstMove: match.firstMove ? 1 : 0,
    points: match.points ? 1 : 0,
    perfect: match.perfect ? 1 : 0,
    countReveal: match.countReveal ? 1 : 0,
  };
}

export function globalFeatures(obs, belief, match = {}) {
  const g = new Float64Array(FEAT.G);
  const map = mostProbableTriple(belief);
  let pMap = 0;
  if (map && belief.totalWeight) pMap = (belief.potCounts.get(map.slice().sort().join(",")) || 0) / belief.totalWeight;
  let ent = 0;
  for (const t of potEntries(belief)) if (t.p > 0) ent -= t.p * Math.log2(t.p);
  const unknown = unknownIdsFromObs(obs).length;
  const stacks = obs.stacks || [];
  const eligible = stacks.filter((s) => s.response && s.response.eligibleGuess).length;
  const myHidden = stacks.filter((s) => s.response && !s.response.revealed && s.response.owner === obs.viewer).length;
  const m = matchGlob(match);
  g[0] = 1;
  g[1] = (obs.turnNumber || 1) / 20;
  g[2] = (obs.hand || []).length / 12;
  g[3] = (obs.opponentHandSize || 0) / 12;
  g[4] = unknown / 26;
  g[5] = obs.viewer === obs.firstPlayer ? 1 : 0;
  g[6] = obs.viewer === 0 ? 1 : 0;
  g[7] = obs.phase === PHASE.PLAYER_TURN ? 1 : 0;
  g[8] = obs.phase === PHASE.AWAITING_RESPONSE ? 1 : 0;
  g[9] = obs.phase === PHASE.POT_GUESS_FIRST ? 1 : 0;
  g[10] = obs.phase === PHASE.POT_GUESS_SECOND ? 1 : 0;
  g[11] = obs.potGuessUsed && obs.potGuessUsed[obs.viewer] ? 1 : 0;
  g[12] = obs.potGuessUsed && obs.potGuessUsed[obs.viewer === 0 ? 1 : 0] ? 1 : 0;
  g[13] = obs.forcedPotGuess ? 1 : 0;
  g[14] = pMap;
  g[15] = ent / 10;
  g[16] = eligible / 4;
  g[17] = myHidden / 4;
  g[18] = m.myScore / 10;
  g[19] = m.oppScore / 10;
  g[20] = m.perfect ? m.games / 10 : m.games / 30;
  g[21] = m.firstMove;
  g[22] = m.points;
  g[23] = m.countReveal;
  g[24] = obs.firstPotCorrect != null ? 1 : 0;
  g[25] = obs.firstPotCorrect != null ? obs.firstPotCorrect / 3 : 0;
  g[26] = belief.ok ? 1 : 0;
  g[27] = Math.min(stacks.length, 12) / 12;
  g[28] = m.perfect;
  if (FEAT.G > 32) {
    const target = 10;
    const maxG = m.perfect ? 10 : 30;
    const my = m.myScore ?? 0, opp = m.oppScore ?? 0, games = m.games ?? 0;
    g[32] = Math.max(0, target - my) / target;
    g[33] = Math.max(0, target - opp) / target;
    g[34] = Math.max(0, maxG - games) / maxG;
    g[35] = Math.max(-1, Math.min(1, (my - opp) / target));
    const rec = match.oppRec;
    if (rec && rec.games > 0) {
      g[36] = 1;
      g[37] = rec.potInits / rec.games;
      g[38] = rec.potInits ? (rec.initTurnSum / rec.potInits) / 10 : 0;
      g[39] = rec.lastInitTurn / 10;
      g[40] = rec.potResolved ? (rec.potCardsSum / rec.potResolved) / 3 : 0;
      g[41] = rec.lastPotCards / 3;
      g[42] = rec.cg ? rec.cgHit / rec.cg : 0;
      g[43] = Math.min(rec.cg, 20) / 20;
      const askN = rec.askN || 0;
      for (let i = 0; i < 13; i++) g[44 + i] = askN ? (rec.askRanks[i] || 0) / askN : 0;
    }
  }
  if (READ && FEAT.G > 60) {
    // Opponent-model summary for the torso: active, how much reads reshaped the
    // belief (1 - effective-sample fraction), how readable the opponent looked.
    const rs = belief.readStats;
    g[57] = 1;
    g[58] = rs ? Math.max(0, Math.min(1, 1 - rs.ess)) : 0;
    g[59] = rs ? Math.max(-1, Math.min(1, rs.meanLL)) : 0;
    g[60] = rs ? Math.min(rs.nEvents, 20) / 20 : 0;
  }
  return { g, map, pMap, ent };
}

const LT_MEMO = new WeakMap();
function liveTightFn(obs) {
  let m = LT_MEMO.get(obs);
  if (!m) { m = new Map(); LT_MEMO.set(obs, m); }
  return (id) => {
    let v = m.get(id);
    if (v === undefined) { v = liveTightness(obs, id); m.set(id, v); }
    return v;
  };
}

function clampUnit(v) {
  return v < -1 ? -1 : v > 1 ? 1 : v;
}

function candX(kindHead, fill) {
  const x = new Float64Array(C_DIM);
  x[kindHead] = 1; // 0 ask, 1 respond, 2 guess, 3 init, 4 pot — wait C_DIM uses 0-4 then features
  fill(x);
  return x;
}

function fillCard(x, off, id, obs) {
  const f = cardFeat(id);
  x[off] = f.group;
  x[off + 1] = f.tight;
  x[off + 2] = f.hub;
  x[off + 3] = f.suitS;
  x[off + 4] = liveTightness(obs, id) / 6;
}

export function actionHead(action) {
  if (action.type === "ask") return HEAD.ask;
  if (action.type === "respond") return HEAD.respond;
  if (action.type === "guess_card") return HEAD.guess;
  return HEAD.pot;
}

function askCand(obs, belief, cardId) {
  const x = new Float64Array(FEAT.C);
  x[0] = 1;
  fillCard(x, 5, cardId, obs);
  const look = lookScore(obs, belief, { type: "ask", cardId });
  x[27] = look;
  if (READ && READ.l2) x[21] = READ.l2 * clampUnit(exposure(obs, { type: "ask", cardId }, READ.betaPlay || 1, liveTightFn(obs)) / 2);
  return { action: { type: "ask", cardId }, kind: "ask", head: HEAD.ask, x, look };
}

function respondCand(obs, belief, cardId) {
  const x = new Float64Array(FEAT.C);
  x[1] = 1;
  fillCard(x, 5, cardId, obs);
  const look = lookScore(obs, belief, { type: "respond", cardId });
  x[27] = look;
  const n = liveTightness(obs, cardId);
  x[10] = n ? 1 / n : 1;
  if (READ && READ.l2) x[21] = READ.l2 * clampUnit(exposure(obs, { type: "respond", cardId }, READ.betaPlay || 1, liveTightFn(obs)) / 2);
  return { action: { type: "respond", cardId }, kind: "respond", head: HEAD.respond, x, look };
}

function guessCand(obs, belief, stack, id, p) {
  const x = new Float64Array(FEAT.C);
  x[2] = 1;
  fillCard(x, 5, id, obs);
  x[10] = p;
  x[11] = (obs.hand || []).includes(id) ? 1 : 0;
  x[12] = (obs.hand || []).length <= 1 ? 1 - p : 0;
  const look = lookScore(obs, belief, { type: "guess_card", stackId: stack.id, namedCardId: id });
  x[27] = look;
  // Level 2: naming our own card misleads a trusting reader toward "it's in the pot".
  if (READ && READ.l2) x[21] = READ.l2 * x[11] * Math.tanh((READ.betaName || 1) / 4);
  const kind = (obs.hand || []).includes(id) ? "card-bluff" : p < 0.6 ? "card-risky" : "card-confident";
  return { action: { type: "guess_card", stackId: stack.id, namedCardId: id }, kind, head: HEAD.guess, x, look, p };
}

function initCand(obs, belief) {
  const x = new Float64Array(FEAT.C);
  x[3] = 1;
  const look = lookScore(obs, belief, { type: "initiate_pot_guess", forced: false });
  x[27] = look;
  const ev = evOfPot(obs, belief, mostProbableTriple(belief) || []);
  x[13] = ev.ev;
  x[14] = ev.p3;
  x[15] = ev.eC / 3;
  x[16] = (obs.hand || []).length <= 2 ? 1 : 0;
  return { action: { type: "initiate_pot_guess", forced: false }, kind: "init-pot", head: HEAD.pot, x, look, ev: ev.ev };
}

function potCand(obs, belief, cards, kind) {
  const x = new Float64Array(FEAT.C);
  x[4] = 1;
  const ev = evOfPot(obs, belief, cards);
  const look = lookScore(obs, belief, { type: "pot_guess", cards });
  x[13] = ev.ev;
  x[14] = ev.p3;
  x[15] = ev.eC / 3;
  const hand = new Set(obs.hand || []);
  x[17] = cards.filter((id) => hand.has(id)).length / 3;
  if (READ && READ.l2 && obs.phase === PHASE.POT_GUESS_FIRST) x[21] = READ.l2 * x[17] * Math.tanh((READ.betaName || 1) / 4);
  const ranks = cards.map((id) => parseCardId(id).rank);
  x[18] = new Set(ranks).size < 3 ? 1 : 0;
  const heard = obs.firstPotGuess ? new Set(obs.firstPotGuess) : null;
  x[19] = heard ? cards.filter((id) => heard.has(id)).length / 3 : 0;
  const map = mostProbableTriple(belief);
  x[20] = map && potKey(map) === potKey(cards) ? 1 : 0;
  x[27] = look;
  return { action: { type: "pot_guess", cards: cards.slice() }, kind, head: HEAD.pot, x, look, ev: ev.ev };
}

/** Belief-mass pot candidates (no v3 deceptivePotCandidates). */
export function potCandidateList(obs, belief) {
  const out = [];
  const seen = new Set();
  const add = (cards, kind) => {
    if (!cards || cards.length !== 3 || new Set(cards).size !== 3) return;
    const k = potKey(cards);
    if (seen.has(k)) return;
    seen.add(k);
    out.push(potCand(obs, belief, cards, kind));
  };
  const { candidates } = guessCandidates(belief, { topN: 10, maxCands: 18 });
  const map = mostProbableTriple(belief);
  if (map) add(map, "pot-map");
  for (const c of candidates) add(c, "pot-mass");
  if (obs.phase === PHASE.POT_GUESS_SECOND && obs.firstPotGuess) {
    add(obs.firstPotGuess, "pot-copy");
    const marg = Object.keys(belief.p || {})
      .map((id) => ({ id, p: belief.p[id].pot || 0 }))
      .sort((a, b) => b.p - a.p)
      .slice(0, 5);
    for (let i = 0; i < 3; i++) for (const m of marg) {
      if (obs.firstPotGuess.includes(m.id)) continue;
      const h = obs.firstPotGuess.slice();
      h[i] = m.id;
      add(h, "pot-heard-swap");
    }
  }
  // Both-suits of a high-P rank + filler (lets the net invent a split).
  const pOf = (id) => (belief.p && belief.p[id] && belief.p[id].pot) || 0;
  const byRank = new Map();
  for (const id of ALL) {
    const r = parseCardId(id).rank;
    if (!byRank.has(r)) byRank.set(r, []);
    byRank.get(r).push(id);
  }
  const ranked = [...byRank.entries()]
    .map(([rank, ids]) => ({ rank, ids, s: ids.reduce((a, id) => a + pOf(id), 0) }))
    .sort((a, b) => b.s - a.s)
    .slice(0, 3);
  for (const r of ranked) {
    if (r.ids.length < 2) continue;
    const filler = (map || ALL).find((id) => parseCardId(id).rank !== r.rank && !r.ids.includes(id));
    if (filler) add([r.ids[0], r.ids[1], filler], "pot-split");
  }
  // Hand-card swaps of the MAP (lets the net invent a bait).
  if (map) {
    const drop = map.slice().sort((a, b) => pOf(a) - pOf(b))[0];
    for (const hid of (obs.hand || []).slice(0, 3)) {
      if (map.includes(hid) || hid === drop) continue;
      add(map.map((id) => (id === drop ? hid : id)), "pot-bait");
    }
    const mid = ALL.filter((id) => !map.includes(id) && pOf(id) > 0.05 && pOf(id) < 0.4)
      .sort((a, b) => pOf(b) - pOf(a))
      .slice(0, 3);
    for (const id of mid) add(map.map((c) => (c === drop ? id : c)), "pot-bluff");
  }
  if (!out.length) {
    const pool = ALL.filter((id) => !(obs.hand || []).includes(id));
    add(pool.slice(0, 3), "pot-fallback");
  }
  return out;
}

export function candidates(obs, belief) {
  const legal = obs.legalActions || [];
  if (obs.phase === PHASE.PLAYER_TURN) {
    const forced = legal.find((a) => a.type === "initiate_pot_guess" && a.forced);
    if (forced) return { forced, cands: [] };
  }
  let cands = [];
  if (obs.phase === PHASE.AWAITING_RESPONSE) {
    cands = legal.filter((a) => a.type === "respond").map((a) => respondCand(obs, belief, a.cardId));
  } else if (obs.phase === PHASE.POT_GUESS_FIRST || obs.phase === PHASE.POT_GUESS_SECOND) {
    cands = potCandidateList(obs, belief);
  } else {
    for (const a of legal) if (a.type === "ask") cands.push(askCand(obs, belief, a.cardId));
    for (const s of (obs.stacks || []).filter((st) => st.response && st.response.eligibleGuess)) {
      const probs = [];
      for (const id of ALL) {
        if (!validNamed(s.questionCard, id)) continue;
        const p = hiddenP(belief, s.id, id);
        if (p > 0 || (obs.hand || []).includes(id)) probs.push({ id, p });
      }
      probs.sort((a, b) => b.p - a.p);
      const top = probs.filter((c) => !(obs.hand || []).includes(c.id)).slice(0, 4);
      const own = probs.filter((c) => (obs.hand || []).includes(c.id)).slice(0, 2);
      for (const c of [...top, ...own]) cands.push(guessCand(obs, belief, s, c.id, c.p));
    }
    if (legal.some((a) => a.type === "initiate_pot_guess")) cands.push(initCand(obs, belief));
  }
  return { cands };
}

export function featuresForAction(obs, belief, action) {
  if (action.type === "ask") return askCand(obs, belief, action.cardId);
  if (action.type === "respond") return respondCand(obs, belief, action.cardId);
  if (action.type === "initiate_pot_guess") return initCand(obs, belief);
  if (action.type === "pot_guess") return potCand(obs, belief, action.cards, "pot-given");
  if (action.type === "guess_card") {
    const st = (obs.stacks || []).find((s) => s.id === (action.stackId ?? action.targetId));
    if (!st) return null;
    const p = hiddenP(belief, st.id, action.namedCardId);
    return guessCand(obs, belief, st, action.namedCardId, p);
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

export function decisionInputs(obs, rng, match, opts = {}) {
  const prev = FEAT;
  const prevRead = READ;
  if (opts.layout) setFeatLayout(opts.layout);
  READ = opts.read || null;
  try {
    const events = encodeHistory(obs);
    const belief = beliefOf(obs, rng, opts.read || null);
    const { g, map, pMap } = globalFeatures(obs, belief, match);
    const { forced, cands } = candidates(obs, belief);
    return { events, glob: g, belief, map, pMap, forced, cands };
  } finally {
    FEAT = prev;
    READ = prevRead;
  }
}

export function featuresForActionWithLayout(obs, belief, action, layout) {
  const prev = FEAT;
  if (layout) setFeatLayout(layout);
  try {
    return featuresForAction(obs, belief, action);
  } finally {
    FEAT = prev;
  }
}
