/**
 * Smart pot-guess EV. Uses the joint contest (k and m are correlated
 * through the same pot):
 *
 *   EV(G) = P(k=3) + sum_k P(k) * P(opp's score ⪯ k | k, hears G)
 *
 * where ⪯ includes ties going to the first guesser, and 0-0 is both-lose
 * (payoff 0). Equivalent to the expected scoreContest payoff.
 *
 * Also: hedge/decoy triples, wait-vs-now, and a second-guesser update
 * that reweights pots by how likely the first player was to name G.
 */

import { allCardIds } from "../cards.js";
import { countCorrect, scoreContest } from "../engine.js";
import { mostProbableTriple } from "./belief.js";
import { potKey } from "./potkey.js";

export { potKey };

// key -> { cards, canon }: memo of the split + canonical key (bounded by the number of distinct pots).
// Callers get a fresh `cards` copy each time, exactly as before.
const KEY_MEMO = new Map();

// belief -> sorted entries. Beliefs are not changed after they are built, and the
// same belief is ranked many times per decision (look scores per candidate), so the
// sort runs once; callers still get fresh entry objects and fresh `cards` arrays.
const ENTRY_MEMO = new WeakMap();

export function potEntries(belief) {
  const memo = ENTRY_MEMO.get(belief);
  if (memo && memo.potCounts === belief.potCounts && memo.n === (belief.potCounts ? belief.potCounts.size : -1) && memo.total === belief.totalWeight) {
    const src = memo.out, out = new Array(src.length);
    for (let i = 0; i < src.length; i++) { const e = src[i]; out[i] = { cards: e.cards.slice(), w: e.w, p: e.p, key: e.key }; }
    return out;
  }
  const out = potEntriesRaw(belief);
  if (out.length) ENTRY_MEMO.set(belief, { potCounts: belief.potCounts, n: belief.potCounts.size, total: belief.totalWeight, out: out.map((e) => ({ ...e, cards: e.cards.slice() })) });
  return out;
}

function potEntriesRaw(belief) {
  const out = [];
  const total = belief.totalWeight || 0;
  if (!total || !belief.potCounts) return out;
  for (const [key, w] of belief.potCounts) {
    let m = KEY_MEMO.get(key);
    if (!m) {
      const cs = key.split(",");
      m = { cards: cs, canon: potKey(cs) };
      KEY_MEMO.set(key, m);
    }
    out.push({ cards: m.cards.slice(), w, p: w / total, key: m.canon });
  }
  out.sort((a, b) => b.w - a.w);
  return out;
}

function payoffFirst(sc) {
  if (sc.winner === "first") return 1;
  if (sc.winner === "second") return -1;
  return 0;
}

function payoffSecond(sc) {
  return -payoffFirst(sc);
}

/**
 * Opponent's reply to our first guess G: they pick the H that maximizes
 * their second-guesser EV under our pot posterior (a level-0 model of
 * someone who heard G and shares the public posterior). Always includes
 * copying G.
 */
export function oppReplyTo(pots, firstGuess, maxCands = 24) {
  if (!pots.length) return firstGuess.slice();
  const cands = [];
  const seen = new Set();
  const add = (cards) => {
    const k = cards.slice().sort().join(",");
    if (seen.has(k)) return;
    seen.add(k);
    cands.push(cards);
  };
  add(firstGuess);
  for (const t of pots.slice(0, maxCands)) add(t.cards);
  let best = firstGuess;
  let bestEv = -Infinity;
  for (const h of cands) {
    let ev = 0;
    for (const pot of pots) ev += pot.p * payoffSecond(scoreContest(firstGuess, h, pot.cards));
    if (ev > bestEv) {
      bestEv = ev;
      best = h;
    }
  }
  return best;
}

/**
 * EV of naming `ours` as the first guess, after the opponent hears it
 * and replies with oppReplyTo (or a provided reply).
 */
export function evFirstGuess(belief, ours, opts = {}) {
  const pots = opts.pots || potEntries(belief);
  if (!pots.length) return { ev: -1, p3: 0, reply: ours };
  const reply = opts.reply || oppReplyTo(pots, ours, opts.maxCands ?? 24);
  let ev = 0;
  let p3 = 0;
  const pK = [0, 0, 0, 0];
  const pOppLeqGivenK = [0, 0, 0, 0];
  const massK = [0, 0, 0, 0];
  for (const pot of pots) {
    const sc = scoreContest(ours, reply, pot.cards);
    ev += pot.p * payoffFirst(sc);
    const k = countCorrect(ours, pot.cards);
    const m = sc.secondCorrect == null ? 0 : sc.secondCorrect;
    pK[k] += pot.p;
    if (k === 3) p3 += pot.p;
    massK[k] += pot.p;
    // ⪯ : they do not beat us. For k>0 a tie goes to us; for k=0 a tie is both-lose
    // (not a win, but also not a loss). The payoff formula uses the contest rules.
    if (k === 3 || m < k || (m === k && k > 0)) pOppLeqGivenK[k] += pot.p;
  }
  for (let k = 0; k <= 3; k++) {
    pOppLeqGivenK[k] = massK[k] ? pOppLeqGivenK[k] / massK[k] : 0;
  }
  return { ev, p3, pK, pOppLeqGivenK, reply };
}

/** High-mass pots plus one-card hedges (decoys) of the mode. */
export function guessCandidates(belief, opts = {}) {
  const pots = potEntries(belief);
  const out = [];
  const seen = new Set();
  const add = (cards) => {
    if (!cards || cards.length !== 3) return;
    const k = cards.slice().sort().join(",");
    if (seen.has(k)) return;
    seen.add(k);
    out.push(cards.slice());
  };
  const topN = opts.topN ?? 12;
  for (const t of pots.slice(0, topN)) add(t.cards);
  const mode = pots[0] ? pots[0].cards : mostProbableTriple(belief);
  if (mode) add(mode);
  // Hedge: replace one card of the mode with another high-P(pot) identity.
  const marginal = [];
  if (belief.p) {
    for (const id of Object.keys(belief.p)) marginal.push({ id, p: belief.p[id].pot });
    marginal.sort((a, b) => b.p - a.p);
  }
  if (mode) {
    const pool = marginal.slice(0, 10).map((x) => x.id);
    for (let i = 0; i < 3; i++) {
      for (const alt of pool) {
        if (mode.includes(alt)) continue;
        const h = mode.slice();
        h[i] = alt;
        if (new Set(h).size === 3) add(h);
      }
    }
  }
  return { pots, candidates: out };
}

export function bestFirstGuess(belief, opts = {}) {
  const { pots, candidates } = guessCandidates(belief, opts);
  if (!candidates.length) return { cards: null, ev: -1, pots };
  let best = candidates[0];
  let bestEv = -Infinity;
  let bestInfo = null;
  for (const g of candidates) {
    const info = evFirstGuess(belief, g, { pots, maxCands: opts.maxCands ?? 16 });
    if (info.ev > bestEv) {
      bestEv = info.ev;
      best = g;
      bestInfo = info;
    }
  }
  return { cards: best, ev: bestEv, info: bestInfo, pots };
}

/**
 * Reweight pot worlds by a simple model of why the first player named
 * `heard`: in each world they would name the MAP (or a top pot) of the
 * posterior conditioned on their own hand not intersecting the pot.
 * Worlds where that MAP equals `heard` get a high likelihood; others get
 * a small leftover mass (they might hedge).
 */
export function reweightForSecondGuess(belief, heard, opts = {}) {
  const pots = potEntries(belief);
  if (!pots.length) return { pots, belief };
  const heardKey = potKey(heard);
  const worlds = belief.worlds || [];
  if (worlds.length >= 8) {
    const counts = new Map();
    let total = 0;
    const leak = opts.leak ?? 0.15;
    for (const w of worlds) {
      const hand = new Set(w.handUnknown || []);
      // Their MAP among pots that don't intersect their hand, using the
      // global weights as a stand-in for their public-ish posterior.
      let mapKey = null;
      let mapW = -1;
      for (const t of pots) {
        if (t.cards.some((id) => hand.has(id))) continue;
        if (t.w > mapW) {
          mapW = t.w;
          mapKey = t.key;
        }
      }
      const match = mapKey === heardKey;
      const lw = (w.weight ?? 1) * (match ? 1 - leak : leak / Math.max(4, pots.length));
      const key = (w.pot || []).slice().sort().join(",");
      counts.set(key, (counts.get(key) || 0) + lw);
      total += lw;
    }
    if (total > 0) {
      const reweighted = [];
      for (const [key, w] of counts) reweighted.push({ cards: key.split(","), w, p: w / total, key });
      reweighted.sort((a, b) => b.w - a.w);
      return { pots: reweighted, total, usedWorlds: true };
    }
  }
  // Fallback without worlds: boost the heard triple (they often name their mode)
  // but keep the rest of the posterior, since they may be hedging or wrong.
  const boost = opts.boost ?? 2;
  const reweighted = pots.map((t) => {
    const w = t.key === heardKey ? t.w * boost : t.w;
    return { ...t, w };
  });
  const total = reweighted.reduce((s, t) => s + t.w, 0);
  for (const t of reweighted) t.p = total ? t.w / total : 0;
  reweighted.sort((a, b) => b.w - a.w);
  return { pots: reweighted, total, usedWorlds: false };
}

export function bestSecondGuess(belief, heard, opts = {}) {
  const { pots } = reweightForSecondGuess(belief, heard, opts);
  const { candidates } = guessCandidates({ ...belief, potCounts: new Map(pots.map((t) => [t.key, t.w])), totalWeight: pots.reduce((s, t) => s + t.w, 0), p: belief.p }, opts);
  const cands = candidates.slice();
  const heardKey = potKey(heard);
  if (!cands.some((c) => c.slice().sort().join(",") === heardKey)) cands.unshift(heard.slice());
  let best = heard.slice();
  let bestEv = -Infinity;
  for (const h of cands) {
    let ev = 0;
    for (const pot of pots) ev += pot.p * payoffSecond(scoreContest(heard, h, pot.cards));
    if (ev > bestEv) {
      bestEv = ev;
      best = h;
    }
  }
  return { cards: best, ev: bestEv, pots };
}

/**
 * Estimate EV of waiting one more turn instead of initiating now.
 * pOppInit rises as hands and the unknown set shrink; infoGain is larger
 * when a tight live probe is still available.
 */
export function evWait(obs, evNow, evAsSecond, opts = {}) {
  const hand = (obs.hand || []).length;
  const oppHand = obs.opponentHandSize ?? 11;
  const unknown = 26 - Object.keys(obs.cards || {}).length;
  const turn = obs.turnNumber ?? 1;
  const theyUsed = obs.potGuessUsed && obs.potGuessUsed[obs.viewer === 0 ? 1 : 0];
  let pOpp = 0;
  if (!theyUsed) {
    if (oppHand <= 2 || unknown <= 5) pOpp = 0.55;
    else if (oppHand <= 4 || unknown <= 8) pOpp = 0.28;
    else if (turn >= 12) pOpp = 0.18;
    else pOpp = 0.08;
  }
  const tightAsk = opts.bestLiveTight;
  let info = 0.03;
  if (tightAsk === 0) info = 0.01;
  else if (tightAsk === 1) info = 0.12;
  else if (tightAsk === 2) info = 0.08;
  else if (tightAsk != null && tightAsk <= 4) info = 0.05;
  // Diminishing: cannot push EV above 1.
  const evIfWeStay = Math.min(1, evNow + info * Math.max(0, 1 - evNow));
  const asSecond = evAsSecond == null ? evNow * 0.45 - 0.1 : evAsSecond;
  return { ev: (1 - pOpp) * evIfWeStay + pOpp * asSecond, pOpp, info };
}

export function fallbackTriple(obs, rng) {
  const seen = new Set(obs.hand || []);
  for (const id of Object.keys(obs.cards || {})) {
    const loc = obs.cards[id].location;
    if (loc && loc !== "POT") seen.add(id);
  }
  const unknown = allCardIds().filter((id) => !seen.has(id));
  const pool = unknown.length >= 3 ? unknown : allCardIds();
  const pick = [];
  const used = new Set();
  for (const id of pool) {
    if (used.has(id)) continue;
    pick.push(id);
    used.add(id);
    if (pick.length === 3) break;
  }
  while (pick.length < 3) {
    const id = allCardIds()[rng.int(26)];
    if (!used.has(id)) {
      pick.push(id);
      used.add(id);
    }
  }
  return pick;
}

