/**
 * Level-1 opponent model ("reads").
 *
 * The viewer's belief is a set of hidden worlds (pot, opponent hand, the
 * opponent's face-down responses). Each world is reweighted by the
 * likelihood of the opponent's *whole observed action sequence* under a
 * model of how a player holding that world would have chosen:
 *
 *     P(action_t | world) = softmax_beta( score_opp(option | world, t) ) over the
 *                           options the opponent actually had at time t.
 *
 * score_opp is the GA2 bot's own look-ahead scorer (src/ga2/look.js),
 * evaluated from the opponent's point of view at that moment: it knows its own
 * hand, its own face-down cards and the public cards, and treats everything
 * else (our hand, our face-down cards, the pot) as unknown (a level-0 belief).
 *
 *   ask        options = its hand at t;   score = info value of the question
 *              (entropy of "can the other side answer?", hypergeometric)
 *   respond    options = its valid cards; score = -1/live-tightness (harder to guess)
 *              (works for face-down responses too: the chosen card is the world's slot card)
 *   card guess options = valid names;     score = p*0.9 - (1-p)*cost, p from its view
 *   pot guess  options = all cards;       score = its P(card in pot) (per card)
 *   timing     initiating a pot guess scores the same in every world under a
 *              level-0 belief (it depends only on public counts), so it carries
 *              no world information here; the GRU still sees it in the event log.
 *
 * beta (inverse temperature) per family comes from genes: 0 = ignore that family
 * (uniform), > 0 = trust the opponent to act on its own interest, < 0 = expect
 * contrarian / bluffing play. Evolution sets them; nothing about what to play is
 * scripted.
 *
 * Key fact that keeps this cheap: from the opponent's view at time t the unknown
 * set is U_t = (our hand at t) ∪ (our face-down at t) ∪ pot. Our part is known to
 * us, so every score depends on the world only through the pot (and the option set
 * through the opponent's hand). Score tables are cached per (event, pot ranks).
 *
 * Also applies one hard rule fact the uniform belief omitted: as second pot
 * guesser, the heard first guess was not 3-correct, so pot != heard triple.
 */
import { allCardIds, parseCardId, RANKS, RESPONSE_RANKS } from "../cards.js";
import { PHASE } from "../engine.js";

const ALL = allCardIds();
const R = RANKS.length;
const RANK_IX = Object.fromEntries(RANKS.map((r, i) => [r, i]));
const CARD_RANK = Object.fromEntries(ALL.map((id) => [id, RANK_IX[parseCardId(id).rank]]));
// VALID[q][r] = 1 if rank r answers question rank q.
const VALID = RANKS.map((q) => RANKS.map((r) => (RESPONSE_RANKS[q].includes(r) ? 1 : 0)));
const VALID_LIST = RANKS.map((q, i) => VALID[i].map((v, j) => (v ? j : -1)).filter((j) => j >= 0));

function other(p) {
  return p === 0 ? 1 : 0;
}

export function hypergeomCannot(U, V, h) {
  if (h <= 0) return V === 0 ? 1 : 0;
  if (V <= 0) return 1;
  if (U - V < h) return 0;
  if (U < h) return 0;
  let p = 1;
  for (let i = 0; i < h; i++) p *= (U - V - i) / (U - i);
  return p < 0 ? 0 : p > 1 ? 1 : p;
}
function entropy2(p) {
  if (p <= 0 || p >= 1) return 0;
  return -p * Math.log2(p) - (1 - p) * Math.log2(1 - p);
}

/** Replay history backward from the current hands to get "hand just before event j". */
function handsBefore(obs) {
  const me = obs.viewer;
  const opp = other(me);
  const hist = obs.history || [];
  const n = hist.length;
  const myBefore = new Array(n);
  const oppKnownBefore = new Array(n); // opp-hand cards we can identify, just before event j
  const mine = new Set(obs.hand || []);
  const oppK = new Set();
  for (const id of Object.keys(obs.cards || {})) {
    const c = obs.cards[id];
    if (c.location === "HAND" && c.owner === opp) oppK.add(id);
  }
  for (let j = n - 1; j >= 0; j--) {
    const ev = hist[j];
    if (ev.type === "ask" && ev.cardId) (ev.player === me ? mine : oppK).add(ev.cardId);
    else if (ev.type === "respond" && ev.cardId) (ev.player === me ? mine : oppK).add(ev.cardId);
    else if (ev.type === "guess_card" && ev.stolenCardId) {
      // Wrong guess: the guesser gave stolenCardId to the other side.
      if (ev.player === me) { mine.add(ev.stolenCardId); oppK.delete(ev.stolenCardId); }
      else { oppK.add(ev.stolenCardId); mine.delete(ev.stolenCardId); }
    }
    myBefore[j] = [...mine];
    oppKnownBefore[j] = [...oppK];
  }
  return { myBefore, oppKnownBefore };
}

// Score tables are a pure function of (family, beta, question, the opponent's
// unseen-set counts at that moment) and the pot ranks, so they are shared across
// decisions and games. Bounded; cleared when full.
const TABLE_CACHE = new Map();
const TABLE_CACHE_MAX = 50000;
function tablesFor(kind, beta, q, uSize, myHandN, myRank) {
  const k = `${kind}|${beta}|${q}|${uSize}|${myHandN}|${myRank.join(",")}`;
  let m = TABLE_CACHE.get(k);
  if (!m) {
    if (TABLE_CACHE.size >= TABLE_CACHE_MAX) TABLE_CACHE.clear();
    m = new Map();
    TABLE_CACHE.set(k, m);
  }
  return m;
}
export function clearReadCache() {
  TABLE_CACHE.clear();
}

/**
 * Precompute opponent decisions visible in `obs`. Returns null when there is
 * nothing to read.
 */
export function buildReadContext(obs, read = {}) {
  if (obs.potRevealed) return null;
  const me = obs.viewer;
  const opp = other(me);
  const hist = obs.history || [];
  const known = obs.cards || {};
  const myHandNow = new Set(obs.hand || []);
  const unknownToUs = (id) => !known[id] && !myHandNow.has(id);
  const stackQ = new Map((obs.stacks || []).map((s) => [s.id, s.questionCard]));
  const { myBefore, oppKnownBefore } = handsBefore(obs);
  const bPlay = read.betaPlay || 0;
  const bName = read.betaName || 0;

  // Opp hidden responses in order (their world card is slots[stackId]).
  const hiddenIdx = [];
  for (let i = 0; i < hist.length; i++) {
    const ev = hist[i];
    if (ev.type === "respond" && ev.player === opp && (ev.hidden || ev.cardId == null)) hiddenIdx.push({ i, stackId: ev.stackId });
  }

  const events = [];
  const myDown = new Map();
  let heard = null;
  for (let i = 0; i < hist.length; i++) {
    const ev = hist[i];
    const isOpp = ev.player === opp;
    if (isOpp && (ev.type === "ask" || ev.type === "respond" || ev.type === "guess_card")) {
      // Our side at t, as counts by rank: what the opponent could not see.
      const myRank = new Int32Array(R);
      let uSize = 3;
      for (const id of myBefore[i]) { myRank[CARD_RANK[id]] += 1; uSize += 1; }
      for (const id of myDown.values()) { myRank[CARD_RANK[id]] += 1; uSize += 1; }
      const myHandN = myBefore[i].length;
      const myStuff = new Set([...myBefore[i], ...myDown.values()]);
      const laterSlots = hiddenIdx.filter((h) => h.i >= i).map((h) => h.stackId);
      const base = { i, uSize, myRank, myHandN, oppKnown: oppKnownBefore[i], laterSlots };
      if (ev.type === "ask" && bPlay) {
        events.push({ ...base, kind: "ask", beta: bPlay, chosen: ev.cardId, slotOf: null, cache: tablesFor("ask", bPlay, -1, uSize, myHandN, myRank) });
      } else if (ev.type === "respond" && bPlay) {
        const q = ev.questionCard ?? stackQ.get(ev.stackId);
        if (q) {
          const hiddenResp = ev.hidden || ev.cardId == null;
          const qi = RANK_IX[parseCardId(q).rank];
          events.push({ ...base, kind: "respond", beta: bPlay, q: qi, chosen: hiddenResp ? null : ev.cardId, slotOf: hiddenResp ? ev.stackId : null, cache: tablesFor("respond", bPlay, qi, uSize, myHandN, myRank) });
        }
      } else if (ev.type === "guess_card" && bName && ev.namedCardId) {
        const q = stackQ.get(ev.stackId) ?? ev.questionCard;
        if (q) {
          const X = ev.namedCardId;
          const oppHandN = (oppKnownBefore[i] || []).length; // only used for the "last card" cost flag; refined per world below
          events.push({
            ...base, kind: "guess", beta: bName, q: RANK_IX[parseCardId(q).rank], x: X,
            xUnknown: unknownToUs(X), xFreeConst: unknownToUs(X) ? null : myStuff.has(X), oppHandN,
          });
        }
      }
    }
    if (ev.type === "pot_guess" && ev.role === "first" && isOpp && ev.cards) heard = ev.cards.slice();
    if (ev.type === "respond" && ev.player === me && ev.cardId != null) myDown.set(ev.stackId, ev.cardId);
    if (ev.type === "guess_card") myDown.delete(ev.stackId);
  }
  if (!heard && obs.phase === PHASE.POT_GUESS_SECOND && obs.firstPotGuess) heard = obs.firstPotGuess.slice();
  let heardUnknown = null, heardKey = null;
  if (heard) {
    heardUnknown = heard.filter(unknownToUs);
    heardKey = heard.slice().sort().join(",");
  }
  if (!events.length && !heard) return null;
  return { events, heard, heardUnknown, heardKey, betaName: bName, nEvents: events.length + (heard && bName ? 1 : 0) };
}

function potRankCounts(pot) {
  const c = new Int32Array(R);
  for (const id of pot) c[CARD_RANK[id]] += 1;
  return c;
}
function potRankKey(pot) {
  // order-independent key of the pot's three ranks (no allocation)
  let a = CARD_RANK[pot[0]], b = pot.length > 1 ? CARD_RANK[pot[1]] : 15, c = pot.length > 2 ? CARD_RANK[pot[2]] : 15, t;
  if (a > b) { t = a; a = b; b = t; }
  if (b > c) { t = b; b = c; c = t; }
  if (a > b) { t = a; a = b; b = t; }
  return a * 256 + b * 16 + c;
}
/** Unseen-by-opponent cards of a rank set (valid answers to question rank q). */
function liveFromOpp(ev, potC, q) {
  let n = 0;
  for (const r of VALID_LIST[q]) n += ev.myRank[r] + potC[r];
  return n;
}

/** exp(beta * score) per option rank for this event and pot ranks (cached). */
function expTable(ev, pot) {
  const key = potRankKey(pot);
  let t = ev.cache.get(key);
  if (t) return t;
  const potC = potRankCounts(pot);
  t = new Float64Array(R);
  if (ev.kind === "ask") {
    for (let r = 0; r < R; r++) {
      const V = liveFromOpp(ev, potC, r);
      const s = entropy2(1 - hypergeomCannot(ev.uSize, V, ev.myHandN)); // in [0,1]
      t[r] = Math.exp(ev.beta * s);
    }
  } else if (ev.kind === "respond") {
    for (let r = 0; r < R; r++) {
      if (!VALID[ev.q][r]) continue;
      const n = liveFromOpp(ev, potC, r);
      t[r] = Math.exp(ev.beta * (-1 / Math.max(1, n)));
    }
  }
  ev.cache.set(key, t);
  return t;
}

/**
 * Relative likelihood of every read opponent decision in one world.
 * world = { pot: [3 ids], handUnknown: [...], slots: {stackId: id} }.
 * Returns 0 for worlds the hard heard-guess fact rules out.
 */
export function readWorldWeight(rctx, pot, handUnknown, slots) {
  if (!rctx) return 1;
  if (rctx.heardKey && pot.length === 3) {
    let all = true;
    for (const id of rctx.heard) if (!pot.includes(id)) { all = false; break; }
    if (all) return 0;
  }
  let w = 1;
  const pk = potRankKey(pot);
  for (const ev of rctx.events) {
    if (ev.kind === "guess") {
      // From its view: P(X is our face-down) = 1/F for X it cannot see, else 0.
      // The two multipliers depend on the pot only through its ranks (cached per key).
      let gm = ev.lastKey === pk ? ev.lastG : null;
      if (!gm) {
        if (!ev.gcache) ev.gcache = new Map();
        gm = ev.gcache.get(pk);
        if (!gm) {
          let F = 0;
          for (const r of VALID_LIST[ev.q]) F += ev.myRank[r];
          for (const id of pot) if (VALID[ev.q][CARD_RANK[id]]) F += 1;
          const N = 2 * VALID_LIST[ev.q].length;
          const p = F > 0 ? 1 / F : 0;
          const sFree = p * 0.9 - (1 - p) * 0.35;
          const sKnown = -0.35;
          const eF = Math.exp(ev.beta * sFree), eK = Math.exp(ev.beta * sKnown);
          const denom = F * eF + (N - F) * eK;
          // N * (.)/denom = 1 at beta 0, O(1) otherwise.
          gm = [(N * eK) / denom, (N * eF) / denom];
          ev.gcache.set(pk, gm);
        }
        ev.lastKey = pk; ev.lastG = gm;
      }
      const xFree = ev.xUnknown ? pot.includes(ev.x) : ev.xFreeConst;
      w *= xFree ? gm[1] : gm[0];
      continue;
    }
    let t;
    if (ev.lastKey === pk) t = ev.lastT; else { t = expTable(ev, pot); ev.lastKey = pk; ev.lastT = t; }
    // Opponent's hand just before this decision, in this world (same summation order as v1).
    let sum = 0, n = 0;
    const resp = ev.kind === "respond";
    for (let i = 0; i < handUnknown.length; i++) {
      const id = handUnknown[i];
      if (!id) continue;
      const v = t[CARD_RANK[id]];
      if (resp && v === 0) continue;
      sum += v; n += 1;
    }
    const ok = ev.oppKnown || [];
    for (let i = 0; i < ok.length; i++) {
      const id = ok[i];
      if (!id) continue;
      const v = t[CARD_RANK[id]];
      if (resp && v === 0) continue;
      sum += v; n += 1;
    }
    const ls = ev.laterSlots;
    for (let i = 0; i < ls.length; i++) {
      const id = slots[ls[i]];
      if (!id) continue;
      const v = t[CARD_RANK[id]];
      if (resp && v === 0) continue;
      sum += v; n += 1;
    }
    const chosen = ev.chosen ?? (ev.slotOf != null ? slots[ev.slotOf] : null);
    if (!chosen || !(sum > 0)) continue;
    w *= (n * t[CARD_RANK[chosen]]) / sum; // n/sum normalizes to 1 at beta 0
  }
  if (rctx.betaName && rctx.heardUnknown) {
    // Its pot guess: per card, P(in pot) from its view is 3/|U| for unseen cards, 0 otherwise.
    // An unseen-by-us card it named is unseen-by-it iff it is in the pot.
    const e = Math.exp(-rctx.betaName);
    for (const id of rctx.heardUnknown) if (!pot.includes(id)) w *= e;
  }
  return w;
}

/** Gene values -> read parameters. Gene 0 (default) = off. Range [-1, 2] -> beta [-4, 8]. */
/**
 * Lie gene -> lie level. Gene in [0, 2] is the original linear range (lie = gene/2,
 * up to 1 = the old "max"), unchanged for existing genomes. Above 2 it opens up
 * exponentially (lie = e^(gene-2)) to LIE_GENE_MAX = 5.25 -> lie ~25.8, where every
 * liar rate is saturated at 100% of its eligible moments: an open space from honest
 * to heavy lying for evolution to explore.
 */
export const LIE_GENE_MAX = 5.25;
export function lieFromGene(g) {
  const x = Math.max(0, Math.min(LIE_GENE_MAX, g || 0));
  return x <= 2 ? x / 2 : Math.exp(x - 2);
}

export function readParamsFromGenes(nameGene, playGene, l2Gene, lieGene = 0) {
  const c = (x) => Math.max(-1, Math.min(2, x || 0));
  return {
    betaName: 4 * c(nameGene),
    betaPlay: 4 * c(playGene),
    l2: Math.max(0, Math.min(1, l2Gene || 0)),
    lie: lieFromGene(lieGene),
  };
}

export function readActive(read) {
  return Boolean(read && (read.betaName || read.betaPlay));
}

/**
 * Level-2 exposure of one of OUR candidate actions: how much a level-1 reader
 * (the opponent running this same model on us, with our own beta as a proxy)
 * would learn from it. log P_reader(a | our hand) - log(1/#options).
 * ask: info score over our hand; respond: tightness score over our valid cards.
 */
export function exposure(obs, action, beta, liveTight) {
  if (!beta) return 0;
  const hand = obs.hand || [];
  if (action.type === "ask") {
    const U = Object.keys(obs.cards || {}).length;
    const unk = 26 - U;
    const oppH = obs.opponentHandSize || 0;
    let sum = 0, mine = 0;
    for (const id of hand) {
      const V = liveTight(id);
      const e = Math.exp(beta * entropy2(1 - hypergeomCannot(unk, V, oppH)));
      sum += e;
      if (id === action.cardId) mine = e;
    }
    return sum > 0 && mine > 0 ? Math.log((mine * hand.length) / sum) : 0;
  }
  if (action.type === "respond") {
    const legal = (obs.legalActions || []).filter((a) => a.type === "respond").map((a) => a.cardId);
    let sum = 0, mine = 0;
    for (const id of legal) {
      const e = Math.exp(beta * (-1 / Math.max(1, liveTight(id))));
      sum += e;
      if (id === action.cardId) mine = e;
    }
    return sum > 0 && mine > 0 ? Math.log((mine * legal.length) / sum) : 0;
  }
  return 0;
}
