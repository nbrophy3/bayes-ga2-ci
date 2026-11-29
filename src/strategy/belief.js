/**
 * Observation-only belief over hidden cards, using group-aware exact
 * enumeration when the assignment tree is small and uniform weighted
 * sampling otherwise.
 *
 * Worlds are uniform over assignments of unseen cards to (pot, opponent
 * hand, hidden face-down slots) that satisfy public facts:
 *   - pot has 3 cards
 *   - opponent hand size matches
 *   - each hidden response has a valid rank for its question
 *   - each historic cannot_respond means the opponent held no valid-rank
 *     card at that moment
 *   - if a question is currently awaiting the opponent's response, they
 *     hold at least one valid-rank card now
 *
 * When opts.priorMix is set, worlds are reweighted by a mixture of
 * uniform and keep-hubs/dump-duplicates over the opponent's hidden
 * responses. Otherwise worlds are uniform over public-fact-consistent
 * assignments.
 */

import { allCardIds, parseCardId, validResponseRanks } from "../cards.js";
import { PHASE } from "../engine.js";
import { makeRng, shuffled } from "../rng.js";
import { groupOfRank } from "./groups.js";
import { potKey } from "./potkey.js";
import { assignmentPriorWeight } from "./prior.js";
import { remainingByRank } from "./counts.js";
import { buildReadContext, readWorldWeight } from "./oppread.js";

const DEFAULT_EXACT_MAX = 200_000;
const DEFAULT_SAMPLES = 4000;

function other(p) {
  return p === 0 ? 1 : 0;
}

export function knownIdsFromObs(obs) {
  return new Set(Object.keys(obs.cards || {}));
}

export function unknownIdsFromObs(obs) {
  const known = knownIdsFromObs(obs);
  return allCardIds().filter((id) => !known.has(id));
}

export function knownOppHandIds(obs) {
  const opp = other(obs.viewer);
  const ids = [];
  for (const id of Object.keys(obs.cards || {})) {
    const c = obs.cards[id];
    if (c.location === "HAND" && c.owner === opp) ids.push(id);
  }
  return ids;
}

/**
 * Public constraints extracted from an observation. Used by both exact
 * enumeration and rejection sampling.
 */
export function publicConstraints(obs) {
  const opp = other(obs.viewer);
  const hiddenSlots = [];
  const cannots = [];
  const knownHandSnapshots = []; // known opp-hand cards at each cannot index

  let knownOpp = new Set();
  const applyEventToKnown = (ev) => {
    if (ev.type === "guess_card" && ev.stolenCardId) {
      if (ev.player === opp) knownOpp.delete(ev.stolenCardId);
      else knownOpp.add(ev.stolenCardId);
    }
    if (ev.type === "ask" && ev.player === opp) knownOpp.delete(ev.cardId);
    if (ev.type === "respond" && ev.player === opp && ev.cardId) knownOpp.delete(ev.cardId);
  };

  for (const ev of obs.history || []) {
    if (ev.type === "cannot_respond" && ev.player === opp) {
      const qRank = parseCardId(ev.questionCard).rank;
      cannots.push({
        validRanks: validResponseRanks(qRank),
        laterSlotIds: [],
        knownHand: [...knownOpp],
      });
    }
    if (ev.type === "respond" && ev.player === opp) {
      for (const c of cannots) c.laterSlotIds.push(ev.stackId);
      if (ev.hidden || ev.cardId == null) {
        const qRank = parseCardId(ev.questionCard).rank;
        hiddenSlots.push({
          stackId: ev.stackId,
          questionCard: ev.questionCard,
          validRanks: validResponseRanks(qRank),
          knownHand: [...knownOpp],
          atOrLaterSlotIds: [ev.stackId],
          laterSlotIds: [],
        });
      }
      // Hidden slots that already happened also get this later response on the at-or-later list.
      for (const s of hiddenSlots) {
        if (s.stackId !== ev.stackId) {
          if (!s.laterSlotIds.includes(ev.stackId)) s.laterSlotIds.push(ev.stackId);
          if (!s.atOrLaterSlotIds.includes(ev.stackId)) s.atOrLaterSlotIds.push(ev.stackId);
        }
      }
    }
    applyEventToKnown(ev);
  }

  // Cross-check: current known opp hand from cards should match the walk.
  const nowKnown = knownOppHandIds(obs);
  // If history and cards disagree, trust cards for the "now" set.
  const pendingMustHave =
    obs.phase === PHASE.AWAITING_RESPONSE && obs.pendingQuestion && obs.pendingQuestion.responder === opp
      ? validResponseRanks(parseCardId(obs.pendingQuestion.questionCard).rank)
      : null;

  const unknown = unknownIdsFromObs(obs);
  const oppUnknownHandSize = obs.opponentHandSize - nowKnown.length;
  const potUnknown = obs.potRevealed ? 0 : obs.potCount ?? 3;

  return {
    unknown,
    hiddenSlots,
    cannots,
    pendingMustHave,
    knownOppNow: nowKnown,
    oppUnknownHandSize,
    potUnknown,
    viewer: obs.viewer,
    opp,
  };
}

function cardAllowedInSlot(id, slot) {
  return slot.validRanks.includes(parseCardId(id).rank);
}

function hasValid(ids, validRanks) {
  for (const id of ids) {
    if (validRanks.includes(parseCardId(id).rank)) return true;
  }
  return false;
}

/**
 * Check an assignment against historic cannot_respond and pending-must-have.
 * `slots` maps stackId -> cardId; `handUnknown` is the set/array of unknown
 * cards currently in the opponent's hand; `pot` is unused here.
 */
export function assignmentSatisfies(ctx, slots, handUnknown) {
  const { cannots, pendingMustHave, knownOppNow } = ctx;
  for (const c of cannots) {
    if (hasValid(c.knownHand, c.validRanks)) return false;
    const unknownThen = [];
    for (const id of handUnknown) unknownThen.push(id);
    for (const sid of c.laterSlotIds) {
      const id = slots[sid];
      if (id) unknownThen.push(id);
    }
    if (hasValid(unknownThen, c.validRanks)) return false;
  }
  if (pendingMustHave) {
    if (!hasValid(handUnknown, pendingMustHave) && !hasValid(knownOppNow, pendingMustHave)) return false;
  }
  return true;
}

function emptyMarginals(unknown, hiddenSlots) {
  const p = {};
  for (const id of unknown) {
    const hidden = {};
    for (const s of hiddenSlots) hidden[s.stackId] = 0;
    p[id] = { oppHand: 0, pot: 0, hidden, total: 0 };
  }
  return p;
}

function addWorld(marginals, potCounts, slots, pot, handUnknown, weight) {
  for (const id of pot) {
    if (marginals[id]) {
      marginals[id].pot += weight;
      marginals[id].total += weight;
    }
  }
  for (const id of handUnknown) {
    if (marginals[id]) {
      marginals[id].oppHand += weight;
      marginals[id].total += weight;
    }
  }
  for (const [sid, id] of Object.entries(slots)) {
    if (marginals[id]) {
      marginals[id].hidden[sid] = (marginals[id].hidden[sid] || 0) + weight;
      marginals[id].total += weight;
    }
  }
  const key = potKey(pot);
  potCounts.set(key, (potCounts.get(key) || 0) + weight);
}

const WORLD_RESERVOIR = 250;

function reservoirPush(worlds, world, nSeen, rng) {
  if (worlds.length < WORLD_RESERVOIR) {
    worlds.push(world);
    return;
  }
  // Deterministic-ish without requiring rng: keep a spread by replacing
  // at 1/n probability when rng is absent.
  const u = rng ? rng() : ((nSeen * 1103515245 + 12345) >>> 0) / 4294967296;
  if (u < WORLD_RESERVOIR / nSeen) {
    worlds[Math.floor(u * worlds.length) % worlds.length] = world;
  }
}

function normalizeMarginals(marginals, totalWeight) {
  if (!totalWeight) return marginals;
  for (const id of Object.keys(marginals)) {
    const m = marginals[id];
    m.oppHand /= totalWeight;
    m.pot /= totalWeight;
    for (const sid of Object.keys(m.hidden)) m.hidden[sid] /= totalWeight;
    m.total /= totalWeight;
  }
  return marginals;
}

function estimateHiddenTree(unknown, hiddenSlots) {
  // Crude upper bound: product of candidate counts, slots in listed order.
  // Used only to decide exact vs sampling.
  const used = 0;
  let est = 1;
  const pool = unknown.slice();
  const slots = hiddenSlots.slice().sort((a, b) => {
    const ca = pool.filter((id) => cardAllowedInSlot(id, a)).length;
    const cb = pool.filter((id) => cardAllowedInSlot(id, b)).length;
    return ca - cb;
  });
  const remaining = pool.slice();
  for (const s of slots) {
    const c = remaining.filter((id) => cardAllowedInSlot(id, s)).length;
    est *= Math.max(1, c);
    if (est > 1e12) return est;
    // Remove one typical candidate (size drops by 1).
    const idx = remaining.findIndex((id) => cardAllowedInSlot(id, s));
    if (idx >= 0) remaining.splice(idx, 1);
  }
  const left = remaining.length;
  const pot = 3;
  if (left >= pot) {
    // C(left, 3)
    est *= (left * (left - 1) * (left - 2)) / 6;
  }
  return est;
}

/**
 * Exact enumeration of consistent worlds. Returns null if the search hits
 * `exactMax` nodes (caller should sample instead).
 */
export function enumerateBelief(ctx, exactMax = DEFAULT_EXACT_MAX, opts = {}) {
  const mix = opts.priorMix ?? 0;
  const read = opts.read || null;
  if (read) { read.sumW = 0; read.sumW2 = 0; read.n = 0; }
  const { unknown, hiddenSlots, oppUnknownHandSize, potUnknown } = ctx;
  if (unknown.length !== potUnknown + oppUnknownHandSize + hiddenSlots.length) {
    return {
      ok: false,
      reason: `unknown ${unknown.length} != pot ${potUnknown} + hand ${oppUnknownHandSize} + hidden ${hiddenSlots.length}`,
      method: "exact",
      totalWeight: 0,
    };
  }

  const slotsOrdered = hiddenSlots.slice().sort((a, b) => {
    const ca = unknown.filter((id) => cardAllowedInSlot(id, a)).length;
    const cb = unknown.filter((id) => cardAllowedInSlot(id, b)).length;
    return ca - cb;
  });

  const marginals = emptyMarginals(unknown, hiddenSlots);
  const potCounts = new Map();
  const worlds = [];
  let nWorldsSeen = 0;
  let totalWeight = 0;
  let nodes = 0;
  let aborted = false;
  const assigned = Object.create(null);
  const used = new Set();

  function finish(rest) {
    // rest goes to pot (potUnknown) + hand (oppUnknownHandSize)
    if (rest.length !== potUnknown + oppUnknownHandSize) return;
    const potN = potUnknown;
    const n = rest.length;
    // combinations of potN out of rest, in lexicographic index order
    const idx = [];
    function recPot(start, k) {
      if (aborted) return;
      if (k === potN) {
        nodes += 1;
        if (nodes > exactMax) {
          aborted = true;
          return;
        }
        const pot = idx.map((i) => rest[i]);
        // Same as rest.filter((_, i) => !idx.includes(i)) (order preserved), without O(n*k) includes.
        const inPot = new Uint8Array(n);
        for (let q = 0; q < potN; q++) inPot[idx[q]] = 1;
        const handUnknown = [];
        for (let q = 0; q < n; q++) if (!inPot[q]) handUnknown.push(rest[q]);
        if (!assignmentSatisfies(ctx, assigned, handUnknown)) return;
        let weight = mix ? assignmentPriorWeight(ctx, assigned, handUnknown, mix) : 1;
        if (read) {
          const rw = readWorldWeight(read.rctx, pot, handUnknown, assigned);
          if (!(rw > 0)) return;
          weight *= rw;
          read.sumW += rw;
          read.sumW2 += rw * rw;
          read.n += 1;
        }
        totalWeight += weight;
        addWorld(marginals, potCounts, assigned, pot, handUnknown, weight);
        nWorldsSeen += 1;
        reservoirPush(
          worlds,
          { pot: pot.slice(), handUnknown: handUnknown.slice(), slots: { ...assigned }, weight },
          nWorldsSeen,
        );
        return;
      }
      for (let i = start; i <= n - (potN - k); i++) {
        idx[k] = i;
        recPot(i + 1, k + 1);
        if (aborted) return;
      }
    }
    if (potN === 0) {
      recPot(0, 0);
      return;
    }
    recPot(0, 0);
  }

  function recSlot(si) {
    if (aborted) return;
    nodes += 1;
    if (nodes > exactMax) {
      aborted = true;
      return;
    }
    if (si === slotsOrdered.length) {
      const rest = unknown.filter((id) => !used.has(id));
      finish(rest);
      return;
    }
    const slot = slotsOrdered[si];
    for (const id of unknown) {
      if (used.has(id)) continue;
      if (!cardAllowedInSlot(id, slot)) continue;
      used.add(id);
      assigned[slot.stackId] = id;
      recSlot(si + 1);
      delete assigned[slot.stackId];
      used.delete(id);
      if (aborted) return;
    }
  }

  recSlot(0);

  if (aborted) return { ok: false, reason: "exact-max", method: "exact", totalWeight: 0, nodes };

  normalizeMarginals(marginals, totalWeight);
  return {
    ok: true,
    method: "exact",
    totalWeight,
    nodes,
    p: marginals,
    potCounts,
    worlds,
    priorMix: mix || 0,
  };
}

/**
 * Uniform rejection sampling over raw assignments (shuffle unknown, cut into
 * hidden slots + pot + hand). Accepted samples are uniform over assignments
 * that pass slot rank checks and historic constraints.
 */
export function sampleBelief(ctx, rng, nSamples = DEFAULT_SAMPLES, maxTries = null, opts = {}) {
  const mix = opts.priorMix ?? 0;
  const read = opts.read || null;
  if (read) { read.sumW = 0; read.sumW2 = 0; read.n = 0; }
  // Weighted (read / prior) sampling stops on accepted count, not summed weight,
  // so small likelihoods do not run the sampler to its try limit.
  const byCount = Boolean(opts.countAccepted);
  let accepted = 0;
  const { unknown, hiddenSlots, oppUnknownHandSize, potUnknown } = ctx;
  if (unknown.length !== potUnknown + oppUnknownHandSize + hiddenSlots.length) {
    return {
      ok: false,
      reason: `unknown ${unknown.length} != pot ${potUnknown} + hand ${oppUnknownHandSize} + hidden ${hiddenSlots.length}`,
      method: "sampled",
      totalWeight: 0,
    };
  }
  const triesLimit = maxTries ?? Math.max(nSamples * 80, 2000);
  const marginals = emptyMarginals(unknown, hiddenSlots);
  const potCounts = new Map();
  const worlds = [];
  let totalWeight = 0;
  let tries = 0;
  const slotList = hiddenSlots;

  while ((byCount ? accepted : totalWeight) < nSamples && tries < triesLimit) {
    tries += 1;
    const pool = shuffled(unknown, rng);
    const slots = Object.create(null);
    let ok = true;
    let i = 0;
    for (const slot of slotList) {
      const id = pool[i++];
      if (!cardAllowedInSlot(id, slot)) {
        ok = false;
        break;
      }
      slots[slot.stackId] = id;
    }
    if (!ok) continue;
    const pot = pool.slice(i, i + potUnknown);
    const handUnknown = pool.slice(i + potUnknown);
    if (handUnknown.length !== oppUnknownHandSize) continue;
    if (!assignmentSatisfies(ctx, slots, handUnknown)) continue;
    let weight = mix ? assignmentPriorWeight(ctx, slots, handUnknown, mix) : 1;
    if (read) {
      const rw = readWorldWeight(read.rctx, pot, handUnknown, slots);
      if (!(rw > 0)) continue;
      weight *= rw;
      read.sumW += rw;
      read.sumW2 += rw * rw;
      read.n += 1;
    }
    accepted += 1;
    totalWeight += weight;
    addWorld(marginals, potCounts, slots, pot, handUnknown, weight);
    if (worlds.length < 800) {
      worlds.push({ pot: pot.slice(), handUnknown: handUnknown.slice(), slots: { ...slots }, weight });
    }
  }

  normalizeMarginals(marginals, totalWeight);
  return {
    ok: totalWeight > 0,
    method: "sampled",
    totalWeight,
    tries,
    p: marginals,
    potCounts,
    worlds,
    priorMix: mix || 0,
  };
}

/**
 * Infer a belief from a player's observation. Never takes a live state.
 */
export function inferBelief(obs, opts = {}) {
  const ctx = publicConstraints(obs);
  const exactMax = opts.exactMax ?? DEFAULT_EXACT_MAX;
  const samples = opts.samples ?? DEFAULT_SAMPLES;
  const rng = opts.rng ?? makeRng(opts.seed ?? 1);

  // Trivial or inconsistent shape.
  if (ctx.unknown.length === 0) {
    return {
      ok: true,
      method: "exact",
      totalWeight: 1,
      p: {},
      potCounts: new Map(obs.pot ? [[obs.pot.slice().sort().join(","), 1]] : []),
      worlds: [],
      ctx,
      remaining: remainingByRank(obs),
    };
  }

  const est = estimateHiddenTree(ctx.unknown, ctx.hiddenSlots);
  let result;
  const priorOpts = { priorMix: opts.priorMix ?? 0 };
  // Opponent reads (GA2 gene-controlled). Absent or all-zero => exactly the old path.
  const oppRead = opts.oppRead;
  if (oppRead && (oppRead.betaName || oppRead.betaPlay)) {
    const rctx = buildReadContext(obs, oppRead);
    if (rctx) priorOpts.read = { rctx, sumW: 0, sumW2: 0, n: 0 };
    priorOpts.countAccepted = true;
  }
  if (opts.forceSample) {
    result = sampleBelief(ctx, rng, samples, opts.maxTries, priorOpts);
  } else if (opts.forceExact || est <= exactMax) {
    result = enumerateBelief(ctx, exactMax, priorOpts);
    if (!result.ok && result.reason === "exact-max") {
      result = sampleBelief(ctx, rng, samples, opts.maxTries, priorOpts);
    }
  } else {
    result = sampleBelief(ctx, rng, samples, opts.maxTries, priorOpts);
  }
  result.ctx = ctx;
  result.est = est;
  if (priorOpts.read) {
    // How much the reads reshaped the belief: effective-sample fraction (1 = no change)
    // and mean log-likelihood per read opponent decision (how "readable" they looked).
    const r = priorOpts.read;
    const ess = r.sumW2 > 0 ? (r.sumW * r.sumW) / (r.n * r.sumW2) : 1;
    const meanW = r.n ? r.sumW / r.n : 1;
    result.readStats = { ess, meanLL: r.rctx.nEvents ? Math.log(Math.max(meanW, 1e-12)) / r.rctx.nEvents : 0, nEvents: r.rctx.nEvents };
  }
  result.remaining = remainingByRank(obs);

  // Known cards: fill in degenerate beliefs so callers can ask about any id.
  result.known = {};
  for (const id of Object.keys(obs.cards || {})) {
    const c = obs.cards[id];
    const loc = c.location;
    const opp = other(obs.viewer);
    result.known[id] = {
      oppHand: loc === "HAND" && c.owner === opp ? 1 : 0,
      pot: loc === "POT" ? 1 : 0,
      hidden: {},
      total: 1,
      location: loc,
      owner: c.owner,
    };
  }
  return result;
}

export function locationProb(belief, cardId) {
  if (belief.p && belief.p[cardId]) return belief.p[cardId];
  if (belief.known && belief.known[cardId]) return belief.known[cardId];
  return { oppHand: 0, pot: 0, hidden: {}, total: 0 };
}

export function hiddenSlotProb(belief, stackId, cardId) {
  const loc = locationProb(belief, cardId);
  return loc.hidden[stackId] || 0;
}

export function mostProbableTriple(belief) {
  let best = null;
  let w = -1;
  for (const [key, c] of belief.potCounts || []) {
    if (c > w) {
      w = c;
      best = key.split(",");
    }
  }
  return best;
}

export function tripleWeight(belief, cards) {
  const key = cards.slice().sort().join(",");
  return (belief.potCounts && belief.potCounts.get(key)) || 0;
}

export function tripleProb(belief, cards) {
  if (!belief.totalWeight) return 0;
  return tripleWeight(belief, cards) / belief.totalWeight;
}

/** Rank-level group counts under the posterior (expected cards in opp hand / pot). */
export function expectedGroupCounts(belief, unknownIds) {
  const out = {};
  const ids = unknownIds ?? Object.keys(belief.p || {});
  for (const id of ids) {
    const rank = parseCardId(id).rank;
    const g = groupOfRank(rank);
    const gid = g ? g.id : rank;
    if (!out[gid]) out[gid] = { oppHand: 0, pot: 0, hidden: 0 };
    const loc = locationProb(belief, id);
    out[gid].oppHand += loc.oppHand;
    out[gid].pot += loc.pot;
    let h = 0;
    for (const v of Object.values(loc.hidden || {})) h += v;
    out[gid].hidden += h;
  }
  return out;
}
