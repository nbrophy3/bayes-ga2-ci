/**
 * BAYES v1 agents: random, improved heuristic, legacy heuristic, and
 * observation-only sampling AI. Agents never read live hidden cards.
 */

import { allCardIds, isValidResponseRank, parseCardId, RESPONSE_RANKS } from "./cards.js";
import {
  applyAction,
  createGame,
  knownCardSet,
  observe,
  PHASE,
  replayHistory,
  scoreContest,
} from "./engine.js";
import { makeRng, seedToInt, shuffled } from "./rng.js";

export const DIFFICULTY = {
  random: { kind: "random" },
  easy: { kind: "heuristic" },
  legacy: { kind: "legacy" },
  medium: { kind: "sampling", samples: 32, rollouts: 2, thinkMs: 250 },
  hard: { kind: "sampling", samples: 48, rollouts: 3, thinkMs: 800 },
};

/** Response-equivalence groups (hubs A/2/3 answer three ranks). */
export const RANK_GROUP = {
  A: 1, 9: 1, J: 1,
  2: 2, 8: 2, Q: 2,
  3: 3, 7: 3, K: 3,
  4: 4, 6: 4,
  5: 5,
  10: 6,
};
export const HUB_RANKS = new Set(["A", "2", "3"]);

function other(p) {
  return p === 0 ? 1 : 0;
}

export function randomBot(obs, rng) {
  return chooseRandom(obs, rng);
}

function chooseRandom(obs, rng) {
  if (obs.phase === PHASE.POT_GUESS_FIRST || obs.phase === PHASE.POT_GUESS_SECOND) {
    return { type: "pot_guess", cards: randomTriple(obs, rng) };
  }
  const acts = (obs.legalActions || []).filter((a) => a.type !== "pot_guess_needed");
  if (!acts.length) {
    if (obs.phase === PHASE.AWAITING_RESPONSE) throw new Error("no responses");
    return { type: "initiate_pot_guess", forced: true };
  }
  return acts[rng.int(acts.length)];
}

function randomTriple(obs, rng, preferUnknown = true) {
  let pool = allCardIds();
  if (preferUnknown) {
    const unk = unknownIds(obs);
    if (unk.length >= 3) pool = unk;
  }
  return shuffled(pool, rng).slice(0, 3);
}

export function unknownIds(obs) {
  const seen = new Set(obs.hand || []);
  for (const id of Object.keys(obs.cards || {})) {
    if (obs.cards[id].location && obs.cards[id].location !== "POT") seen.add(id);
  }
  return allCardIds().filter((id) => !seen.has(id));
}

function tightness(obs, cardId) {
  const rank = (obs.cards?.[cardId] || parseCardId(cardId)).rank;
  return (RESPONSE_RANKS[rank] || []).length;
}

function guessTargetsFromLegal(obs) {
  const ids = [];
  for (const a of obs.legalActions || []) {
    if (a.type === "guess_card" && !ids.includes(a.stackId)) ids.push(a.stackId);
  }
  return ids;
}

/** Face-down card we can name with only one unseen legal identity. */
export function forcedGuesses(obs) {
  const out = [];
  const targets = guessTargetsFromLegal(obs);
  const eligible = (obs.stacks || []).filter((s) => s.response && s.response.eligibleGuess);
  if (eligible.length !== targets.length) return out;
  for (let i = 0; i < eligible.length; i++) {
    const q = parseCardId(eligible[i].questionCard).rank;
    const candidates = unknownIds(obs).filter((id) => isValidResponseRank(q, parseCardId(id).rank));
    if (candidates.length === 1) {
      out.push({ type: "guess_card", stackId: targets[i], namedCardId: candidates[0] });
    }
  }
  return out;
}

function plausibleGuess(obs, rng) {
  const targets = guessTargetsFromLegal(obs);
  const targetId = targets[rng.int(targets.length)];
  const namedCardId = unknownIds(obs)[0] || allCardIds()[0];
  return { type: "guess_card", stackId: targetId, namedCardId };
}

/**
 * Cards that must be in the pot given public+private history, e.g. the other 5
 * after asking a 5 that could not be answered and is not in our hand or on the table.
 */
export function inferredMustBeInPot(obs) {
  const excluded = new Set(unknownIds(obs).length >= 0 ? [] : []);
  const knownNotPot = new Set(obs.hand || []);
  for (const id of Object.keys(obs.cards || {})) {
    const loc = obs.cards[id].location;
    if (loc && loc !== "POT") knownNotPot.add(id);
  }
  const must = new Set();
  for (const ev of obs.history || []) {
    if (ev.type !== "cannot_respond") continue;
    const qid = ev.questionCard;
    if (!qid) continue;
    const qRank = parseCardId(qid).rank;
    const validUnknown = allCardIds().filter(
      (id) => !knownNotPot.has(id) && isValidResponseRank(qRank, parseCardId(id).rank),
    );
    // Hidden unrevealed responses could be one of these identities, so only
    // lock them in when no such hidden card could account for them.
    const hiddenCouldAbsorb = (obs.stacks || []).some((s) => {
      if (!s.response || s.response.revealed || s.response.cardId) return false;
      return isValidResponseRank(qRank, parseCardId(s.questionCard).rank) || isValidResponseRank(parseCardId(s.questionCard).rank, qRank);
    });
    // Singleton probes (5, 10): at most one unseen copy. If unseen, it's the pot
    // (it was not in the responder's hand, not in ours, not on the table).
    if (!hiddenCouldAbsorb && validUnknown.length >= 1 && validUnknown.length <= 3) {
      // If every remaining valid copy is unseen, they sat in the pot at that time.
      if (validUnknown.length === 1 || validUnknown.length + countHiddenResponses(obs) <= 3) {
        for (const id of validUnknown) must.add(id);
      }
    }
  }
  void excluded;
  return [...must];
}

function countHiddenResponses(obs) {
  return (obs.stacks || []).filter((s) => s.response && !s.response.revealed && !s.response.cardId).length;
}

/** Weight unknown cards for a deduced pot guess (higher = more likely in pot). */
export function potWeights(obs) {
  const unk = unknownIds(obs);
  const must = new Set(inferredMustBeInPot(obs));
  const w = new Map();
  for (const id of unk) {
    let s = 1;
    if (must.has(id)) s += 8;
    for (const ev of obs.history || []) {
      if (ev.type === "cannot_respond" && ev.questionCard) {
        const qRank = parseCardId(ev.questionCard).rank;
        if (isValidResponseRank(qRank, parseCardId(id).rank)) s += 2;
      }
    }
    w.set(id, s);
  }
  return w;
}

export function heuristicPot(obs, rng) {
  const unk = unknownIds(obs);
  const must = inferredMustBeInPot(obs).filter((id) => unk.includes(id));
  const picks = must.slice(0, 3);
  if (picks.length === 3) return picks;
  const w = potWeights(obs);
  const rest = unk.filter((id) => !picks.includes(id)).sort((a, b) => (w.get(b) || 0) - (w.get(a) || 0) || a.localeCompare(b));
  for (const id of rest) {
    if (picks.length >= 3) break;
    picks.push(id);
  }
  while (picks.length < 3) {
    const extra = allCardIds().find((id) => !picks.includes(id));
    if (!extra) break;
    picks.push(extra);
  }
  return picks.slice(0, 3);
}

export function shouldHeuristicPotGuess(obs) {
  if (obs.forcedPotGuess || (obs.hand && obs.hand.length === 0)) return true;
  const must = inferredMustBeInPot(obs);
  if (must.length >= 3) return true;
  const unk = unknownIds(obs);
  if (unk.length <= 3) return true;
  if (unk.length <= 4 && must.length >= 2) return true;
  return false;
}

/**
 * Prefer playing a non-hub, preferably a duplicate. Keep A/2/3 (each answers
 * three ranks) when there is another legal choice.
 */
export function pickResponse(obs, acts, rng) {
  const hand = obs.hand || [];
  const scored = acts.map((a) => {
    const rank = parseCardId(a.cardId).rank;
    const copies = hand.filter((id) => parseCardId(id).rank === rank).length;
    const hub = HUB_RANKS.has(rank) ? 1 : 0;
    const tight = tightness(obs, a.cardId);
    // Higher score = more willing to play it.
    const score = copies * 4 - hub * 5 + tight;
    return { a, score };
  });
  scored.sort((x, y) => y.score - x.score || x.a.cardId.localeCompare(y.a.cardId));
  // Tiny jitter among equals
  const top = scored.filter((s) => s.score === scored[0].score);
  return top[rng.int(top.length)].a;
}

function validUnseenForAsk(obs, cardId) {
  const rank = parseCardId(cardId).rank;
  const unk = unknownIds(obs);
  return unk.filter((id) => isValidResponseRank(rank, parseCardId(id).rank)).length;
}

function alreadyFailedRank(obs, rank) {
  return (obs.history || []).some((ev) => {
    if (ev.type !== "cannot_respond" || !ev.questionCard) return false;
    return parseCardId(ev.questionCard).rank === rank;
  });
}

function pickAsk(obs, asks, rng) {
  const ranked = asks.map((a) => {
    const rank = parseCardId(a.cardId).rank;
    const unseen = validUnseenForAsk(obs, a.cardId);
    const failed = alreadyFailedRank(obs, rank);
    // Asking a rank whose every valid answer we already hold (unseen === 0) is a wasted probe.
    const waste = unseen === 0 ? 1 : 0;
    const tight = tightness(obs, a.cardId);
    // Prefer tight, informative, not already-failed, not wasted probes.
    const score = -waste * 20 - (failed ? 8 : 0) + unseen * 2 - tight;
    return { a, score };
  });
  ranked.sort((x, y) => y.score - x.score || x.a.cardId.localeCompare(y.a.cardId));
  const top = ranked.slice(0, Math.min(3, ranked.length));
  return top[rng.int(top.length)].a;
}

export function heuristicChoose(obs, rng) {
  if (obs.phase === PHASE.POT_GUESS_FIRST || obs.phase === PHASE.POT_GUESS_SECOND) {
    return { type: "pot_guess", cards: heuristicPot(obs, rng) };
  }
  if (obs.phase === PHASE.AWAITING_RESPONSE) {
    const acts = obs.legalActions.filter((a) => a.type === "respond");
    return pickResponse(obs, acts, rng);
  }
  const asks = obs.legalActions.filter((a) => a.type === "ask");
  const canPot = obs.legalActions.some((a) => a.type === "initiate_pot_guess");
  const forced = forcedGuesses(obs);
  if (forced.length) return forced[0];
  if (canPot && shouldHeuristicPotGuess(obs)) {
    return { type: "initiate_pot_guess", forced: Boolean(obs.forcedPotGuess) };
  }
  if (asks.length) return pickAsk(obs, asks, rng);
  const targets = guessTargetsFromLegal(obs);
  if (targets.length) return plausibleGuess(obs, rng);
  if (canPot) return { type: "initiate_pot_guess", forced: false };
  return chooseRandom(obs, rng);
}

export function chooseHeuristic(obs, rng) {
  return heuristicChoose(obs, rng);
}

/** v1 heuristic, kept only as a sim baseline. */
export function chooseLegacy(obs, rng) {
  if (obs.phase === PHASE.POT_GUESS_FIRST || obs.phase === PHASE.POT_GUESS_SECOND) {
    return { type: "pot_guess", cards: randomTriple(obs, rng, true) };
  }
  if (obs.phase === PHASE.AWAITING_RESPONSE) {
    const acts = obs.legalActions.filter((a) => a.type === "respond");
    const hand = obs.hand;
    const scored = acts.map((a) => {
      const rank = parseCardId(a.cardId).rank;
      const copies = hand.filter((id) => parseCardId(id).rank === rank).length;
      return { a, copies, tightness: tightness(obs, a.cardId) };
    });
    scored.sort((x, y) => y.copies - x.copies || y.tightness - x.tightness);
    return scored[0].a;
  }
  const asks = obs.legalActions.filter((a) => a.type === "ask");
  const canPot = obs.legalActions.some((a) => a.type === "initiate_pot_guess");
  const forced = forcedGuesses(obs);
  if (forced.length) return forced[0];
  const unknown = unknownIds(obs);
  if (canPot && (obs.hand.length <= 2 || unknown.length <= 5)) {
    return { type: "initiate_pot_guess", forced: false };
  }
  if (asks.length) {
    const ranked = asks.slice().sort((a, b) => tightness(obs, a.cardId) - tightness(obs, b.cardId) || a.cardId.localeCompare(b.cardId));
    const top = ranked.slice(0, Math.min(3, ranked.length));
    return top[rng.int(top.length)];
  }
  const targets = guessTargetsFromLegal(obs);
  if (targets.length) return plausibleGuess(obs, rng);
  if (canPot) return { type: "initiate_pot_guess", forced: false };
  return chooseRandom(obs, rng);
}

export function heuristicBot(obs, rng) {
  return heuristicChoose(obs, rng);
}


/** Sample complete worlds consistent with the viewer's observation + live state hidden slots. */
export function sampleWorlds(liveState, player, rng, n, maxTriesPer = 80) {
  const known = knownCardSet(liveState, player);
  const unknown = allCardIds().filter((id) => !known.has(id));
  const opp = other(player);
  const hiddenResponses = liveState.stacks.filter(
    (s) => s.responseCard && !s.responseRevealed && liveState.cards[s.responseCard].owner !== player,
  );
  const worlds = [];
  let tries = 0;
  const limit = Math.max(n * maxTriesPer, maxTriesPer);
  const seen = new Set();
  while (worlds.length < n && tries < limit) {
    tries += 1;
    const pool = shuffled(unknown, rng);
    const mapping = {};
    let ok = true;
    for (const s of hiddenResponses) {
      const qRank = liveState.cards[s.questionCard].rank;
      const idx = pool.findIndex((id) => isValidResponseRank(qRank, parseCardId(id).rank));
      if (idx < 0) {
        ok = false;
        break;
      }
      mapping[s.responseCard] = pool.splice(idx, 1)[0];
    }
    if (!ok) continue;
    let i = 0;
    for (const pid of liveState.pot) {
      if (known.has(pid)) continue; // only after pot reveal, and then there is nothing to sample
      mapping[pid] = pool[i++];
    }
    for (const hid of liveState.hands[opp]) {
      if (known.has(hid)) continue; // e.g. a card stolen in view of both players
      mapping[hid] = pool[i++];
    }
    if (i !== pool.length) continue;
    const key = Object.values(mapping).slice().sort().join(",");
    let replayed;
    try {
      replayed = replayHistory(liveState, player, mapping, rng.int(2 ** 31));
    } catch {
      continue;
    }
    if (!replayed.ok) continue;
    if (seen.has(key) && worlds.length >= Math.min(4, n)) {
      // allow some pot diversity; still accept occasionally
      if (rng() < 0.7) continue;
    }
    seen.add(key);
    worlds.push(replayed.state);
  }
  return worlds;
}

function payoff(result, player) {
  if (!result) return 0;
  if (result.winner === player) return 1;
  if (result.winner == null) return 0;
  return -1;
}

function rolloutPolicy(obs, rng, potBias = null) {
  if (obs.phase === PHASE.POT_GUESS_FIRST || obs.phase === PHASE.POT_GUESS_SECOND) {
    if (potBias && potBias.length === 3) return { type: "pot_guess", cards: potBias };
    return { type: "pot_guess", cards: heuristicPot(obs, rng) };
  }
  return heuristicChoose(obs, rng);
}

function playOut(state, rng, maxSteps = 80) {
  let g = state;
  for (let i = 0; i < maxSteps && g.phase !== PHASE.GAME_OVER; i++) {
    const obs = observe(g, g.currentPlayer);
    const action = rolloutPolicy(obs, rng);
    g = applyAction(g, action, { check: false });
  }
  return g;
}

function bestPotFromWorlds(worlds, player, firstHeard) {
  const counts = new Map();
  for (const w of worlds) {
    const key = w.pot.slice().sort().join(",");
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  if (!firstHeard) {
    let best = null;
    let n = -1;
    for (const [k, c] of counts) {
      if (c > n) {
        n = c;
        best = k.split(",");
      }
    }
    return best || randomTriple({ hand: [], cards: {} }, makeRng(1));
  }
  // Second guesser: maximize P(win) given firstHeard, over unique sample pots as candidates
  // plus the first guess itself and mode.
  const candidates = new Set([...counts.keys(), firstHeard.slice().sort().join(",")]);
  let best = null;
  let bestEv = -Infinity;
  for (const key of candidates) {
    const cards = key.split(",");
    let ev = 0;
    for (const w of worlds) {
      const sc = scoreContest(firstHeard, cards, w.pot);
      const winnerIsFirst = sc.winner === "first";
      const winnerIsSecond = sc.winner === "second";
      // We are the second player relative to firstHeard (the initiator).
      if (winnerIsSecond) ev += 1;
      else if (winnerIsFirst) ev -= 1;
    }
    ev /= worlds.length;
    if (ev > bestEv) {
      bestEv = ev;
      best = cards;
    }
  }
  return best || firstHeard.slice();
}

/** Mode pot and its in-sample frequency. */
export function potMode(worlds) {
  const counts = new Map();
  for (const w of worlds) {
    const key = w.pot.slice().sort().join(",");
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  let best = null;
  let n = 0;
  for (const [k, c] of counts) {
    if (c > n) {
      n = c;
      best = k.split(",");
    }
  }
  return { cards: best, count: n, freq: worlds.length ? n / worlds.length : 0, unique: counts.size };
}

/**
 * Voluntary pot-guess only when the belief is actually concentrated, or the
 * hidden set is tiny. A mode that appears 1–2 times in 16 worlds is noise —
 * scoring it on those same worlds (the v1 bug) made turn-1 pots look great.
 */
export function shouldConsiderVoluntaryPot(obs, worlds) {
  if (obs.forcedPotGuess || (obs.hand && obs.hand.length === 0)) return true;
  const unk = unknownIds(obs).length;
  if (unk <= 3) return true;
  if (!worlds || worlds.length < 8) return unk <= 3;
  const { freq } = potMode(worlds);
  if (freq >= 0.4) return true;
  if (unk <= 4 && freq >= 0.25 && obs.hand.length <= 3) return true;
  return false;
}

function evIfPotNow(worlds, player, rng) {
  // Leave-one-out: pick the mode from all worlds except w, then score on w.
  // This avoids the in-sample overfit that caused first-turn pot guesses.
  if (!worlds.length) return -1;
  let ev = 0;
  let n = 0;
  for (let i = 0; i < worlds.length; i++) {
    const rest = worlds.filter((_, j) => j !== i);
    const guess = rest.length ? bestPotFromWorlds(rest, player, null) : heuristicPot(observe(worlds[i], player), rng);
    let g = applyAction(worlds[i], { type: "initiate_pot_guess", forced: false }, { check: false });
    g = applyAction(g, { type: "pot_guess", cards: guess }, { check: false });
    if (g.phase !== "GAME_OVER") {
      const oppObs = observe(g, g.currentPlayer);
      const oppGuess = heuristicPot(oppObs, rng);
      g = applyAction(g, { type: "pot_guess", cards: oppGuess }, { check: false });
    }
    ev += payoff(g.result, player);
    n += 1;
  }
  return n ? ev / n : -1;
}

export function samplingChoose(liveState, player, rng, opts = {}) {
  const t0 = Date.now();
  const thinkMs = opts.thinkMs ?? 250;
  const samples = opts.samples ?? 24;
  const rollouts = opts.rollouts ?? 2;
  const timedOut = () => Date.now() - t0 >= thinkMs;
  const obs = observe(liveState, player);
  if (obs.currentPlayer !== player) throw new Error("not this player's turn");

  if (obs.phase === PHASE.POT_GUESS_FIRST || obs.phase === PHASE.POT_GUESS_SECOND) {
    const worlds = sampleWorlds(liveState, player, rng, samples);
    if (!worlds.length) return { type: "pot_guess", cards: heuristicPot(obs, rng) };
    const firstHeard = obs.phase === PHASE.POT_GUESS_SECOND ? obs.firstPotGuess : null;
    return { type: "pot_guess", cards: bestPotFromWorlds(worlds, player, firstHeard) };
  }

  if (obs.phase === PHASE.AWAITING_RESPONSE) {
    const acts = obs.legalActions.filter((a) => a.type === "respond");
    if (acts.length === 1) return acts[0];
    const worlds = sampleWorlds(liveState, player, rng, Math.min(samples, 20));
    if (!worlds.length) return pickResponse(obs, acts, rng);
    let best = acts[0];
    let bestEv = -Infinity;
    for (const a of acts) {
      let ev = 0;
      let n = 0;
      for (const w of worlds) {
        let g = applyAction(w, a, { check: false });
        for (let r = 0; r < Math.max(1, rollouts); r++) {
          const end = playOut(g, rng);
          ev += payoff(end.result, player);
          n += 1;
        }
      }
      ev = n ? ev / n : -1;
      if (ev > bestEv) {
        bestEv = ev;
        best = a;
      }
    }
    return best;
  }

  // PLAYER_TURN: evaluate ask (each card), initiate_pot_guess, and occasional card guesses.
  // With 14 unknown cards, sampling cannot concentrate a pot; skip the expensive
  // rollouts and use the improved heuristic until the hidden set shrinks.
  const earlyUnk = unknownIds(obs).length;
  if (earlyUnk > 8) {
    const forcedEarly = forcedGuesses(obs);
    if (forcedEarly.length) return forcedEarly[0];
    if (!shouldHeuristicPotGuess(obs)) return heuristicChoose(obs, rng);
  }
  const worlds = sampleWorlds(liveState, player, rng, samples);
  const asks = obs.legalActions.filter((a) => a.type === "ask");
  const canPot = obs.legalActions.some((a) => a.type === "initiate_pot_guess");
  const forced = forcedGuesses(obs);
  const targets = guessTargetsFromLegal(obs);

  const candidates = [];
  // Cap asks evaluated: tightest few plus a couple of random ones.
  const rankedAsks = asks.slice().sort((a, b) => tightness(obs, a.cardId) - tightness(obs, b.cardId));
  const askSample = [...rankedAsks.slice(0, 4), ...shuffled(rankedAsks.slice(4), rng).slice(0, 2)];
  const seenAsk = new Set();
  for (const a of askSample) {
    if (seenAsk.has(a.cardId)) continue;
    seenAsk.add(a.cardId);
    candidates.push(a);
  }
  if (forced.length) candidates.push(forced[0]);
  else if (targets.length && worlds.length) {
    // If a target is the same card in many worlds, guess it.
    for (const t of targets) {
      const counts = new Map();
      for (const w of worlds) {
        const id = w.cards[t] ? t : null;
        // t is the real id; in a sampled world the card object at that location has a remapped id.
        const stack = w.stacks.find((s) => s.asker === player && s.responseCard && !s.responseRevealed);
        // Match by stack position: find corresponding unrevealed response in front of player.
      }
    }
    // Guess using mode identity per target if confident.
    const liveTargets = liveState.stacks.filter((s) => s.asker === player && s.responseCard && !s.responseRevealed);
    for (const s of liveTargets) {
      const counts = new Map();
      for (const w of worlds) {
        const ws = w.stacks.find((x) => x.id === s.id);
        if (!ws || !ws.responseCard) continue;
        counts.set(ws.responseCard, (counts.get(ws.responseCard) || 0) + 1);
      }
      let mode = null;
      let c = 0;
      for (const [id, n] of counts) {
        if (n > c) {
          c = n;
          mode = id;
        }
      }
      if (mode && c / worlds.length >= 0.55) {
        candidates.push({ type: "guess_card", stackId: s.id, namedCardId: mode });
      }
    }
  }
  if (canPot && shouldConsiderVoluntaryPot(obs, worlds)) {
    candidates.push({ type: "initiate_pot_guess", forced: false });
  }
  if (!candidates.length) return heuristicChoose(obs, rng);

  let best = candidates[0];
  let bestEv = -Infinity;
  for (const a of candidates) {
    let ev = 0;
    let n = 0;
    if (a.type === "initiate_pot_guess" && worlds.length) {
      ev = evIfPotNow(worlds, player, rng);
      n = 1;
    } else if (worlds.length) {
      for (const w of worlds) {
        if (timedOut()) break;
        let g;
        try {
          g = applyAction(w, a, { check: false });
        } catch {
          continue;
        }
        const reps = a.type === "ask" ? rollouts : Math.max(1, rollouts);
        for (let r = 0; r < reps; r++) {
          if (timedOut()) break;
          const end = playOut(g, rng);
          ev += payoff(end.result, player);
          n += 1;
        }
      }
      ev = n ? ev / n : -1;
    } else {
      ev = a.type === "initiate_pot_guess" ? -0.2 : 0;
      n = 1;
    }
    if (n && ev > bestEv) {
      bestEv = ev;
      best = a;
    }
  }
  return best;
}

/**
 * Choose an action for a player. Sampling bots need the live state to sample
 * consistent worlds, but they only *decide* from observations + sampled worlds
 * consistent with those observations (never the live hidden cards directly).
 */
export function chooseAction(liveState, player, rng, spec = DIFFICULTY.medium) {
  const obs = observe(liveState, player);
  if (spec.kind === "random") return chooseRandom(obs, rng);
  if (spec.kind === "legacy") return chooseLegacy(obs, rng);
  if (spec.kind === "heuristic") return heuristicChoose(obs, rng);
  return samplingChoose(liveState, player, rng, spec);
}

/** First voluntary or forced pot-guess initiation, if any. */
export function firstPotGuessStats(state) {
  const ev = state.history.find((e) => e.type === "initiate_pot_guess");
  if (!ev) return null;
  return { player: ev.player, turn: ev.turnNumber ?? null, forced: Boolean(ev.forced), step: ev.step };
}

/** Play a complete game between two bot specs. Returns the final state. */
export function playGame(seed, spec0, spec1, opts = {}) {
  let g = createGame({ seed });
  const rng0 = makeRng(seedToChild(seed, 1));
  const rng1 = makeRng(seedToChild(seed, 2));
  const maxSteps = opts.maxSteps ?? 200;
  for (let i = 0; i < maxSteps && g.phase !== PHASE.GAME_OVER; i++) {
    const p = g.currentPlayer;
    const spec = p === 0 ? spec0 : spec1;
    const rng = p === 0 ? rng0 : rng1;
    const action = chooseAction(g, p, rng, spec);
    g = applyAction(g, action, { check: opts.check !== false });
  }
  return g;
}

function seedToChild(seed, k) {
  return (seedToInt(seed) ^ Math.imul(k, 0x9e3779b9)) >>> 0;
}

export { heuristicChoose as heuristicBotChoose, chooseRandom };
