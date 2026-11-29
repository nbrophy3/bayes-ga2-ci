/**
 * Decision-time search on top of a GA2 champion net (play only; training is untouched).
 *
 * Determinized Monte Carlo (PIMC): sample hidden worlds consistent with the
 * public history (uniform over deals, same sampler the look-ahead AI uses),
 * and for each of the net's top-K candidate moves play the rest of the
 * current game with the same net for both seats. Every candidate sees the
 * same world and the same rollout seed (common random numbers), so the
 * comparison is paired. The leaf value is the game's effect on the match,
 * read straight from the match rules (applyGameToMatch): points scored for
 * points matches, a 3/3 perfect for perfect matches. No hand-written strategy.
 *
 * Anytime: stops at `budgetMs` (phones) or `worlds` (tests / evaluation),
 * whichever comes first, and falls back to the plain net move if too few
 * worlds were played. With search off this is exactly netChooser.
 */
import { observe, applyAction, PHASE, createGame, viewerInitialHand, knownCardSet } from "../engine.js";
import { allCardIds, isValidResponseRank, parseCardId } from "../cards.js";
import { shuffled } from "../rng.js";
import { makeRng } from "../rng.js";
import { decisionInputs } from "./features.js";
import { randomizeSuitAction } from "./equiv.js";
import { gruForward, torsoOf, scoreAll, genesOf, unpackGenome, layoutOf } from "./gru.js";
import { netChooser, readOf } from "./players.js";
import { liarOverride } from "./liar.js";
import { applyGameToMatch } from "../match.js";

export const SEARCH_DEFAULTS = {
  topK: 3,          // candidates searched (by net probability)
  minP: 0.02,       // drop candidates the net gives < 2%
  skipP: 0.97,      // net already sure: no search
  worlds: 24,       // max worlds per decision
  minWorlds: 6,     // fewer than this when the clock runs out: keep the net move
  budgetMs: 1500,   // wall-clock cap per decision
  maxSteps: 160,    // rollout safety cap
  prior: 0.15,      // tie-break weight on the net's own probability (in value units)
};


function sortIds(ids) {
  return ids.slice().sort();
}

/**
 * Rebuild a full game from the viewer's own initial hand plus a sampled
 * mapping of every hidden card, replaying the public action list. Same idea
 * as engine.replayHistory, but seat-aware: the first player holds 12 cards
 * whichever seat that is (engine.replayHistory assumes seat 0 moved first).
 */
export function replayFor(state, player, mapping, seed) {
  const opp = player === 0 ? 1 : 0;
  const viewerInit = viewerInitialHand(state, player);
  const first = state.firstPlayer;
  if (viewerInit.length !== (player === first ? 12 : 11)) return { ok: false, reason: "viewer hand size" };
  const pot = state.pot.map((id) => mapping[id] ?? id);
  const used = new Set([...viewerInit, ...pot]);
  const oppInit = allCardIds().filter((id) => !used.has(id));
  const seatHands = [];
  seatHands[player] = viewerInit.slice();
  seatHands[opp] = oppInit;
  const deal = { pot, hands: [seatHands[first], seatHands[first === 0 ? 1 : 0]] };
  if (deal.hands[0].length !== 12 || deal.hands[1].length !== 11) return { ok: false, reason: "hand sizes" };
  let g = createGame({ deal, seed: seed ?? 1, gameId: "search", firstPlayer: first, countReveal: Boolean(state.rules && state.rules.countReveal) });
  for (const ev of state.history) {
    const t = ev.type;
    if (t === "deal" || t === "cannot_respond" || t === "await_second_pot_guess" || t === "pot_revealed" || t === "game_over") continue;
    try {
      if (t === "ask") {
        if (g.phase !== PHASE.PLAYER_TURN || g.currentPlayer !== ev.player) return { ok: false, reason: "ask" };
        g = applyAction(g, { type: "ask", cardId: ev.cardId }, { check: false });
        // The responder's number of valid answers is public (it is in every player's
        // history): a sampled deal must reproduce it.
        if (ev.validResponseCount != null) {
          const mine = g.history.filter((x) => x.type === "ask" && x.stackId === ev.stackId).at(-1);
          if (!mine || mine.validResponseCount !== ev.validResponseCount) return { ok: false, reason: "valid count" };
        }
      } else if (t === "respond") {
        const cardId = mapping[ev.cardId] ?? ev.cardId;
        if (g.phase !== PHASE.AWAITING_RESPONSE || !g.hands[ev.player].includes(cardId)) return { ok: false, reason: "respond" };
        g = applyAction(g, { type: "respond", cardId }, { check: false });
      } else if (t === "guess_card") {
        const a = { type: "guess_card", stackId: ev.stackId, namedCardId: ev.namedCardId };
        if (ev.stolenCardId) a.stolenCardId = ev.stolenCardId;
        if (g.phase !== PHASE.PLAYER_TURN || g.currentPlayer !== ev.player) return { ok: false, reason: "guess" };
        g = applyAction(g, a, { check: false });
      } else if (t === "initiate_pot_guess") {
        if (g.phase !== PHASE.PLAYER_TURN || g.currentPlayer !== ev.player) return { ok: false, reason: "init" };
        g = applyAction(g, { type: "initiate_pot_guess", forced: ev.forced }, { check: false });
      } else if (t === "pot_guess") {
        if (g.currentPlayer !== ev.player) return { ok: false, reason: "pot" };
        g = applyAction(g, { type: "pot_guess", cards: ev.cards }, { check: false });
      }
    } catch (e) {
      return { ok: false, reason: "throw " + e.message };
    }
  }
  if (g.phase !== state.phase || g.currentPlayer !== state.currentPlayer) return { ok: false, reason: "phase" };
  if (sortIds(g.hands[player]).join() !== sortIds(state.hands[player]).join()) return { ok: false, reason: "viewer hand" };
  if (g.hands[opp].length !== state.hands[opp].length) return { ok: false, reason: "opp hand size" };
  if (g.stacks.length !== state.stacks.length) return { ok: false, reason: "stacks" };
  return { ok: true, state: g };
}

/**
 * Worlds consistent with what `player` has seen. Hidden ids of the live
 * state are only used as slot names: each slot gets a uniformly drawn unknown
 * card, and the draw is kept only if the public history replays.
 */
export function sampleWorldsFor(state, player, rng, n, maxTriesPer = 60) {
  const known = knownCardSet(state, player);
  const unknown = allCardIds().filter((id) => !known.has(id));
  const opp = player === 0 ? 1 : 0;
  const hidden = state.stacks.filter((s) => s.responseCard && !s.responseRevealed && state.cards[s.responseCard].owner !== player);
  const out = [];
  let tries = 0;
  const limit = Math.max(n * maxTriesPer, maxTriesPer);
  while (out.length < n && tries < limit) {
    tries += 1;
    const pool = shuffled(unknown, rng);
    const mapping = {};
    let ok = true;
    for (const s of hidden) {
      if (known.has(s.responseCard)) continue;
      const q = state.cards[s.questionCard].rank;
      const idx = pool.findIndex((id) => isValidResponseRank(q, parseCardId(id).rank));
      if (idx < 0) { ok = false; break; }
      mapping[s.responseCard] = pool.splice(idx, 1)[0];
    }
    if (!ok) continue;
    let i = 0;
    for (const id of state.pot) if (!known.has(id)) mapping[id] = pool[i++];
    for (const id of state.hands[opp]) if (!known.has(id)) mapping[id] = pool[i++];
    if (i !== pool.length) continue;
    const r = replayFor(state, player, mapping, (rng() * 2 ** 31) >>> 0);
    if (r.ok) out.push(r.state);
  }
  return out;
}

function now() {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

function matchFor(m, player) {
  if (!m) return {};
  return {
    myScore: m.scores ? m.scores[player] : 0,
    oppScore: m.scores ? m.scores[player === 0 ? 1 : 0] : 0,
    games: m.games || 0,
    firstMove: m.first === player,
    points: Boolean(m.points),
    perfect: Boolean(m.perfect),
    countReveal: Boolean(m.countReveal),
    target: m.target || 10,
    maxGames: m.maxGames || (m.perfect ? 10 : 30),
    oppRec: m.oppRec ? m.oppRec[player] : null,
  };
}

function probs(g, t, cands) {
  if (cands.length <= 1) return [1];
  const { temp } = genesOf(g);
  const s = scoreAll(g, t, cands).map((v) => v / temp);
  const m = Math.max(...s);
  const e = s.map((v) => Math.exp(v - m));
  const z = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / z);
}

/** Match-rule value of a finished game for `player`, in [-1, 1]. */
export function leafValue(game, player, match) {
  const res = game.result || {};
  const scores = res.scores || [null, null];
  const fp = res.firstPlayer ?? game.firstPlayer;
  const sp = res.secondPlayer ?? null;
  const result = {
    winner: game.phase === PHASE.GAME_OVER ? res.winner ?? null : null,
    scores,
    potGuesserFirst: fp,
    potGuesserSecond: sp,
    firstCorrect: fp != null ? scores[fp] : null,
    secondCorrect: sp != null ? scores[sp] : null,
  };
  const mode = match && match.perfect ? "perfect" : "points";
  const base = {
    mode,
    scores: match && match.scores ? match.scores.slice() : [0, 0],
    first: match && match.first != null ? match.first : game.firstPlayer,
    games: (match && match.games) || 0,
    target: match && match.target ? match.target : mode === "perfect" ? 1 : 10,
    maxGames: match && match.maxGames ? match.maxGames : mode === "perfect" ? 10 : 30,
  };
  const next = applyGameToMatch(base, result);
  const o = player === 0 ? 1 : 0;
  if (next.done && next.winner === player) return 1;
  if (next.done && next.winner === o) return -1;
  if (mode === "perfect") return 0;
  // Points: share of the target gained this game (match currency), clipped.
  const d = (next.scores[player] - base.scores[player]) - (next.scores[o] - base.scores[o]);
  return Math.max(-1, Math.min(1, d / Math.max(3, base.target - Math.max(base.scores[player], base.scores[o]))));
}

function rolloutMatch(match) {
  // Fresh side fields so rollouts never touch the real match memory.
  const mem = (p) => {
    const m = match && match.netMem && match.netMem[p];
    return { h0: m && m.h0 ? Float64Array.from(m.h0) : undefined };
  };
  return { ...(match || {}), netMem: { 0: mem(0), 1: mem(1) } };
}

function playOut(state, chooseFor, rng, maxSteps) {
  let g = state;
  for (let i = 0; i < maxSteps && g.phase !== PHASE.GAME_OVER; i++) {
    const p = g.currentPlayer;
    g = applyAction(g, chooseFor[p](g, p, rng), { check: false });
  }
  return g;
}

/**
 * Chooser with the same signature as netChooser. `opts.search` = false gives the
 * plain net. `opts.onSearch(info)` receives per-decision stats (tests / UI).
 */
export function searchChooser(genome, match = {}, opts = {}) {
  const g = genome instanceof Float64Array ? genome : unpackGenome(genome);
  const lay = layoutOf(g);
  const read = readOf(g);
  const cfg = { ...SEARCH_DEFAULTS, ...(opts.config || {}) };
  const plain = netChooser(g, match, null, opts.hook || null);
  if (opts.search === false) return plain;
  return (state, player, rng) => {
    const obs = observe(state, player);
    const d = decisionInputs(obs, rng, matchFor(match, player), { layout: lay, read });
    if (d.forced || !d.cands.length || d.cands.length === 1) return plain(state, player, rng);
    if (read && read.lie) {
      // Keep the trained liar gene's own moves unchanged (it fires rarely).
      const peek = makeRng((rng.state ? rng.state() : 1) >>> 0);
      if (liarOverride(obs, d, peek, read.lie)) return plain(state, player, rng);
    }
    let h0;
    if (match) {
      if (!match.netMem) match.netMem = {};
      if (!match.netMem[player]) match.netMem[player] = { h0: new Float64Array(lay.H) };
      h0 = match.netMem[player].h0;
    }
    const { h } = gruForward(g, d.events, h0);
    const { t } = torsoOf(g, h, d.glob);
    const p = probs(g, t, d.cands);
    const order = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
    // Suit twins (ask/respond with the same rank) score identically and are
    // resolved by randomizeSuitAction anyway: search only one of each pair.
    const twinKey = (a) => (a.type === "ask" || a.type === "respond") && a.cardId ? `${a.type}:${parseCardId(a.cardId).rank}` : null;
    const top = [];
    const seenTwin = new Set();
    for (const [v, i] of order) {
      if (top.length >= cfg.topK) break;
      if (top.length && v < cfg.minP) break;
      const tk = twinKey(d.cands[i].action);
      if (tk && seenTwin.has(tk)) continue;
      if (tk) seenTwin.add(tk);
      top.push(i);
    }
    const netPick = () => plain(state, player, rng);
    if (top.length < 2 || order[0][0] >= cfg.skipP) return netPick();

    const t0 = now();
    const srng = makeRng(((rng() * 2 ** 32) >>> 0) ^ 0x5ea7c4);
    const worlds = sampleWorldsFor(state, player, srng, cfg.worlds);
    const sum = top.map(() => 0);
    let n = 0;
    for (const w of worlds) {
      if (n >= cfg.minWorlds && now() - t0 > cfg.budgetMs) break;
      const seed = (srng() * 2 ** 32) >>> 0;
      for (let k = 0; k < top.length; k++) {
        const a = d.cands[top[k]].action;
        let s1;
        try {
          s1 = applyAction(w, a, { check: false });
        } catch {
          sum[k] -= 1;
          continue;
        }
        const rm = rolloutMatch(match);
        const choose = [netChooser(g, rm), netChooser(g, rm)];
        const end = playOut(s1, choose, makeRng(seed), cfg.maxSteps);
        sum[k] += leafValue(end, player, match);
      }
      n += 1;
    }
    const info = { n, ms: now() - t0, top: top.map((i, k) => ({ i, p: p[i], v: n ? sum[k] / n : null })), d, h0: h0 ? Float64Array.from(h0) : undefined, player };
    if (n < cfg.minWorlds) {
      if (opts.onSearch) opts.onSearch({ ...info, used: false });
      return netPick();
    }
    let best = 0;
    let bestScore = -Infinity;
    for (let k = 0; k < top.length; k++) {
      const sc = sum[k] / n + cfg.prior * p[top[k]];
      if (sc > bestScore) { bestScore = sc; best = k; }
    }
    // Keep memory in step with the plain path.
    if (match && match.netMem && match.netMem[player]) match.netMem[player].lastH = h;
    const chosen = d.cands[top[best]].action;
    const action = randomizeSuitAction(chosen, obs.legalActions || [], rng);
    if (opts.hook) opts.hook({ belief: d.belief, action, obs });
    if (opts.onSearch) opts.onSearch({ ...info, used: true, changed: best !== 0, y: top[best] });
    return action;
  };
}
