/**
 * Descriptors -> choosers, series play, cloning.
 * Frozen origin heuristics are for validation / progress only.
 */
import { observe, PHASE } from "../engine.js";
import { makeRng, seedToInt } from "../rng.js";
import { chooseAction as chooseExisting, DIFFICULTY } from "../ai.js";
import { chooseAction as chooseGroups, v1Choose, GROUPS_V1_SPEC, GROUPS_V2_SPEC, GROUPS_V3_SPEC, GROUPS_V4_SPEC } from "../strategy/groupsBot.js";
import { validResponseRanks, parseCardId } from "../cards.js";
import { decisionInputs, featuresForAction, featuresForActionWithLayout, actionKey } from "./features.js";
import { randomizeSuitAction } from "./equiv.js";
import { gruForward, torsoOf, pickIndex, unpackGenome, layoutOf, activeLayout, genesOf, LAYOUT_V3 } from "./gru.js";
import { readParamsFromGenes } from "../strategy/oppread.js";
import { liarOverride } from "./liar.js";
import { emptyOppRec, updateOppRec } from "./oppRecord.js";
import { playGame, regionConfig, REGION, applyGameToMatch, newMatch, trainingPayoff } from "../match.js";
import { netChooser as r1Chooser } from "../ga/players.js";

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
  return v1Choose(obs, rng, GROUPS_V1_SPEC);
}

export function heuristicChooser(kind) {
  switch (kind) {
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
    default:
      throw new Error(`unknown heuristic ${kind}`);
  }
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

export function record(trace, obs, c, nested = false) {
  trace.decisions = (trace.decisions || 0) + 1;
  const k = c.kind, a = c.action;
  if (a.type === "guess_card") {
    trace.cardGuesses = (trace.cardGuesses || 0) + 1;
    if (k === "card-bluff") trace.cardBluffs = (trace.cardBluffs || 0) + 1;
    if (k === "card-risky") trace.riskyGuesses = (trace.riskyGuesses || 0) + 1;
  } else if (a.type === "initiate_pot_guess") {
    trace.potInits = (trace.potInits || 0) + 1;
    trace.potInitTurnSum = (trace.potInitTurnSum || 0) + (obs.turnNumber || 0);
    if ((obs.turnNumber || 0) <= 3) trace.rushes = (trace.rushes || 0) + 1;
    if ((obs.turnNumber || 0) <= 4) trace.rushes4 = (trace.rushes4 || 0) + 1;
  } else if (a.type === "pot_guess" && obs.phase === PHASE.POT_GUESS_FIRST) {
    trace.firstPots = (trace.firstPots || 0) + 1;
    if (k === "pot-split") trace.potSplits = (trace.potSplits || 0) + 1;
    if (k === "pot-bait") trace.potBaits = (trace.potBaits || 0) + 1;
    if (k === "pot-bluff") trace.potBluffs = (trace.potBluffs || 0) + 1;
  } else if (a.type === "pot_guess") {
    trace.secondPots = (trace.secondPots || 0) + 1;
    if (k === "pot-copy") trace.copies = (trace.copies || 0) + 1;
  } else if (a.type === "respond") {
    trace.responds = (trace.responds || 0) + 1;
  }
  if (!nested) {
    const seat = obs.viewer === obs.firstPlayer ? "first" : "second";
    if (!trace[seat] || typeof trace[seat] !== "object" || Array.isArray(trace[seat])) trace[seat] = {};
    record(trace[seat], obs, c, true);
  }
}

/** Opponent-model params of a v5 genome, or null (v3/v4, or all genes off). */
export function readOf(g) {
  const lay = layoutOf(g);
  if (!lay.N_READ) return null;
  const ge = genesOf(g);
  const r = readParamsFromGenes(ge.readNameGene, ge.readPlayGene, ge.readL2Gene, ge.lieGene);
  return r.betaName || r.betaPlay || r.l2 || r.lie ? r : null;
}

export function netChooser(genome, match = {}, trace = null, hook = null) {
  const g = genome instanceof Float64Array ? genome : unpackGenome(genome);
  const lay = layoutOf(g);
  const read = readOf(g);
  return (state, player, rng) => {
    const obs = observe(state, player);
    const d = decisionInputs(obs, rng, matchFor(match, player), { layout: lay, read });
    if (trace && d.belief && d.belief.readError) trace.readErrors = (trace.readErrors || 0) + 1;
    const finish = (action) => {
      if (typeof hook === "function") hook({ belief: d.belief, action, obs });
      return action;
    };
    if (d.forced) return finish(d.forced);
    if (!d.cands.length) return finish(heuristicChooser("v1")(state, player, rng));
    if (read && read.lie) {
      const o = liarOverride(obs, d, rng, read.lie);
      if (o) {
        if (trace) { record(trace, obs, { kind: o.kind, action: o.action }); trace.liarFires = (trace.liarFires || 0) + 1; }
        return finish(o.action);
      }
    }
    let h0;
    if (match) {
      if (!match.netMem) match.netMem = {};
      if (!match.netMem[player]) match.netMem[player] = { h0: new Float64Array(lay.H) };
      h0 = match.netMem[player].h0;
    }
    const { h } = gruForward(g, d.events, h0);
    if (match && match.netMem && match.netMem[player]) match.netMem[player].lastH = h;
    const { t } = torsoOf(g, h, d.glob);
    const i = pickIndex(g, t, d.cands, rng);
    const c = d.cands[i];
    // Break suit-lock: if both suits of the chosen rank are legal show-cards
    // (ask/respond), pick the twin uniformly with the game RNG. Does not
    // change naming actions (guess_card / pot_guess), which are scored by
    // exact id, and does not change genome layout.
    const action = randomizeSuitAction(c.action, obs.legalActions || [], rng);
    if (trace) record(trace, obs, action === c.action ? c : { ...c, action });
    return finish(action);
  };
}

export function chooserFor(desc, match = {}, trace = null, gameSeed = 0) {
  if (!desc) throw new Error("missing descriptor");
  const kind = desc.kind || desc.type;
  if (kind === "net") return netChooser(desc.genome, match, trace);
  // Caller-built chooser (e.g. netSearch.searchChooser) that needs the live match object.
  if (kind === "custom" && typeof desc.make === "function") return desc.make(match, trace);
  if (kind === "r1") return (s, p, r) => r1Chooser(desc.genome)(s, p, r);
  if (kind === "mix") {
    const r = makeRng(seedToInt(gameSeed) ^ 0x51ed);
    const w = desc.weights || desc.members.map(() => 1);
    let u = r() * w.reduce((a, b) => a + b, 0);
    let i = 0;
    for (; i < desc.members.length - 1; i++) {
      u -= w[i];
      if (u <= 0) break;
    }
    return chooserFor(desc.members[i], match, trace, gameSeed + i + 1);
  }
  return heuristicChooser(kind);
}

function dealMakeup(state, player) {
  const hand = state.hands[player];
  const ranks = hand.map((id) => parseCardId(id).rank);
  return {
    hubs: ranks.filter((r) => r === "A" || r === "2" || r === "3").length,
    fives: ranks.filter((r) => r === "5").length,
    tens: ranks.filter((r) => r === "10").length,
    n: hand.length,
    first: state.firstPlayer === player,
  };
}

/**
 * Play a win/loss game or a points match, keeping match score in the net's
 * inputs, and optionally recording a PG/BC log for player 0.
 */
export function playSeries(seed, desc0, desc1, region, opts = {}) {
  const cfg = regionConfig(region);
  const startingFirst = opts.startingFirst ?? 0;
  const matchState = {
    scores: [0, 0],
    games: 0,
    first: startingFirst,
    points: cfg.points,
    perfect: cfg.perfect,
    countReveal: cfg.countReveal,
    target: cfg.target || 10,
    maxGames: cfg.maxGames,
    oppRec: [emptyOppRec(), emptyOppRec()],
    netMem: {},
  };
  const traces = [opts.trace0 || null, opts.trace1 || null];
  const pg = opts.pg ? [] : null;
  const makeup = [];
  const gameStats = [];

  const mkChoose = (d, player) => (state, p, rng) => {
    const ch = chooserFor(d, matchState, traces[player], seed);
    if (pg && p === 0) {
      const obs = observe(state, p);
      const isNet = d.kind === "net" || d.type === "net";
      const lay = isNet ? layoutOf(d.genome) : null;
      const rd = isNet && lay && lay.N_READ ? readOf(d.genome instanceof Float64Array ? d.genome : unpackGenome(d.genome)) : null;
      const inp = decisionInputs(obs, rng, matchFor(matchState, p), { layout: lay || undefined, read: rd });
      const action = ch(state, p, rng);
      if (!inp.forced && inp.cands && inp.cands.length >= 2) {
        let y = inp.cands.findIndex((c) => actionKey(c.action) === actionKey(action));
        if (y < 0) {
          const extra = lay ? featuresForActionWithLayout(obs, inp.belief, action, lay) : featuresForAction(obs, inp.belief, action);
          if (extra) {
            inp.cands.push(extra);
            y = inp.cands.length - 1;
          }
        }
        if (y >= 0) {
          const mem = matchState.netMem && matchState.netMem[0];
          pg.push({
            gi: matchState.games,
            events: inp.events,
            glob: inp.glob,
            cands: inp.cands.map((c) => ({ x: c.x, head: c.head })),
            y,
            h0: mem && mem.h0 ? Float64Array.from(mem.h0) : undefined,
          });
        }
      }
      return action;
    }
    return ch(state, p, rng);
  };

  const gamesList = [];
  let match = cfg.match
    ? newMatch({ mode: cfg.perfect ? "perfect" : "points", firstPlayer: startingFirst, target: cfg.target, maxGames: cfg.maxGames })
    : null;
  let first = startingFirst;
  let scores = [0, 0];
  let firstKept = 0;
  let bothLoseGames = 0;
  let house = false;
  let winner = null;
  const maxG = cfg.maxGames;
  const choose0 = mkChoose(desc0, 0);
  const choose1 = mkChoose(desc1, 1);
  for (let i = 0; i < maxG; i++) {
    matchState.scores = scores.slice();
    matchState.games = i;
    matchState.first = first;
    const gseed = (seedToInt(seed) ^ Math.imul(i + 1, 0x9e3779b9)) >>> 0;
    let captured = false;
    const onDecision = (state) => {
      if (captured) return;
      captured = true;
      makeup.push({ p0: dealMakeup(state, 0), p1: dealMakeup(state, 1), first: state.firstPlayer });
    };
    const g = playGame(gseed, choose0, choose1, {
      firstPlayer: first,
      countReveal: cfg.countReveal,
      onDecision,
      check: opts.check === true,
      keepState: true,
    });
    updateOppRec(matchState.oppRec[0], g, 1);
    updateOppRec(matchState.oppRec[1], g, 0);
    if (matchState.netMem) {
      for (const p of [0, 1]) {
        const mem = matchState.netMem[p];
        // Carry only the units added in v4 (index >= the v3 width); the v3 units reset each
        // game exactly as before, so a warm-started net plays the same moves in every game
        // of a match on day one while the new memory units are free to learn.
        if (mem && mem.lastH) {
          const h0 = Float64Array.from(mem.lastH);
          for (let i = 0; i < Math.min(LAYOUT_V3.H, h0.length); i++) h0[i] = 0;
          mem.h0 = h0;
        }
      }
    }
    if (g.state) g.state = null;
    gamesList.push(g);
    gameStats.push({
      winner: g.winner,
      turns: g.turns,
      scores: g.scores,
      firstPotTurn: g.firstPotTurn,
      firstCorrect: g.firstCorrect,
      secondCorrect: g.secondCorrect,
      immediate: g.immediate,
      firstPlayer: g.firstPlayer,
      potGuesserFirst: g.potGuesserFirst,
      potGuesserSecond: g.potGuesserSecond,
    });
    if (!cfg.match) {
      winner = g.winner;
      break;
    }
    match = applyGameToMatch(match, g);
    scores = match.scores;
    first = match.first;
    firstKept = match.firstKept;
    bothLoseGames = match.bothLoseGames;
    house = match.house;
    winner = match.winner;
    if (match.done) break;
  }
  const seriesOut = {
    region,
    points: cfg.points,
    perfect: cfg.perfect,
    winner,
    house,
    games: gamesList.length,
    matchScores: cfg.match ? scores.slice() : null,
    game: gamesList[gamesList.length - 1],
    gameStats,
  };
  if (pg) {
    const ret = trainingPayoff(seriesOut, { bothZeroPenalty: opts.bothZeroPenalty ?? 0 });
    const perGame = opts.pgCredit === "game" && cfg.match;
    for (const d of pg) {
      // Train v3 (pgCredit "game"): in a match, a decision is credited with half the match
      // result and half its own game's result (scored the match's way: points for points,
      // 3-for-3 for perfect), instead of the match result alone.
      let r = ret;
      if (perGame) {
        const gs = gameStats[d.gi];
        let gr = 0;
        if (gs && gs.winner === 0) gr = cfg.perfect ? (gs.scores && gs.scores[0] === 3 ? 1 : 0) : (gs.scores && gs.scores[0] >= 2 ? gs.scores[0] / 3 : 0);
        r = 0.5 * ret + 0.5 * gr;
      }
      d.ret = r;
      d.adv = r - 0.5;
    }
  }
  return {
    region,
    points: cfg.points,
    perfect: cfg.perfect,
    winner,
    house,
    games: gamesList.length,
    matchScores: cfg.match ? scores.slice() : null,
    firstKept,
    bothLoseGames,
    startingFirst,
    game: gamesList[gamesList.length - 1],
    gamesList,
    gameStats,
    makeup,
    trace0: traces[0],
    pg,
  };
}

export function collectClone(teacher, opp, seeds, region = REGION.WINLOSS) {
  const data = [];
  const reveal = regionConfig(region).countReveal;
  for (const seed of seeds) {
    for (const seat of [0, 1]) {
      const t = chooserFor(teacher);
      const o = chooserFor(opp);
      const wrap = (ch, isTeacher) => (s, p, r) => {
        const a = ch(s, p, r);
        if (isTeacher && p === seat) {
          const obs = observe(s, p);
          const rng = makeRng((seedToInt(seed) ^ (p + 1) * 99991) >>> 0);
          const inp = decisionInputs(obs, rng, { firstMove: s.firstPlayer === p, points: false, countReveal: reveal }, { layout: activeLayout() });
          if (inp.forced || !inp.cands || inp.cands.length < 2) return a;
          let y = inp.cands.findIndex((c) => actionKey(c.action) === actionKey(a));
          if (y < 0) {
            const extra = featuresForAction(obs, inp.belief, a);
            if (!extra) return a;
            inp.cands.push(extra);
            y = inp.cands.length - 1;
          }
          data.push({
            events: inp.events,
            glob: Array.from(inp.glob),
            cands: inp.cands.map((c) => ({ x: Array.from(c.x), head: c.head })),
            y,
          });
        }
        return a;
      };
      playGame(seed, wrap(seat === 0 ? t : o, seat === 0), wrap(seat === 0 ? o : t, seat === 1), { countReveal: reveal });
    }
  }
  return data;
}

export { REGION, regionConfig, playGame };
