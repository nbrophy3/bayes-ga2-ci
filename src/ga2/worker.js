import { parentPort } from "node:worker_threads";
import { makeRng } from "../rng.js";
import { collectClone, playSeries, chooserFor } from "./players.js";
import { seriesIsBothZero } from "../match.js";
import { adamTrain, cloneAccuracy, unpackGenome, packGenome, randomGenome, copyGenome, setActiveLayout, layoutOf, LAYOUT_V3, LAYOUT_V4 } from "./gru.js";
import { mutate } from "./search.js";

parentPort.on("message", (msg) => {
  const { id, task } = msg;
  try {
    parentPort.postMessage({ id, result: handle(task) });
  } catch (err) {
    parentPort.postMessage({ id, error: String(err && err.stack ? err.stack : err) });
  }
});

function net(g) {
  return { kind: "net", genome: typeof g === "string" ? g : packGenome(g) };
}

function activateFrom(task) {
  const packed = task.genome || task.init;
  if (packed) {
    try {
      const g = unpackGenome(packed);
      if (g && g.length) setActiveLayout(layoutOf(g));
    } catch { /* keep current */ }
  } else if (task.netVersion === 3) setActiveLayout(LAYOUT_V3);
  else if (task.netVersion === 4) setActiveLayout(LAYOUT_V4);
}

function handle(task) {
  activateFrom(task);
  if (task.op === "collect") return collectClone(task.teacher, task.opp, task.seeds, task.region);
  if (task.op === "train") {
    const rng = makeRng(task.seed);
    const g = task.init ? unpackGenome(task.init) : randomGenome(rng, 0.5);
    adamTrain(g, task.data, rng, { epochs: task.epochs ?? 8, lr: task.lr ?? 0.002 });
    return { genome: packGenome(g), accuracy: cloneAccuracy(g, task.data) };
  }
  if (task.op === "series") {
    const r = playSeries(task.seed, task.a, task.b, task.region, {
      startingFirst: task.startingFirst ?? 0,
      trace0: task.trace ? {} : null,
      pg: Boolean(task.pg),
      bothZeroPenalty: task.bothZeroPenalty ?? 0,
    });
    return slim(r);
  }
  if (task.op === "eval") {
    return evalBot(task);
  }
  if (task.op === "pg") {
    const g = unpackGenome(task.genome);
    const rng = makeRng(task.seed ?? 1);
    adamTrain(g, task.data, rng, { epochs: task.epochs ?? 2, lr: task.lr ?? 0.0008 });
    return { genome: packGenome(g) };
  }
  throw new Error(`unknown op ${task.op}`);
}

function slim(r) {
  return {
    winner: r.winner,
    house: r.house,
    games: r.games,
    matchScores: r.matchScores,
    firstKept: r.firstKept,
    bothLoseGames: r.bothLoseGames || 0,
    startingFirst: r.startingFirst,
    gameStats: r.gameStats,
    makeup: r.makeup,
    trace0: r.trace0,
    pg: r.pg
      ? r.pg.slice(0, 24).map((d) => ({
          events: d.events.map((e) => Array.from(e)),
          glob: Array.from(d.glob),
          cands: d.cands.map((c) => ({ x: Array.from(c.x), head: c.head })),
          y: d.y,
          adv: d.adv,
          ret: d.ret,
          h0: d.h0 ? Array.from(d.h0) : undefined,
        }))
      : null,
    lastTurns: r.game ? r.game.turns : 0,
    lastScores: r.game ? r.game.scores : [null, null],
  };
}

function evalBot(task) {
  const a = { kind: "net", genome: task.genome };
  const out = {
    n: 0,
    wins: 0,
    losses: 0,
    bothLose: 0,
    bothZero: 0,
    house: 0,
    games: 0,
    turns: 0,
    cardsCorrect: 0,
    firstKept: 0,
    trace: {},
    gameStats: [],
    makeup: [],
    pg: [],
    seat: { first: { n: 0, wins: 0 }, second: { n: 0, wins: 0 } },
  };
  for (const o of task.opponents) {
    for (const seed of o.seeds) {
      const startingFirst = o.startingFirst != null ? o.startingFirst : seed % 2;
      const r = playSeries(seed, a, o.desc, task.region, {
        startingFirst,
        trace0: out.trace,
        pg: Boolean(task.pg),
        pgCredit: task.pgCredit || (task.pgMode === "v3" ? "game" : "series"),
        bothZeroPenalty: task.bothZeroPenalty ?? 0,
      });
      out.n += 1;
      out.games += r.games;
      out.firstKept += r.firstKept || 0;
      out.bothLoseGames = (out.bothLoseGames || 0) + (r.bothLoseGames || 0);
      if (r.house) out.house += 1;
      if (seriesIsBothZero(r)) out.bothZero += 1;
      if (r.winner === 0) out.wins += 1;
      else if (r.winner == null) out.bothLose += 1;
      else out.losses += 1;
      const seat = startingFirst === 0 ? "first" : "second";
      out.seat[seat].n += 1;
      if (r.winner === 0) out.seat[seat].wins += 1;
      if (o.desc && o.desc.archiveId) {
        out.vsArchive = out.vsArchive || {};
        const a = (out.vsArchive[o.desc.archiveId] = out.vsArchive[o.desc.archiveId] || { n: 0, wins: 0 });
        a.n += 1;
        if (r.winner === 0) a.wins += 1;
      }
      for (const g of r.gameStats || []) {
        out.turns += g.turns;
        out.cardsCorrect += g.scores && g.scores[0] != null ? g.scores[0] : 0;
        out.gameStats.push(g);
      }
      if (r.makeup) out.makeup.push(...r.makeup);
      if (r.pg) out.pg.push(...r.pg);
    }
  }
  if (task.pg && out.pg.length && task.pgMode === "v3") {
    // Train v3 PG: every decision of every series (uniform subsample up to 256, not the
    // first 24 of the last few series), advantage = return minus the batch mean, scaled by
    // the batch std, so a winning batch no longer just imitates its own sampled moves.
    const r = makeRng((task.pgSeed ?? 1) ^ 0x7f4a7c15);
    let data = out.pg;
    if (data.length > 256) {
      data = data.slice();
      for (let i = data.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [data[i], data[j]] = [data[j], data[i]]; }
      data = data.slice(0, 256);
    }
    const rets = data.map((d) => d.ret);
    const m = rets.reduce((a, b) => a + b, 0) / rets.length;
    const sd = Math.sqrt(rets.reduce((a, b) => a + (b - m) ** 2, 0) / rets.length);
    if (sd > 1e-6) {
      const g = unpackGenome(task.genome);
      adamTrain(g, data.map((d) => ({ ...d, adv: (0.5 * (d.ret - m)) / sd })), makeRng(task.pgSeed ?? 1), { epochs: 2, lr: 0.0008 });
      out.newGenome = packGenome(g);
    }
  } else if (task.pg && out.pg.length) {
    const cap = out.pg.slice(-40);
    const g = unpackGenome(task.genome);
    adamTrain(g, cap, makeRng(task.pgSeed ?? 1), { epochs: 2, lr: 0.0008 });
    out.newGenome = packGenome(g);
  }
  out.pg = undefined; // drop from IPC
  return out;
}
