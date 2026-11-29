/**
 * Replay a saved human game and emit collectClone / adamTrain samples for
 * the human's decisions. Node-only (imports the GA feature stack); the
 * browser bundle must not import this file.
 */
import { applyAction, observe, PHASE } from "../engine.js";
import { makeRng, seedToInt } from "../rng.js";
import { actionKey, decisionInputs, featuresForAction } from "./features.js";
import { actionFromEvent, openDeal } from "../humanGames.js";

function serializeSample(inp, y) {
  return {
    events: (inp.events || []).map((e) => Array.from(e)),
    glob: Array.from(inp.glob),
    cands: inp.cands.map((c) => ({ x: Array.from(c.x), head: c.head })),
    y,
  };
}

/**
 * @returns {{ ok: boolean, reason?: string, samples: object[], stats: object|null, state?: object }}
 */
export function extractHumanSamples(record) {
  let g;
  try {
    g = openDeal(record);
  } catch (err) {
    return { ok: false, reason: err.message, samples: [], stats: null };
  }
  const seats = new Set(record.humanSeats || (record.human != null ? [record.human] : []));
  const countReveal = Boolean(record.rules?.countReveal);
  const points = record.rules?.scoring === "points";
  const seed = record.seed;
  const samples = [];
  const stats = { raw: 0, kept: 0, forced: 0, noMatch: 0, byType: {} };

  for (const ev of record.history || []) {
    const action = actionFromEvent(ev);
    if (!action) continue;
    if (seats.has(ev.player)) {
      stats.raw += 1;
      stats.byType[ev.type] = (stats.byType[ev.type] || 0) + 1;
      const obs = observe(g, ev.player);
      const rng = makeRng((seedToInt(seed) ^ (ev.player + 1) * 99991) >>> 0);
      const inp = decisionInputs(obs, rng, {
        firstMove: g.firstPlayer === ev.player,
        points,
        countReveal,
      });
      if (inp.forced || !inp.cands || inp.cands.length < 2) {
        stats.forced += 1;
      } else {
        let y = inp.cands.findIndex((c) => actionKey(c.action) === actionKey(action));
        if (y < 0) {
          const extra = featuresForAction(obs, inp.belief, action);
          if (extra) {
            inp.cands.push(extra);
            y = inp.cands.length - 1;
          }
        }
        if (y < 0) stats.noMatch += 1;
        else {
          samples.push(serializeSample(inp, y));
          stats.kept += 1;
        }
      }
    }
    try {
      g = applyAction(g, action);
    } catch (err) {
      return { ok: false, reason: `${ev.type}: ${err.message}`, samples, stats };
    }
  }
  if (g.phase !== PHASE.GAME_OVER) {
    return { ok: false, reason: `ended in phase ${g.phase}`, samples, stats };
  }
  return { ok: true, samples, stats, state: g };
}

export function opponentKey(rec) {
  if (rec.mode === "hvh") return "hot-seat";
  return rec.opponent || rec.opponentLabel || "unknown-ai";
}

export function resultForHuman(rec) {
  const w = rec.result ? rec.result.winner : undefined;
  if (rec.mode === "hvh") return w == null ? "bothLose" : "decided";
  const seat = rec.human ?? (rec.humanSeats && rec.humanSeats[0]);
  if (w == null) return "bothLose";
  if (seat == null) return "decided";
  return w === seat ? "win" : "loss";
}

export function summarizeImport(results) {
  const byOpp = {};
  let games = 0, skipped = 0, decisions = 0, raw = 0, forced = 0, noMatch = 0;
  const byType = {};
  for (const r of results) {
    if (!r.ok) { skipped += 1; continue; }
    games += 1;
    decisions += r.stats.kept;
    raw += r.stats.raw;
    forced += r.stats.forced;
    noMatch += r.stats.noMatch;
    for (const [t, n] of Object.entries(r.stats.byType)) byType[t] = (byType[t] || 0) + n;
    const k = opponentKey(r.record);
    const bucket = byOpp[k] || { games: 0, wins: 0, losses: 0, bothLose: 0, decided: 0, decisions: 0 };
    bucket.games += 1;
    bucket.decisions += r.stats.kept;
    const kind = resultForHuman(r.record);
    bucket[kind] = (bucket[kind] || 0) + 1;
    byOpp[k] = bucket;
  }
  return { games, skipped, decisions, raw, forced, noMatch, byType, byOpp, perGame: games ? decisions / games : 0 };
}

export function formatSummaryMarkdown(inputPath, sum) {
  const lines = [
    "# Human game import",
    "",
    `Source: \`${inputPath}\``,
    "",
    `- Games replayed: ${sum.games}` + (sum.skipped ? ` (${sum.skipped} failed and were skipped)` : ""),
    `- Human decisions kept (imitation samples): ${sum.decisions}`,
    `- Raw human actions: ${sum.raw} (skipped forced/single-option: ${sum.forced}, unmatched: ${sum.noMatch})`,
    `- Mean collectable decisions per game: ${sum.perGame.toFixed(1)}`,
    "",
    "## By opponent",
    "",
    "| Opponent | Games | Wins | Losses | Both lose | Decisions | Win rate |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
  ];
  for (const [k, b] of Object.entries(sum.byOpp)) {
    const wr = k === "hot-seat" || !(b.games)
      ? "—"
      : `${((b.wins / b.games) * 100).toFixed(1)}%`;
    lines.push(`| ${k} | ${b.games} | ${b.wins || 0} | ${b.losses || 0} | ${b.bothLose || 0} | ${b.decisions} | ${wr} |`);
  }
  lines.push("", "## Action types (raw human actions)", "");
  for (const [t, n] of Object.entries(sum.byType)) lines.push(`- ${t}: ${n}`);
  lines.push(
    "",
    "See the header of `scripts/human-import.mjs` for how to train a `nicholas` clone and inject it later. Nothing is injected by this script.",
    "",
  );
  return lines.join("\n");
}
