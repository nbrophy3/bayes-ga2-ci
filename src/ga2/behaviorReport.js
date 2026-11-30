/**
 * Every-10-gen behavior snapshot of official bests vs handmade bots.
 * Records bluff rates, pot-call timing vs score, per-opponent adaptation,
 * and capped-match (house) rate vs rusher. Training-only; no style rewards.
 */
import { writeFileSync } from "node:fs";
import { playSeries } from "./players.js";
import { unpackGenome } from "./gru.js";
import { regionConfig } from "../match.js";

const HANDMADE = ["v1", "slow", "rusher", "bluffer"];

function officialBest(st, region) {
  const lastV = st.validations && st.validations.at(-1);
  let best = null;
  for (const island of Object.keys(st.regions[region].islands || {})) {
    const I = st.regions[region].islands[island];
    const val = lastV && lastV.rows && lastV.rows.find((r) => r.region === region && r.island === island);
    const champ = I.champion;
    const cand = champ || (I.pop && I.pop[0]);
    if (!cand) continue;
    const score = val ? val.overall : 0;
    if (!best || score > best.score) best = { region, island, id: cand.id, genome: cand.genome, score, val };
  }
  return best;
}

function pct(n, d) {
  if (!d) return "—";
  return `${(100 * n / d).toFixed(1)}%`;
}

function summarize(traces, series) {
  const t = traces || {};
  const games = series.reduce((a, s) => a + (s.games || 0), 0) || 1;
  const wins = series.filter((s) => s.winner === 0).length;
  const house = series.filter((s) => s.house).length;
  const n = series.length || 1;
  return {
    n,
    wins,
    win: wins / n,
    house,
    houseRate: house / n,
    games,
    cardGuesses: t.cardGuesses || 0,
    cardBluffs: t.cardBluffs || 0,
    riskyGuesses: t.riskyGuesses || 0,
    potInits: t.potInits || 0,
    potInitTurn: t.potInits ? (t.potInitTurnSum || 0) / t.potInits : 0,
    rushes: t.rushes || 0,
  };
}

function timingByScore(series) {
  // Mean first-pot turn when ahead / tied / behind at the start of the last game is
  // not always available; use match scores at end as a coarse split of house vs win.
  const won = series.filter((s) => s.winner === 0);
  const lost = series.filter((s) => s.winner === 1);
  const avgGames = (xs) => xs.length ? xs.reduce((a, s) => a + (s.games || 0), 0) / xs.length : 0;
  return { wonGames: avgGames(won), lostGames: avgGames(lost), wonN: won.length, lostN: lost.length };
}

export function writeBehaviorReport(st, opts = {}) {
  const deals = opts.deals ?? 16;
  const path = opts.path;
  const regions = opts.regions || Object.keys(st.regions || {}).filter((r) => r !== "winloss");
  const lines = [];
  lines.push(`# Behavior report — gen ${st.gen}`);
  lines.push("");
  lines.push(`${deals} deals × 2 seats vs v1, slow, rusher, bluffer. Fitness is still match wins only; this is a read-out, not a training target.`);
  lines.push("");
  const rows = [];
  for (const region of regions) {
    if (!st.regions[region]) continue;
    const best = officialBest(st, region);
    if (!best || !best.genome) continue;
    const genome = typeof best.genome === "string" ? unpackGenome(best.genome) : best.genome;
    const cfg = regionConfig(region);
    lines.push(`## ${region} — ${best.id} (${best.island}, official val ${best.score != null ? (100 * best.score).toFixed(1) + "%" : "n/a"})`);
    lines.push("");
    lines.push("| vs | W-L-H | win | house | card-bluff/guesses | risky | pot inits/game | mean init turn | games/match |");
    lines.push("|---|---|---|---|---|---|---|---|---|");
    const perOpp = {};
    for (const kind of HANDMADE) {
      const series = [];
      const trace = {};
      for (let i = 0; i < deals; i++) {
        for (const startingFirst of [0, 1]) {
          const seed = (2_700_000 + (st.gen || 0) * 10_000 + deals * 2 + i * 2 + startingFirst) >>> 0;
          const r = playSeries(seed, { kind: "net", genome }, { kind }, region, { startingFirst, trace0: trace });
          series.push(r);
        }
      }
      const sm = summarize(trace, series);
      perOpp[kind] = sm;
      const g = sm.cardGuesses;
      lines.push(
        `| ${kind} | ${sm.wins}-${sm.n - sm.wins - sm.house}-${sm.house} | ${pct(sm.wins, sm.n)} | ${pct(sm.house, sm.n)} | ${sm.cardBluffs}/${g} (${pct(sm.cardBluffs, g)}) | ${sm.riskyGuesses}/${g} | ${(sm.potInits / sm.games).toFixed(3)} | ${sm.potInitTurn.toFixed(1)} | ${(sm.games / sm.n).toFixed(2)} |`,
      );
    }
    const rusher = perOpp.rusher;
    lines.push("");
    lines.push(`Capped-match (house) rate vs rusher: ${rusher ? pct(rusher.house, rusher.n) : "—"}.`);
    lines.push("");
    rows.push({ region, id: best.id, island: best.island, perOpp });
  }
  lines.push("Bluff here means a named-from-own-hand card guess (legal, necessarily wrong) or the existing trace's card-bluff kind. Risky is a card guess at belief P<0.6.");
  lines.push("");
  const md = lines.join("\n");
  if (path) writeFileSync(path, md);
  return { md, path, rows };
}
