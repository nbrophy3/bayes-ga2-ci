/**
 * Bradley–Terry / Elo ladders for GA2, fitted from stored validation series
 * (no extra games). v1 is a fixed 1500 anchor. Each rule region has its own
 * ladder. A 0-0 both-lose, or a house-won match, is a loss for each
 * player against the other (two directed loss observations), not a draw
 * and not a result against a house player.
 */
import { closeSync, existsSync, openSync, readFileSync, readSync, statSync, writeFileSync } from "node:fs";
import { applyGameToMatch, newMatch, REGION } from "../match.js";

export const ELO_SCALE = 400;
export const ANCHOR_ID = "v1";
export const ANCHOR_RATING = 1500;
export const DEFAULT_VAL_SEEDS = { v1: 20, rusher: 8, slow: 6, bluffer: 6, hard: 4 };
export const HANDMADE = ["v1", "rusher", "slow", "bluffer", "hard"];
export const LIVE_REGIONS = [REGION.WINLOSS, REGION.POINTS, REGION.PERFECT];
export const HISTORICAL_REGIONS = [REGION.WINLOSS_REVEAL, REGION.POINTS_REVEAL];
export const REGION_ORDER = [...LIVE_REGIONS, ...HISTORICAL_REGIONS];

export function isMatchRegion(region) {
  return region === REGION.POINTS || region === REGION.POINTS_REVEAL || region === REGION.PERFECT;
}

export function isHistoricalRegion(region) {
  return HISTORICAL_REGIONS.includes(region);
}

/** True when both players scored 0 on the pot (a both-lose game). */
export function isBothZeroGame(g) {
  if (!g) return false;
  if (g.firstCorrect === 0 && g.secondCorrect === 0) return true;
  if (Array.isArray(g.scores) && g.scores[0] === 0 && g.scores[1] === 0) return true;
  return false;
}

export function expectedScore(ra, rb, scale = ELO_SCALE) {
  return 1 / (1 + 10 ** ((rb - ra) / scale));
}

export function opponentSchedule(valSeeds = DEFAULT_VAL_SEEDS) {
  const opps = [];
  for (const [name, n] of Object.entries(valSeeds)) {
    for (let i = 0; i < n; i++) {
      opps.push({ name, startingFirst: 0 });
      opps.push({ name, startingFirst: 1 });
    }
  }
  return opps;
}

/**
 * Rebuild one validation row's 88 series from stored gameStats, then split
 * them by the fixed opponent schedule. Match regions (points, perfect,
 * historical points-reveal) are recovered by replaying applyGameToMatch.
 */
export function reconstructPairs(row, valSeeds = DEFAULT_VAL_SEEDS) {
  const games = row.last?.gameStats;
  const schedule = opponentSchedule(valSeeds);
  if (!Array.isArray(games) || !games.length) {
    return fallbackPairs(row, "no-gameStats");
  }
  const matches = [];
  if (!isMatchRegion(row.region)) {
    for (const g of games) {
      const house = g.winner == null;
      matches.push({
        winner: g.winner ?? null,
        house,
        bothZeroGames: house || isBothZeroGame(g) ? 1 : 0,
      });
    }
  } else {
    const mode = row.region === REGION.PERFECT ? "perfect" : "points";
    let i = 0;
    while (i < games.length) {
      let match = newMatch({ mode });
      let bothZeroGames = 0;
      while (!match.done && i < games.length) {
        const g = games[i++];
        if (isBothZeroGame(g)) bothZeroGames += 1;
        match = applyGameToMatch(match, g);
      }
      if (!match.done) return fallbackPairs(row, "truncated-match");
      matches.push({ winner: match.winner, house: match.house, bothZeroGames });
    }
  }
  if (matches.length !== schedule.length) {
    return fallbackPairs(row, `match-count ${matches.length} != ${schedule.length}`);
  }
  const wins = matches.filter((m) => m.winner === 0).length;
  if (row.wins != null && wins !== row.wins) {
    return fallbackPairs(row, `wins ${wins} != ${row.wins}`);
  }
  const byOpp = new Map();
  for (let i = 0; i < matches.length; i++) {
    const name = schedule[i].name;
    let rec = byOpp.get(name);
    if (!rec) {
      rec = { opp: name, wins: 0, draws: 0, losses: 0, n: 0, mutualLosses: 0 };
      byOpp.set(name, rec);
    }
    const m = matches[i];
    if (m.winner === 0) {
      rec.wins += 1;
      rec.n += 1;
    } else if (m.winner === 1) {
      rec.losses += 1;
      rec.n += 1;
    } else {
      // Series both-lose / house-won match: each player loses to the other.
      rec.mutualLosses += 1;
    }
    // 0-0 games inside a match are extra mutual losses. A single-game
    // both-lose is already counted above, so only add leftovers.
    if (isMatchRegion(row.region) && m.bothZeroGames) rec.mutualLosses += m.bothZeroGames;
  }
  return { ok: true, reason: null, pairs: [...byOpp.values()], fallback: false };
}

function fallbackPairs(row, reason) {
  const mutualLosses = (row.last?.bothLose || 0) + (row.last?.house || 0);
  const losses = row.last?.losses != null
    ? row.last.losses
    : Math.max(0, (row.n || 0) - (row.wins || 0) - mutualLosses);
  return {
    ok: false,
    reason,
    fallback: true,
    pairs: [{
      opp: "field",
      wins: row.wins || 0,
      draws: 0,
      losses,
      n: (row.wins || 0) + losses,
      mutualLosses,
    }],
  };
}

/** Aggregate (a vs b) results into pairwise records, a's perspective. */
export function addPair(list, a, b, wins, draws, losses, meta = {}) {
  const mutualLosses = meta.mutualLosses || 0;
  if (!wins && !draws && !losses && !mutualLosses) return;
  const rest = { ...meta };
  delete rest.mutualLosses;
  list.push({ a, b, wins, draws, losses, mutualLosses, n: wins + draws + losses + mutualLosses, ...rest });
}

/**
 * Maximum-likelihood Bradley–Terry ratings on an Elo scale.
 * `pairs` items: { a, b, wins, draws, losses, mutualLosses? } from a's
 * perspective. mutualLosses are 0-0 / house-won matches: A loses to B and
 * B loses to A (two directed losses, not a draw).
 * `v1` (or opts.anchorId) is held at opts.anchorRating (default 1500).
 * A weak Gaussian prior (sd = priorSd) keeps 0–N or N–0 ratings finite.
 */
export function fitElo(pairs, opts = {}) {
  const scale = opts.scale ?? ELO_SCALE;
  const anchorId = opts.anchorId ?? ANCHOR_ID;
  const anchorRating = opts.anchorRating ?? ANCHOR_RATING;
  const priorSd = opts.priorSd ?? 400;
  const lambda = 1 / (priorSd * priorSd);
  const ids = new Set();
  for (const p of pairs) {
    ids.add(p.a);
    ids.add(p.b);
  }
  if (opts.ensure) for (const id of opts.ensure) ids.add(id);
  const players = [...ids];
  if (!players.length) return { ratings: {}, se: {}, nGames: {}, players: [] };
  const hasAnchor = players.includes(anchorId);
  const free = players.filter((id) => id !== anchorId);
  const idx = new Map(free.map((id, i) => [id, i]));
  const ratingOf = (id, x) => (id === anchorId && hasAnchor ? anchorRating : x[idx.get(id)]);
  const x = free.map(() => anchorRating);
  const k = Math.LN10 / scale;

  const observe = (xCur, g, H, a, b, n, s) => {
    if (!n) return;
    const ev = expectedScore(ratingOf(a, xCur), ratingOf(b, xCur), scale);
    const w = n * ev * (1 - ev) * k * k;
    const grad = n * (s - ev) * k;
    const ia = a === anchorId && hasAnchor ? -1 : idx.get(a);
    const ib = b === anchorId && hasAnchor ? -1 : idx.get(b);
    if (ia >= 0) g[ia] += grad;
    if (ib >= 0) g[ib] -= grad;
    if (H) {
      if (ia >= 0) H[ia][ia] += w;
      if (ib >= 0) H[ib][ib] += w;
      if (ia >= 0 && ib >= 0) {
        H[ia][ib] -= w;
        H[ib][ia] -= w;
      }
    }
  };
  const accum = (xCur, g, H) => {
    for (const p of pairs) {
      const n = (p.wins || 0) + (p.draws || 0) + (p.losses || 0);
      if (n) {
        const s = ((p.wins || 0) + 0.5 * (p.draws || 0)) / n;
        observe(xCur, g, H, p.a, p.b, n, s);
      }
      if (p.mutualLosses) {
        observe(xCur, g, H, p.a, p.b, p.mutualLosses, 0);
        observe(xCur, g, H, p.b, p.a, p.mutualLosses, 0);
      }
    }
    for (let i = 0; i < free.length; i++) {
      const prior = lambda * (xCur[i] - anchorRating);
      g[i] -= prior;
      if (H) H[i][i] += lambda;
    }
  };

  const solve = (H, g) => {
    // Gaussian elimination on the information matrix for Newton step.
    const n = g.length;
    const A = H.map((row, i) => row.slice().concat([g[i]]));
    for (let col = 0; col < n; col++) {
      let piv = col;
      for (let r = col + 1; r < n; r++) if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
      if (Math.abs(A[piv][col]) < 1e-12) continue;
      if (piv !== col) [A[col], A[piv]] = [A[piv], A[col]];
      const div = A[col][col];
      for (let c = col; c <= n; c++) A[col][c] /= div;
      for (let r = 0; r < n; r++) {
        if (r === col) continue;
        const f = A[r][col];
        for (let c = col; c <= n; c++) A[r][c] -= f * A[col][c];
      }
    }
    return A.map((row) => row[n] || 0);
  };

  for (let iter = 0; iter < 40; iter++) {
    const g = free.map(() => 0);
    const H = free.map(() => free.map(() => 0));
    accum(x, g, H);
    const step = solve(H, g);
    let max = 0;
    for (let i = 0; i < free.length; i++) {
      x[i] += step[i];
      max = Math.max(max, Math.abs(step[i]));
    }
    if (max < 1e-5) break;
  }

  const g = free.map(() => 0);
  const H = free.map(() => free.map(() => 0));
  accum(x, g, H);
  const se = {};
  if (free.length) {
    const I = H.map((row) => row.slice());
    const inv = invertSpd(I);
    for (let i = 0; i < free.length; i++) {
      const v = inv ? inv[i][i] : 1 / Math.max(I[i][i], 1e-9);
      se[free[i]] = Math.sqrt(Math.max(0, v));
    }
  }
  if (hasAnchor) se[anchorId] = 0;

  const ratings = {};
  const nGames = {};
  for (const id of players) {
    ratings[id] = id === anchorId && hasAnchor ? anchorRating : x[idx.get(id)];
    nGames[id] = 0;
  }
  for (const p of pairs) {
    const n = (p.wins || 0) + (p.draws || 0) + (p.losses || 0);
    nGames[p.a] = (nGames[p.a] || 0) + n;
    nGames[p.b] = (nGames[p.b] || 0) + n;
    if (p.mutualLosses) {
      nGames[p.a] = (nGames[p.a] || 0) + p.mutualLosses;
      nGames[p.b] = (nGames[p.b] || 0) + p.mutualLosses;
    }
  }
  return { ratings, se, nGames, players, anchorId, anchorRating, scale };
}

function invertSpd(M) {
  const n = M.length;
  if (!n) return [];
  const A = M.map((row, i) => {
    const r = row.slice();
    for (let j = 0; j < n; j++) r.push(i === j ? 1 : 0);
    return r;
  });
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
    if (Math.abs(A[piv][col]) < 1e-12) return null;
    if (piv !== col) [A[col], A[piv]] = [A[piv], A[col]];
    const div = A[col][col];
    for (let c = 0; c < 2 * n; c++) A[col][c] /= div;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = A[r][col];
      for (let c = 0; c < 2 * n; c++) A[r][c] -= f * A[col][c];
    }
  }
  return A.map((row) => row.slice(n));
}

export function recordFromValidations(validations, valSeeds = DEFAULT_VAL_SEEDS) {
  const byRegion = new Map();
  const warnings = [];
  for (const v of validations || []) {
    for (const row of v.rows || []) {
      if (!byRegion.has(row.region)) byRegion.set(row.region, []);
      const rec = reconstructPairs(row, valSeeds);
      if (!rec.ok) warnings.push(`${row.region}/${row.island}/${row.id} gen ${v.gen}: ${rec.reason}; used overall vs field`);
      const list = byRegion.get(row.region);
      const meta = {
        gen: v.gen,
        island: row.island,
        region: row.region,
        champId: row.id,
        fallback: rec.fallback,
      };
      for (const p of rec.pairs) {
        addPair(list, row.id, p.opp, p.wins, p.draws, p.losses, { ...meta, mutualLosses: p.mutualLosses || 0 });
      }
    }
  }
  return { byRegion, warnings };
}

export function ladderForRegion(region, pairs, validations, opts = {}) {
  const ensure = [...(opts.handmade || HANDMADE)];
  const fit = fitElo(pairs, { ...opts, ensure: opts.anchorId === "v1" ? ensure : ensure });
  const lastV = (validations || []).filter((v) => (v.rows || []).some((r) => r.region === region)).at(-1);
  const latestGen = lastV ? lastV.gen : null;
  const latestIds = new Set((lastV?.rows || []).filter((r) => r.region === region).map((r) => r.id));
  const meta = new Map();
  for (const id of HANDMADE) {
    meta.set(id, { id, kind: "handmade", island: id === "v1" ? "v1" : id, label: id === "v1" ? "v1 (anchor)" : id });
  }
  meta.set("field", { id: "field", kind: "field", island: "—", label: "validation mix (fallback)" });
  for (const v of validations || []) {
    for (const row of v.rows || []) {
      if (row.region !== region) continue;
      if (!meta.has(row.id) || latestIds.has(row.id)) {
        meta.set(row.id, {
          id: row.id,
          kind: "champion",
          island: row.island,
          gen: v.gen,
          label: `${row.id} (${row.island} island, gen ${v.gen})`,
        });
      }
    }
  }
  const wdl = new Map();
  const bump = (id, wins, draws, losses) => {
    const rec = wdl.get(id) || { wins: 0, draws: 0, losses: 0, n: 0 };
    rec.wins += wins;
    rec.draws += draws;
    rec.losses += losses;
    rec.n += wins + draws + losses;
    wdl.set(id, rec);
  };
  for (const p of pairs) {
    bump(p.a, p.wins, p.draws, p.losses + (p.mutualLosses || 0));
    bump(p.b, p.losses, p.draws, p.wins);
    if (p.mutualLosses) bump(p.b, 0, 0, p.mutualLosses);
  }
  const rows = [];
  for (const id of fit.players) {
    if (id === "field" && !latestIds.has(id) && !(wdl.get(id)?.n)) continue;
    const m = meta.get(id) || { id, kind: "other", island: "—", label: id };
    const current = m.kind === "handmade" || m.kind === "field" || latestIds.has(id);
    const rec = wdl.get(id) || { wins: 0, draws: 0, losses: 0, n: 0 };
    rows.push({
      id,
      label: m.label,
      kind: m.kind,
      island: m.island,
      gen: m.gen ?? null,
      rating: fit.ratings[id],
      se: fit.se[id] ?? 0,
      ci95: 1.96 * (fit.se[id] ?? 0),
      ...rec,
      current,
    });
  }
  rows.sort((a, b) => b.rating - a.rating || a.id.localeCompare(b.id));
  const history = [];
  for (const v of validations || []) {
    for (const row of (v.rows || []).filter((r) => r.region === region)) {
      if (fit.ratings[row.id] == null) continue;
      history.push({
        gen: v.gen,
        island: row.island,
        id: row.id,
        rating: fit.ratings[row.id],
        se: fit.se[row.id] ?? 0,
        ci95: 1.96 * (fit.se[row.id] ?? 0),
        overall: row.overall,
        n: row.n,
      });
    }
  }
  return {
    region,
    latestGen,
    fit,
    rows,
    current: rows.filter((r) => r.current),
    history,
  };
}

export function buildLadders(validations, opts = {}) {
  const { byRegion, warnings } = recordFromValidations(validations, opts.valSeeds || DEFAULT_VAL_SEEDS);
  const ladders = {};
  for (const region of REGION_ORDER) {
    const pairs = byRegion.get(region) || [];
    if (!pairs.length && region === REGION.PERFECT) {
      ladders[region] = { region, latestGen: null, fit: { ratings: {}, se: {}, nGames: {}, players: [] }, rows: [], current: [], history: [], empty: true };
      continue;
    }
    if (!pairs.length) continue;
    ladders[region] = ladderForRegion(region, pairs, validations, opts);
  }
  // Any unexpected region names
  for (const region of byRegion.keys()) {
    if (!ladders[region]) ladders[region] = ladderForRegion(region, byRegion.get(region), validations, opts);
  }
  return { ladders, warnings };
}

function fmtRating(r) {
  return Number.isFinite(r) ? Math.round(r).toString() : "—";
}
function fmtCI(row) {
  if (row.id === ANCHOR_ID || !Number.isFinite(row.ci95) || row.ci95 === 0) return "—";
  return `±${Math.round(row.ci95)}`;
}
function fmtWdl(row) {
  return `${row.wins}–${row.draws}–${row.losses}`;
}

export function renderLadderTable(ladder, opts = {}) {
  const L = [];
  const title = opts.heading ?? `## ${ladder.region}`;
  L.push(title, "");
  if (ladder.empty) {
    L.push("No validation results yet. Rankings will appear after the next validation on this region.", "");
    return L.join("\n");
  }
  const genNote = ladder.latestGen == null ? "" : ` Latest validation: generation ${ladder.latestGen}.`;
  L.push(`Bradley–Terry fit on stored validation series, Elo scale, v1 fixed at 1500.${genNote} ± is a 95% interval from the observed information matrix. A 0-0 both-lose, or a house-won match, is a loss for each player against the other (not a draw).`, "");
  L.push("| Rank | Player | Elo | ±95% | W–D–L | N | Role |", "|---|---:|---:|---:|---|---:|---|");
  const show = opts.all ? ladder.rows : ladder.current;
  show.forEach((row, i) => {
    const role = row.kind === "handmade" ? "handmade" : row.kind === "champion" ? `champ / ${row.island}` : row.kind;
    L.push(`| ${i + 1} | ${row.label} | ${fmtRating(row.rating)} | ${fmtCI(row)} | ${fmtWdl(row)} | ${row.n} | ${role} |`);
  });
  L.push("");
  if (ladder.history?.length && opts.history !== false) {
    L.push("### Island champions over time", "");
    L.push("| Gen | Island | Id | Elo | ±95% | Val. win % | N |", "|---:|---|---|---:|---:|---:|---:|");
    for (const h of ladder.history) {
      L.push(`| ${h.gen} | ${h.island} | ${h.id} | ${fmtRating(h.rating)} | ${h.id === ANCHOR_ID || !h.ci95 ? "—" : `±${Math.round(h.ci95)}`} | ${h.overall == null ? "—" : `${(100 * h.overall).toFixed(1)}%`} | ${h.n ?? "—"} |`);
    }
    L.push("");
  }
  return L.join("\n");
}

export function renderEloMarkdown(result, opts = {}) {
  const L = [];
  if (!opts.omitTitle) {
    L.push("# GA2 Elo rankings", "");
    L.push(
      "Computed from stored validation series (no extra games). One ladder per rule region because a single-game rating does not transfer to match rules. The validation mix is v1 20, rusher 8, slow 6, bluffer 6, hard 4 deals × two seats (88 series). A 0-0 both-lose or a house-won match is a loss for each player against the other. Live regions are winloss, points, and perfect.",
      "",
    );
  } else {
    L.push("## Elo rankings", "");
    L.push("Bradley–Terry / Elo from stored validation series only, v1 fixed at 1500. Each live region (winloss, points, perfect) has its own ladder. A 0-0 both-lose or a house-won match is a loss for each player against the other. ± is a 95% interval.", "");
  }
  if (result.warnings?.length && opts.warnings) {
    L.push("Reconstruction notes:", ...result.warnings.map((w) => `- ${w}`), "");
  }
  const liveOnly = opts.liveOnly ?? Boolean(opts.omitTitle);
  let wroteHistoricalHead = false;
  for (const region of REGION_ORDER) {
    if (liveOnly && isHistoricalRegion(region)) continue;
    const ladder = result.ladders[region];
    if (!ladder) continue;
    if (!liveOnly && isHistoricalRegion(region) && !wroteHistoricalHead) {
      L.push("## Historical regions (retired)", "");
      L.push("winloss-reveal and points-reveal are no longer live training regions. These ladders are kept from stored validations.", "");
      wroteHistoricalHead = true;
    }
    const retired = isHistoricalRegion(region) ? " (historical; region retired)" : "";
    const heading = opts.omitTitle ? `### ${region}${retired}` : `## ${region}${retired}`;
    L.push(renderLadderTable(ladder, { heading, history: !opts.omitTitle, all: false }).trim(), "");
  }
  if (opts.humanSection) L.push(String(opts.humanSection).trim(), "");
  if (opts.updated) L.push(`Updated: ${opts.updated}`, "");
  return L.join("\n") + "\n";
}

export function formatPtNow(d = new Date()) {
  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone: "America/Los_Angeles",
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
    hour12: true,
  }).formatToParts(d);
  const get = (t) => parts.find((p) => p.type === t)?.value;
  return `${get("month")} ${get("day")}, ${get("year")}, ${get("hour")}:${get("minute")} ${get("dayPeriod")} PT`;
}

export function loadValidationsFromCkpt(ckptPath) {
  const st = statSync(ckptPath);
  const fd = openSync(ckptPath, "r");
  try {
    const headLen = Math.min(256 * 1024, st.size);
    const head = Buffer.alloc(headLen);
    readSync(fd, head, 0, headLen, 0);
    const key = Buffer.from('"validations":');
    const idx = head.indexOf(key);
    if (idx < 0) throw new Error(`no "validations" key near the start of ${ckptPath}`);
    let filePos = idx + key.length;
    const pieces = [];
    let depth = 0;
    let inStr = false;
    let escape = false;
    let started = false;
    let done = false;
    const feed = (bytes, n) => {
      let start = 0;
      for (let i = 0; i < n; i++) {
        const c = bytes[i];
        if (inStr) {
          if (escape) escape = false;
          else if (c === 92) escape = true;
          else if (c === 34) inStr = false;
          continue;
        }
        if (!started) {
          if (c === 32 || c === 10 || c === 13 || c === 9) continue;
          if (c !== 91) throw new Error("validations value is not an array");
          started = true;
          depth = 1;
          start = i;
          continue;
        }
        if (c === 34) { inStr = true; continue; }
        if (c === 91 || c === 123) depth += 1;
        else if (c === 93 || c === 125) {
          depth -= 1;
          if (depth === 0) {
            pieces.push(Buffer.from(bytes.subarray(start, i + 1)));
            done = true;
            return;
          }
        }
      }
      if (started) pieces.push(Buffer.from(bytes.subarray(start, n)));
    };
    // remaining head
    const first = head.subarray(filePos);
    feed(first, first.length);
    filePos = headLen;
    const chunk = Buffer.alloc(1024 * 1024);
    while (!done && filePos < st.size) {
      const n = readSync(fd, chunk, 0, chunk.length, filePos);
      if (!n) break;
      feed(chunk, n);
      filePos += n;
    }
    if (!done) throw new Error("could not find the end of the validations array");
    const raw = Buffer.concat(pieces);
    const data = JSON.parse(raw.toString("utf8"));
    if (!Array.isArray(data)) throw new Error("validations is not an array");
    return data;
  } finally {
    closeSync(fd);
  }
}

function peekFile(path, n = 120) {
  const fd = openSync(path, "r");
  try {
    const buf = Buffer.alloc(n);
    const got = readSync(fd, buf, 0, n, 0);
    return buf.subarray(0, got).toString("utf8");
  } finally {
    closeSync(fd);
  }
}

export function loadValidations(source) {
  if (!source) return [];
  if (Array.isArray(source)) return source;
  if (source.validations) return source.validations;
  if (typeof source === "string") {
    if (!existsSync(source)) throw new Error(`no file at ${source}`);
    const peek = peekFile(source, 160);
    const trimmed = peek.trimStart();
    if (trimmed.startsWith("{") && (trimmed.includes('"validations"') || trimmed.includes('"version"'))) {
      return loadValidationsFromCkpt(source);
    }
    if (trimmed.startsWith("[") || trimmed.startsWith("{")) {
      const parsed = JSON.parse(readFileSync(source, "utf8"));
      return parsed.validations || parsed;
    }
  }
  return [];
}

export function upsertMarkdownSection(md, heading, body) {
  const text = md || "";
  const headingRe = new RegExp(`^## ${heading.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\s*$`, "m");
  const start = text.search(headingRe);
  const block = body.trimEnd() + "\n";
  if (start < 0) {
    const trimmed = text.replace(/\s*$/, "\n");
    return trimmed + (trimmed.endsWith("\n\n") ? "" : "\n") + block + (block.endsWith("\n") ? "" : "\n");
  }
  const after = text.slice(start + 1);
  const next = after.search(/^## /m);
  const end = next < 0 ? text.length : start + 1 + next;
  return text.slice(0, start) + block + (next < 0 || text.slice(end).startsWith("\n") ? "" : "\n") + text.slice(end);
}

export function handmadeRatings(ladders, region = REGION.WINLOSS) {
  const ladder = ladders[region];
  const out = {};
  if (!ladder) return out;
  for (const row of ladder.rows) {
    if (row.kind === "handmade") out[row.id] = { rating: row.rating, se: row.se, ci95: row.ci95, n: row.n };
  }
  return out;
}

/** Site-bot calibration matches (single-game win/loss, both-lose = draw). */
export const SITE_SIM_MATCHES = [
  // groups-sim.md, 200 games per seat
  { a: "groups-v2", b: "groups", wins: 102, draws: 32, losses: 66, src: "logs/groups-sim.md" },
  { a: "groups", b: "groups-v2", wins: 84, draws: 20, losses: 96, src: "logs/groups-sim.md" },
  { a: "groups-v2", b: "easy", wins: 134, draws: 23, losses: 43, src: "logs/groups-sim.md" },
  { a: "easy", b: "groups-v2", wins: 36, draws: 24, losses: 140, src: "logs/groups-sim.md" },
  { a: "groups-v2", b: "random", wins: 132, draws: 28, losses: 40, src: "logs/groups-sim.md" },
  { a: "random", b: "groups-v2", wins: 62, draws: 25, losses: 113, src: "logs/groups-sim.md" },
  { a: "groups-v2", b: "hard", wins: 125, draws: 18, losses: 57, src: "logs/groups-sim.md" },
  { a: "hard", b: "groups-v2", wins: 67, draws: 11, losses: 122, src: "logs/groups-sim.md" },
  { a: "hard", b: "medium", wins: 106, draws: 0, losses: 94, src: "logs/groups-sim.md" },
  { a: "medium", b: "hard", wins: 98, draws: 0, losses: 102, src: "logs/groups-sim.md" },
  // groups-v3.md
  { a: "groups-v3", b: "groups", wins: 98, draws: 14, losses: 88, src: "logs/groups-v3.md" },
  { a: "groups", b: "groups-v3", wins: 94, draws: 21, losses: 85, src: "logs/groups-v3.md" },
  { a: "groups-v3", b: "groups-v2", wins: 70, draws: 38, losses: 92, src: "logs/groups-v3.md" },
  { a: "groups-v2", b: "groups-v3", wins: 111, draws: 32, losses: 57, src: "logs/groups-v3.md" },
  { a: "groups-v3", b: "hard", wins: 77, draws: 2, losses: 21, src: "logs/groups-v3.md" },
  { a: "hard", b: "groups-v3", wins: 34, draws: 2, losses: 64, src: "logs/groups-v3.md" },
  // groups-v4.md
  { a: "groups-v4", b: "groups", wins: 104, draws: 2, losses: 94, src: "logs/groups-v4.md" },
  { a: "groups", b: "groups-v4", wins: 129, draws: 2, losses: 69, src: "logs/groups-v4.md" },
  { a: "groups-v4", b: "groups-v3", wins: 39, draws: 5, losses: 56, src: "logs/groups-v4.md" },
  { a: "groups-v3", b: "groups-v4", wins: 55, draws: 4, losses: 41, src: "logs/groups-v4.md" },
  { a: "groups-v4", b: "hard", wins: 72, draws: 0, losses: 28, src: "logs/groups-v4.md" },
  { a: "hard", b: "groups-v4", wins: 38, draws: 0, losses: 62, src: "logs/groups-v4.md" },
  // logs/sim-summary.md
  { a: "medium", b: "random", wins: 167, draws: 8, losses: 125, src: "logs/sim-summary.md" },
  { a: "random", b: "medium", wins: 126, draws: 12, losses: 162, src: "logs/sim-summary.md" },
  { a: "hard", b: "random", wins: 170, draws: 10, losses: 120, src: "logs/sim-summary.md" },
  { a: "random", b: "hard", wins: 133, draws: 10, losses: 157, src: "logs/sim-summary.md" },
  { a: "medium", b: "easy", wins: 142, draws: 2, losses: 156, src: "logs/sim-summary.md" },
  { a: "easy", b: "random", wins: 80, draws: 14, losses: 106, src: "logs/sim-summary.md" },
];

const SITE_LABELS = {
  groups: "Group tracker (v1)",
  v1: "Group tracker (v1)",
  "groups-v2": "Group tracker + counts (v2)",
  "groups-v3": "Look-ahead (v3)",
  "groups-v3-match": "Look-ahead, match score (v3)",
  "groups-v3-house": "Look-ahead, house score (v3)",
  "groups-v4": "Look-ahead tracker (v4)",
  hard: "Deep sampler (Hard)",
  medium: "Sampler (Medium)",
  easy: "Rule-of-thumb (Easy)",
  random: "Random",
};

/**
 * Site-menu ratings: v1 and hard are taken from the winloss ladder (hard is
 * already a validation anchor). Other UI bots are fitted from published
 * single-game sims, with those two anchors held fixed so the play-menu scale
 * matches the GA2 winloss ladder.
 */
export function fitSiteRatings(ladders, opts = {}) {
  const wl = handmadeRatings(ladders, opts.region || REGION.WINLOSS);
  const v1 = wl.v1?.rating ?? ANCHOR_RATING;
  const hard = wl.hard?.rating;
  const pairs = SITE_SIM_MATCHES.map((p) => ({ a: p.a, b: p.b, wins: p.wins, draws: p.draws, losses: p.losses }));
  // Alias groups <-> v1 so sim "groups" shares the v1 anchor.
  const remap = (id) => (id === "groups" ? "v1" : id);
  const remapped = pairs.map((p) => ({ ...p, a: remap(p.a), b: remap(p.b) }));
  // If we know hard's ladder rating, add a tightly weighted pseudo-match that
  // holds it there by treating it as a second anchor via a two-step fit:
  // first fit with only v1 anchored, then... better: fix both by pinning.
  // Implement pin by running fitElo with anchor v1, then shifting? No — that
  // wouldn't hold hard. Use a custom pin list via a strong prior pair.
  // Simplest: add many virtual draws between a dummy and hard at the target,
  // or extend fitElo with extraAnchors.
  const extraAnchors = { v1 };
  if (Number.isFinite(hard)) extraAnchors.hard = hard;
  const fit = fitEloPinned(remapped, extraAnchors, { priorSd: opts.priorSd ?? 400 });
  const asOfGen = ladders[REGION.WINLOSS]?.latestGen ?? null;
  const ratings = {};
  const put = (id, key, source) => {
    const r = fit.ratings[key];
    if (r == null) return;
    ratings[id] = {
      rating: r,
      se: fit.se[key] ?? 0,
      ci95: 1.96 * (fit.se[key] ?? 0),
      source,
      label: SITE_LABELS[id] || id,
    };
  };
  put("groups", "v1", "ladder:v1");
  put("v1", "v1", "ladder:v1");
  put("hard", "hard", "ladder:hard");
  for (const id of ["groups-v2", "groups-v3", "groups-v4", "medium", "easy", "random"]) {
    put(id, id, "sim+ladder");
  }
  // Same policy, different objective; site still plays a single win/loss game.
  if (ratings["groups-v3"]) {
    ratings["groups-v3-match"] = { ...ratings["groups-v3"], label: SITE_LABELS["groups-v3-match"], source: "approx:groups-v3" };
    ratings["groups-v3-house"] = { ...ratings["groups-v3"], label: SITE_LABELS["groups-v3-house"], source: "approx:groups-v3" };
  }
  return { ratings, asOfGen, fit };
}

/** Like fitElo, but several ids can be held at fixed ratings. */
export function fitEloPinned(pairs, anchors, opts = {}) {
  const scale = opts.scale ?? ELO_SCALE;
  const priorSd = opts.priorSd ?? 400;
  const lambda = 1 / (priorSd * priorSd);
  const ids = new Set();
  for (const p of pairs) {
    ids.add(p.a);
    ids.add(p.b);
  }
  for (const id of Object.keys(anchors)) ids.add(id);
  const players = [...ids];
  const pinned = new Map(Object.entries(anchors).map(([id, r]) => [id, r]));
  const free = players.filter((id) => !pinned.has(id));
  const idx = new Map(free.map((id, i) => [id, i]));
  const defaultR = pinned.get(ANCHOR_ID) ?? ANCHOR_RATING;
  const ratingOf = (id, x) => (pinned.has(id) ? pinned.get(id) : x[idx.get(id)]);
  const x = free.map(() => defaultR);
  const k = Math.LN10 / scale;

  const accum = (xCur, g, H) => {
    for (const p of pairs) {
      const n = (p.wins || 0) + (p.draws || 0) + (p.losses || 0);
      if (!n) continue;
      const s = ((p.wins || 0) + 0.5 * (p.draws || 0)) / n;
      const ev = expectedScore(ratingOf(p.a, xCur), ratingOf(p.b, xCur), scale);
      const w = n * ev * (1 - ev) * k * k;
      const grad = n * (s - ev) * k;
      const ia = pinned.has(p.a) ? -1 : idx.get(p.a);
      const ib = pinned.has(p.b) ? -1 : idx.get(p.b);
      if (ia >= 0) g[ia] += grad;
      if (ib >= 0) g[ib] -= grad;
      if (H) {
        if (ia >= 0) H[ia][ia] += w;
        if (ib >= 0) H[ib][ib] += w;
        if (ia >= 0 && ib >= 0) {
          H[ia][ib] -= w;
          H[ib][ia] -= w;
        }
      }
    }
    for (let i = 0; i < free.length; i++) {
      g[i] -= lambda * (xCur[i] - defaultR);
      if (H) H[i][i] += lambda;
    }
  };

  const solve = (H, g) => {
    const n = g.length;
    const A = H.map((row, i) => row.slice().concat([g[i]]));
    for (let col = 0; col < n; col++) {
      let piv = col;
      for (let r = col + 1; r < n; r++) if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
      if (Math.abs(A[piv][col]) < 1e-12) continue;
      if (piv !== col) [A[col], A[piv]] = [A[piv], A[col]];
      const div = A[col][col];
      for (let c = col; c <= n; c++) A[col][c] /= div;
      for (let r = 0; r < n; r++) {
        if (r === col) continue;
        const f = A[r][col];
        for (let c = col; c <= n; c++) A[r][c] -= f * A[col][c];
      }
    }
    return A.map((row) => row[n] || 0);
  };

  for (let iter = 0; iter < 40; iter++) {
    if (!free.length) break;
    const g = free.map(() => 0);
    const H = free.map(() => free.map(() => 0));
    accum(x, g, H);
    const step = solve(H, g);
    let max = 0;
    for (let i = 0; i < free.length; i++) {
      x[i] += step[i];
      max = Math.max(max, Math.abs(step[i]));
    }
    if (max < 1e-5) break;
  }

  const ratings = {};
  const se = {};
  for (const [id, r] of pinned) {
    ratings[id] = r;
    se[id] = 0;
  }
  if (free.length) {
    const g = free.map(() => 0);
    const H = free.map(() => free.map(() => 0));
    accum(x, g, H);
    const inv = invertSpd(H.map((row) => row.slice()));
    for (let i = 0; i < free.length; i++) {
      ratings[free[i]] = x[i];
      const v = inv ? inv[i][i] : 1 / Math.max(H[i][i], 1e-9);
      se[free[i]] = Math.sqrt(Math.max(0, v));
    }
  }
  return { ratings, se, players };
}

export function renderSiteRatingsMarkdown(site) {
  const L = ["## Site opponent ratings (win/loss, for Nicholas's Elo)", ""];
  L.push(
    "The play menu uses these baked win/loss ratings. v1 and Hard come from the winloss validation ladder; the other menu bots are fitted from existing single-game sims with those two held fixed. Look-ahead match/house variants use the v3 rating (the site still plays a single win/loss game).",
    "",
  );
  if (site.asOfGen != null) L.push(`Winloss ladder as of generation ${site.asOfGen}.`, "");
  L.push("A 0-0 both-lose on the site is a loss against that AI opponent's baked rating.", "");
  L.push("| Opponent | Elo | ±95% | Source |", "|---|---:|---:|---|");
  const ids = ["groups", "groups-v2", "groups-v3", "groups-v3-match", "groups-v3-house", "groups-v4", "hard", "medium", "easy", "random"];
  for (const id of ids) {
    const r = site.ratings[id];
    if (!r) continue;
    const ci = r.source?.startsWith("ladder") || r.source?.startsWith("approx") ? (r.source.startsWith("ladder:v1") ? "—" : (r.ci95 ? `±${Math.round(r.ci95)}` : "—")) : (r.ci95 ? `±${Math.round(r.ci95)}` : "—");
    L.push(`| ${r.label} (\`${id}\`) | ${Math.round(r.rating)} | ${ci} | ${r.source} |`);
  }
  L.push("");
  return L.join("\n");
}

export function renderHumanMarkdown(human, opts = {}) {
  const L = ["## Nicholas (Human vs AI)", ""];
  if (!human || !human.n) {
    L.push(
      "No exported Human vs AI games loaded. Play on the site (win/loss, no count reveal) and export, or run `node scripts/elo.mjs --human bayes-games-YYYYMMDD.json`. The play menu also shows a running Elo from games saved in the browser. Ratings are provisional until 20 games.",
      "",
    );
    return L.join("\n");
  }
  const tag = human.provisional ? "provisional" : "established";
  L.push(`Running Elo: **${Math.round(human.rating)}** (${human.n} game${human.n === 1 ? "" : "s"}, ${tag}, start 1500, K=${human.n < 20 ? 40 : 20} after the 20th). Opponent ratings are the baked win/loss ladder / sim scale. A 0-0 both-lose is a loss against that AI opponent.`, "");
  L.push(`Record vs AI: ${human.wins}–${human.draws}–${human.losses}.`, "");
  if (human.skipped?.length) {
    L.push(`Skipped ${human.skipped.length} record${human.skipped.length === 1 ? "" : "s"} (hot-seat, unrated opponent, or incomplete).`, "");
  }
  if (opts.history && human.history?.length) {
    L.push("| # | Game | Opponent | Opp. Elo | Result | Elo after |", "|---:|---|---|---:|---|---:|");
    for (const h of human.history) {
      const res = h.score === 1 ? "win" : h.score === 0 ? "loss" : "draw";
      L.push(`| ${h.n} | ${h.id || "—"} | ${h.opponentLabel || h.opponent} | ${Math.round(h.oppRating)} | ${res} | ${Math.round(h.after)} |`);
    }
    L.push("");
  }
  return L.join("\n");
}

export function writeEloRatingsModule(site, destPath) {
  const body = `/**
 * Baked opponent Elo for the site play menu (win/loss, no count reveal).
 * Generated by \`node scripts/elo.mjs --bake\`. v1 is the 1500 anchor.
 * Do not import ga2/ from this file — the standalone bundle must stay lean.
 */
export const ELO_SCALE = 400;
export const ANCHOR_ID = "v1";
export const ANCHOR_RATING = 1500;
export const START_RATING = 1500;
export const PROVISIONAL_GAMES = 20;
export const K_PROVISIONAL = 40;
export const K_STABLE = 20;
export const RATINGS_AS_OF_GEN = ${site.asOfGen == null ? "null" : JSON.stringify(site.asOfGen)};
export const SITE_RATINGS = ${JSON.stringify(site.ratings, null, 2)};

/** Map leftover ids / labels onto SITE_RATINGS keys. */
export const OPPONENT_ALIASES = {
  v1: "groups",
  "groups-v1": "groups",
  groups: "groups",
  "group tracker": "groups",
  "group tracker (v1, strongest)": "groups",
  "group tracker (v1)": "groups",
  "groups v1": "groups",
  "groups-v2": "groups-v2",
  "group tracker + counts (v2)": "groups-v2",
  "groups-v3": "groups-v3",
  "look-ahead (v3)": "groups-v3",
  "groups-v3-match": "groups-v3-match",
  "look-ahead, match score (v3)": "groups-v3-match",
  "groups-v3-house": "groups-v3-house",
  "look-ahead, house score (v3)": "groups-v3-house",
  "groups-v4": "groups-v4",
  "look-ahead tracker (v4)": "groups-v4",
  hard: "hard",
  "deep sampler (hard)": "hard",
  medium: "medium",
  "sampler (medium)": "medium",
  easy: "easy",
  "rule-of-thumb (easy)": "easy",
  random: "random",
  rusher: "rusher",
  slow: "slow",
  bluffer: "bluffer",
};
`;
  writeFileSync(destPath, body);
  return destPath;
}

/** Cheap hook for evolve2: compute ladders from in-memory validations and render. */
export function eloSectionFromValidations(validations, opts = {}) {
  const result = buildLadders(validations, opts);
  return {
    ...result,
    markdown: renderEloMarkdown(result, { omitTitle: opts.omitTitle !== false, warnings: false, updated: opts.updated, humanSection: opts.humanSection }),
    fullMarkdown: renderEloMarkdown(result, { omitTitle: false, warnings: true, updated: opts.updated, humanSection: opts.humanSection }),
  };
}
