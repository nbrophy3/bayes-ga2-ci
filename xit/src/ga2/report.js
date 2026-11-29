/** Text-only strategy reports (every 10 gens) and end-of-run SVG graphs. */
import { writeFileSync } from "node:fs";

export const fmt = (x) => `${(100 * x).toFixed(1)}%`;
export function avg(xs) {
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0;
}

export function wilson(k, n, z = 1.96) {
  if (!n) return { p: 0, lo: 0, hi: 0 };
  const p = k / n, z2 = z * z, den = 1 + z2 / n;
  const c = (p + z2 / (2 * n)) / den;
  const h = (z * Math.sqrt((p * (1 - p) + z2 / (4 * n)) / n)) / den;
  return { p, lo: Math.max(0, c - h), hi: Math.min(1, c + h) };
}

function rate(t, a, b) {
  const d = t[b] || 0;
  return d ? (t[a] || 0) / d : 0;
}

export function summarizeTrace(t = {}, nGames = 1) {
  return {
    potInitsPerGame: (t.potInits || 0) / Math.max(1, nGames),
    initTurn: t.potInits ? t.potInitTurnSum / t.potInits : 0,
    rush3: rate(t, "rushes", "potInits"),
    rush4: rate(t, "rushes4", "potInits"),
    cardBluff: rate(t, "cardBluffs", "cardGuesses"),
    risky: rate(t, "riskyGuesses", "cardGuesses"),
    split: rate(t, "potSplits", "firstPots"),
    bait: rate(t, "potBaits", "firstPots"),
    potBluff: rate(t, "potBluffs", "firstPots"),
    copy: rate(t, "copies", "secondPots"),
    wrongGuess: t.cardGuesses ? 1 - ((t.cardGuesses - (t.riskyGuesses || 0) - (t.cardBluffs || 0)) / t.cardGuesses) : 0,
  };
}

export function potTable(gameStats, who) {
  // who: "first" | "second". Rows by turn bucket, cols 0/1/2/3 right.
  const buckets = ["1-3", "4-6", "7-9", "10-14", "15+"];
  const bucket = (t) => (t <= 3 ? 0 : t <= 6 ? 1 : t <= 9 ? 2 : t <= 14 ? 3 : 4);
  const rows = buckets.map((label) => ({ label, n: 0, c: [0, 0, 0, 0], sum: 0 }));
  for (const g of gameStats) {
    const turn = g.firstPotTurn ?? g.turns;
    const corr = who === "first" ? g.firstCorrect : g.secondCorrect;
    if (corr == null) continue;
    const r = rows[bucket(turn)];
    r.n += 1;
    r.c[Math.max(0, Math.min(3, corr))] += 1;
    r.sum += corr;
  }
  return rows;
}

export function afterZeroFirst(gameStats) {
  let n = 0, secondWins = 0, house = 0, firstWins = 0;
  for (const g of gameStats) {
    if (g.firstCorrect !== 0) continue;
    n += 1;
    if (g.winner == null) house += 1;
    else if (g.potGuesserSecond != null && g.winner === g.potGuesserSecond) secondWins += 1;
    else firstWins += 1;
  }
  return { n, secondWins, house, firstWins };
}

export function ties11(gameStats) {
  let n = 0, tot = 0;
  for (const g of gameStats) {
    if (g.firstCorrect == null || g.secondCorrect == null) continue;
    tot += 1;
    if (g.firstCorrect === 1 && g.secondCorrect === 1) n += 1;
  }
  return { n, tot };
}

export function makeupWins(makeup, gameStats, player) {
  // Align by index if same length; otherwise skip.
  const rows = [
    { key: "hubs>=3", pred: (m) => m.hubs >= 3 },
    { key: "hubs<=1", pred: (m) => m.hubs <= 1 },
    { key: "holds both 5s", pred: (m) => m.fives >= 2 },
    { key: "holds a 10", pred: (m) => m.tens >= 1 },
    { key: "started (12 cards)", pred: (m) => m.first },
  ];
  const out = [];
  const n = Math.min(makeup.length, gameStats.length);
  for (const row of rows) {
    let a = 0, aw = 0, b = 0, bw = 0;
    for (let i = 0; i < n; i++) {
      const m = player === 0 ? makeup[i].p0 : makeup[i].p1;
      const w = gameStats[i].winner === player;
      if (row.pred(m)) {
        a += 1;
        if (w) aw += 1;
      } else {
        b += 1;
        if (w) bw += 1;
      }
    }
    out.push({ key: row.key, yes: a ? aw / a : 0, no: b ? bw / b : 0, nYes: a, nNo: b });
  }
  return out;
}

export function renderReport(gen, data) {
  const L = [];
  L.push(`# GA2 strategy report — generation ${gen}`, "");
  L.push(`Text only (graphs are written at the end of the run). ${data.note || ""}`, "");

  L.push(`## Win rate by seat, island, and rule set`, "");
  L.push(`| Region | Island | Bot | Overall | As first | As second | N |`, `|---|---|---|---|---|---|---|`);
  for (const r of data.islandRows || []) {
    L.push(`| ${r.region} | ${r.island} | ${r.id} | ${fmt(r.overall)} | ${fmt(r.asFirst)} | ${fmt(r.asSecond)} | ${r.n} |`);
  }
  L.push("");

  const zRows = (data.islandRows || []).filter((r) => r.region === "winloss");
  if (zRows.length && zRows.some((r) => r.bothZeroRate != null)) {
    L.push(`## Both-zero rate (winloss)`, "");
    L.push(`Official validation is still win rate. In training, a both-zero game in a single-game region scores as -1 (strictly below a loss). Live regions are winloss, points, and perfect.`, "");
    L.push(`| Region | Island | Bot | Win rate | Both-zero rate | N |`, `|---|---|---|---|---|---|`);
    for (const r of zRows) {
      L.push(`| ${r.region} | ${r.island} | ${r.id} | ${fmt(r.overall)} | ${fmt(r.bothZeroRate || 0)} | ${r.n} |`);
    }
    L.push("");
  }

  if (data.eloSection) {
    L.push(String(data.eloSection).trim(), "");
  }

  L.push(`## Do deals / hand makeup predict wins?`, "");
  L.push(`Win rate when the island champion's starting hand matches the predicate, vs when it does not (validation + self-play sample).`, "");
  L.push(`| Predicate | Win if yes | Win if no | N yes | N no |`, `|---|---|---|---|---|`);
  for (const m of data.makeup || []) L.push(`| ${m.key} | ${fmt(m.yes)} | ${fmt(m.no)} | ${m.nYes} | ${m.nNo} |`);
  L.push("");

  L.push(`## Rushing (pot initiated on turn ≤3 / ≤4)`, "");
  L.push(`| Region | Island | Rush ≤3 | Rush ≤4 | As first ≤3 | As second ≤3 | vs v1 | vs rusher | vs slow | vs bluffer | vs hard |`, `|---|---|---|---|---|---|---|---|---|---|---|`);
  for (const r of data.rushRows || []) {
    L.push(`| ${r.region} | ${r.island} | ${fmt(r.rush3)} | ${fmt(r.rush4)} | ${fmt(r.first3)} | ${fmt(r.second3)} | ${fmt(r.vsV1 || 0)} | ${fmt(r.vsRusher || 0)} | ${fmt(r.vsSlow || 0)} | ${fmt(r.vsBluffer || 0)} | ${fmt(r.vsHard || 0)} |`);
  }
  L.push("");

  const renderPot = (title, rows) => {
    L.push(`### ${title}`, "");
    L.push(`| Turn guessed | N | 0 right | 1 | 2 | 3 | Avg cards |`, `|---|---|---|---|---|---|---|`);
    for (const row of rows) {
      if (!row.n) {
        L.push(`| ${row.label} | 0 | — | — | — | — | — |`);
        continue;
      }
      L.push(`| ${row.label} | ${row.n} | ${fmt(row.c[0] / row.n)} | ${fmt(row.c[1] / row.n)} | ${fmt(row.c[2] / row.n)} | ${fmt(row.c[3] / row.n)} | ${(row.sum / row.n).toFixed(2)} |`);
    }
    L.push("");
  };
  L.push(`## Pot guesses: first and second guesser`, "");
  renderPot("First guesser — cards correct by turn", data.potFirst || []);
  renderPot("Second guesser — cards correct by turn", data.potSecond || []);

  const z = data.zeroFirst || { n: 0 };
  L.push(`## After a 0-right first guess`, "");
  L.push(z.n
    ? `N=${z.n}: second guesser wins ${fmt(z.secondWins / z.n)}, first still wins ${fmt(z.firstWins / z.n)}, house / both-lose ${fmt(z.house / z.n)}.`
    : "No 0-right first guesses in this sample.", "");
  L.push("");

  const t11 = data.ties11 || { n: 0, tot: 0 };
  L.push(`## 1-1 ties`, "");
  L.push(t11.tot ? `${t11.n} of ${t11.tot} contests with both scores known (${fmt(t11.n / t11.tot)}). Under current rules the first guesser wins a 1-1.` : "No two-guess contests in this sample.", "");
  L.push("");

  L.push(`## Per-seat strategy differences (island champions)`, "");
  L.push(`| Region | Island | First: rush≤3 / bluff / inits | Second: rush≤3 / bluff / inits |`, `|---|---|---|---|`);
  for (const r of data.seatStyle || []) L.push(`| ${r.region} | ${r.island} | ${r.first} | ${r.second} |`);
  L.push("");

  L.push(`## Island style over time (this checkpoint)`, "");
  L.push(`| Region | Island | Rush≤3 | Patient (init turn) | Card bluff | Wrong/risky guess | Pot split | Bait | Pot bluff | Copy |`, `|---|---|---|---|---|---|---|---|---|---|`);
  for (const r of data.style || []) {
    L.push(`| ${r.region} | ${r.island} | ${fmt(r.rush3)} | ${r.initTurn.toFixed(1)} | ${fmt(r.cardBluff)} | ${fmt(r.risky)} | ${fmt(r.split)} | ${fmt(r.bait)} | ${fmt(r.potBluff)} | ${fmt(r.copy)} |`);
  }
  L.push("");

  L.push(`## Which island's champions take over where`, "");
  L.push(data.takeover || "No migration recorded yet.", "");
  L.push("");

  L.push(`## Match regions (points & perfect)`, "");
  L.push(`| Region | Island | Games/match | House-loss rate (cap) | First move kept / match | Match win rate |`, `|---|---|---|---|---|---|`);
  for (const r of data.points || []) L.push(`| ${r.region} | ${r.island} | ${r.gamesPerMatch.toFixed(2)} | ${fmt(r.houseRate)} | ${r.firstKept.toFixed(2)} | ${fmt(r.win)} |`);
  L.push("");

  L.push(`## Count reveal vs no reveal`, "");
  L.push(data.revealCmp || "", "");

  const pn = (data.progress && data.progress[0] && data.progress[0].n) || 200;
  L.push(`## Progress vs frozen origin (${pn} games, ${pn / 2} deals × 2 seats)`, "");
  L.push(`| Region | Island | Origin | Win rate | 95% CI | Cards correct/game | Turns |`, `|---|---|---|---|---|---|---|`);
  for (const r of data.progress || []) {
    const w = wilson(r.wins, r.n);
    L.push(`| ${r.region} | ${r.island} | ${r.origin} | ${fmt(w.p)} | ${fmt(w.lo)}–${fmt(w.hi)} | ${r.cards.toFixed(2)} | ${r.turns.toFixed(1)} |`);
  }
  L.push("");

  L.push(`## Nash mix (PSRO over region champions)`, "");
  L.push(data.nash || "No mix yet (built every 10 generations).", "");
  L.push("");
  return L.join("\n") + "\n";
}

export function lineChart(series, opts = {}) {
  const w = opts.w ?? 800, h = opts.h ?? 320, pad = 48;
  const all = series.flatMap((s) => s.ys);
  const minY = opts.minY ?? Math.min(0, ...all);
  const maxY = opts.maxY ?? Math.max(1, ...all);
  const maxX = Math.max(...series.map((s) => s.xs[s.xs.length - 1] || 1), 1);
  const sx = (x) => pad + (x / maxX) * (w - 2 * pad);
  const sy = (y) => h - pad - ((y - minY) / (maxY - minY || 1)) * (h - 2 * pad);
  const colors = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#4b5563", "#65a30d", "#ea580c", "#0d9488", "#1d4ed8"];
  let d = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" font-family="sans-serif" font-size="12">`;
  d += `<rect width="${w}" height="${h}" fill="#fff"/>`;
  d += `<line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#111"/>`;
  d += `<line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h - pad}" stroke="#111"/>`;
  d += `<text x="${w / 2}" y="20" text-anchor="middle" font-size="14">${opts.title || ""}</text>`;
  d += `<text x="${pad}" y="${h - 16}" text-anchor="start">0</text>`;
  d += `<text x="${w - pad}" y="${h - 16}" text-anchor="end">${maxX}</text>`;
  d += `<text x="12" y="${pad}" transform="rotate(-90 12 ${pad})">${opts.yLabel || ""}</text>`;
  series.forEach((s, i) => {
    const col = colors[i % colors.length];
    const pts = s.xs.map((x, j) => `${sx(x)},${sy(s.ys[j])}`).join(" ");
    d += `<polyline fill="none" stroke="${col}" stroke-width="1.8" points="${pts}"/>`;
    d += `<text x="${w - pad + 4}" y="${pad + 14 * (i + 1)}" fill="${col}">${s.label}</text>`;
  });
  d += `</svg>`;
  return d;
}

export function writeSvg(path, svg) {
  writeFileSync(path, svg);
}
