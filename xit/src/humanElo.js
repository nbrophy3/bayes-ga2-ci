/**
 * Running Elo for a human playing the site (single-game win/loss, no reveal).
 * Uses baked-in opponent ratings from src/eloRatings.js so the standalone
 * bundle does not pull in the GA2 training stack.
 */
import {
  ELO_SCALE,
  START_RATING,
  PROVISIONAL_GAMES,
  K_PROVISIONAL,
  K_STABLE,
  SITE_RATINGS,
  OPPONENT_ALIASES,
} from "./eloRatings.js";
import { HOUSE_ELO, resolveHouseId, houseRating, HOUSE_ELO_METHOD_NOTE } from "./houseRatings.js";

export {
  ELO_SCALE,
  START_RATING,
  PROVISIONAL_GAMES,
  K_PROVISIONAL,
  K_STABLE,
  SITE_RATINGS,
};

export function expectedScore(ra, rb, scale = ELO_SCALE) {
  return 1 / (1 + 10 ** ((rb - ra) / scale));
}

export function updateElo(ra, score, rb, k, scale = ELO_SCALE) {
  return ra + k * (score - expectedScore(ra, rb, scale));
}

function norm(s) {
  return String(s || "").trim().toLowerCase();
}

/** Map a saved-game opponent id or label to a baked SITE_RATINGS entry. */
export function resolveOpponent(record, ratings = SITE_RATINGS) {
  const tries = [];
  if (record && record.opponent != null && record.opponent !== "") tries.push(String(record.opponent));
  if (record && record.opponentLabel) tries.push(String(record.opponentLabel));
  for (const raw of tries) {
    const key = OPPONENT_ALIASES[norm(raw)] || OPPONENT_ALIASES[raw] || raw;
    const hid = resolveHouseId(key) || resolveHouseId(raw);
    if (ratings[key]) {
      return { id: key, ...ratings[key] };
    }
    if (hid && ratings[hid]) return { id: hid, ...ratings[hid] };
    if (ratings[raw]) return { id: raw, ...ratings[raw] };
  }
  return null;
}


/** Play region for a saved game: points, perfect, or official single-game (winloss). */
export function gameRegion(record) {
  const r = (record && (record.region || record.rules?.scoring)) || "winloss";
  return r === "points" || r === "perfect" ? r : "winloss";
}

/** Fixed opponent ratings for one house-player ladder. */
export function ratingsMapForRegion(region = "winloss") {
  const key = region === "points" || region === "perfect" ? region : "winloss";
  const table = HOUSE_ELO[key] || {};
  const out = {};
  for (const [id, row] of Object.entries(table)) {
    out[id] = { rating: row.rating, ci95: row.ci95, label: id, source: "house-player" };
  }
  return out;
}

/** A finished game with no winner is a 0-0 both-lose. */
export function isBothLoseResult(result) {
  if (!result) return false;
  if (result.winner != null) return false;
  return true;
}

export function scoreForHuman(record, ratings) {
  if (!record || record.mode !== "hva") {
    return { skip: true, reason: record?.mode === "hvh" ? "hot-seat" : "not-hva" };
  }
  const region = gameRegion(record);
  const table = ratings || ratingsMapForRegion(region);
  const opp = resolveOpponent(record, table);
  if (!opp) return { skip: true, reason: "unrated-opponent" };
  const human = record.human ?? (Array.isArray(record.humanSeats) ? record.humanSeats[0] : 0);
  if (isBothLoseResult(record.result)) {
    return { skip: false, score: 0, opponent: opp, human };
  }
  const winner = record.result ? record.result.winner : undefined;
  const score = winner === human ? 1 : 0;
  return { skip: false, score, opponent: opp, human };
}

function sortGames(games) {
  return [...games].sort((a, b) => {
    const ta = a.savedAt || a.id || "";
    const tb = b.savedAt || b.id || "";
    if (ta < tb) return -1;
    if (ta > tb) return 1;
    return String(a.id || "").localeCompare(String(b.id || ""));
  });
}

/**
 * Sequential running Elo, starting at 1500. Opponent ratings stay fixed.
 * K is 40 for the first 20 counted games, then 20. Hot-seat and unrated
 * opponents are skipped. A 0-0 both-lose is a loss against that AI opponent's rating.
 */
export function runningHumanElo(games, opts = {}) {
  const region = opts.region || null;
  const ratings = opts.ratings || (region ? ratingsMapForRegion(region) : null);
  let rating = opts.start ?? START_RATING;
  const history = [];
  const skipped = [];
  let wins = 0, draws = 0, losses = 0;
  let n = 0;
  for (const game of sortGames(games || [])) {
    if (region && gameRegion(game) !== region) {
      skipped.push({ id: game.id, reason: "other-region", opponent: game.opponent || game.opponentLabel || null });
      continue;
    }
    const ev = scoreForHuman(game, ratings || ratingsMapForRegion(gameRegion(game)));
    if (ev.skip) {
      skipped.push({ id: game.id, reason: ev.reason, opponent: game.opponent || game.opponentLabel || null });
      continue;
    }
    const k = n < PROVISIONAL_GAMES ? K_PROVISIONAL : K_STABLE;
    const after = updateElo(rating, ev.score, ev.opponent.rating, k);
    n += 1;
    if (ev.score === 1) wins += 1;
    else if (ev.score === 0) losses += 1;
    else draws += 1;
    history.push({
      n,
      id: game.id,
      savedAt: game.savedAt,
      opponent: ev.opponent.id,
      opponentLabel: ev.opponent.label || ev.opponent.id,
      oppRating: ev.opponent.rating,
      score: ev.score,
      k,
      before: rating,
      after,
    });
    rating = after;
  }
  return {
    rating,
    n,
    wins,
    draws,
    losses,
    provisional: n < PROVISIONAL_GAMES,
    history,
    skipped,
    region: region || null,
  };
}

export function formatHumanElo(result) {
  const label = result && result.region === "points" ? "Points Elo" : result && result.region === "perfect" ? "Perfect Elo" : "Elo";
  if (!result || !result.n) {
    return `Your ${label}: — (play Human vs AI games to get a rating)`;
  }
  const rounded = Math.round(result.rating);
  if (result.provisional) {
    const games = result.n === 1 ? "1 game" : `${result.n} games`;
    return `Your ${label}: ${rounded} (provisional, ${games}; stable after ${PROVISIONAL_GAMES}; house-player, v1 = 1500)`;
  }
  return `Your ${label}: ${rounded} (${result.n} games; house-player, v1 = 1500)`;
}

export function formatAllHumanElo(games) {
  const parts = [];
  for (const region of ["winloss", "points", "perfect"]) {
    parts.push(formatHumanElo(runningHumanElo(games, { region })));
  }
  return parts.join("\n");
}

export { HOUSE_ELO_METHOD_NOTE };
