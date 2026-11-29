/**
 * Save, export, and exact replay of finished human games (Human vs AI and
 * hot-seat). Browser UI and the Node importer share this module.
 *
 * The site currently plays a single win/loss game with count-reveal off.
 * Records still store `rules.scoring` and `rules.countReveal` so a later
 * points-match or reveal mode can be added without changing the format.
 *
 * This file must stay free of ga2/ imports so the standalone bundle does
 * not pull in the training stack.
 */
import { applyAction, createGame, PHASE } from "./engine.js";

export const APP_VERSION = "1.0.0";
export const FORMAT = "bayes-human-games";
export const FORMAT_VERSION = 1;
export const STORAGE_KEY = "bayes.savedGames.v1";
export const MAX_SAVED_GAMES = 500;

export const ACTION_EVENT_TYPES = ["ask", "respond", "guess_card", "initiate_pot_guess", "pot_guess"];

const memoryStore = (() => {
  const map = new Map();
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => { map.set(k, String(v)); },
    removeItem: (k) => { map.delete(k); },
  };
})();

/** Prefer localStorage; fall back to an in-memory store if it is missing or throws. */
export function openStore(preferred) {
  if (preferred) return { store: preferred, persistent: preferred !== memoryStore };
  try {
    const s = globalThis.localStorage;
    if (!s) return { store: memoryStore, persistent: false, reason: "no localStorage" };
    const probe = "__bayes_ls_probe";
    s.setItem(probe, "1");
    s.removeItem(probe);
    return { store: s, persistent: true };
  } catch (err) {
    return { store: memoryStore, persistent: false, reason: String(err && err.message ? err.message : err) };
  }
}

export function snapshotDeal(state) {
  return {
    pot: state.pot.slice(),
    hands: [state.hands[0].slice(), state.hands[1].slice()],
  };
}

export function actionFromEvent(ev) {
  if (!ev || !ACTION_EVENT_TYPES.includes(ev.type)) return null;
  if (ev.type === "ask") return { type: "ask", cardId: ev.cardId };
  if (ev.type === "respond") return { type: "respond", cardId: ev.cardId };
  if (ev.type === "guess_card") {
    const a = { type: "guess_card", stackId: ev.stackId, namedCardId: ev.namedCardId };
    if (ev.stolenCardId) a.stolenCardId = ev.stolenCardId;
    return a;
  }
  if (ev.type === "initiate_pot_guess") return { type: "initiate_pot_guess", forced: Boolean(ev.forced) };
  if (ev.type === "pot_guess") return { type: "pot_guess", cards: ev.cards.slice() };
  return null;
}

function cloneJson(x) {
  return JSON.parse(JSON.stringify(x));
}

/**
 * Build a portable record of a finished game. `deal` should be the opening
 * pot and hands; if omitted, it is reconstructed from `seed` (custom deals
 * must be passed in).
 */
export function recordFinishedGame(opts) {
  const state = opts.state;
  if (!state || state.phase !== PHASE.GAME_OVER) {
    throw new Error("recordFinishedGame requires a finished game");
  }
  const playMode = opts.playMode;
  if (playMode !== "hva" && playMode !== "hvh") {
    throw new Error("only human vs AI and hot-seat games are recorded");
  }
  const seed = state.seed;
  const firstPlayer = state.firstPlayer ?? 0;
  const countReveal = Boolean(opts.countReveal ?? state.rules?.countReveal);
  const deal = opts.deal
    ? cloneJson(opts.deal)
    : snapshotDeal(createGame({ seed, firstPlayer, countReveal }));
  const humanSeats = playMode === "hvh" ? [0, 1] : [opts.human ?? 0];
  const savedAt = opts.savedAt || new Date().toISOString();
  return {
    id: opts.id || `${state.gameId || "bayes"}-${savedAt}`,
    savedAt,
    appVersion: opts.appVersion || APP_VERSION,
    ruleset: state.ruleset,
    mode: playMode,
    region: opts.region === "points" || opts.region === "perfect" ? opts.region : "winloss",
    rules: {
      scoring: opts.region === "points" || opts.region === "perfect" ? opts.region : (opts.scoring || "winloss"),
      countReveal,
    },
    humanSeats,
    human: playMode === "hva" ? humanSeats[0] : null,
    opponent: playMode === "hva" ? (opts.opponent ?? null) : null,
    opponentLabel: playMode === "hva" ? (opts.opponentLabel ?? null) : null,
    seed,
    firstPlayer,
    deal,
    history: cloneJson(state.history),
    result: cloneJson(state.result),
    gameId: state.gameId,
    turnNumber: state.turnNumber,
  };
}

/** Opening position of a saved record (deal snapshot, or reseated from seed). */
export function openDeal(record) {
  const countReveal = Boolean(record.rules?.countReveal);
  const firstPlayer = record.firstPlayer ?? 0;
  const seed = record.seed;
  const deal = record.deal;
  return deal
    ? createGame({ seed, deal, firstPlayer, countReveal, gameId: record.gameId })
    : createGame({ seed, firstPlayer, countReveal, gameId: record.gameId });
}

/** Replay a saved record from its deal (or seed) and history. Uses steal overrides. */
export function replayGame(record) {
  if (!record) return { ok: false, reason: "missing record" };
  let g;
  try {
    g = openDeal(record);
  } catch (err) {
    return { ok: false, reason: `deal: ${err.message}` };
  }
  for (const ev of record.history || []) {
    const action = actionFromEvent(ev);
    if (!action) continue;
    try {
      g = applyAction(g, action);
    } catch (err) {
      return { ok: false, reason: `${ev.type}: ${err.message}`, state: g };
    }
  }
  if (g.phase !== PHASE.GAME_OVER) {
    return { ok: false, reason: `ended in phase ${g.phase}`, state: g };
  }
  return { ok: true, state: g };
}

/** Comparable slice of a finished state's outcome (not rng or object identity). */
export function finalSnapshot(state) {
  const sort = (ids) => (ids || []).slice().sort();
  return {
    phase: state.phase,
    winner: state.result ? state.result.winner ?? null : null,
    scores: state.result ? state.result.scores : null,
    pot: sort(state.pot),
    hands: [sort(state.hands[0]), sort(state.hands[1])],
    turnNumber: state.turnNumber,
    historyTypes: (state.history || []).map((e) => e.type),
  };
}

export function exportFilename(d = new Date()) {
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `bayes-games-${y}${m}${day}.json`;
}

export function exportEnvelope(games, opts = {}) {
  return {
    format: FORMAT,
    formatVersion: FORMAT_VERSION,
    appVersion: opts.appVersion || APP_VERSION,
    exportedAt: opts.exportedAt || new Date().toISOString(),
    games: games || [],
  };
}

export function parseExport(json) {
  const data = typeof json === "string" ? JSON.parse(json) : json;
  if (!data || (data.format && data.format !== FORMAT)) {
    throw new Error(`unrecognized export format ${data && data.format}`);
  }
  const games = Array.isArray(data) ? data : data.games;
  if (!Array.isArray(games)) throw new Error("export has no games array");
  return { ...data, games };
}

export function loadGames(store) {
  const raw = store.getItem(STORAGE_KEY);
  if (!raw) return [];
  try {
    const data = JSON.parse(raw);
    if (Array.isArray(data)) return data;
    if (data && Array.isArray(data.games)) return data.games;
    return [];
  } catch {
    return [];
  }
}

function persist(store, games) {
  store.setItem(STORAGE_KEY, JSON.stringify(games));
}

export function saveGame(record, store) {
  const games = loadGames(store);
  if (games.some((g) => g.id === record.id)) return { added: false, count: games.length };
  games.push(record);
  const trimmed = games.length > MAX_SAVED_GAMES ? games.slice(games.length - MAX_SAVED_GAMES) : games;
  persist(store, trimmed);
  return { added: true, count: trimmed.length };
}

export function clearGames(store) {
  store.removeItem(STORAGE_KEY);
}

export function gameCount(store) {
  return loadGames(store).length;
}

export function exportJson(store, opts = {}) {
  return JSON.stringify(exportEnvelope(loadGames(store), opts), null, 2);
}

/**
 * Trigger a file download in the browser. Returns false if the environment
 * cannot download, so the caller can show the JSON some other way.
 */
export function triggerDownload(text, filename) {
  try {
    if (typeof document === "undefined" || typeof URL === "undefined" || typeof Blob === "undefined") {
      return false;
    }
    const blob = new Blob([text], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.rel = "noopener";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
    return true;
  } catch {
    return false;
  }
}
