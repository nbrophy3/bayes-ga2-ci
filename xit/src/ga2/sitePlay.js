/**
 * Site play helpers for baked GA2 island champions.
 * Loads a static JSON snapshot of genomes (never the live checkpoint)
 * and plays them with the same netChooser / match memory as training.
 */
import { netChooser } from "./players.js";
import { emptyOppRec, updateOppRec } from "./oppRecord.js";
import { regionConfig } from "../match.js";
import { LAYOUT_V3 } from "./gru.js";

let data = null;

export function setChampData(payload) {
  if (!payload || !Array.isArray(payload.champs)) {
    throw new Error("invalid champ data");
  }
  const byId = {};
  for (const c of payload.champs) byId[c.id] = c;
  data = { ...payload, byId };
  return data;
}

export function champData() {
  return data;
}

export function champLoaded(id) {
  return Boolean(data && data.byId && data.byId[id] && data.byId[id].genome);
}

export function packedGenome(id) {
  const c = data && data.byId && data.byId[id];
  if (!c || !c.genome) throw new Error(`champ genome not loaded: ${id}`);
  return c.genome;
}

/**
 * Load the static snapshot. `loader` should return the parsed JSON
 * (browser: fetch, tests: JSON.parse of the file, standalone: a preloaded object).
 */
export async function loadChampData(loader) {
  if (data) return data;
  if (typeof globalThis !== "undefined" && globalThis.__BAYES_CHAMPS) {
    return setChampData(globalThis.__BAYES_CHAMPS);
  }
  if (typeof loader !== "function") {
    throw new Error("champ loader required");
  }
  return setChampData(await loader());
}

/** Attach training-style side fields to a UI match object (not scoring rules). */
export function attachSiteNetMatch(match, region) {
  if (!match) return match;
  const cfg = regionConfig(region);
  match.points = Boolean(cfg.points);
  match.perfect = Boolean(cfg.perfect);
  match.countReveal = Boolean(cfg.countReveal);
  if (!match.oppRec) match.oppRec = [emptyOppRec(), emptyOppRec()];
  if (!match.netMem) match.netMem = {};
  return match;
}

/** Same v3-reset / v4-carry rule training uses between games of a match. */
export function carryNetMem(match) {
  if (!match || !match.netMem) return match;
  for (const p of [0, 1]) {
    const mem = match.netMem[p];
    if (mem && mem.lastH) {
      const h0 = Float64Array.from(mem.lastH);
      for (let i = 0; i < Math.min(LAYOUT_V3.H, h0.length); i++) h0[i] = 0;
      mem.h0 = h0;
    }
  }
  return match;
}

export function gameRecordForOpp(state, result) {
  const history = (state && state.history) || [];
  let firstPotTurn = null;
  for (const ev of history) {
    if (ev.type === "initiate_pot_guess" && firstPotTurn == null) firstPotTurn = ev.turnNumber;
  }
  return {
    ...result,
    firstPotTurn,
    history,
    state,
  };
}

/**
 * After a finished UI game: update opponent records and carry net memory,
 * then copy those side fields onto the already-applied next match object.
 */
export function preserveNetMatch(prev, next, state, result) {
  if (!prev) return next;
  const rec = gameRecordForOpp(state, result);
  if (prev.oppRec) {
    updateOppRec(prev.oppRec[0], rec, 1);
    updateOppRec(prev.oppRec[1], rec, 0);
  }
  carryNetMem(prev);
  if (!next) return prev;
  next.oppRec = prev.oppRec;
  next.netMem = prev.netMem;
  next.points = prev.points;
  next.perfect = prev.perfect;
  next.countReveal = prev.countReveal;
  return next;
}

/** Same decision path training uses: netChooser(genome, match). */
export function chooseChampAction(id, state, player, rng, match, hook = null) {
  return netChooser(packedGenome(id), match || {}, null, hook)(state, player, rng);
}

export function champChooser(id, match, hook = null) {
  return netChooser(packedGenome(id), match || {}, null, hook);
}
