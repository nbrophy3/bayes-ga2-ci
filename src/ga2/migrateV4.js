/**
 * Walk every net genome in a GA2 checkpoint and expand v3 → v4
 * with the function-preserving mapper. Also snapshot current
 * champions into HOF + a frozen sidecar file.
 */
import { writeFileSync, mkdirSync, existsSync } from "node:fs";
import { packGenome, unpackGenome, mapV3toV4, LAYOUT_V3, LAYOUT_V4, isKnownGenomeLen } from "./gru.js";

function asGenome(g) {
  if (g == null) return null;
  try {
    return typeof g === "string" ? unpackGenome(g) : (g instanceof Float64Array ? g : Float64Array.from(g));
  } catch {
    return null;
  }
}

function writeBack(holder, key, packed, g4) {
  holder[key] = packed ? packGenome(g4) : g4;
}

function visit(holder, key, acc) {
  if (!holder || holder[key] == null) return;
  const packed = typeof holder[key] === "string";
  const g = asGenome(holder[key]);
  if (!g) { acc.skipped += 1; return; }
  if (g.length === LAYOUT_V4.GENOME_LEN) { acc.already += 1; return; }
  if (g.length !== LAYOUT_V3.GENOME_LEN) { acc.skipped += 1; return; }
  writeBack(holder, key, packed, mapV3toV4(g));
  acc.mapped += 1;
}

function visitValue(holder, key, acc) {
  visit(holder, key, acc);
}

/**
 * Visit every genome-bearing field anywhere in the checkpoint: any `genome` or `newGenome`
 * string (champion, pop, hof, sharedHof, clone, cloneOpps, exploiters, poolExploiters,
 * regionExploiters, nashMix members, pop[].last.newGenome ...). Generic on purpose so a new
 * holder cannot be missed.
 */
const GENOME_KEYS = new Set(["genome", "newGenome"]);
export function forEachGenomeHolder(node, fn, depth = 0) {
  if (!node || typeof node !== "object" || depth > 12) return;
  if (Array.isArray(node)) {
    for (const v of node) forEachGenomeHolder(v, fn, depth + 1);
    return;
  }
  for (const k of Object.keys(node)) {
    const v = node[k];
    if (GENOME_KEYS.has(k) && (typeof v === "string" || v instanceof Float64Array)) fn(node, k);
    else if (v && typeof v === "object") forEachGenomeHolder(v, fn, depth + 1);
  }
}

export function migrateStateToV4(st) {
  const acc = { mapped: 0, already: 0, skipped: 0 };
  forEachGenomeHolder(st, (holder, key) => visitValue(holder, key, acc));
  return acc;
}

export function snapshotChampsToHof(st) {
  const saved = [];
  if (!st || !st.regions) return saved;
  st.sharedHof = st.sharedHof || [];
  for (const region of Object.keys(st.regions)) {
    const isl = st.regions[region].islands || {};
    for (const island of Object.keys(isl)) {
      const I = isl[island];
      const ch = I && I.champion;
      if (!ch || !ch.genome) continue;
      I.hof = I.hof || [];
      const packed = typeof ch.genome === "string" ? ch.genome : packGenome(ch.genome);
      const entry = {
        id: ch.id,
        region,
        island,
        gen: st.gen,
        genome: packed,
        score: ch.score ?? null,
        ancestry: ch.ancestry,
        frozenPreV4: true,
      };
      if (!I.hof.some((h) => h.id === ch.id)) I.hof.push(entry);
      if (!st.sharedHof.some((h) => h.id === ch.id)) st.sharedHof.push(entry);
      saved.push({ id: ch.id, region, island, gen: st.gen });
    }
  }
  return saved;
}

export function writeFrozenChampsBackup(st, path) {
  const champs = [];
  if (st && st.regions) {
    for (const region of Object.keys(st.regions)) {
      const isl = st.regions[region].islands || {};
      for (const island of Object.keys(isl)) {
        const ch = isl[island] && isl[island].champion;
        if (!ch || !ch.genome) continue;
        champs.push({
          id: ch.id,
          region,
          island,
          gen: st.gen,
          genome: typeof ch.genome === "string" ? ch.genome : packGenome(ch.genome),
          ancestry: ch.ancestry || null,
        });
      }
    }
  }
  const dir = path.replace(/\/[^/]+$/, "");
  if (dir && !existsSync(dir)) mkdirSync(dir, { recursive: true });
  writeFileSync(path, JSON.stringify({ gen: st.gen, at: new Date().toISOString(), champs }, null, 2));
  return champs.length;
}

export function maybeMapInjected(g, trainV4On) {
  if (!g) return g;
  if (trainV4On && g.length === LAYOUT_V3.GENOME_LEN) return mapV3toV4(g);
  return g;
}

export { isKnownGenomeLen };
