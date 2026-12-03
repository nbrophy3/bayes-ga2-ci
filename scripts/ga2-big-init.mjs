#!/usr/bin/env node
/**
 * Build the BIG-lineage side-run state from a main-run checkpoint (public repo, no secrets).
 *   node scripts/ga2-big-init.mjs <main-state-dir> <big-state-dir> [--layout 6] [--gens 40]
 * Every population member and island champion of points/perfect is grown function-preservingly
 * (src/ga2/growth.js); counters/exploiters/clones/HOF are copied as they are. The main state is only read.
 */
import { existsSync, mkdirSync, cpSync, renameSync, readdirSync, statSync } from "node:fs";
import path from "node:path";
import { loadChunked, saveChunked } from "../src/ga2/ckpt-io.js";
import { packGenome } from "../src/ga2/gru.js";
import { growState } from "../src/ga2/growth.js";

const a = process.argv.slice(2);
const [src, dst] = a;
const opt = (n, d) => { const i = a.indexOf(n); return i >= 0 ? a[i + 1] : d; };
if (!src || !dst) { console.error("usage: ga2-big-init.mjs <main-state-dir> <big-state-dir> [--layout 6] [--gens 40]"); process.exit(2); }
const layout = Number(opt("--layout", 6)), gens = Number(opt("--gens", 40));
const ISLANDS = ["v1", "hard", "rusher", "champs", "mixed", "random"];

const st = loadChunked(path.join(src, "ckpt.json"));
if (!st.config || !st.config.trainV4) throw new Error("source is not a v4 checkpoint");
const res = growState(st, layout, ["points", "perfect"], ISLANDS);
st.config.bigLineage = { baseGen: st.gen, layout, gens, builtAt: new Date().toISOString(), note: "side lineage; the small lineage is untouched" };
st.maxGen = st.gen + gens;
st.done = false; st.stopReason = null;
mkdirSync(dst, { recursive: true });
for (const f of readdirSync(src)) { // small side files (inject/consumed counters, diversity, flags); never the checkpoint
  if (f === "ckpt.json" || f.startsWith("ckpt.json.") || f.startsWith("archive-") || f.startsWith("stop-after-gen")) continue;
  cpSync(path.join(src, f), path.join(dst, f), { recursive: true });
}
const tmp = path.join(dst, "ckpt.json.tmp");
saveChunked(tmp, st, (k, v) => (v instanceof Float64Array ? packGenome(v) : v));
renameSync(tmp, path.join(dst, "ckpt.json"));
console.log(JSON.stringify({ baseGen: st.gen, maxGen: st.maxGen, ...res, bytes: statSync(path.join(dst, "ckpt.json")).size }));
