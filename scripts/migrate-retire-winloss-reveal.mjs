#!/usr/bin/env node
/**
 * Reversible checkpoint migration:
 *   1. Backs up ckpt.json before modifying anything.
 *   2. Archives the retired "winloss-reveal" region (populations, HOFs,
 *      latest validation/progress, shared HOF entries) to
 *      ga2-state/archive-winloss-reveal-gen<gen>.json.
 *   3. Removes "winloss-reveal" from st.regions and st.sharedHof.
 *
 * Idempotent: if the region is already gone, returns { alreadyMigrated: true }.
 *
 * Usage:
 *   node scripts/migrate-retire-winloss-reveal.mjs [--state-dir ga2-state] [--dry-run]
 */
import { copyFileSync, existsSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { REGION } from "../src/match.js";
import { loadChunked } from "../src/ga2/ckpt-io.js";

const ROOT = resolve(join(dirname(fileURLToPath(import.meta.url)), ".."));
const argv = process.argv.slice(2);
const flag = (n) => argv.includes(n);
const arg = (n, d) => { const i = argv.indexOf(n); return i >= 0 && argv[i + 1] != null ? argv[i + 1] : d; };

const STATE_DIR = resolve(ROOT, arg("--state-dir", "ga2-state"));

const ptNow = () => new Date().toLocaleString("en-US", { timeZone: "America/Los_Angeles" }) + " PT";

export function migrateCheckpoint(stateDir = STATE_DIR, opts = {}) {
  const ckptPath = join(stateDir, "ckpt.json");
  if (!existsSync(ckptPath)) throw new Error(`missing checkpoint: ${ckptPath}`);
  const st = loadChunked(ckptPath);
  if (!st.regions) throw new Error("checkpoint has no regions");
  if (!st.regions[REGION.WINLOSS_REVEAL]) {
    return { alreadyMigrated: true, gen: st.gen };
  }

  const backupPath = join(stateDir, `ckpt.json.bak-before-retire-winloss-reveal-gen${st.gen}`);
  const archivePath = join(stateDir, `archive-winloss-reveal-gen${st.gen}.json`);
  if (!opts.dryRun) {
    if (!existsSync(backupPath)) copyFileSync(ckptPath, backupPath);
  }

  const retired = st.regions[REGION.WINLOSS_REVEAL] || null;
  const lastVal = (st.validations || []).at(-1);
  const lastProg = (st.progressLog || []).at(-1);
  const archive = {
    archivedAt: ptNow(),
    gen: st.gen,
    reason: "Retired winloss-reveal region per user request; live regions are winloss, points, and perfect",
    regionName: REGION.WINLOSS_REVEAL,
    region: retired,
    lastValidation: lastVal ? (lastVal.rows || []).filter((r) => r.region === REGION.WINLOSS_REVEAL) : [],
    lastProgress: lastProg ? (lastProg.rows || []).filter((r) => r.region === REGION.WINLOSS_REVEAL) : [],
    sharedHof: (st.sharedHof || []).filter((h) => h.region === REGION.WINLOSS_REVEAL),
  };
  if (!opts.dryRun) {
    const tmpA = archivePath + ".tmp";
    writeFileSync(tmpA, JSON.stringify(archive));
    renameSync(tmpA, archivePath);
  }

  delete st.regions[REGION.WINLOSS_REVEAL];
  if (Array.isArray(st.sharedHof)) {
    st.sharedHof = st.sharedHof.filter((h) => h.region !== REGION.WINLOSS_REVEAL);
  }
  st.winlossRevealRetiredAt = { gen: st.gen, at: ptNow() };

  if (!opts.dryRun) {
    const tmp = ckptPath + ".tmp";
    writeFileSync(tmp, JSON.stringify(st));
    renameSync(tmp, ckptPath);
  }
  return {
    alreadyMigrated: false,
    gen: st.gen,
    backupPath,
    archivePath,
    retiredIslands: retired ? Object.keys(retired.islands || {}).length : 0,
  };
}

const isMain = process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1]);
if (isMain) {
  const res = migrateCheckpoint(STATE_DIR, { dryRun: flag("--dry-run") });
  console.log(JSON.stringify(res, null, 2));
}
