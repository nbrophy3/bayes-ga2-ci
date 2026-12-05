#!/usr/bin/env node
/**
 * BAYES GA round 2: 3 rule regions × 6 islands × 12 bots, GRU policy,
 * self-play + PBT-style gradient steps, PSRO Nash mix, no early stop.
 *
 *   node evolve2.js                 fresh run, 200 gens
 *   node evolve2.js --gens 150
 *   node evolve2.js --resume --gens 50
 *   node evolve2.js --status
 *   node evolve2.js --analyze       final report + graphs from the checkpoint
 *
 * State: ga2-state/   Logs: logs/ga2-*  (does not overwrite round 1).
 * Simulation variants only; default engine/app rules are unchanged.
 */
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync, appendFileSync, readdirSync, openSync } from "node:fs";
import { spawn as spawnChild } from "node:child_process";
import os from "node:os";
import { Pool, memAvailableMb, suggestWorkers } from "./src/ga2/pool.js";
import { HybridPool } from "./src/ga2/remotePool.js";
import { CiStatus } from "./src/ga2/ciStatus.js";
import { LocalProcessTransport, GithubActionsTransport } from "./src/ga2/remoteTransports.js";
import { mergeEvalResults, chunkOpponents, runWithDeadline } from "./src/ga2/chunks.js";
import { makeRng } from "./src/rng.js";
import { saveChunked, loadChunked } from "./src/ga2/ckpt-io.js";
import { randomGenome, unpackGenome, packGenome, copyGenome, cloneAccuracy, GENOME_LEN, mapV3toV4, setActiveLayout, LAYOUT_V3, LAYOUT_V4, LAYOUT_V5, isKnownGenomeLen } from "./src/ga2/gru.js";
import { OPP_INFER_VERSION, migratePopsToV5, seedIslands, seedSpread, zeroReadGenes, withGenes, LIAR_OPP, LIAR_HEAVY, popSummary, summaryLine } from "./src/ga2/oppInferRun.js";
import { migrateStateToV4, snapshotChampsToHof, writeFrozenChampsBackup } from "./src/ga2/migrateV4.js";
import { writeBehaviorReport } from "./src/ga2/behaviorReport.js";
import { recordDiversity } from "./src/ga2/diversity.js";
import { applyRequestedCounterLeagueSettings, applyHandmadeShare, applyOppMixRequest } from "./src/ga2/counterLeagueSettings.js";
import { seedChampArchiveFromHof, snapshotCurrentChamps, pickPastChamp, recordPastChampResults } from "./src/ga2/champArchive.js";
import { staleRefresh } from "./src/ga2/staleRefresh.js";
import { upsertActive, retireBeaten, pickFromPools, allCounters, RETIRE } from "./src/ga2/counterPool.js";
import { layoutByVersion } from "./src/ga2/gru.js";
import { growthStep, costFactor, growthRegion, newUnitIndices, perturbNew, WARM } from "./src/ga2/growth.js";
import { readJsonl } from "./src/ga2/growthJudge.js";
import { PROMO_GUARD, ensureOldSample, sampleKey, guardVerdict } from "./src/ga2/promoGuards.js";
import { mutate, nextGeneration, runningFit, currentFit, setReadMutation } from "./src/ga2/search.js";
import {
  applyTrainBoostConfig,
  trainBoostLogLine,
  clampStateSigmas,
  ensureLineageState,
  sigmaOfGenome,
  adaptLineageSigma,
  promoGateResult,
  promoGateFutile,
  promoGateCheckpoints,
  promoGateChunks,
  lineageKey,
  trainingSeriesCount,
  promoSeriesCount,
  oppMixThresholds,
  initLineageSigmaFromChamp,
  compactTrainBoostLine,
  mostExploitedTarget,
  replaceWeakestNonElite,
  DEFAULT_TRAIN_BOOST,
} from "./src/ga2/trainBoost.js";
import { REGION, REGIONS, regionConfig, applyRunConfig, bothZeroPenaltyFor, trainingFitness, activeRegionsFrom } from "./src/match.js";
import { migrateCheckpoint as retireWinlossReveal } from "./scripts/migrate-retire-winloss-reveal.mjs";
import { equilibrium, hasCycle } from "./src/ga/ga.js";
import { renderReport, wilson, fmt, potTable, afterZeroFirst, ties11, makeupWins, summarizeTrace, lineChart, writeSvg } from "./src/ga2/report.js";
import { eloSectionFromValidations, formatPtNow, writeEloRatingsModule, fitSiteRatings, renderSiteRatingsMarkdown } from "./src/ga2/elo.js";

const argv = process.argv.slice(2);
const flag = (n) => argv.includes(n);
const arg = (n, d) => {
  const i = argv.indexOf(n);
  return i >= 0 && argv[i + 1] != null ? argv[i + 1] : d;
};
const DEFAULT_CAP = 200; // raised from 150 (owner, Nov 28 2026)

const ROOT = new URL("./", import.meta.url).pathname;
const STATE_DIR = ROOT + arg("--state-dir", "ga2-state") + "/";
const LOGS = ROOT + "logs/";
const tag = arg("--state-dir", "ga2-state") === "ga2-state" ? "" : "-" + arg("--state-dir", "ga2-state");
const SUMMARY = `${LOGS}ga2-summary${tag}.md`;
const STATUS = `${LOGS}ga2-status${tag}.txt`;
const PROGRESS = `${LOGS}ga2-progress${tag}.log`;
const CLONE = `${LOGS}ga2-clone${tag}.md`;
const CKPT = STATE_DIR + "ckpt.json";
const INJECT_DIR = STATE_DIR + "inject/";
mkdirSync(STATE_DIR, { recursive: true });
mkdirSync(LOGS, { recursive: true });

const ISLANDS = ["v1", "hard", "rusher", "champs", "mixed", "random"];
const POP = 12;
const CFG = {
  pop: POP,
  elites: 3,
  validateEvery: 5,
  reportEvery: 10,
  migrateEvery: 5,
  wlSeries: 25, // × 2 seats = 50 games
  pointsMatches: 8,
  perfectMatches: 10,
  valSeeds: { v1: 20, rusher: 8, slow: 6, bluffer: 6, hard: 4 },
  validateChunk: 22, // series per validation task (88 per island → 4 chunks)
  validateDeadlineS: 2400, // validation phase deadline (training ops; official n stays 88 when it finishes)
  progressDeals: 40, // × 2 seats = 80 per island in the periodic report (was 100; the 200-series perfect/points tasks took ~1 h)
  finalProgressDeals: 200, // × 2 = 400
  exploitPop: 12,
  exploitGens: 4,
  bc: { v1: 40, v2: 40, rusher: 40, slow: 30, bluffer: 30, hard: 12, v3: 8, v4: 8, r1: 8 },
  bcEpochs: 10,
};

const now = () => Date.now();
const seedsFrom = (base, n) => Array.from({ length: n }, (_, i) => (base + i) >>> 0);
const netDesc = (g) => ({ kind: "net", genome: typeof g === "string" ? g : packGenome(g) });

function regionPenalty(st, region) {
  return bothZeroPenaltyFor(region, st.config);
}

function applyConfigToCfg(st) {
  const c = st.config || {};
  if (c.pointsMatches != null) CFG.pointsMatches = c.pointsMatches;
  if (c.perfectMatches != null) CFG.perfectMatches = c.perfectMatches;
  if (c.wlSeries != null) CFG.wlSeries = c.wlSeries;
  if (c.exploitGens != null) CFG.exploitGens = c.exploitGens;
}

/**
 * Watchdog loop fallback (env GA2_FALLBACK=1|2), in memory only, never saved to the
 * checkpoint: set when the same checkpoint was killed for no progress repeatedly.
 *   1: half-size champion gates, fewer exploiter gens, smaller progress report.
 *   2: also skip the exploiter/Nash and report phases for this generation.
 */
export function fallbackLevel() {
  const n = Number(process.env.GA2_FALLBACK || 0);
  return Number.isFinite(n) && n > 0 ? Math.min(2, Math.floor(n)) : 0;
}
function applyFallbackToCfg() {
  const lvl = fallbackLevel();
  if (!lvl) return;
  CFG.exploitGens = Math.min(CFG.exploitGens, 3);
  CFG.progressDeals = Math.min(CFG.progressDeals, 30);
  progress(`LOOP FALLBACK level ${lvl} active: exploitGens=${CFG.exploitGens} progressDeals=${CFG.progressDeals}` +
    ` halfGate=true skipExploiterAndReport=${lvl >= 2}`);
}
function effectiveGateCfg(st) {
  const cfg = st.config || DEFAULT_TRAIN_BOOST;
  if (!fallbackLevel()) return cfg;
  return { ...cfg, promoGateWlDeals: Math.ceil(cfg.promoGateWlDeals / 2), promoGateMatchSeries: Math.ceil(cfg.promoGateMatchSeries / 2) };
}

/** Train v3 (training-only, opt-in with --train-v3; persisted on st.config.trainV3). */
export const TRAIN_V3_DEFAULT = {
  version: 3,
  regionPureOpps: true, crn: true, crossover: 0, pgFix: true, frozenRegions: ["winloss"], noCrossRegionMigration: true,
  selection: "rank", selectFit: "current", parentPool: 6,
  // v2: PG credit = match outcome for every decision (fitness was already match outcome).
  pgCredit: "match",
  // v2: per-region exploitability check on report gens (every 10): a fresh best-response
  // population is evolved against the region's top-3 champions, then measured on held-out
  // matches; the best exploiter joins that region's training pool.
  exploitCheck: { pop: 12, gens: 6, matchesPerTarget: 16, measureSeries: 100, keep: 4 },
  // v3: the best exploiter of each region enters that region's 320-series champion gate;
  // a win promotes it into the island (it becomes the island champion).
  exploiterPromo: true,
  // v3: every 10 gens (same report slot), each region's top-3 champions challenge the
  // other region's same-island champions under the *destination* rules, same gate.
  // Training opponents stay same-region; breeding stays mutation-only.
  crossRegionChallenge: true,
  // Tuned values written onto st.config on every start (persisted, so --resume keeps them).
  tune: {
    pointsMatches: 96, // was 16 (v1: 48): evaluation quality over speed; ~6x games per genome
    perfectMatches: 120, // was 20 (v1: 60)
    sigmaFloor: 0.04, // unchanged
    sigmaAdaptCap: 0.25, // was 0.15: points/perfect nets barely react to small steps (σ0.15 changed 2-9% of moves)
    sigmaMutateCap: 0.4, // unchanged
    broodSigmaMultipliers: [0.5, 1, 2, 4], // unchanged: spread of step sizes per brood
    promoGateZ: 1.645, // one-sided 95% (v1 had 1.28 with 120 series); more series instead of a looser bar
    promoGateMatchSeries: 320, // was 160 (v1: 120): 160 deals x 2 seats; ~90% power at a 7-point edge, futility stop keeps losers cheap
    promoGateMinDecided: 30, // unchanged
    promoGateFutility: 0.54, // unchanged early stop
  },
};
export const TRAIN_V4_DEFAULT = {
  version: 1,
  net: "v4",
  H: 128, HEAD_H: 48, G_DIM: 64, C_DIM: 32,
  memoryAcrossGames: true,
  altBelief: true,
  oppRecord: true,
  matchPressure: true,
  oppMix: { handmade: 0.12, clone: 0.08, islandmate: 0.20, elite: 0.18, hof: 0.27, nashOrExploiter: 0.15 },
};
const HANDMADE_KINDS = ["v1", "slow", "rusher", "bluffer"];
const V4_REVERTED = () => existsSync(STATE_DIR + "v4-reverted");

let SELECT_FIT = runningFit;
function selFit(ind) { return SELECT_FIT(ind); }
function trainV3(st) {
  return (st && st.config && st.config.trainV3) || {};
}
function trainV4(st) {
  return (st && st.config && st.config.trainV4) || null;
}
/** Regions still being trained. Frozen regions keep their genomes/champions/HOF untouched. */
function trainRegions(st) {
  const fr = trainV3(st).frozenRegions || [];
  return REGIONS.filter((r) => !fr.includes(r));
}

function applyTrainV4(st) {
  const reverted = Boolean((st.config && st.config.trainV4Reverted) || V4_REVERTED());
  if (reverted) {
    if (st.config) st.config.trainV4Reverted = true;
    setActiveLayout(LAYOUT_V3);
    if (flag("--train-v4")) progress("train v4 skipped: checkpoint was reverted to pre-v4 (train-v3); not remigrating");
    return;
  }
  const want = flag("--train-v4") || Boolean(st.config && st.config.trainV4);
  if (!want) {
    setActiveLayout(LAYOUT_V3);
    return;
  }
  st.config = st.config || {};
  if (st.config.trainV4 && st.config.trainV4.migrated) {
    setActiveLayout(LAYOUT_V4);
    if (st.config.trainV4.oppMix) st.config.oppMix = { ...st.config.trainV4.oppMix };
    return;
  }
  const snap = snapshotChampsToHof(st);
  try {
    writeFrozenChampsBackup(st, STATE_DIR + "frozen-pre-v4-champs.json");
  } catch (e) {
    progress(`train v4: frozen champs backup failed (${e.message})`);
  }
  const stats = migrateStateToV4(st);
  st.config.trainV4 = {
    ...TRAIN_V4_DEFAULT,
    setAt: { gen: st.gen ?? 0, at: new Date().toLocaleString("en-US", { timeZone: "America/Chicago" }) + " CT" },
    mapped: stats.mapped,
    already: stats.already,
    skipped: stats.skipped,
    champsToHof: snap.length,
    migrated: true,
  };
  if (TRAIN_V4_DEFAULT.oppMix) st.config.oppMix = { ...TRAIN_V4_DEFAULT.oppMix };
  setActiveLayout(LAYOUT_V4);
  progress(`train v4 on at gen ${st.gen}: mapped ${stats.mapped} genomes (already ${stats.already}, skipped ${stats.skipped}); ${snap.length} champs saved to HOF + frozen-pre-v4-champs.json (persisted; --resume keeps it)`);
}

/**
 * BAY-28 opponent model. Turned on by the file ga2-state/oppinfer-enable (or a
 * checkpoint that already migrated); turned off for good by ga2-state/oppinfer-off
 * (written by the per-gen health check or the watchdog check), which zeroes the four
 * genes so every bot plays exactly like its v4 weights again. Never touches v3/v4
 * revert logic: a reverted (train-v3) checkpoint is left alone.
 */
const OPPINFER_ENABLE = () => existsSync(STATE_DIR + "oppinfer-enable");
const OPPINFER_OFF = () => existsSync(STATE_DIR + "oppinfer-off");
function oppInferOn(st) {
  const c = st && st.config && st.config.oppInfer;
  return Boolean(c && c.migrated && !c.disabled);
}
function applyOppInfer(st) {
  if (!st.regions || (st.config && st.config.trainV4Reverted) || V4_REVERTED() || !trainV4(st)) return;
  st.config = st.config || {};
  const c = st.config.oppInfer;
  if (c && c.migrated) {
    setActiveLayout(LAYOUT_V5);
    if (!c.disabled && OPPINFER_OFF()) oppInferFallback(st, "oppinfer-off file present");
    if (!c.disabled && (c.version || 1) < 3) {
      // v3 (owner, Nov 28): open lying space. Add moderate/heavy liar seeds next to the
      // existing honest readers and subtle liars, and use moderate + heavy liar opponents.
      const sp = seedSpread(st, trainRegions(st), ISLANDS, SELECT_FIT, st.nextId || 0);
      st.nextId = sp.nextId;
      c.version = 3; c.spreadAt = { gen: st.gen, placed: sp.placed };
      // Reading is now near-universal (143/144 genomes at gen 114), so the slow-gen strike
      // baseline moves from the pre-read local gen (700 s) to a reads-on local gen.
      c.baselineSec = Math.max(Number(c.baselineSec) || 0, 1000);
      progress(`oppinfer v3 at gen ${st.gen}: lie gene range opened to [0, 5.25] (lie up to ~25.8, rates saturate at 100%); +${sp.placed} seeds (heavy on even islands, moderate on odd) next to the honest readers / subtle liars; liar opponents now moderate or heavy; high lying is logged, never auto-off`);
    }
    setReadMutation(!st.config.oppInfer.disabled);
    return;
  }
  if (!OPPINFER_ENABLE() || OPPINFER_OFF()) return;
  // Optional JSON in the enable file, e.g. {"baselineSec": 700} when CI is off at deploy.
  let en = {};
  try { en = JSON.parse(readFileSync(STATE_DIR + "oppinfer-enable", "utf8") || "{}"); } catch { en = {}; }
  const regions = trainRegions(st);
  const mig = migratePopsToV5(st, regions, ISLANDS);
  const seeded = seedIslands(st, regions, ISLANDS, SELECT_FIT, st.nextId || 0);
  st.nextId = seeded.nextId;
  st.config.oppInfer = {
    version: OPP_INFER_VERSION, migrated: true, disabled: false,
    setAt: { gen: st.gen ?? 0, at: new Date().toLocaleString("en-US", { timeZone: "America/Chicago" }) + " CT" },
    mapped: mig.mapped, seeded: seeded.placed,
    baselineSec: Number(en.baselineSec) > 0 ? Number(en.baselineSec) : st.timing && st.timing.secPerGen ? Math.round(st.timing.secPerGen) : null,
    liarShare: 0.5, strikes: [], health: [],
  };
  setActiveLayout(LAYOUT_V5);
  setReadMutation(true);
  progress(`oppinfer on at gen ${st.gen}: ${mig.mapped} genomes -> v5 (genes off = identical play), ${seeded.placed} seeded copies (reader/liar), liar opponents in the handmade band; baseline ${st.config.oppInfer.baselineSec ?? "?"} s/gen`);
}
function oppInferFallback(st, why) {
  const c = st.config.oppInfer;
  const n = zeroReadGenes(st, trainRegions(st), ISLANDS);
  c.disabled = true;
  c.disabledAt = { gen: st.gen, why };
  setReadMutation(false);
  try { writeFileSync(STATE_DIR + "oppinfer-off", `${new Date().toISOString()} gen ${st.gen}: ${why}\n`); } catch { /* best effort */ }
  progress(`oppinfer FALLBACK at gen ${st.gen}: ${why}; zeroed genes in ${n} genomes (plays as v4 weights); feature off`);
}

/**
 * Per-gen opponent-model monitoring + self-fix. Appends one "oppinfer gen N" line to
 * the progress log and writes logs/ga2-oppinfer-status.json for the watchdog check.
 * Self-fixes: 3 strikes (posterior errors / slow gens; lying is logged only, never a strike) /
 * slow gens) in the last 5 gens -> feature off (genes zeroed = v4 play).
 */
async function oppInferAfterGen(pool, st, dt) {
  const c = st.config.oppInfer;
  const regions = trainRegions(st);
  const sum = popSummary(st, regions, ISLANDS);
  const probe = [];
  if (!c.disabled) {
    try {
      const tasks = [], own = [];
      for (const region of regions) {
        const champ = islandChampionInd(st, region, "champs");
        if (!champ) continue;
        for (const [tier, genes] of [["moderate", LIAR_OPP], ["heavy", LIAR_HEAVY]]) {
        const liarG = withGenes(champ.genome, genes);
        const opps = [];
        for (const island of ISLANDS) {
          const ch = islandChampionInd(st, region, island);
          if (!ch) continue;
          for (let k = 0; k < 2; k++) for (const sf of [0, 1]) opps.push({ desc: netDesc(ch.genome), seeds: [(9_100_000 + st.gen * 101 + k) >>> 0], startingFirst: sf });
        }
        for (let i = 0; i < opps.length; i += 8) { tasks.push({ op: "eval", genome: packGenome(liarG), region, opponents: opps.slice(i, i + 8), pg: false }); own.push(`${region}|${tier}`); }
        }
      }
      if (tasks.length) {
        const res = await pool.run(tasks);
        const agg = {};
        res.forEach((r, i) => {
          const [rg, tr] = own[i].split("|");
          const a = (agg[own[i]] = agg[own[i]] || { region: rg, tier: tr, n: 0, wins: 0, liarFires: 0, decisions: 0, cardBluffs: 0, potBaits: 0 });
          a.n += r.n || 0; a.wins += r.wins || 0;
          const t = r.trace || {};
          a.liarFires += t.liarFires || 0; a.decisions += t.decisions || 0; a.cardBluffs += t.cardBluffs || 0; a.potBaits += t.potBaits || 0;
        });
        for (const a of Object.values(agg)) probe.push({ ...a, liarWin: a.n ? a.wins / a.n : 0 });
      }
    } catch (e) {
      progress(`oppinfer probe failed: ${e && e.message ? e.message : e}`);
    }
  }
  progress(summaryLine(st.gen, sum, probe));
  const strikes = (c.strikes || []).filter((x) => x.gen > st.gen - 5);
  const reportGen = st.gen % CFG.validateEvery === 0 || st.gen % CFG.reportEvery === 0;
  const slowLimit = c.baselineSec ? c.baselineSec * 1.6 : null;
  const slow = !reportGen && slowLimit && dt > slowLimit && dt < c.baselineSec * 4; // >4x is a frozen box, not us
  if (!c.disabled) {
    if (sum.trace.readErrors > 0) strikes.push({ gen: st.gen, why: `posterior errors ${sum.trace.readErrors}` });
    // Owner (Nov 28): lying is an open space for evolution. High rates are logged only.
    if (sum.bluffRate > 0.25 || sum.liarFireRate > 0.05) progress(`oppinfer note gen ${st.gen}: high lying (bluff ${(sum.bluffRate * 100).toFixed(1)}% of guesses, liar ${(sum.liarFireRate * 100).toFixed(2)}%/dec); logged only`);
    if (slow) {
      const prevSlow = (c.health || []).slice(-1)[0];
      if (prevSlow && prevSlow.slow) strikes.push({ gen: st.gen, why: `slow gens ${dt.toFixed(0)}s vs baseline ${c.baselineSec}s` });
    }
  }
  c.strikes = strikes;
  c.health = [...(c.health || []), { gen: st.gen, sec: Math.round(dt), slow: Boolean(slow), bluff: +sum.bluffRate.toFixed(4), err: sum.trace.readErrors }].slice(-20);
  if (!c.disabled && strikes.length >= 3) oppInferFallback(st, `3 strikes in 5 gens: ${strikes.map((x) => `g${x.gen} ${x.why}`).join("; ")}`);
  const doc = {
    gen: st.gen, at: new Date().toISOString(), on: !c.disabled, disabled: Boolean(c.disabled), disabledAt: c.disabledAt || null,
    setAtGen: c.setAt ? c.setAt.gen : null, genSec: Math.round(dt), baselineSec: c.baselineSec, slow: Boolean(slow),
    bluffRate: sum.bluffRate, riskyRate: sum.riskyRate, potBaitRate: sum.potBaitRate, liarFireRate: sum.liarFireRate,
    readErrors: sum.trace.readErrors, genesOn: sum.readersOn, n: sum.n, dist: sum.dist, probe, strikes,
  };
  try { writeFileSync(`${LOGS}ga2-oppinfer-status${tag}.json`, JSON.stringify(doc, null, 1)); } catch { /* best effort */ }
}

function applyAndPersistRunConfig(st) {
  if (flag("--train-v3") && !(st.config && st.config.trainV3)) {
    st.config = st.config || {};
    st.config.trainV3 = { ...TRAIN_V3_DEFAULT, setAt: { gen: st.gen ?? 0, at: new Date().toLocaleString("en-US", { timeZone: "America/Chicago" }) + " CT" } };
    progress(`train v3 on at gen ${st.gen}: ${JSON.stringify(TRAIN_V3_DEFAULT)} (persisted in checkpoint config; --resume keeps it)`);
  }
  if (flag("--train-v3") && st.config && st.config.trainV3 && st.config.trainV3.version !== TRAIN_V3_DEFAULT.version) {
    // Upgrade to a newer train-v3 version: new defaults win, history (setAt, tuneBefore) kept.
    const old = st.config.trainV3;
    st.config.trainV3 = { ...old, ...TRAIN_V3_DEFAULT, setAt: old.setAt, tuneBefore: old.tuneBefore, tuneAppliedAt: old.tuneAppliedAt,
      upgradedAt: { gen: st.gen ?? 0, from: old.version ?? 1, at: new Date().toLocaleString("en-US", { timeZone: "America/Chicago" }) + " CT" } };
    progress(`train v3 upgraded to v${TRAIN_V3_DEFAULT.version} at gen ${st.gen}: ${JSON.stringify(TRAIN_V3_DEFAULT)}`);
  }
  const before = JSON.stringify(st.config || null);
  const hadPenaltyStamp = Boolean(st.config && st.config.singleGameBothZeroPenaltySetAt);
  const hadBoostStamp = Boolean(st.config && st.config.trainBoostSetAt);
  applyRunConfig(st);
  applyTrainBoostConfig(st);
  const v3cfg = st.config && st.config.trainV3;
  if (v3cfg && v3cfg.tune) {
    if (!v3cfg.tuneAppliedAt) {
      v3cfg.tuneBefore = Object.fromEntries(Object.keys(v3cfg.tune).map((k) => [k, st.config[k]]));
      v3cfg.tuneAppliedAt = { gen: st.gen ?? 0, at: new Date().toLocaleString("en-US", { timeZone: "America/Chicago" }) + " CT" };
    }
    for (const [k, v] of Object.entries(v3cfg.tune)) st.config[k] = Array.isArray(v) ? v.slice() : v;
  }
  applyTrainV4(st);
  SELECT_FIT = v3cfg && v3cfg.selectFit === "current" ? currentFit : runningFit;
  applyOppInfer(st);
  // Adaptive-growth side lineage (src/ga2/growth.js): new genomes follow the grown layout.
  if (st.config && st.config.growLayout && layoutByVersion(st.config.growLayout.version)) setActiveLayout(layoutByVersion(st.config.growLayout.version));
  applyConfigToCfg(st);
  applyFallbackToCfg();
  if (st.regions) ensureLineageState(st, REGIONS, ISLANDS);
  const clamp = st.regions
    ? clampStateSigmas(st, st.config.sigmaFloor, st.config.sigmaMutateCap)
    : { n: 0, raised: 0 };
  if (clamp.raised && !st.config.sigmaFloorClamped) {
    st.config.sigmaFloorClamped = {
      gen: st.gen ?? 0,
      raised: clamp.raised,
      n: clamp.n,
      at: new Date().toLocaleString("en-US", { timeZone: "America/Los_Angeles" }) + " PT",
    };
  }
  const after = JSON.stringify(st.config);
  if (after !== before || clamp.raised) {
    save(st);
    if (!hadPenaltyStamp) {
      progress(`run config: single-game both-zero training penalty=${st.config.singleGameBothZeroPenalty ?? st.config.winlossBothZeroPenalty} (recorded at gen ${st.gen})`);
    }
    if (!hadBoostStamp || clamp.raised) {
      const extra = clamp.raised ? `(clamped ${clamp.raised}/${clamp.n} genomes up to σ>=${st.config.sigmaFloor})` : "";
      progress(trainBoostLogLine(st, extra));
    }
  }
}

/**
 * Supervisor-of-the-supervisor: after every live gen save, if the watchdog supervisor
 * is dead and nobody asked it to stop (logs/ga2-watchdog.stop absent), respawn it
 * detached with this process's environment (same GA2_* settings). Live run only;
 * GA2_NO_WD_RESPAWN=1 disables. Never throws.
 */
function ensureWatchdog() {
  if (tag || process.env.GA2_NO_WD_RESPAWN === "1" || process.env.GA2_SELFTEST) return;
  try {
    if (existsSync(LOGS + "ga2-watchdog.stop")) return;
    const pidOk = (f) => {
      try { const pid = Number(readFileSync(f, "utf8").trim()); if (!(pid > 0)) return false; process.kill(pid, 0); return true; } catch { return false; }
    };
    if (pidOk(LOGS + "ga2-watchdog.supervisor.pid") || pidOk(LOGS + "ga2-watchdog.pid")) return;
    const script = ROOT + "scripts/ga2-watchdog.sh";
    if (!existsSync(script)) return;
    const out = openSync(LOGS + "ga2-watchdog.log", "a");
    const child = spawnChild("bash", [script], { cwd: ROOT, env: process.env, detached: true, stdio: ["ignore", out, out] });
    child.unref();
    progress(`watchdog respawned by evolve2 (supervisor was dead, no stop request): pid ${child.pid}`);
  } catch (e) {
    progress(`watchdog respawn failed: ${e && e.message}`);
  }
}

function save(state) {
  const tmp = CKPT + ".tmp";
  saveChunked(tmp, state, (k, v) => {
    if (v instanceof Float64Array) return packGenome(v);
    return v;
  });
  renameSync(tmp, CKPT);
}
function status(line) {
  writeFileSync(STATUS, line + "\n");
}
function progress(line) {
  appendFileSync(PROGRESS, line + "\n");
}
// "Green" beats: written ONLY on real forward progress (a worker task finished, a phase
// finished, a generation saved) — never from a timer. The watchdog treats a long gap with no
// green as a failure. File: logs/ga2-green.txt = "<epoch ms> <count> <reason>" (overwritten).
const GREEN = `${LOGS}ga2-green${tag}.txt`; // isolated --state-dir runs never touch the live green beat
let greenCount = 0, greenLast = 0;
function green(reason, force = false) {
  greenCount += 1;
  const t = Date.now();
  if (!force && t - greenLast < 20_000) return; // throttle task-level greens
  greenLast = t;
  try { writeFileSync(GREEN, `${t} ${greenCount} ${reason}\n`); } catch { /* monitoring only */ }
}

export function loadR1(path = ROOT + "ga-state/ckpt.json") {
  const st = loadChunked(path);
  const last = (st.validations || []).at(-1);
  const champs = (last?.rows || []).map((r) => {
    const g = findGenome(st, r.id);
    return { id: r.id, pop: r.pop, genome: g, score: r.score };
  }).filter((c) => c.genome);
  const hof = (st.hof || []).map((h) => ({ id: h.id, pop: h.pop, genome: h.genome, score: h.score })).filter((h) => h.genome);
  return { champs, hof, best: st.best };
}
function findGenome(st, id) {
  for (const pop of Object.values(st.pops || {})) {
    const f = pop.find((p) => p.id === id);
    if (f) return f.genome;
  }
  const h = (st.hof || []).find((x) => x.id === id);
  return h ? h.genome : st.best && st.best.id === id ? st.best.genome : null;
}

function frozenOrigin(island, r1) {
  if (island === "v1") return { kind: "v1" };
  if (island === "hard") return { kind: "hard" };
  if (island === "rusher") return { kind: "rusher" };
  if (island === "random") return { kind: "random" };
  if (island === "mixed") {
    return { kind: "mix", members: ["v2", "v3", "v4", "slow", "bluffer"].map((k) => ({ kind: k })), weights: [1, 1, 1, 1, 1] };
  }
  const best = r1.best?.genome ? { kind: "r1", genome: r1.best.genome, id: r1.best.id } : { kind: "v1" };
  return best;
}

function allBots(st, regions = REGIONS) {
  const out = [];
  for (const region of regions) for (const island of ISLANDS) {
    for (const ind of st.regions[region].islands[island].pop) out.push({ region, island, ind });
  }
  return out;
}

function elitesOf(st, region, k = 3) {
  const out = [];
  for (const island of ISLANDS) {
    const pop = st.regions[region].islands[island].pop;
    const ranked = pop.slice().sort((a, b) => runningFit(b) - runningFit(a));
    const champ = st.regions[region].islands[island].champion;
    let list = ranked;
    if (champ) {
      const live = pop.find((p) => p.id === champ.id);
      const head = live || championAsInd(champ);
      list = [head, ...ranked.filter((p) => p.id !== head.id)];
    }
    out.push(...list.slice(0, k).map((ind) => ({ island, ind })));
  }
  return out;
}

function championAsInd(ch) {
  return {
    id: ch.id,
    genome: typeof ch.genome === "string" ? unpackGenome(ch.genome) : ch.genome,
    ancestry: ch.ancestry,
    origin: ch.origin,
    evals: ch.evals || [],
  };
}

function fitBestOf(pop) {
  return pop.slice().sort((a, b) => selFit(b) - selFit(a))[0];
}

function islandChampionInd(st, region, island) {
  const isle = st.regions[region].islands[island];
  if (isle.champion) {
    const live = (isle.pop || []).find((p) => p.id === isle.champion.id);
    return live || championAsInd(isle.champion);
  }
  return isle.pop && isle.pop.length ? fitBestOf(isle.pop) : null;
}

function packChamp(ind, gen) {
  return {
    id: ind.id,
    genome: packGenome(ind.genome),
    ancestry: ind.ancestry,
    origin: ind.origin,
    sinceGen: gen,
  };
}

function ensureChampInPop(isle, champ, elites) {
  const pop = isle.pop;
  const live = pop.find((p) => p.id === champ.id);
  if (live) {
    live.genome = copyGenome(champ.genome);
    return;
  }
  const ranked = pop.slice().sort((a, b) => runningFit(b) - runningFit(a));
  const protectedIds = new Set(ranked.slice(0, elites).map((p) => p.id));
  let wi = pop.findIndex((p) => !protectedIds.has(p.id));
  if (wi < 0) wi = pop.reduce((w, p, i) => (runningFit(p) < runningFit(pop[w]) ? i : w), 0);
  pop[wi] = {
    id: champ.id,
    genome: copyGenome(champ.genome),
    evals: champ.evals ? champ.evals.slice() : [],
    age: champ.age || 0,
    origin: champ.origin,
    ancestry: champ.ancestry,
  };
}

/**
 * Run one generation phase with start/end timing lines and a heartbeat every
 * `beat` seconds listing the oldest pending worker tasks, so a long periodic
 * phase (validate / exploiters / report) is visible in logs/ga2-progress.log.
 */
let CUR_POOL = null;
async function phase(name, fn, beat = 300) {
  const t0 = now();
  progress(`phase ${name} start`);
  let lastBeat = now();
  const beatNow = () => {
    lastBeat = now();
    const s = CUR_POOL ? CUR_POOL.stats() : null;
    const top = s ? Object.entries(s.by).sort((a, b) => b[1].maxAge - a[1].maxAge).slice(0, 4).map(([k, v]) => `${k}×${v.n}@${v.maxAge.toFixed(0)}s`).join(" ") : "";
    progress(`phase ${name} heartbeat ${((now() - t0) / 1000).toFixed(0)}s w=${s ? s.workers : "?"} running=${s ? s.running : "?"} queued=${s ? s.queued : "?"} ${top}`);
  };
  const timer = setInterval(beatNow, beat * 1000);
  // Also beat from task completions (wall clock), in case libuv timers stall after a VM restore.
  if (CUR_POOL) CUR_POOL.onDone = () => { if (now() - lastBeat >= beat * 1000) beatNow(); };
  try {
    return await fn();
  } finally {
    clearInterval(timer);
    if (CUR_POOL) CUR_POOL.onDone = null;
    progress(`phase ${name} done ${((now() - t0) / 1000).toFixed(0)}s`);
    green(`phase ${name} done`, true);
  }
}

function gatePending(st, region, island, best, kind, extra = {}) {
  const cfg = effectiveGateCfg(st);
  const rc = regionConfig(region);
  const n = promoSeriesCount(region, cfg, rc);
  const tag = `${kind}:${region}/${island}:${best.id}:${extra.sourceRegion || ""}`;
  return {
    region, island, best, kind,
    k: lineageKey(region, island),
    n,
    base: (7_000_000 + st.gen * 1000 + seedish(tag)) >>> 0,
    chunk: (rc.points || rc.perfect) ? (cfg.promoGateChunkMatch ?? 10) : (cfg.promoGateChunkWl ?? 50),
    checkpoints: promoGateCheckpoints(n, cfg.promoGateRounds),
    done: 0, wins: 0, losses: 0, stoppedAt: null,
    adaptSigma: extra.adaptSigma === true,
    sourceRegion: extra.sourceRegion,
  };
}

/**
 * Run the sequential significance gate for a list of pending pairings.
 * Each pending.best is evaluated under pending.region rules against that
 * island's current champion. On a promo of kind "island" the best (already in
 * the pop) becomes champion; for "exploiter" / "cross" a copy is inserted
 * (replacing the weakest non-elite) and becomes the island champion.
 */
function promoGuardOn(st) {
  const cl = counterLeague(st);
  return Boolean(cl && cl.promoGuard !== false);
}
/**
 * (B)+(D) for gate winners. One pool.run for the challengers plus any champions not cached yet.
 * old-counter sample + deals are fixed (same deals for challenger and champion), handmade mix = valSeeds x PROMO_GUARD.valScale
 * on seeds disjoint from validate(). Returns Map(pending -> verdict).
 */
async function promoGuards(pool, st, cands) {
  const cl = counterLeague(st);
  const out = new Map();
  st.promoGuardCache = st.promoGuardCache || {};
  const jobs = []; // {key, p, who: "ch"|"ck", region, genome, which: "old"|"val"}
  const tasks = [], owner = [];
  const regionInfo = {};
  for (const p of cands) {
    if (!(cl.regions || []).includes(p.region)) continue;
    if (!regionInfo[p.region]) {
      const ids = ensureOldSample(cl, st, p.region, allCounters);
      const byId = new Map(allCounters(st, p.region).map((e) => [e.id, e]));
      regionInfo[p.region] = { ids, key: sampleKey(ids), counters: ids.map((id) => byId.get(id)).filter(Boolean) };
    }
  }
  const mkOpps = (region, which) => {
    const opps = [];
    if (which === "old") {
      const base = 6_300_000 + seedish(region);
      for (const e of regionInfo[region].counters) for (let k = 0; k < PROMO_GUARD.oldDeals; k++) for (const sf of [0, 1]) opps.push({ desc: netDesc(e.genome), seeds: [base + k], startingFirst: sf });
    } else {
      let base = 6_500_000 + seedish(region);
      for (const [name, n] of Object.entries(CFG.valSeeds)) {
        for (let i = 0; i < n * PROMO_GUARD.valScale; i++) for (const sf of [0, 1]) opps.push({ desc: { kind: name }, seeds: [base + i], startingFirst: sf });
        base += 1000;
      }
    }
    return opps;
  };
  const acc = new Map(); // acc key -> [{n,wins}...] parts
  const want = (key, region, genome, which) => {
    if (acc.has(key)) return;
    acc.set(key, []);
    for (const part of chunkOpponents(mkOpps(region, which), CFG.validateChunk)) {
      tasks.push({ op: "eval", genome: packGenome(genome), region, opponents: part, pg: false });
      owner.push(key);
    }
  };
  const cached = (p) => {
    const isle = st.regions[p.region].islands[p.island];
    const c = st.promoGuardCache[`${p.region}/${p.island}`];
    return c && c.champId === isle.champion.id && c.sample === regionInfo[p.region].key && c.v === 1 ? c : null;
  };
  const live = cands.filter((p) => regionInfo[p.region]);
  for (const p of live) {
    const isle = st.regions[p.region].islands[p.island];
    const tag = `${p.region}/${p.island}`;
    if (regionInfo[p.region].counters.length >= 3) want(`ch:${tag}:${p.best.id}:old`, p.region, p.best.genome, "old");
    want(`ch:${tag}:${p.best.id}:val`, p.region, p.best.genome, "val");
    if (!cached(p)) {
      const cg = unpackGenome(isle.champion.genome);
      if (regionInfo[p.region].counters.length >= 3) want(`ck:${tag}:${isle.champion.id}:old`, p.region, cg, "old");
      want(`ck:${tag}:${isle.champion.id}:val`, p.region, cg, "val");
    }
  }
  const res = tasks.length ? await pool.run(tasks) : [];
  const parts = new Map();
  res.forEach((r, i) => { if (!parts.has(owner[i])) parts.set(owner[i], []); parts.get(owner[i]).push(r); });
  const tot = (key) => { const m = mergeEvalResults(parts.get(key) || []); return m && m.n ? { n: m.n, wins: m.wins } : null; };
  for (const p of live) {
    const isle = st.regions[p.region].islands[p.island];
    const tag = `${p.region}/${p.island}`;
    const ch = { old: tot(`ch:${tag}:${p.best.id}:old`), val: tot(`ch:${tag}:${p.best.id}:val`) };
    let ck = cached(p);
    if (!ck) {
      ck = { v: 1, champId: isle.champion.id, sample: regionInfo[p.region].key, old: tot(`ck:${tag}:${isle.champion.id}:old`), val: tot(`ck:${tag}:${isle.champion.id}:val`) };
      st.promoGuardCache[`${p.region}/${p.island}`] = ck;
    }
    const verdict = guardVerdict(ch, ck);
    out.set(p, verdict);
    const f = (x) => (x ? `${(x.wins / x.n * 100).toFixed(1)}% n=${x.n}` : "—");
    progress(`promo-guard gen ${st.gen} ${tag} ${p.best.id}: old-ctr ${f(ch.old)} vs champ ${f(ck.old)}; handmade ${f(ch.val)} vs champ ${f(ck.val)} -> ${verdict.blocked ? "BLOCKED " + verdict.reasons.join("; ") : "ok"}`);
    try { appendFileSync(COUNTER_HOLDS_LOG(), JSON.stringify({ type: "promoGuard", gen: st.gen, region: p.region, island: p.island, challenger: p.best.id, champion: isle.champion.id, kind: p.kind, ch, ck: { old: ck.old, val: ck.val }, blocked: verdict.blocked, reasons: verdict.reasons }) + "\n"); } catch { /* ignore */ }
  }
  return out;
}

async function playPromoGates(pool, st, pending) {
  const cfg = effectiveGateCfg(st);
  if (!pending.length) return [];
  const opp = (p, i) => ({
    desc: netDesc(st.regions[p.region].islands[p.island].champion.genome),
    seeds: [p.base + Math.floor(i / 2)],
    startingFirst: i % 2,
  });
  const rounds = Math.max(1, ...pending.map((p) => p.checkpoints.length));
  for (let r = 0; r < rounds; r++) {
    const tasks = [];
    const owners = [];
    for (const p of pending) {
      if (p.stoppedAt != null || r >= p.checkpoints.length) continue;
      for (const [a, b] of promoGateChunks(p.done, p.checkpoints[r], p.chunk)) {
        const opponents = [];
        for (let i = a; i < b; i++) opponents.push(opp(p, i));
        tasks.push({ op: "eval", genome: packGenome(p.best.genome), region: p.region, opponents, pg: false });
        owners.push(p);
      }
    }
    if (!tasks.length) break;
    const res = await pool.run(tasks);
    res.forEach((x, i) => { owners[i].wins += x.wins || 0; owners[i].losses += x.losses || 0; });
    for (const p of pending) {
      if (p.stoppedAt != null || r >= p.checkpoints.length) continue;
      p.done = p.checkpoints[r];
      const last = r === p.checkpoints.length - 1;
      if (!last && promoGateFutile(p.wins, p.losses, { stopZ: cfg.promoGateStopZ, futility: cfg.promoGateFutility })) p.stoppedAt = p.done;
    }
  }
  const rows = [];
  const gates = pending.map((p) => promoGateResult(p.wins, p.losses, {
    threshold: cfg.promoGateThreshold,
    minDecided: cfg.promoGateMinDecided,
    z: cfg.promoGateZ,
  }));
  // Promotion guards (B old-counter regression, D handmade-val drop): only for gate winners; fail open on errors.
  const guards = new Map();
  try {
    const cands = pending.filter((p, i) => gates[i].promo);
    if (cands.length && promoGuardOn(st)) for (const [p, g] of await promoGuards(pool, st, cands)) guards.set(p, g);
  } catch (e) { progress(`promo-guard failed (promotions allowed): ${e && e.message ? e.message : e}`); }
  for (let pi = 0; pi < pending.length; pi++) {
    const p = pending[pi];
    let gate = gates[pi];
    const guard = guards.get(p);
    if (gate.promo && guard && guard.blocked) gate = { ...gate, promo: false };
    const isle = st.regions[p.region].islands[p.island];
    if (p.adaptSigma) st.lineageAdapt[p.k] = adaptLineageSigma(st.lineageAdapt[p.k], gate.promo, cfg);
    let placedId = p.best.id;
    if (gate.promo) {
      if (p.kind === "island") {
        isle.champion = packChamp(p.best, st.gen);
        if (st.lineageAdapt[p.k]) st.lineageAdapt[p.k].lastPromoGen = st.gen;
      } else {
        const ind = {
          id: `${p.best.id}->${p.region}-${p.island}-${st.nextId++}`,
          genome: copyGenome(p.best.genome),
          evals: [],
          age: 0,
          origin: p.kind === "exploiter" ? `exploit:${p.best.origin || p.best.id}` : p.best.origin,
          ancestry: p.kind === "cross"
            ? `${p.best.ancestry || p.best.id}>${p.region}`
            : `exploit:${p.best.origin || p.best.id}`,
        };
        isle.champion = packChamp(ind, st.gen);
        if (st.lineageAdapt[p.k]) st.lineageAdapt[p.k].lastPromoGen = st.gen;
        // Becoming champion also inserts into the pop, replacing the weakest non-elite.
        ensureChampInPop(isle, championAsInd(isle.champion), CFG.elites);
        placedId = ind.id;
      }
    } else if (p.kind === "island") {
      ensureChampInPop(isle, championAsInd(isle.champion), CFG.elites);
    }
    rows.push({
      region: p.region,
      island: p.island,
      kind: p.kind || "island",
      sourceRegion: p.sourceRegion,
      action: gate.promo ? "promo" : (guard && guard.blocked ? "blocked" : "keep"),
      guard: guard ? { blocked: guard.blocked, reasons: guard.reasons } : undefined,
      id: isle.champion.id,
      challenger: placedId,
      challengerFrom: p.best.id,
      sigma: st.lineageAdapt[p.k] ? st.lineageAdapt[p.k].sigma : null,
      decisive: gate.decisive,
      decided: gate.decided,
      wins: gate.wins,
      losses: gate.losses,
      lower: gate.lower,
      planned: p.n,
      playedSeries: p.done,
      stoppedEarly: p.stoppedAt != null,
      failStreak: st.lineageAdapt[p.k] ? st.lineageAdapt[p.k].failStreak : 0,
      bumped: Boolean(st.lineageAdapt[p.k] && st.lineageAdapt[p.k].bumped),
    });
  }
  return rows;
}

async function promotionGates(pool, st) {
  const cfg = effectiveGateCfg(st);
  ensureLineageState(st, REGIONS, ISLANDS);
  const rows = [];
  const pending = [];
  for (const region of trainRegions(st)) {
    for (const island of ISLANDS) {
      const isle = st.regions[region].islands[island];
      const best = fitBestOf(isle.pop);
      const k = lineageKey(region, island);
      if (!isle.champion) {
        isle.champion = packChamp(best, st.gen);
        const sig = initLineageSigmaFromChamp(sigmaOfGenome(best.genome), cfg);
        st.lineageAdapt[k].sigma = sig;
        rows.push({
          region, island, kind: "island", action: "init", id: best.id, challenger: best.id,
          sigma: st.lineageAdapt[k].sigma, decisive: null, decided: 0,
          wins: 0, losses: 0, failStreak: st.lineageAdapt[k].failStreak,
        });
        continue;
      }
      pending.push(gatePending(st, region, island, best, "island", { adaptSigma: true }));
    }
  }
  rows.push(...await playPromoGates(pool, st, pending));
  st.lastTrainBoost = { gen: st.gen, rows };
  progress(compactTrainBoostLine(st.gen, rows));
  return rows;
}

/** After the exploitability search, gate the best exploiter vs the island it exploited most. */
async function exploiterChampionGates(pool, st, exRows) {
  ensureLineageState(st, REGIONS, ISLANDS);
  const pending = [];
  for (const row of exRows || []) {
    const t = mostExploitedTarget(row.per);
    if (!t || !st.regions[row.region] || !st.regions[row.region].islands[t.island]) continue;
    const rec = ((st.regionExploiters || {})[row.region] || []).find((e) => e.id === row.exploiter);
    if (!rec || !rec.genome) continue;
    const best = {
      id: row.exploiter,
      genome: unpackGenome(rec.genome),
      origin: row.origin,
      ancestry: `exploit:${row.origin || row.exploiter}`,
      evals: [],
    };
    pending.push(gatePending(st, row.region, t.island, best, "exploiter", { adaptSigma: false }));
  }
  const rows = await playPromoGates(pool, st, pending);
  const bits = rows.map((r) => `${r.region}/${r.island} ${r.action} ${r.decisive != null ? r.decisive.toFixed(2) : "—"} n=${r.decided} (${r.challengerFrom})`).join("; ");
  progress(`exploiter-gate gen ${st.gen}: ${bits || "none"}`);
  st.lastExploiterGate = { gen: st.gen, rows };
  return rows;
}

/**
 * Every 10 gens: each training region's top-3 champions challenge the other
 * region's same-island champions under the destination region's rules.
 */
async function crossRegionChallenge(pool, st) {
  ensureLineageState(st, REGIONS, ISLANDS);
  const regions = trainRegions(st);
  const pending = [];
  for (const src of regions) {
    const top = ISLANDS.map((island) => ({ island, ind: islandChampionInd(st, src, island) }))
      .filter((t) => t.ind)
      .sort((a, b) => selFit(b.ind) - selFit(a.ind))
      .slice(0, 3);
    for (const dest of regions) {
      if (dest === src) continue;
      for (const t of top) {
        if (!st.regions[dest].islands[t.island] || !st.regions[dest].islands[t.island].champion) continue;
        pending.push(gatePending(st, dest, t.island, t.ind, "cross", { adaptSigma: false, sourceRegion: src }));
      }
    }
  }
  const rows = await playPromoGates(pool, st, pending);
  const bits = rows.map((r) => `${r.sourceRegion}→${r.region}/${r.island} ${r.action} ${r.decisive != null ? r.decisive.toFixed(2) : "—"} n=${r.decided} (${r.challengerFrom})`).join("; ");
  progress(`cross-region gen ${st.gen}: ${bits || "none"}`);
  st.lastCrossRegion = { gen: st.gen, rows };
  return rows;
}

async function bcPhase(pool, st, rng) {
  const t0 = now();
  const r1 = st.r1;
  const jobs = [];
  const label = [];
  const add = (name, teacher, n, opp = { kind: "v1" }) => {
    const per = name === "v3" || name === "v4" || name === "hard" ? 2 : 10;
    let base = 400_000 + label.length * 10_000;
    for (let i = 0; i < n; i += per) {
      jobs.push({ op: "collect", teacher, opp, seeds: seedsFrom(base + i, Math.min(per, n - i)) });
      label.push(name);
    }
  };
  for (const k of ["v1", "v2", "rusher", "slow", "bluffer", "hard", "v3", "v4"]) add(k, { kind: k }, CFG.bc[k]);
  const r1teachers = [...r1.champs, ...r1.hof.filter((h) => !r1.champs.some((c) => c.id === h.id)).slice(0, 6)];
  st.r1Teachers = r1teachers.map((t) => ({ id: t.id, pop: t.pop }));
  for (const t of r1teachers) add(`r1:${t.id}`, { kind: "r1", genome: t.genome }, CFG.bc.r1);
  status(`behavior cloning (${jobs.length} collect jobs)… ${new Date().toLocaleString("en-US", { timeZone: "America/Los_Angeles" })} PT`);
  const collected = await pool.run(jobs);
  const data = {};
  collected.forEach((d, i) => {
    const n = label[i];
    data[n] = (data[n] || []).concat(d);
  });
  const trainJobs = Object.entries(data).map(([name, d], i) => ({
    op: "train",
    data: d,
    seed: 700 + i,
    epochs: CFG.bcEpochs,
  }));
  const trained = await pool.run(trainJobs);
  st.clone = {};
  Object.keys(data).forEach((name, i) => {
    st.clone[name] = { accuracy: trained[i].accuracy, samples: data[name].length, genome: trained[i].genome };
  });
  st.timing.bcSeconds = (now() - t0) / 1000;
  const lines = ["# GA2 behavior-clone accuracy (agreement with the teacher on held-in training decisions)", "",
    `Took ${st.timing.bcSeconds.toFixed(0)} s.`, "",
    "| Teacher | Agreement | Samples |", "|---|---|---|"];
  for (const [name, c] of Object.entries(st.clone)) lines.push(`| ${name} | ${fmt(c.accuracy)} | ${c.samples} |`);
  writeFileSync(CLONE, lines.join("\n") + "\n");
  progress(`clone done in ${st.timing.bcSeconds.toFixed(0)}s: ` + Object.entries(st.clone).map(([n, c]) => `${n} ${fmt(c.accuracy)} (${c.samples})`).join(", "));
}

function initPops(st, rng) {
  st.regions = {};
  st.nextId = 0;
  const cloneG = (name) => unpackGenome(st.clone[name].genome);
  const maybe = (name) => (st.clone[name] ? cloneG(name) : randomGenome(rng, 1));
  for (const region of REGIONS) {
    st.regions[region] = { islands: {} };
    for (const island of ISLANDS) {
      const members = [];
      const seeds = [];
      if (island === "v1") for (let i = 0; i < POP; i++) seeds.push(maybe("v1"));
      else if (island === "hard") for (let i = 0; i < POP; i++) seeds.push(maybe("hard"));
      else if (island === "rusher") for (let i = 0; i < POP; i++) seeds.push(maybe("rusher"));
      else if (island === "random") for (let i = 0; i < POP; i++) seeds.push(randomGenome(rng, 1));
      else if (island === "mixed") {
        const src = ["v2", "v3", "v4", "slow", "bluffer"];
        for (let i = 0; i < POP; i++) seeds.push(maybe(src[i % src.length]));
      } else {
        const teachers = (st.r1Teachers || []).map((t) => `r1:${t.id}`);
        for (let i = 0; i < POP; i++) seeds.push(teachers.length ? maybe(teachers[i % teachers.length]) : maybe("v1"));
      }
      for (let i = 0; i < POP; i++) {
        let g = seeds[i];
        if (i > 0 && island !== "random") g = mutate(g, rng, { rate: 0.1 });
        members.push({
          id: `${region.slice(0, 2)}-${island}-${st.nextId++}`,
          genome: g,
          evals: [],
          age: 0,
          origin: island,
          ancestry: island,
        });
      }
      st.regions[region].islands[island] = { pop: members, hof: [] };
    }
  }
  st.frozen = Object.fromEntries(ISLANDS.map((i) => [i, frozenOrigin(i, st.r1)]));
  st.sharedHof = [];
  st.nashMix = null;
  st.poolExploiters = [];
  st.exploiters = [];
}

/**
 * Drop-in injection (read at a generation boundary, i.e. on start/resume and at the top of
 * every generation). Files: <state>/inject/*.json = { name, genome (packed), regions?, islands, copies? }.
 * Each clone is ADDED: it replaces the worst non-elite members of its target islands, joins a
 * small extra opponent pool (st.cloneOpps, 6% of training opponents, taken from the islandmate
 * share), and is appended to the exploiter population (which keeps its own members).
 * Consumed files move to inject/consumed/. Recorded in st.injections so a crash can't double-apply.
 */
function applyInjections(st, rng) {
  if (!existsSync(INJECT_DIR)) return [];
  const files = readdirSync(INJECT_DIR).filter((f) => f.endsWith(".json")).sort();
  if (!files.length) return [];
  st.cloneOpps = st.cloneOpps || [];
  st.injections = st.injections || [];
  const notes = [];
  for (const f of files) {
    if (st.injections.some((x) => x.file === f)) { notes.push(`${f} already applied`); continue; }
    let spec;
    try {
      spec = JSON.parse(readFileSync(INJECT_DIR + f, "utf8"));
    } catch (e) {
      notes.push(`${f} unreadable (${e.message}); skipped`);
      continue;
    }
    let g;
    try {
      g = typeof spec.genome === "string" ? unpackGenome(spec.genome) : null;
    } catch { g = null; }
    if (g && g.every(Number.isFinite) && g.length === LAYOUT_V3.GENOME_LEN && trainV4(st)) g = mapV3toV4(g);
    if (!g || !isKnownGenomeLen(g.length) || !g.every(Number.isFinite)) {
      notes.push(`${f} bad genome; skipped`);
      st.injections.push({ file: f, gen: st.gen, skipped: true });
      continue;
    }
    const name = String(spec.name || f.replace(/\.json$/, "")).replace(/[^\w.-]/g, "");
    const regions = activeRegionsFrom(spec.regions);
    const islands = (spec.islands || []).filter((i) => ISLANDS.includes(i));
    const copies = Math.max(1, Math.min(3, Number(spec.copies) || 1));
    let placed = 0;
    for (const region of regions) for (const island of islands) {
      const pop = st.regions[region].islands[island].pop;
      const protectedIds = new Set(pop.slice().sort((a, b) => runningFit(b) - runningFit(a)).slice(0, CFG.elites).map((p) => p.id));
      for (let c = 0; c < copies; c++) {
        let wi = -1;
        pop.forEach((p, i) => {
          if (protectedIds.has(p.id) || String(p.origin || "").startsWith("clone2:")) return;
          if (wi < 0 || runningFit(p) < runningFit(pop[wi])) wi = i;
        });
        if (wi < 0) break;
        pop[wi] = {
          id: `${region.slice(0, 2)}-${island}-c2${name}-${st.nextId++}`,
          genome: c === 0 ? copyGenome(g) : mutate(g, rng, { rate: 0.05 }),
          evals: [],
          age: 0,
          origin: `clone2:${name}`,
          ancestry: `clone2:${name}`,
        };
        placed += 1;
      }
    }
    st.cloneOpps = st.cloneOpps.filter((c) => c.name !== name);
    st.cloneOpps.push({ id: `clone2-${name}`, name, genome: packGenome(g), gen: st.gen });
    if (st.exploiters && st.exploiters.length) {
      st.exploiters.push({ id: `exp-c2${name}-${st.nextId++}`, genome: copyGenome(g), evals: [], origin: `clone2:${name}` });
    }
    st.injections.push({ file: f, name, gen: st.gen, placed, islands, regions });
    if (!islands.length && /^xl-/.test(f)) {
      // Active pool, upsert by stable counterId so hourly snapshots replace the previous one.
      // Retired (beaten) counters live in the archive and are never deleted.
      const counterId = String(spec.counterId || name || f.replace(/\.json$/, ""));
      for (const region of regions) if (region === REGION.POINTS || region === REGION.PERFECT) {
        upsertActive(st, region, { id: counterId, src: "xit", gen: st.gen, genome: packGenome(g), leveledOff: Boolean(spec.leveledOff), trainGen: spec.trainGen ?? null, file: f });
      }
    }
    if (islands.length) {
      notes.push(`${name} → ${islands.join("/")} ×${copies} in ${regions.length} regions (${placed} placed) + opp pool + exploiters`);
    } else {
      notes.push(`${name} → opponent-only in ${regions.join("/") || "no-region"} (not inserted into island pops) + opp pool + exploiters`);
    }
  }
  return notes;
}

function consumeInjectFiles() {
  if (!existsSync(INJECT_DIR)) return;
  mkdirSync(INJECT_DIR + "consumed/", { recursive: true });
  for (const f of readdirSync(INJECT_DIR).filter((x) => x.endsWith(".json"))) {
    try { renameSync(INJECT_DIR + f, INJECT_DIR + "consumed/" + f); } catch { /* ignore */ }
  }
}

function injectionStep(st, rng) {
  const notes = applyInjections(st, rng);
  if (!notes.length) return notes;
  st.rngState = rng.state();
  save(st); // persist before marking consumed, so a crash can't lose or double-apply it
  consumeInjectFiles();
  progress(`inject at gen ${st.gen}: ${notes.join("; ")} | exploiters now ${(st.exploiters || []).length}, clone opps ${(st.cloneOpps || []).length}`);
  return notes;
}

/**
 * Counter league (training-only, opt-in with --counter-league; persisted on
 * st.config.counterLeague so --resume keeps it). share / newestShare can also be
 * updated mid-run from logs/ga2-counter-league.json at resume and every gen
 * boundary (same idea as ga2-target-gen.txt). Fitness stays match wins only.
 *  - share of every bot's training games is played vs the counter archive (rest = normal mix)
 *  - inside that share: newestShare is uniform over the ACTIVE pool (in-progress
 *    snapshots + finished exploiters not yet beaten); if the active pool is empty,
 *    it falls back to the newest counter of each source. The rest is PFSP over the
 *    retired archive, weight max(floor, (1 - hold)^pow), hold = champs' EMA win rate.
 *  - a finished exploiter stays in the active pool until champs beat it: Wilson
 *    CI-low of the last retireGens (3) per-counter holds is >= retireCiLow (0.5).
 *    Only then does it move to the archive (never deleted). Snapshots upsert by id.
 *  - every gen the 6 island champions play every active + archived counter
 *    (measureDeals x 2 seats, no PG) -> hold EMAs + logs/ga2-counter-holds.jsonl
 *  - guard: if the val mix (top-3 island mean) falls > guardDrop below its pre-league
 *    baseline on 2 validations in a row, share is halved (floor guardMinShare).
 */
export const COUNTER_LEAGUE_DEFAULT = {
  version: 1, share: 0.6, newestShare: 2 / 3, pfspPow: 2, pfspFloor: 0.05, emaAlpha: 0.35,
  measureDeals: 4, regions: ["points", "perfect"], guardDrop: 0.05, guardMinShare: 0.14,
  retireCiLow: RETIRE.ciLow, retireGens: RETIRE.gens,
};
const CL_PICKS = { total: 0, counter: 0, newest: 0 }; // per-gen sanity counter (not persisted)
const COUNTER_HOLDS_LOG = () => `${LOGS}ga2-counter-holds${tag}.jsonl`;
const TARGET_GEN_FILE = `${LOGS}ga2-target-gen.txt`;
/** League loop: the cap can be raised (never lowered) at a gen boundary via logs/ga2-target-gen.txt. Live root only. */
function raiseCapFromTargetFile(st) {
  if (tag) return;
  try {
    const n = Number(readFileSync(TARGET_GEN_FILE, "utf8").trim());
    if (Number.isFinite(n) && n > st.maxGen && n <= 1000) {
      progress(`cap raised ${st.maxGen} -> ${n} from ga2-target-gen.txt (league stop criterion not met yet)`);
      st.maxGen = n;
      st.done = false;
      st.stopReason = null;
    }
  } catch { /* no target file */ }
}
const COUNTER_LEAGUE_SETTINGS_FILE = `${LOGS}ga2-counter-league.json`;
/** Live root only. Re-read at resume and every gen boundary. */

const STALE_REFRESH_FILE = `${LOGS}ga2-stale-refresh.json`;
function applyStaleRefresh(st, rng) {
  if (tag) return;
  let req;
  try { req = JSON.parse(readFileSync(STALE_REFRESH_FILE, "utf8")); } catch { return; }
  try {
    const ev = staleRefresh(st, req, { regions: trainRegions(st), islands: ISLANDS, gen: st.gen, rng });
    if (!ev || ev.action === "skip") return;
    if (ev.action === "revert") { progress(`STALE-REFRESH revert at gen ${st.gen}: removed ${ev.removed} injected non-elites, sigmaAdaptCap ${ev.sigmaAdaptCap}`); return; }
    const bits = Object.entries(ev.per || {}).map(([r, x]) => `${r} donors ${ (x.donors || []).join("+") } replaced ${x.replaced} sigma-bumped ${x.sigmaBumped}`);
    progress(`STALE-REFRESH at gen ${ev.gen}: sigmaAdaptCap ${ev.sigmaAdaptCap.from} -> ${ev.sigmaAdaptCap.to}, injected ${ev.injected} (${bits.join("; ")}); same rule both regions`);
  } catch (e) { progress(`STALE-REFRESH failed (ignored): ${e && e.message ? e.message : e}`); }
}

function applyCounterLeagueSettings(st) {
  if (tag) return;
  const cl = counterLeague(st);
  if (!cl) return;
  let req;
  try { req = JSON.parse(readFileSync(COUNTER_LEAGUE_SETTINGS_FILE, "utf8")); }
  catch { return; }
  const at = new Date().toLocaleString("en-US", { timeZone: "America/Los_Angeles" }) + " PT";
  const r = applyRequestedCounterLeagueSettings(cl, req, { gen: st.gen, at });
  if (!r.ok) progress(`counter league settings file ignored: ${r.reason}`);
  else if (r.changed) progress(`counter league settings from ga2-counter-league.json at gen ${st.gen}: share ${r.was.share} -> ${r.now.share}, newestShare ${r.was.newestShare} -> ${r.now.newestShare}`);
  try {
    if (req.pastChampShare != null || (req.handmadeShare != null && Object.prototype.hasOwnProperty.call(req, "pastChampShare"))) {
      const mx = applyOppMixRequest(st.config, req);
      if (!mx.ok) progress(`oppMix request ignored: ${mx.reason}`);
      else if (mx.changed) progress(`oppMix handmade ${mx.was.handmade} -> ${mx.now.handmade}, pastChamp ${mx.was.pastChamp} -> ${mx.now.pastChamp}, islandmate ${mx.was.islandmate} -> ${mx.now.islandmate} at gen ${st.gen} (from ga2-counter-league.json; applies to every region)`);
    } else {
      const hm = applyHandmadeShare(st.config, req);
      if (!hm.ok) progress(`handmadeShare ignored: ${hm.reason}`);
      else if (hm.changed) progress(`oppMix handmade ${hm.was.handmade} -> ${hm.now.handmade}, islandmate ${hm.was.islandmate} -> ${hm.now.islandmate} at gen ${st.gen} (from ga2-counter-league.json; applies to every region)`);
    }
  } catch (e) { progress(`oppMix request failed (ignored): ${e && e.message ? e.message : e}`); }
  // One-shot guard re-baseline (token in the file): the share guard compares val with its pre-league baseline;
  // promotion guard D now protects the regular mix per promotion, so restart the share guard from the current val.
  if (r.ok && req.rebaseGuard && cl.rebaseToken !== req.rebaseGuard) {
    const lastV = (st.validations || []).at(-1);
    if (lastV) {
      const was = { ...(cl.valBaseline || {}) };
      for (const region of cl.regions) { const v = top3Val(lastV.rows, region); if (v != null) cl.valBaseline = { ...(cl.valBaseline || {}), [region]: v }; }
      cl.guardStrikes = 0;
      cl.rebaseToken = req.rebaseGuard;
      progress(`counter league guard re-baselined at gen ${st.gen} from val gen ${lastV.gen}: ${JSON.stringify(was)} -> ${JSON.stringify(cl.valBaseline)}`);
    }
  }
}
function counterLeague(st) {
  return (st && st.config && st.config.counterLeague) || null;
}
function addCounter(st, region, e) {
  st.counterArchive = st.counterArchive || {};
  const arc = (st.counterArchive[region] = st.counterArchive[region] || []);
  if (arc.some((x) => x.id === e.id)) return false;
  arc.push({ hold: null, n: 0, ...e });
  return true;
}
function counterGenomeFromSpec(st, spec) {
  let g;
  try { g = typeof spec.genome === "string" ? unpackGenome(spec.genome) : null; } catch { g = null; }
  if (g && g.every(Number.isFinite) && g.length === LAYOUT_V3.GENOME_LEN && trainV4(st)) g = mapV3toV4(g);
  if (!g || !isKnownGenomeLen(g.length) || !g.every(Number.isFinite)) return null;
  return packGenome(g);
}
function seedCounterArchive(st) {
  const cl = counterLeague(st);
  if (!cl) return [];
  const added = [];
  for (const region of cl.regions) {
    for (const e of (st.regionExploiters || {})[region] || []) {
      if (addCounter(st, region, { id: e.id, src: "exp", gen: e.gen, genome: e.genome })) added.push(e.id);
    }
  }
  const dir = INJECT_DIR + "consumed/";
  if (existsSync(dir)) {
    for (const f of readdirSync(dir).sort()) {
      const m = /^xl-(points|perfect)-r(\d+)\.json$/.exec(f);
      if (!m || !cl.regions.includes(m[1])) continue;
      try {
        const spec = JSON.parse(readFileSync(dir + f, "utf8"));
        const genome = counterGenomeFromSpec(st, spec);
        const inj = (st.injections || []).find((x) => x.file === f);
        if (genome && addCounter(st, m[1], { id: f.replace(/\.json$/, ""), src: "xit", round: Number(m[2]), gen: inj ? inj.gen : st.gen, genome })) added.push(f);
      } catch { /* unreadable: skip */ }
    }
  }
  return added;
}
function applyCounterLeague(st) {
  if (!flag("--counter-league") && !counterLeague(st)) return;
  st.config = st.config || {};
  const at = new Date().toLocaleString("en-US", { timeZone: "America/Los_Angeles" }) + " PT";
  if (!st.config.counterLeague) {
    const lastV = (st.validations || []).at(-1);
    const baseline = {};
    if (lastV) for (const region of COUNTER_LEAGUE_DEFAULT.regions) baseline[region] = top3Val(lastV.rows, region);
    st.config.counterLeague = { ...COUNTER_LEAGUE_DEFAULT, setAt: { gen: st.gen ?? 0, at }, valBaseline: baseline, guardStrikes: 0 };
    progress(`counter league on at gen ${st.gen}: ${JSON.stringify(COUNTER_LEAGUE_DEFAULT)} val baseline ${JSON.stringify(baseline)} (persisted; --resume keeps it)`);
  } else if (st.config.counterLeague.version !== COUNTER_LEAGUE_DEFAULT.version) {
    const old = st.config.counterLeague;
    st.config.counterLeague = { ...old, ...COUNTER_LEAGUE_DEFAULT, share: old.share, setAt: old.setAt, valBaseline: old.valBaseline, upgradedAt: { gen: st.gen, at } };
    progress(`counter league upgraded to v${COUNTER_LEAGUE_DEFAULT.version} at gen ${st.gen}`);
  }
  const added = seedCounterArchive(st);
  const sizes = Object.entries(st.counterArchive || {}).map(([r, a]) => `${r} ${a.length}`).join(", ");
  const activeSz = Object.entries(st.counterActive || {}).map(([r, a]) => `${r} ${(a || []).length}`).join(", ");
  progress(`counter league archive: ${sizes}${activeSz ? `; active ${activeSz}` : ""}${added.length ? ` (added ${added.join(" ")})` : ""}; share ${st.config.counterLeague.share}`);
}
function top3Val(rows, region) {
  const xs = rows.filter((r) => r.region === region && r.n).map((r) => r.overall).sort((a, b) => b - a).slice(0, 3);
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
}
function counterLeagueGuard(st, vrows) {
  const cl = counterLeague(st);
  if (!cl || !cl.valBaseline) return "";
  const drops = [];
  for (const region of cl.regions) {
    const b = cl.valBaseline[region], v = top3Val(vrows, region);
    try { appendFileSync(COUNTER_HOLDS_LOG(), JSON.stringify({ type: "val", gen: st.gen, region, top3: v, baseline: b }) + "\n"); } catch { /* ignore */ }
    if (b != null && v != null && v < b - cl.guardDrop) drops.push(`${region} ${fmt(v)} < ${fmt(b)}-${cl.guardDrop}`);
  }
  cl.guardStrikes = drops.length ? (cl.guardStrikes || 0) + 1 : 0;
  if (cl.guardStrikes >= 2 && cl.share > cl.guardMinShare) {
    const was = cl.share;
    cl.share = Math.max(cl.guardMinShare, Math.round(cl.share * 50) / 100);
    cl.guardStrikes = 0;
    progress(`counter league guard: normal val dropped on 2 validations (${drops.join("; ")}); share ${was} -> ${cl.share}`);
    return ` | counter-guard share ${was}->${cl.share}`;
  }
  return drops.length ? ` | counter-guard strike ${cl.guardStrikes}` : "";
}
function pickCounter(st, region, rng) {
  const cl = counterLeague(st);
  const p = pickFromPools(st, region, rng, cl);
  if (!p || !p.entry || !p.entry.genome) return null;
  if (p.kind === "active" || p.kind === "newest") CL_PICKS.newest += 1;
  return netDesc(p.entry.genome);
}
/** Every gen: the 6 island champions vs every archived counter (held fixed deals per gen, both seats, no PG). */
async function counterLeagueMeasure(pool, st) {
  const cl = counterLeague(st);
  const out = [];
  for (const region of trainRegions(st).filter((r) => cl.regions.includes(r))) {
    const arc = allCounters(st, region);
    if (!arc.length) continue;
    const champs = ISLANDS.map((island) => ({ island, ind: islandChampionInd(st, region, island) })).filter((c) => c.ind);
    const base = (9_700_000 + st.gen * 1000 + seedish(region)) >>> 0;
    const tasks = [], own = [];
    arc.forEach((e, ei) => champs.forEach((c, ci) => {
      const opponents = [];
      for (let k = 0; k < cl.measureDeals; k++) for (const sf of [0, 1]) opponents.push({ desc: netDesc(e.genome), seeds: [base + k], startingFirst: sf });
      tasks.push({ op: "eval", genome: packGenome(c.ind.genome), region, opponents, pg: false });
      own.push([ei, ci]);
    }));
    const res = await pool.run(tasks);
    const per = arc.map(() => ({ n: 0, wins: 0, losses: 0 }));
    const perChamp = champs.map(() => ({ n: 0, wins: 0 }));
    res.forEach((r, i) => {
      const [ei, ci] = own[i];
      per[ei].n += r.n || 0; per[ei].wins += r.wins || 0; per[ei].losses += r.losses || 0;
      perChamp[ci].n += r.n || 0; perChamp[ci].wins += r.wins || 0;
    });
    const newestOf = {};
    arc.forEach((e, ei) => {
      const h = per[ei].n ? per[ei].wins / per[ei].n : null;
      if (h != null) { e.hold = e.hold == null ? h : (1 - cl.emaAlpha) * e.hold + cl.emaAlpha * h; e.n = (e.n || 0) + per[ei].n; }
      e.last = h;
      if (!newestOf[e.src] || (e.gen ?? 0) >= (newestOf[e.src].gen ?? 0)) newestOf[e.src] = e;
    });
    const newestIds = new Set(Object.values(newestOf).map((e) => e.id));
    const sum = (xs) => xs.reduce((a, b) => ({ n: a.n + b.n, wins: a.wins + b.wins }), { n: 0, wins: 0 });
    const nw = sum(per.filter((_, i) => newestIds.has(arc[i].id)));
    const old = sum(per.filter((_, i) => !newestIds.has(arc[i].id)));
    const row = {
      type: "holds", gen: st.gen, region, share: cl.share,
      newest: nw.n ? nw.wins / nw.n : null, newestN: nw.n, newestIds: [...newestIds],
      archive: old.n ? old.wins / old.n : null, archiveN: old.n,
      all: sum(per).n ? sum(per).wins / sum(per).n : null,
      perCounter: Object.fromEntries(arc.map((e, i) => [e.id, { hold: per[i].n ? per[i].wins / per[i].n : null, ema: e.hold, n: per[i].n, losses: per[i].losses, gen: e.gen, src: e.src }])),
      perChamp: Object.fromEntries(champs.map((c, i) => [c.ind.id, perChamp[i].n ? perChamp[i].wins / perChamp[i].n : null])),
    };
    const perForRetire = arc.map((e, i) => ({ id: e.id, wins: per[i].wins, n: per[i].n, hold: per[i].n ? per[i].wins / per[i].n : null }));
    const retired = retireBeaten(st, region, perForRetire, { ciLow: cl.retireCiLow ?? RETIRE.ciLow, gens: cl.retireGens ?? RETIRE.gens }, st.gen);
    if (retired.length) row.retired = retired;
    try { appendFileSync(COUNTER_HOLDS_LOG(), JSON.stringify(row) + "\n"); } catch { /* ignore */ }
    out.push(row);
  }
  return out;
}

const GROWTH_REQ_FILE = `${LOGS}ga2-growth.json`;
const GROWTH_STATUS_FILE = () => `${LOGS}ga2-growth-status${tag}.json`;
/** Adaptive growth at a gen boundary (live root only; request file logs/ga2-growth.json, absent = off). */
async function liveGrowth(st, genOverride = null, pool = null) {
  if (tag) return;
  const gen = genOverride ?? st.gen;
  let req = null;
  try { req = JSON.parse(readFileSync(GROWTH_REQ_FILE, "utf8")); } catch { return; }
  const cl = counterLeague(st);
  const regions = (cl ? cl.regions : ["points", "perfect"]).filter((r) => trainRegions(st).includes(r));
  const rows = readJsonl(COUNTER_HOLDS_LOG());
  const lastPromo = (region) => Math.max(-1, ...ISLANDS.map((i) => (st.lineageAdapt[lineageKey(region, i)] || {}).lastPromoGen ?? -1)) || null;
  const events = growthStep(st, rows, req, { regions, islands: ISLANDS, gen, lastPromoGen: lastPromo });
  for (const e of events) {
    progress(`GROWTH ${e.action} ${e.region} at gen ${e.gen}: v${e.from} -> v${e.to}${e.why ? " | " + e.why : ""}${e.diff != null ? ` | big ${(e.big.hold * 100).toFixed(1)}% vs small ${(e.small.hold * 100).toFixed(1)}%` : ""}`);
  }
  if (pool && req.warmStart !== false) {
    for (const e of events.filter((x) => x.action === "grow")) {
      try { await warmStart(pool, st, e.region, e.from, e.to, req, e.gen); } catch (err) { progress(`WARMSTART ${e.region} failed (ignored, zero-init champions kept): ${err && err.message ? err.message : err}`); }
    }
  }
  if (events.length) st.config.growth.heldCache = {};
  if (pool && req.warmStart !== false && req.miniGen !== false) {
    const grewNow = new Set(events.map((x) => x.region));
    for (const region of regions) {
      const pr = growthRegion(st, region, ISLANDS).probation;
      if (!pr || grewNow.has(region)) continue;
      try { await warmStart(pool, st, region, pr.from, pr.to, req, gen, true); } catch (err) { progress(`MINIGEN ${region} failed (ignored, nothing changed): ${err && err.message ? err.message : err}`); }
    }
  }
  const c = st.config.oppInfer;
  if (c && c.baselineSec) { // slow-gen strike baseline scales with the net size (cost ~ H^2)
    c.baselineSec0 = c.baselineSec0 || c.baselineSec;
    const nb = Math.round(c.baselineSec0 * costFactor(st, regions));
    if (nb !== c.baselineSec) { progress(`oppinfer slow-gen baseline ${c.baselineSec}s -> ${nb}s (net size cost x${(nb / c.baselineSec0).toFixed(2)})`); c.baselineSec = nb; }
  }
  try {
    writeFileSync(GROWTH_STATUS_FILE(), JSON.stringify({ gen: st.gen, regions: Object.fromEntries(regions.map((r) => [r, growthRegion(st, r, ISLANDS)])), history: st.config.growth.history.slice(-40), miniGens: (st.config.growth.mini || []).slice(-20), request: req }, null, 1));
  } catch { /* status only */ }
}

/**
 * Warm start right after a zero-init grow (training-only, fitness = match wins). Old weights stay frozen; only the
 * NEW units of each island champion are perturbed. Hill-climb vs the counters that beat the champs most + the handmade
 * mix (fresh seeds every round). A result is only kept per island if it beats the zero-init champion on HELD-OUT
 * counters (fixed old sample + hardest counters, other seeds) and the handmade-val guard D does not block it.
 */
// Per boundary only `islandsPerGen` of the 6 islands get a mini-gen (rotating), so the extra time stays ~<=20% of a gen; every island is served every 6/islandsPerGen gens.
const MINI = { rounds: 1, cands: 3, hardK: 5, hardDeals: 2, handSeeds: 1, sigmas: [0.04], frac: 0.03, heldOldDeals: 2, valScale: 1, heldHard: false, maxMinutes: 2, islandsPerGen: 2 };
async function warmStart(pool, st, region, fromV, toV, req, gen, mini = false) {
  const W = { ...WARM, ...(mini ? MINI : {}), ...((req && typeof req.warmStart === "object" && req.warmStart) || {}), ...(mini && req && typeof req.miniGen === "object" && req.miniGen ? req.miniGen : {}) };
  const gstate = st.config.growth;
  gstate.heldCache = gstate.heldCache || {};
  const t0 = Date.now();
  const cl = counterLeague(st);
  const all = allCounters(st, region).filter((e) => e && e.genome);
  if (all.length < 3) { progress(`WARMSTART ${region}: fewer than 3 counters, skipped`); return null; }
  const idx = newUnitIndices(fromV, toV);
  const rows = readJsonl(COUNTER_HOLDS_LOG()).filter((r) => r.type === "holds" && r.region === region).slice(-3);
  const hb = new Map();
  for (const r of rows) for (const [id, c] of Object.entries(r.perCounter || {})) if (c.hold != null) { const a = hb.get(id) || []; a.push(c.hold); hb.set(id, a); }
  const ranked = all.filter((e) => hb.has(e.id)).map((e) => ({ e, h: hb.get(e.id).reduce((a, b) => a + b, 0) / hb.get(e.id).length })).sort((a, b) => a.h - b.h).slice(0, W.hardK).map((x) => x.e);
  const hard = ranked.length ? ranked : all.slice(-W.hardK);
  const oldIds = ensureOldSample(cl, st, region, allCounters);
  const byId = new Map(all.map((e) => [e.id, e]));
  const oldC = oldIds.map((id) => byId.get(id)).filter(Boolean);
  const mkHard = (cs, deals, base) => { const o = []; for (const e of cs) for (let k = 0; k < deals; k++) for (const sf of [0, 1]) o.push({ desc: netDesc(e.genome), seeds: [base + k], startingFirst: sf }); return o; };
  const mkHand = (per, base) => { const o = []; let b = base; for (const name of Object.keys(CFG.valSeeds)) { for (let i = 0; i < per; i++) for (const sf of [0, 1]) o.push({ desc: { kind: name }, seeds: [b + i], startingFirst: sf }); b += 1000; } return o; };
  const run = async (jobs) => { // jobs: [{key, genome, opps}] -> Map(key -> {n,wins})
    const tasks = [], owner = [];
    for (const j of jobs) for (const part of chunkOpponents(j.opps, CFG.validateChunk)) { tasks.push({ op: "eval", genome: packGenome(j.genome), region, opponents: part, pg: false }); owner.push(j.key); }
    const res = tasks.length ? await pool.run(tasks) : [];
    const parts = new Map();
    res.forEach((r, i) => { if (!parts.has(owner[i])) parts.set(owner[i], []); parts.get(owner[i]).push(r); });
    const out = new Map();
    for (const j of jobs) { const m = mergeEvalResults(parts.get(j.key) || []); out.set(j.key, m && m.n ? { n: m.n, wins: m.wins } : { n: 0, wins: 0 }); }
    return out;
  };
  const rate = (x) => (x && x.n ? x.wins / x.n : 0);
  const orig = {}, cur = {};
  const rot = (() => { if (!mini || !W.islandsPerGen || W.islandsPerGen >= ISLANDS.length) return ISLANDS; const k = W.islandsPerGen, start = ((Number(gen) || 0) * k) % ISLANDS.length; return Array.from({ length: k }, (_, j) => ISLANDS[(start + j) % ISLANDS.length]); })();
  for (const island of rot) { const ch = st.regions[region].islands[island].champion; if (ch && ch.genome) { orig[island] = unpackGenome(ch.genome); cur[island] = orig[island]; } }
  const islands = Object.keys(orig);
  const rng = makeRng(seedish(`warm${region}`) + gen);
  const trace = [];
  for (let r = 0; r < W.rounds; r++) {
    if ((Date.now() - t0) / 60000 > W.maxMinutes) { progress(`WARMSTART ${region}: time budget reached after ${r} rounds`); break; }
    const base = 7_100_000 + r * 100 + seedish(region) % 50;
    const opps = [...mkHard(hard, W.hardDeals, base), ...mkHand(W.handSeeds, base + 50_000)];
    const jobs = [], candOf = {};
    for (const island of islands) {
      candOf[island] = [cur[island]];
      for (let k = 0; k < W.cands; k++) candOf[island].push(perturbNew(cur[island], idx, W.sigmas[Math.min(r, W.sigmas.length - 1)], W.frac, rng));
      candOf[island].forEach((g, k) => jobs.push({ key: `${island}:${k}`, genome: g, opps }));
    }
    const res = await run(jobs);
    let acc = 0, gain = 0;
    for (const island of islands) {
      const sc = candOf[island].map((_, k) => rate(res.get(`${island}:${k}`)));
      let bi = 0; for (let k = 1; k < sc.length; k++) if (sc[k] > sc[bi]) bi = k;
      if (bi > 0 && sc[bi] > sc[0]) { cur[island] = candOf[island][bi]; acc += 1; gain += sc[bi] - sc[0]; }
    }
    trace.push({ round: r, accepted: acc, meanGainPp: islands.length ? Math.round((gain / islands.length) * 1000) / 10 : 0 });
    progress(`WARMSTART ${region} round ${r + 1}/${W.rounds}: ${acc}/${islands.length} islands improved on train seeds (mean ${trace[trace.length - 1].meanGainPp}pp) ${Math.round((Date.now() - t0) / 1000)}s`);
  }
  // Held-out check: only islands that changed.
  const changed = islands.filter((i) => cur[i] !== orig[i]);
  const heldOpps = { old: mkHard(oldC, W.heldOldDeals, 7_900_000 + seedish(region) % 50), hard: W.heldHard === false ? [] : mkHard(hard, W.heldOldDeals, 7_950_000 + seedish(region) % 50) };
  const valOpps = (() => { const o = []; let b = 7_700_000 + seedish(region) % 50; for (const [name, n] of Object.entries(CFG.valSeeds)) { for (let i = 0; i < n * W.valScale; i++) for (const sf of [0, 1]) o.push({ desc: { kind: name }, seeds: [b + i], startingFirst: sf }); b += 1000; } return o; })();
  const sigOf = (island) => `${st.regions[region].islands[island].champion.id}|${W.heldOldDeals}|${W.valScale}|${W.heldHard === false ? 0 : 1}|${sampleKey(oldIds)}`;
  if (!mini) gstate.heldCache = {};
  const jobs = [], cachedB = {};
  for (const i of changed) {
    const c = mini ? gstate.heldCache[`${region}/${i}`] : null;
    const useCache = c && c.sig === sigOf(i);
    const sides = useCache ? [["a", cur[i]]] : [["b", orig[i]], ["a", cur[i]]];
    if (useCache) cachedB[i] = c;
    for (const [tagw, g] of sides) { jobs.push({ key: `${i}:${tagw}:old`, genome: g, opps: heldOpps.old }); if (heldOpps.hard.length) jobs.push({ key: `${i}:${tagw}:hard`, genome: g, opps: heldOpps.hard }); jobs.push({ key: `${i}:${tagw}:val`, genome: g, opps: valOpps }); }
  }
  const hr = jobs.length ? await run(jobs) : new Map();
  const Z = { n: 0, wins: 0 };
  const getR = (i, side, k) => (side === "b" && cachedB[i] ? cachedB[i][k] : hr.get(`${i}:${side}:${k}`)) || Z;
  const sum = (a, b) => ({ n: a.n + b.n, wins: a.wins + b.wins });
  const report = { islands: {}, before: { n: 0, wins: 0 }, after: { n: 0, wins: 0 }, beforeVal: { n: 0, wins: 0 }, afterVal: { n: 0, wins: 0 } };
  for (const island of islands) {
    const isle = st.regions[region].islands[island];
    if (!changed.includes(island)) { report.islands[island] = { kept: "zero-init", why: "no train-seed improvement" }; continue; }
    const bc = sum(getR(island, "b", "old"), getR(island, "b", "hard")), ac = sum(getR(island, "a", "old"), getR(island, "a", "hard"));
    const bv = getR(island, "b", "val"), av = getR(island, "a", "val");
    const gv = guardVerdict({ val: av }, { val: bv });
    // Mini/warm held-out val uses a smaller sample than promo-guard D, so the CI can fail open on a real drop (gen 440 perfect: 64.2% -> 59.7% was kept). Also require the raw val drop not exceed valMargin.
    const valDropOk = !(bv && bv.n && av && av.n) || (rate(av) - rate(bv) >= -((PROMO_GUARD && PROMO_GUARD.valMargin) || 0.02));
    const ok = rate(ac) >= rate(bc) && !gv.blocked && valDropOk;
    report.islands[island] = { kept: ok ? "warm" : "zero-init", counters: [Math.round(rate(bc) * 1000) / 10, Math.round(rate(ac) * 1000) / 10], val: [Math.round(rate(bv) * 1000) / 10, Math.round(rate(av) * 1000) / 10], blocked: gv.blocked ? gv.reasons : undefined };
    report.before = sum(report.before, bc); report.beforeVal = sum(report.beforeVal, bv);
    if (ok) {
      report.after = sum(report.after, ac); report.afterVal = sum(report.afterVal, av);
      const gs = packGenome(cur[island]);
      const member = isle.pop.find((x) => x.id === isle.champion.id);
      if (member) member.genome = unpackGenome(gs);
      isle.champion.genome = gs;
      if (st.promoGuardCache) delete st.promoGuardCache[`${region}/${island}`];
      if (mini) gstate.heldCache[`${region}/${island}`] = { sig: sigOf(island), old: getR(island, "a", "old"), hard: getR(island, "a", "hard"), val: av };
    } else {
      report.after = sum(report.after, bc); report.afterVal = sum(report.afterVal, bv);
      if (mini) gstate.heldCache[`${region}/${island}`] = { sig: sigOf(island), old: getR(island, "b", "old"), hard: getR(island, "b", "hard"), val: bv };
    }
  }
  const kept = Object.values(report.islands).filter((x) => x.kept === "warm").length;
  const ev = { gen, region, action: "warmstart", from: fromV, to: toV, kept, of: islands.length, rounds: trace.length, trace,
    heldoutCounters: [Math.round(rate(report.before) * 1000) / 10, Math.round(rate(report.after) * 1000) / 10], heldoutVal: [Math.round(rate(report.beforeVal) * 1000) / 10, Math.round(rate(report.afterVal) * 1000) / 10], islands: report.islands, seconds: Math.round((Date.now() - t0) / 1000) };
  if (mini) { gstate.mini = (gstate.mini || []).concat([{ ...ev, action: "minigen", islands: undefined, trace: undefined }]).slice(-60); } else st.config.growth.history.push(ev);
  if (mini) { if (!changed.length) { progress(`MINIGEN ${region} gen ${gen}: no candidate beat the current champions on train seeds (${trace.length} round, ${ev.seconds}s)`); return ev; } progress(`MINIGEN ${region} gen ${gen}: ${kept}/${islands.length} islands improved+kept (train-seed rounds ${trace.length}); held-out counters ${ev.heldoutCounters[0]}% -> ${ev.heldoutCounters[1]}%, handmade val ${ev.heldoutVal[0]}% -> ${ev.heldoutVal[1]}% | ${ev.seconds}s`); return ev; }
  progress(`WARMSTART ${region} done: ${kept}/${islands.length} islands kept warm; held-out counters ${ev.heldoutCounters[0]}% -> ${ev.heldoutCounters[1]}% (changed islands), handmade val ${ev.heldoutVal[0]}% -> ${ev.heldoutVal[1]}% | ${ev.seconds}s`);
  return ev;
}

function pickOpp(st, region, island, rng) {
  // Counter league: a fixed share of training games goes to the counter archive first
  // (newest counters + PFSP over every old counter); the rest uses the unchanged normal mix.
  const cl = counterLeague(st);
  if (cl && (cl.regions || []).includes(region)) {
    CL_PICKS.total += 1;
    if (rng() < cl.share) {
      const d = pickCounter(st, region, rng);
      if (d) { CL_PICKS.counter += 1; return d; }
    }
  }
  const u = rng();
  const pop = st.regions[region].islands[island].pop;
  const mix = (st.config && st.config.oppMix) || DEFAULT_TRAIN_BOOST.oppMix;
  const t = oppMixThresholds(mix);
  const elites = elitesOf(st, region, 3);
  // Mix shares are documented in st.config.oppMix. Train v4 adds a handmade
  // band (v1/slow/rusher/bluffer). Empty bands fall through to the next one.
  if (t.handmade && u < t.handmade) {
    // BAY-28: half of the handmade band becomes a liar copy of a same-region elite
    // (champion weights, lie gene at max). Extra rng draw only when the feature is on.
    if (oppInferOn(st) && elites.length && rng() < (st.config.oppInfer.liarShare ?? 0.5)) {
      const eg = elites[Math.floor(rng() * elites.length)].ind.genome;
      return netDesc(withGenes(eg, (st.config.oppInfer.version || 1) >= 3 && rng() < 0.5 ? LIAR_HEAVY : LIAR_OPP));
    }
    return { kind: HANDMADE_KINDS[Math.floor(rng() * HANDMADE_KINDS.length)] };
  }
  if (t.pastChamp && u < t.pastChamp) {
    // Same liar-copy rate as the old handmade band (half of the band) so opponent-model training does not disappear.
    if (oppInferOn(st) && elites.length && rng() < (st.config.oppInfer.liarShare ?? 0.5)) {
      const eg = elites[Math.floor(rng() * elites.length)].ind.genome;
      return netDesc(withGenes(eg, (st.config.oppInfer.version || 1) >= 3 && rng() < 0.5 ? LIAR_HEAVY : LIAR_OPP));
    }
    const d = pickPastChamp(st, region, rng);
    if (d) return d;
  }
  if (u < t.clone && st.cloneOpps && st.cloneOpps.length) return netDesc(st.cloneOpps[Math.floor(rng() * st.cloneOpps.length)].genome);
  if (u < t.islandmate && pop.length) return netDesc(pop[Math.floor(rng() * pop.length)].genome);
  if (u < t.elite && elites.length) return netDesc(elites[Math.floor(rng() * elites.length)].ind.genome);
  const v3 = trainV3(st);
  if (v3.regionPureOpps) {
    // Train v3: opponents come from the same rule set. The shared HOF holds bots from all
    // regions, and the Nash mix / exploiters are winloss-trained, so off-region they are
    // replaced with same-region HOF and heuristic clones.
    const hof = st.sharedHof.filter((h) => h.region === region);
    if (u < t.hof && hof.length) return netDesc(hof[Math.floor(rng() * hof.length)].genome);
    if (region === REGION.WINLOSS) {
      if (st.nashMix) return st.nashMix;
      if (st.poolExploiters.length) return netDesc(st.poolExploiters[Math.floor(rng() * st.poolExploiters.length)].genome);
    } else {
      const ex = (st.regionExploiters && st.regionExploiters[region]) || [];
      if (ex.length && rng() < 0.5) return netDesc(ex[Math.floor(rng() * ex.length)].genome);
      if (st.cloneOpps && st.cloneOpps.length) return netDesc(st.cloneOpps[Math.floor(rng() * st.cloneOpps.length)].genome);
    }
    if (elites.length) return netDesc(elites[Math.floor(rng() * elites.length)].ind.genome);
    return netDesc(pop[0].genome);
  }
  if (u < t.hof && st.sharedHof.length) return netDesc(st.sharedHof[Math.floor(rng() * st.sharedHof.length)].genome);
  if (st.nashMix) return st.nashMix;
  if (st.poolExploiters.length) return netDesc(st.poolExploiters[Math.floor(rng() * st.poolExploiters.length)].genome);
  if (elites.length) return netDesc(elites[Math.floor(rng() * elites.length)].ind.genome);
  return netDesc(pop[0].genome);
}

async function evalGeneration(pool, st, rng) {
  const gen = st.gen;
  const cfg = (region) => regionConfig(region);
  const tasks = [];
  const owners = [];
  const v3 = trainV3(st);
  const shared = new Map(); // Train v3 common random numbers: one opponent+deal list per island per gen
  for (const { region, island, ind } of allBots(st, trainRegions(st))) {
    const c = cfg(region);
    const n = trainingSeriesCount(region, st.config, c);
    let opponents = [];
    const base = v3.crn
      ? (2_000_000 + gen * 10_000 + seedish(`${region}/${island}`)) >>> 0
      : (2_000_000 + gen * 10_000 + seedish(ind.id)) >>> 0;
    const key = `${region}/${island}`;
    if (v3.crn && shared.has(key)) opponents = shared.get(key);
    else {
      for (let i = 0; i < n; i++) {
        opponents.push({ desc: pickOpp(st, region, island, rng), seeds: [v3.crn ? base + Math.floor(i / 2) : base + i], startingFirst: i % 2 });
      }
      if (v3.crn) shared.set(key, opponents);
    }
    tasks.push({ op: "eval", genome: packGenome(ind.genome), region, opponents, pg: true, pgSeed: v3.crn ? (base ^ seedish(ind.id)) >>> 0 : base,
      pgMode: v3.pgFix ? "v3" : undefined, pgCredit: v3.pgCredit === "match" ? "series" : undefined, bothZeroPenalty: regionPenalty(st, region) });
    owners.push({ region, island, ind });
  }
  const res = await pool.run(tasks);
  res.forEach((r, i) => {
    const { region, ind } = owners[i];
    const fit = trainingFitness(r, { bothZeroPenalty: regionPenalty(st, region) });
    ind.evals.push(fit);
    ind.last = r;
    if (r.newGenome) ind.genome = unpackGenome(r.newGenome);
    if (r && r.vsArchive) recordPastChampResults(st, region, r.vsArchive);
  });
}

function seedish(id) {
  let h = 0;
  for (let i = 0; i < id.length; i++) h = (Math.imul(h, 31) + id.charCodeAt(i)) >>> 0;
  return h;
}

async function validate(pool, st) {
  const tasks = [], owners = [], taskOwner = [];
  const styles = Object.entries(CFG.valSeeds);
  let base = 8_000_000;
  for (const region of trainRegions(st)) for (const island of ISLANDS) {
    const best = islandChampionInd(st, region, island)
      || st.regions[region].islands[island].pop.slice().sort((a, b) => runningFit(b) - runningFit(a))[0];
    const opponents = [];
    for (const [name, n] of styles) {
      opponents.push({ desc: { kind: name }, seeds: seedsFrom(base, n * 2).map((s, i) => s), startingFirst: 0 });
      // explicit both seats: n deals, startingFirst 0 then we'll add another block
      base += 200;
    }
    // redo with startingFirst 1 using same counts — simpler: seeds already 2n with startingFirst i%2 in eval style
    const opps = [];
    base = 8_000_000 + seedish(best.id);
    for (const [name, n] of styles) {
      for (let i = 0; i < n; i++) {
        opps.push({ desc: { kind: name }, seeds: [base + i], startingFirst: 0 });
        opps.push({ desc: { kind: name }, seeds: [base + i], startingFirst: 1 });
      }
      base += 500;
    }
    const oi = owners.push({ region, island, ind: best }) - 1;
    for (const part of chunkOpponents(opps, CFG.validateChunk)) {
      tasks.push({ op: "eval", genome: packGenome(best.genome), region, opponents: part, pg: false });
      taskOwner.push(oi);
    }
  }
  // Chunked (≤ validateChunk series per task) so 18 islands balance across workers, with a
  // deadline so a slow box cannot hold validation for hours. Same seeds/opponents as before;
  // chunks that miss the deadline are dropped and each row records the n actually played.
  const deadlineMs = Number(process.env.GA2_VALIDATE_DEADLINE_S || CFG.validateDeadlineS) * 1000;
  const { settled, missed, failed } = await runWithDeadline(pool, tasks, deadlineMs);
  if (missed || failed) progress(`validate: ${missed} missed the ${deadlineMs / 1000}s deadline, ${failed} failed, of ${tasks.length} chunks; rows use the series that finished`);
  const res = owners.map((_, oi) => mergeEvalResults(settled.filter((r, ti) => taskOwner[ti] === oi)) || { n: 0, wins: 0, bothZero: 0, seat: { first: { n: 0, wins: 0 }, second: { n: 0, wins: 0 } } });
  const rows = res.map((r, i) => {
    const o = owners[i];
    return {
      region: o.region,
      island: o.island,
      id: o.ind.id,
      overall: r.n ? r.wins / r.n : 0, // official metric: single-game / match win rate
      n: r.n,
      wins: r.wins,
      bothZero: r.bothZero || 0,
      bothZeroRate: r.n ? (r.bothZero || 0) / r.n : 0,
      asFirst: r.seat.first.n ? r.seat.first.wins / r.seat.first.n : 0,
      asSecond: r.seat.second.n ? r.seat.second.wins / r.seat.second.n : 0,
      last: r,
    };
  });
  // HOF update
  for (const row of rows) {
    const ind = owners.find((o) => o.ind.id === row.id).ind;
    const entry = { id: ind.id, region: row.region, island: row.island, gen: st.gen, genome: packGenome(ind.genome), score: row.overall, ancestry: ind.ancestry };
    st.regions[row.region].islands[row.island].hof.push(entry);
    const hof = st.regions[row.region].islands[row.island].hof;
    if (hof.length > 8) hof.splice(0, hof.length - 8);
    if (!st.sharedHof.some((h) => h.id === entry.id)) st.sharedHof.push(entry);
  }
  if (st.sharedHof.length > 48) st.sharedHof.splice(0, st.sharedHof.length - 48);
  const v = { gen: st.gen, rows };
  st.validations.push(v);
  return v;
}

function migrate(st) {
  // Same-region: each island's best replaces the worst of every other island if not already present.
  for (const region of trainRegions(st)) {
    const bests = ISLANDS.map((island) => {
      const pop = st.regions[region].islands[island].pop;
      const best = islandChampionInd(st, region, island) || pop.slice().sort((a, b) => runningFit(b) - runningFit(a))[0];
      return { island, best };
    });
    for (const { island, best } of bests) {
      for (const dest of ISLANDS) {
        if (dest === island) continue;
        const pop = st.regions[region].islands[dest].pop;
        const worstI = pop.reduce((wi, p, i) => (runningFit(p) < runningFit(pop[wi]) ? i : wi), 0);
        if (runningFit(best) > runningFit(pop[worstI])) {
          pop[worstI] = {
            id: `${best.id}->${dest}-${st.nextId++}`,
            genome: copyGenome(best.genome),
            evals: [],
            age: 0,
            origin: best.origin,
            ancestry: `${best.ancestry}>${dest}`,
          };
        }
      }
    }
  }
  // Cross-region: each region's overall top 3 go into the other regions' champs island (replace worst).
  // Train v3 ("stop mixing them"): no cross-region migration.
  if (trainV3(st).noCrossRegionMigration) { st.lastMigration = ["same-region only (train v3)"]; return st.lastMigration; }
  const regionChamps = REGIONS.map((region) => ({
    region,
    top: elitesOf(st, region, 1).sort((a, b) => runningFit(b.ind) - runningFit(a.ind)).slice(0, 3),
  }));
  const notes = [];
  for (const { region, top } of regionChamps) {
    for (const dest of REGIONS) {
      if (dest === region) continue;
      const pop = st.regions[dest].islands.champs.pop;
      for (const t of top) {
        const worstI = pop.reduce((wi, p, i) => (runningFit(p) < runningFit(pop[wi]) ? i : wi), 0);
        pop[worstI] = {
          id: `${t.ind.id}->${dest}-ch-${st.nextId++}`,
          genome: copyGenome(t.ind.genome),
          evals: [],
          age: 0,
          origin: t.ind.origin,
          ancestry: `${t.ind.ancestry}>${dest}`,
        };
        notes.push(`${t.ind.id} (${region}/${t.island}) → ${dest}/champs`);
      }
    }
  }
  st.lastMigration = notes;
  return notes;
}

/**
 * Train v3 optimality signal: per training region, evolve a fresh best-response population
 * (seeded from heuristic clones, same-region HOF and mutated elites) against the region's
 * top-3 island champions under that region's rules, then measure the best exploiter on
 * held-out matches (both seats). Exploitability of a champion = exploiter win rate vs it
 * (0.5 = not exploitable by this search; a 0-0 / house match is a loss for both).
 */
async function exploitabilityCheck(pool, st, rng) {
  const xc = trainV3(st).exploitCheck || {};
  const POPX = xc.pop ?? 12, GENS = xc.gens ?? 6, MPT = xc.matchesPerTarget ?? 16, MEAS = xc.measureSeries ?? 100;
  st.regionExploiters = st.regionExploiters || {};
  st.exploitHistory3 = st.exploitHistory3 || [];
  const out = [];
  for (const region of trainRegions(st)) {
    if (region === REGION.WINLOSS) continue;
    const targets = ISLANDS.map((island) => ({ island, ind: islandChampionInd(st, region, island) }))
      .filter((t) => t.ind)
      .sort((a, b) => selFit(b.ind) - selFit(a.ind))
      .slice(0, 3);
    const seeds = [
      ...(st.cloneOpps || []).map((c) => ({ g: unpackGenome(c.genome), origin: `clone2:${c.name}` })),
      ...st.sharedHof.filter((h) => h.region === region).slice(-4).map((h) => ({ g: unpackGenome(h.genome), origin: `hof:${h.id}` })),
      ...(st.regionExploiters[region] || []).map((e) => ({ g: unpackGenome(e.genome), origin: `exp:${e.id}` })),
    ];
    let exp = [];
    for (let i = 0; i < POPX; i++) {
      const s0 = seeds.length ? seeds[i % seeds.length] : { g: copyGenome(targets[0].ind.genome), origin: "elite" };
      exp.push({ id: `x${region.slice(0, 2)}-${st.nextId++}`, genome: i < seeds.length ? copyGenome(s0.g) : mutate(s0.g, rng, { sigma: 0.15, sigmaFloor: 0.04, sigmaCap: 0.4 }), evals: [], origin: s0.origin });
    }
    for (let g = 0; g < GENS; g++) {
      const base = (9_500_000 + st.gen * 1000 + g * 100 + seedish(region)) >>> 0;
      const opponents = [];
      for (const t of targets) for (let i = 0; i < MPT; i++) opponents.push({ desc: netDesc(t.ind.genome), seeds: [base + opponents.length], startingFirst: i % 2 });
      const tasks = exp.map((ind) => ({ op: "eval", genome: packGenome(ind.genome), region, opponents, pg: true, pgSeed: (base ^ seedish(ind.id)) >>> 0, pgMode: "v3", pgCredit: "series", bothZeroPenalty: 0 }));
      const res = await pool.run(tasks);
      res.forEach((r, i) => { exp[i].evals.push(r.n ? r.wins / r.n : 0); if (r.newGenome) exp[i].genome = unpackGenome(r.newGenome); });
      if (g < GENS - 1) {
        const nx = nextGeneration(exp, rng, { elites: 3, crossover: 0, selection: "rank", parentPool: 6, fit: currentFit, prefix: `x${region.slice(0, 2)}-`, nextId: st.nextId, sigmaFloor: 0.04, sigmaCap: 0.4, lineageSigma: 0.15 });
        exp = nx.pop; st.nextId = nx.nextId;
      }
    }
    const best = exp.slice().sort((a, b) => currentFit(b) - currentFit(a))[0];
    // Held-out measurement (fresh deals), both seats, per target.
    const mbase = (9_900_000 + st.gen * 1000 + seedish(region)) >>> 0;
    const mtasks = [], mown = [];
    targets.forEach((t, ti) => {
      for (let c = 0; c < MEAS; c += 10) {
        const opponents = [];
        for (let i = c; i < Math.min(MEAS, c + 10); i++) opponents.push({ desc: netDesc(t.ind.genome), seeds: [mbase + ti * 10_000 + Math.floor(i / 2)], startingFirst: i % 2 });
        mtasks.push({ op: "eval", genome: packGenome(best.genome), region, opponents, pg: false });
        mown.push(ti);
      }
    });
    const mres = await pool.run(mtasks);
    const per = targets.map((t) => ({ island: t.island, id: t.ind.id, n: 0, wins: 0, losses: 0 }));
    mres.forEach((r, i) => { const p = per[mown[i]]; p.n += r.n || 0; p.wins += r.wins || 0; p.losses += r.losses || 0; });
    for (const p of per) p.rate = p.n ? p.wins / p.n : 0;
    const worst = Math.max(...per.map((p) => p.rate));
    const row = { gen: st.gen, region, exploiter: best.id, origin: best.origin, trainFit: currentFit(best), worst, per };
    st.exploitHistory3.push(row);
    st.regionExploiters[region] = [...(st.regionExploiters[region] || []), { id: best.id, genome: packGenome(best.genome), gen: st.gen, worst }].slice(-(xc.keep ?? 4));
    addCounter(st, region, { id: best.id, src: "exp", gen: st.gen, genome: packGenome(best.genome) });
    progress(`exploitability ${region} gen ${st.gen}: best-response ${best.id} (from ${best.origin}) wins ` + per.map((p) => `${p.island}:${fmt(p.rate)} (${p.wins}-${p.losses} of ${p.n})`).join(", "));
    out.push(row);
  }
  return out;
}

async function exploiterAndNash(pool, st, rng) {
  const targetsByRegion = {};
  for (const region of REGIONS) {
    targetsByRegion[region] = elitesOf(st, region, 1)
      .sort((a, b) => runningFit(b.ind) - runningFit(a.ind))
      .slice(0, 3)
      .map((t) => ({ region, island: t.island, id: t.ind.id, desc: netDesc(t.ind.genome) }));
  }
  const seedKinds = ["v1", "hard", "rusher", "v2", "random"];
  let exp = st.exploiters;
  if (!exp.length) {
    exp = [];
    for (let i = 0; i < CFG.exploitPop; i++) {
      const k = seedKinds[i % seedKinds.length];
      let g = st.clone[k] ? unpackGenome(st.clone[k].genome) : randomGenome(rng, 1);
      if (i >= seedKinds.length) g = mutate(g, rng, { rate: 0.2 });
      exp.push({ id: `exp-${st.nextId++}`, genome: g, evals: [], origin: k });
    }
    // Injected clones join the exploiter population (in addition to, not instead of).
    for (const c of st.cloneOpps || []) exp.push({ id: `exp-c2${c.name}-${st.nextId++}`, genome: unpackGenome(c.genome), evals: [], origin: `clone2:${c.name}` });
  }
  for (let g = 0; g < CFG.exploitGens; g++) {
    const tasks = exp.map((ind, i) => {
      const opponents = [];
      let s = 9_000_000 + st.gen * 1000 + g * 100 + i;
      for (const region of REGIONS) for (const t of targetsByRegion[region]) {
        opponents.push({ desc: t.desc, seeds: [s++], startingFirst: s % 2 });
      }
      return { op: "eval", genome: packGenome(ind.genome), region: REGION.WINLOSS, opponents, pg: true, pgSeed: s, bothZeroPenalty: regionPenalty(st, REGION.WINLOSS) };
    });
    const res = await pool.run(tasks);
    res.forEach((r, i) => {
      exp[i].evals.push(trainingFitness(r, { bothZeroPenalty: regionPenalty(st, REGION.WINLOSS) }));
      if (r.newGenome) exp[i].genome = unpackGenome(r.newGenome);
    });
    if (g < CFG.exploitGens - 1) {
      const nx = nextGeneration(exp, rng, { elites: 3, prefix: "exp-", nextId: st.nextId });
      exp = nx.pop;
      st.nextId = nx.nextId;
    }
  }
  st.exploiters = exp;
  const best = exp.slice().sort((a, b) => runningFit(b) - runningFit(a))[0];
  st.poolExploiters.push({ id: best.id, genome: packGenome(best.genome), gen: st.gen, fit: runningFit(best) });
  if (st.poolExploiters.length > 4) st.poolExploiters.shift();

  // Round-robin of 4 region champions (best overall each).
  const champs = REGIONS.map((region) => {
    const e = elitesOf(st, region, 1).sort((a, b) => runningFit(b.ind) - runningFit(a.ind))[0];
    return { region, island: e.island, id: e.ind.id, genome: e.ind.genome, ancestry: e.ind.ancestry };
  });
  const M = REGIONS.map(() => REGIONS.map(() => 0));
  const pairTasks = [], pairs = [];
  for (let i = 0; i < REGIONS.length; i++) for (let j = i + 1; j < REGIONS.length; j++) {
    const seeds = seedsFrom(7_000_000 + st.gen * 100 + i * 10 + j, 20);
    // 20 deals, both seats via two tasks? pack as eval of i vs j with startingFirst both
    const opps = seeds.flatMap((s) => [
      { desc: netDesc(champs[j].genome), seeds: [s], startingFirst: 0 },
      { desc: netDesc(champs[j].genome), seeds: [s], startingFirst: 1 },
    ]);
    pairTasks.push({ op: "eval", genome: packGenome(champs[i].genome), region: REGION.WINLOSS, opponents: opps, pg: false });
    pairs.push([i, j]);
  }
  const pr = await pool.run(pairTasks);
  pr.forEach((r, t) => {
    const [i, j] = pairs[t];
    const p = r.n ? (r.wins - r.losses) / r.n : 0;
    M[i][j] = p;
    M[j][i] = -p;
  });
  const eq = equilibrium(M);
  st.nashMix = {
    kind: "mix",
    members: champs.map((c) => netDesc(c.genome)),
    weights: eq.mix,
    labels: champs.map((c, i) => `${c.region}/${c.island}:${c.id}`),
    value: eq.value,
    cyclic: hasCycle(M),
    M,
    gen: st.gen,
  };
  st.exploitHistory = st.exploitHistory || [];
  st.exploitHistory.push({ gen: st.gen, best: runningFit(best), nash: eq.mix, labels: st.nashMix.labels, cyclic: st.nashMix.cyclic });
  return st.nashMix;
}

async function progressVsOrigin(pool, st, deals) {
  // Chunked into small worker tasks (≤ CHUNK series) so the 18 islands balance across
  // workers; one 200-series task per island left most workers idle for a long tail.
  const CHUNK_DEALS = 10;
  const tasks = [], owners = [];
  const bots = [];
  for (const region of trainRegions(st)) for (const island of ISLANDS) {
    const best = st.regions[region].islands[island].pop.slice().sort((a, b) => runningFit(b) - runningFit(a))[0];
    const origin = st.frozen[island];
    const base = 6_500_000 + seedish(region + island);
    const bi = bots.push({ region, island, ind: best, origin: island, n: 0, wins: 0, games: 0, cardsCorrect: 0, turns: 0 }) - 1;
    for (let d0 = 0; d0 < deals; d0 += CHUNK_DEALS) {
      const opponents = [];
      for (let i = d0; i < Math.min(deals, d0 + CHUNK_DEALS); i++) {
        opponents.push({ desc: origin, seeds: [base + i], startingFirst: 0 });
        opponents.push({ desc: origin, seeds: [base + i], startingFirst: 1 });
      }
      tasks.push({ op: "eval", genome: packGenome(best.genome), region, opponents, pg: false });
      owners.push(bi);
    }
  }
  // Deadline: a straggling chunk must not stall the whole generation. Chunks that miss it
  // are dropped from the (monitoring-only) report; the worker finishes in the background.
  const deadlineMs = Number(process.env.GA2_PROGRESS_DEADLINE_S || 900) * 1000;
  const { settled, missed: missedRun, failed } = await runWithDeadline(pool, tasks, deadlineMs);
  const missed = missedRun + failed;
  if (missed) progress(`progress report: ${missed}/${tasks.length} chunks missed the ${deadlineMs / 1000}s deadline; reporting the rest`);
  const res = settled;
  res.forEach((r, i) => {
    if (!r) return;
    const b = bots[owners[i]];
    b.n += r.n || 0;
    b.wins += r.wins || 0;
    b.games += r.games || 0;
    b.cardsCorrect += r.cardsCorrect || 0;
    b.turns += r.turns || 0;
  });
  return bots.map((b) => ({
    region: b.region,
    island: b.island,
    origin: b.origin,
    id: b.ind.id,
    n: b.n,
    wins: b.wins,
    cards: b.n ? b.cardsCorrect / Math.max(1, b.games) : 0,
    turns: b.n ? b.turns / Math.max(1, b.games) : 0,
    last: undefined,
  }));
}

function takeoverText(st) {
  const lines = [];
  for (const region of REGIONS) {
    const c = elitesOf(st, region, 1).sort((a, b) => runningFit(b.ind) - runningFit(a.ind))[0];
    lines.push(`${region}: best is ${c.ind.id} from ancestry ${c.ind.ancestry} (now on ${c.island}, fit ${fmt(runningFit(c.ind))})`);
  }
  if (st.lastMigration?.length) lines.push("Latest migrations: " + st.lastMigration.slice(0, 12).join("; ") + (st.lastMigration.length > 12 ? "…" : ""));
  return lines.join("\n");
}

function revealCmp(rows) {
  const pair = (a, b) => {
    const A = rows.filter((r) => r.region === a);
    const B = rows.filter((r) => r.region === b);
    if (!A.length || !B.length) return null;
    const m = (xs) => xs.reduce((s, r) => s + r.overall, 0) / xs.length;
    return `${a} ${fmt(m(A))} vs ${b} ${fmt(m(B))} (mean of island-champion validation).`;
  };
  return "Count-reveal regions (winloss-reveal, points-reveal) have been retired. Live regions are winloss, points, and perfect.";
}

async function writeTenGenReport(pool, st) {
  const lastV = st.validations.at(-1);
  const prog = await progressVsOrigin(pool, st, CFG.progressDeals);
  st.progressLog = st.progressLog || [];
  st.progressLog.push({ gen: st.gen, rows: prog.map((p) => ({ ...p, last: undefined })) });

  const gameStats = [];
  const makeup = [];
  const islandRows = [];
  const rushRows = [];
  const style = [];
  const seatStyle = [];
  const points = [];
  for (const region of trainRegions(st)) for (const island of ISLANDS) {
    const pop = st.regions[region].islands[island].pop;
    const best = pop.slice().sort((a, b) => runningFit(b) - runningFit(a))[0];
    const last = best.last || {};
    const val = lastV?.rows.find((r) => r.region === region && r.island === island);
    const ev = val?.last || last;
    gameStats.push(...(ev.gameStats || []));
    makeup.push(...(ev.makeup || []));
    const seat = ev.seat || { first: { n: 0, wins: 0 }, second: { n: 0, wins: 0 } };
    islandRows.push({
      region, island, id: val?.id || best.id, // label = the bot the numbers belong to (validated champion)
      overall: ev.n ? ev.wins / ev.n : (val ? val.overall : runningFit(best)),
      asFirst: seat.first.n ? seat.first.wins / seat.first.n : val?.asFirst || 0,
      asSecond: seat.second.n ? seat.second.wins / seat.second.n : val?.asSecond || 0,
      n: ev.n || val?.n || 0,
      bothZeroRate: val?.bothZeroRate ?? (ev.n ? (ev.bothZero || 0) / ev.n : 0),
    });
    const tr = ev.trace || {};
    const sm = summarizeTrace(tr, ev.games || ev.n || 1);
    const smF = summarizeTrace(tr.first || {}, ev.games || 1);
    const smS = summarizeTrace(tr.second || {}, ev.games || 1);
    style.push({ region, island, ...sm });
    seatStyle.push({
      region, island,
      first: `${fmt(smF.rush3)} / ${fmt(smF.cardBluff)} / ${smF.potInitsPerGame.toFixed(2)}`,
      second: `${fmt(smS.rush3)} / ${fmt(smS.cardBluff)} / ${smS.potInitsPerGame.toFixed(2)}`,
    });
    rushRows.push({
      region, island, rush3: sm.rush3, rush4: sm.rush4, first3: smF.rush3, second3: smS.rush3,
    });
    if (regionConfig(region).match) {
      points.push({
        region, island,
        gamesPerMatch: ev.n ? ev.games / ev.n : 0,
        houseRate: ev.n ? ev.house / ev.n : 0,
        firstKept: ev.n ? ev.firstKept / ev.n : 0,
        win: ev.n ? ev.wins / ev.n : 0,
      });
    }
  }
  const nash = st.nashMix
    ? `Gen ${st.nashMix.gen} mix (value ${st.nashMix.value?.toFixed(3)}, cycle ${st.nashMix.cyclic ? "yes" : "no"}): ` +
      st.nashMix.labels.map((l, i) => `${l} ${fmt(st.nashMix.weights[i])}`).join(", ")
    : "Not built yet.";
  const md = renderReport(st.gen, {
    islandRows,
    makeup: makeupWins(makeup, gameStats, 0),
    rushRows,
    potFirst: potTable(gameStats, "first"),
    potSecond: potTable(gameStats, "second"),
    zeroFirst: afterZeroFirst(gameStats),
    ties11: ties11(gameStats),
    seatStyle,
    style,
    takeover: takeoverText(st),
    points,
    revealCmp: lastV ? revealCmp(lastV.rows) : "",
    progress: prog,
    nash,
    eloSection: writeEloArtifacts(st),
  });
  const path = `${LOGS}ga2-report-gen${String(st.gen).padStart(2, "0")}${tag}.md`;
  writeFileSync(path, md);
  if (trainV4(st)) {
    const bpath = `${LOGS}ga2-behavior-gen${String(st.gen).padStart(2, "0")}${tag}.md`;
    try {
      writeBehaviorReport(st, { path: bpath, deals: 16, regions: trainRegions(st) });
      progress(`behavior report ${bpath}`);
    } catch (e) {
      progress(`behavior report failed: ${e.message}`);
    }
  }
  return path;
}


function writeEloArtifacts(st, extra = {}) {
  try {
    if (!(st.validations || []).length) return "";
    const built = eloSectionFromValidations(st.validations, { omitTitle: true, updated: formatPtNow() });
    let full = built.fullMarkdown;
    try {
      const site = fitSiteRatings(built.ladders);
      writeEloRatingsModule(site, ROOT + "src/eloRatings.js");
      const siteMd = renderSiteRatingsMarkdown(site).trim() + "\n\n";
      if (extra.humanSection) {
        full = built.fullMarkdown.replace(/\nUpdated: /, "\n" + siteMd + extra.humanSection.trim() + "\n\nUpdated: ");
      } else {
        full = built.fullMarkdown.replace(/\nUpdated: /, "\n" + siteMd + "Updated: ");
      }
    } catch (err) {
      progress(`elo bake skipped: ${err.message || err}`);
    }
    writeFileSync(`${LOGS}ga2-elo${tag}.md`, full);
    return built.markdown;
  } catch (err) {
    progress(`elo rankings skipped: ${err.message || err}`);
    return "";
  }
}

function writeShortSummary(st) {
  const L = [`# GA2 summary`, "", `Generation ${st.gen} / ${st.maxGen}${st.done ? ` — DONE (${st.stopReason})` : " — running"}.`, ""];
  if (st.clone) {
    L.push("## Clone accuracy", "", "| Teacher | Agreement | Samples |", "|---|---|---|");
    for (const [n, c] of Object.entries(st.clone)) L.push(`| ${n} | ${fmt(c.accuracy)} | ${c.samples} |`);
    L.push("");
  }
  const lastV = (st.validations || []).at(-1);
  if (lastV) {
    L.push(`## Latest validation (gen ${lastV.gen})`, "", "| Region | Island | Id | Win rate | As first | As second | N |", "|---|---|---|---|---|---|---|");
    for (const r of lastV.rows.filter((r) => REGIONS.includes(r.region))) L.push(`| ${r.region} | ${r.island} | ${r.id} | ${fmt(r.overall)} | ${fmt(r.asFirst)} | ${fmt(r.asSecond)} | ${r.n} |`);
    L.push("");
    const zRows = lastV.rows.filter((r) => r.region === REGION.WINLOSS);
    if (zRows.length) {
      L.push("## Both-zero rate (winloss)", "");
      L.push("Official validation is still win rate. In training, a both-zero game in a single-game region scores as -1 (strictly below a loss). The same default applies if a single-game reveal region is ever revived. Live regions are winloss, points, and perfect.", "");
      L.push("| Region | Island | Id | Win rate | Both-zero rate | N |", "|---|---|---|---|---|---|");
      for (const r of zRows) L.push(`| ${r.region} | ${r.island} | ${r.id} | ${fmt(r.overall)} | ${fmt(r.bothZeroRate || 0)} | ${r.n} |`);
      L.push("");
    }
  }
  const eloMd = writeEloArtifacts(st);
  if (eloMd) L.push(eloMd.trim(), "");
  if (st.config && st.config.trainBoostSetAt) {
    const c = st.config;
    const m = c.oppMix || {};
    L.push("## Train boost", "");
    L.push(`Recorded at gen ${c.trainBoostSetAt.gen}. Training only; official validation is still 88 series on the same handmade mix.`, "");
    L.push(`- Mutation: floor σ=${c.sigmaFloor}, adapt cap ${c.sigmaAdaptCap}, ×${c.sigmaAdaptUp} after ${c.sigmaFailGens} failed promotions, ×${c.sigmaAdaptDown} on a promotion, toward the floor. Brood multipliers: ${(c.broodSigmaMultipliers || []).join("×, ")}×.`);
    L.push(`- Promotion gate (sequential, significance-based): a new island champion is promoted only if the one-sided Wilson lower bound (z=${c.promoGateZ}) of its decisive win rate vs the champion is >${c.promoGateThreshold}, with at least ${c.promoGateMinDecided} decided series, after ${c.promoGateWlDeals} deals × 2 seats in single game or ${c.promoGateMatchSeries} match series, played in ${c.promoGateRounds} rounds. Clear losers (Wilson upper bound at z=${c.promoGateStopZ} < ${c.promoGateFutility}) stop early. Otherwise the current champion stays.`);
    L.push(`- Training volume: single game ${c.wlSeries} × 2 seats, points ${c.pointsMatches} matches, perfect ${c.perfectMatches} matches. Exploiter generations: ${c.exploitGens}.`);
    L.push(`- Opponent mix: clone ${(m.clone * 100).toFixed(0)}%, island-mate ${(m.islandmate * 100).toFixed(0)}%, same-region elites ${(m.elite * 100).toFixed(0)}%, shared HOF ${(m.hof * 100).toFixed(0)}%, Nash/exploiters ${(m.nashOrExploiter * 100).toFixed(0)}%.`);
    L.push("");
    const rows = st.lastTrainBoost && st.lastTrainBoost.rows;
    if (rows && rows.length) {
      L.push(`Latest gate (training gen ${st.lastTrainBoost.gen}):`, "");
      L.push("| Region | Island | σ | Champion | Gate | Challenger | Decisive | Decided | Streak |", "|---|---|---:|---|---|---|---:|---:|---:|");
      for (const r of rows) {
        const dec = r.decisive == null ? "—" : `${(100 * r.decisive).toFixed(1)}%`;
        L.push(`| ${r.region} | ${r.island} | ${r.sigma.toFixed(3)} | ${r.id} | ${r.action} | ${r.challenger} | ${dec} | ${r.decided} | ${r.failStreak} |`);
      }
      L.push("");
    }
  }
  L.push("```", "node evolve2.js --status", "node evolve2.js --resume --gens 50", "```", "");
  writeFileSync(SUMMARY, L.join("\n"));
}

async function finalArtifacts(pool, st) {
  const prog = await progressVsOrigin(pool, st, CFG.finalProgressDeals);
  st.finalProgress = prog;
  const lastPath = await writeTenGenReport(pool, st);
  // graphs
  const gens = (st.validations || []).map((v) => v.gen);
  const seriesFor = (region) => ISLANDS.map((island) => ({
    label: `${region}/${island}`,
    xs: gens,
    ys: (st.validations || []).map((v) => v.rows.find((r) => r.region === region && r.island === island)?.overall || 0),
  }));
  for (const region of REGIONS) {
    writeSvg(`${LOGS}ga2-final-val-${region}${tag}.svg`, lineChart(seriesFor(region), { title: `Validation win rate — ${region}`, yLabel: "win rate", minY: 0, maxY: 1 }));
  }
  if (st.progressLog?.length) {
    const xs = st.progressLog.map((p) => p.gen);
    const series = ISLANDS.map((island) => ({
      label: island,
      xs,
      ys: st.progressLog.map((p) => {
        const rows = p.rows.filter((r) => r.island === island);
        return rows.length ? rows.reduce((s, r) => s + r.wins / r.n, 0) / rows.length : 0;
      }),
    }));
    writeSvg(`${LOGS}ga2-final-progress${tag}.svg`, lineChart(series, { title: "Progress vs frozen origin (mean over regions)", yLabel: "win rate", minY: 0, maxY: 1 }));
  }
  appendFileSync(lastPath.replace(/report-gen\d+/, "final") === lastPath ? `${LOGS}ga2-final${tag}.md` : `${LOGS}ga2-final${tag}.md`,
    renderReport(st.gen, {
      ...(await (async () => ({ note: "Final report. Progress checks are 400 games (200 deals × 2 seats). Graphs: logs/ga2-final-*.svg" }))()),
      islandRows: (st.validations.at(-1) || { rows: [] }).rows.map((r) => ({ ...r })),
      makeup: [],
      rushRows: [],
      potFirst: [],
      potSecond: [],
      zeroFirst: { n: 0 },
      ties11: { n: 0, tot: 0 },
      seatStyle: [],
      style: [],
      takeover: takeoverText(st),
      points: [],
      revealCmp: st.validations.at(-1) ? revealCmp(st.validations.at(-1).rows) : "",
      progress: prog,
      nash: st.nashMix ? `Final mix: ${st.nashMix.labels.map((l, i) => `${l} ${fmt(st.nashMix.weights[i])}`).join(", ")}` : "",
      eloSection: writeEloArtifacts(st),
    }) + `\nFinal 400-game progress is in the table above. SVG graphs: logs/ga2-final-*.svg\n`);
}

function statusLine(st, secPerGen, ram) {
  const left = st.maxGen - st.gen;
  const eta = secPerGen ? `${((left * secPerGen) / 3600).toFixed(1)} h` : "—";
  const lastV = (st.validations || []).at(-1);
  const best = lastV ? lastV.rows.slice().sort((a, b) => b.overall - a.overall)[0] : null;
  return `gen ${st.gen}/${st.maxGen} | ${secPerGen ? secPerGen.toFixed(0) : "—"} s/gen | workers ${st.workers} | RAM ${ram != null ? ram.toFixed(0) + " MB avail" : "—"} | val ${best ? `${fmt(best.overall)} ${best.region}/${best.island}` : "—"} | ETA ${eta} | ${st.done ? "DONE: " + st.stopReason : "running"} | ${new Date().toLocaleString("en-US", { timeZone: "America/Los_Angeles" })} PT`;
}

function unpackState(st) {
  for (const b of allBots(st)) {
    if (typeof b.ind.genome === "string") b.ind.genome = unpackGenome(b.ind.genome);
  }
  for (const e of st.exploiters || []) if (typeof e.genome === "string") e.genome = unpackGenome(e.genome);
  return st;
}

async function main() {
  if (flag("--status")) {
    console.log(existsSync(STATUS) ? readFileSync(STATUS, "utf8").trim() : "no ga2 run yet");
    return;
  }
  const cap = Number(arg("--workers", "6"));
  const sug = suggestWorkers(cap);
  let st;
  if (flag("--resume") || flag("--analyze")) {
    if (!existsSync(CKPT)) throw new Error(`no checkpoint at ${CKPT}`);
    if (flag("--resume") && !flag("--analyze")) {
      try {
        const mig = retireWinlossReveal(STATE_DIR.replace(/\/$/, ""));
        if (!mig.alreadyMigrated) progress(`retired winloss-reveal at gen ${mig.gen}; archive ${mig.archivePath}`);
      } catch (err) {
        progress(`winloss-reveal retirement skipped: ${err.message || err}`);
      }
    }
    st = unpackState(loadChunked(CKPT));
    if (flag("--resume")) {
      // --gens N means "N more generations" (maxGen = gen + N). Without --gens,
      // raise a persisted cap that is still below DEFAULT_CAP (200) up to 200.
      if (argv.includes("--gens")) {
        st.maxGen = st.gen + Number(arg("--gens", 50));
      } else {
        st.maxGen = Math.max(Number(st.maxGen) || 0, DEFAULT_CAP);
      }
      if (st.gen < st.maxGen) {
        st.done = false;
        st.stopReason = null;
      }
      progress(`resume at gen ${st.gen}, new cap ${st.maxGen}`);
    }
  } else {
    if (existsSync(CKPT) && !flag("--fresh")) throw new Error(`checkpoint exists at ${CKPT}; use --resume, or --fresh to overwrite`);
    st = {
      version: 2, seed: Number(arg("--seed", 1)), gen: 0, maxGen: Number(arg("--gens", DEFAULT_CAP)),
      rngState: null, validations: [], timing: {}, done: false, stopReason: null,
      exploitHistory: [], progressLog: [],
    };
    writeFileSync(PROGRESS, `# GA2 progress (one line per generation). No early stop; cap ${st.maxGen} gens.\n`);
  }
  if (flag("--resume") && !flag("--analyze") && st.regions) applyAndPersistRunConfig(st);
  else {
    applyRunConfig(st);
    applyTrainBoostConfig(st);
    applyConfigToCfg(st);
  }
  st.workers = sug.n;
  const rng = makeRng(st.rngState || st.seed);
  // Remote eval is OFF unless GA2_CI is set (local = dry-run stand-in on this box, github = Actions runners).
  const ciMode = process.env.GA2_CI || "";
  const ciStatus = new CiStatus(`${LOGS}ga2-ci-status.json`);
  const pool = ciMode === "local" || ciMode === "github"
    ? new HybridPool(sug.n, { memMb: 384, cap, log: (m) => progress(`ci: ${m}`), status: ciStatus,
        shadow: process.env.GA2_CI_SHADOW === "1",
        minRemoteCost: Number(process.env.GA2_CI_MIN_COST || 5000),
        // Mode file (on|shadow|off) is re-read every batch, so remote can be switched without a restart.
        modeFn: () => { try { return readFileSync(`${LOGS}ga2-ci-mode.txt`, "utf8").trim(); } catch { return ""; } },
        minRemoteTasks: Number(process.env.GA2_CI_MIN_TASKS || 24),
        tasksPerShard: Number(process.env.GA2_CI_TASKS_PER_SHARD || 4),
        remoteShare: Number(process.env.GA2_CI_SHARE || 0.7),
        smallMinTasks: Number(process.env.GA2_CI_SMALL_MIN_TASKS || 6),
        smallMinCost: Number(process.env.GA2_CI_SMALL_MIN_COST || 1000),
        // Live tuning file, re-read every batch (no restart): {"remoteShare":0.93,"maxShards":20,...}
        tuneFn: () => { try { return JSON.parse(readFileSync(`${LOGS}ga2-ci-tune.json`, "utf8")); } catch { return null; } },
        transport: ciMode === "github" ? new GithubActionsTransport({ status: ciStatus, pollMs: Number(process.env.GA2_CI_POLL_MS || 15000) }) : new LocalProcessTransport({ workers: 1 }) })
    : new Pool(sug.n, { memMb: 384, cap });
  pool.onProgress = () => green("task");
  progress(`pool start workers=${sug.n} cap=${cap} ram=${sug.avail.toFixed(0)}MB (grows back when MemAvailable >= ${pool.growMb} MB)`);
  try {
    if (!st.r1) {
      st.r1 = loadR1();
      // drop bulky unused fields for ckpt — keep champs/hof genomes only
    }
    if (flag("--analyze")) {
      await finalArtifacts(pool, st);
      writeShortSummary(st);
      status(statusLine(st, st.timing.secPerGen, memAvailableMb()));
      return;
    }
    if (!st.regions) {
      if (!st.clone) await bcPhase(pool, st, rng);
      initPops(st, rng);
      st.rngState = rng.state();
      save(st);
      writeShortSummary(st);
    }
    if (st.regions && !flag("--analyze")) { applyAndPersistRunConfig(st); applyCounterLeague(st); applyCounterLeagueSettings(st); }
    if (flag("--exploit-check-now")) {
      // Offline optimality probe on an isolated copy of the checkpoint (never the live state).
      if (STATE_DIR === ROOT + "ga2-state/") throw new Error("--exploit-check-now needs an isolated --state-dir");
      st.config.trainV3 = { ...TRAIN_V3_DEFAULT, ...(st.config.trainV3 || {}),
        exploitCheck: { pop: Number(arg("--xpop", "8")), gens: Number(arg("--xgens", "3")), matchesPerTarget: Number(arg("--xmpt", "8")), measureSeries: Number(arg("--xmeas", "60")), keep: 4 } };
      SELECT_FIT = currentFit;
      const rows = await exploitabilityCheck(pool, st, rng);
      writeFileSync(STATE_DIR + "exploit-check.json", JSON.stringify(rows.map((r) => ({ ...r })), null, 1));
      console.log(JSON.stringify(rows));
      return;
    }
    if (flag("--inject-test")) {
      if (STATE_DIR === ROOT + "ga2-state/") throw new Error("--inject-test needs an isolated --state-dir");
      const before = JSON.stringify((st.exploiters || []).length);
      const notes = injectionStep(st, rng);
      const counts = {};
      for (let i = 0; i < 5000; i++) {
        const d = pickOpp(st, REGIONS[i % REGIONS.length], ISLANDS[i % 6], rng);
        const hit = d.kind === "net" && (st.cloneOpps || []).some((c) => c.genome === d.genome);
        counts[hit ? "clone" : d.kind] = (counts[hit ? "clone" : d.kind] || 0) + 1;
      }
      const injected = allBots(st).filter((b) => String(b.ind.origin || "").startsWith("clone2:"));
      const one = injected[0];
      let evalRes = null;
      if (one) {
        const r = await pool.run([{ op: "eval", genome: packGenome(one.ind.genome), region: one.region,
          opponents: [{ desc: pickOpp(st, one.region, one.island, rng), seeds: [123], startingFirst: 0 }, { desc: { kind: "v1" }, seeds: [124], startingFirst: 1 }], pg: true, pgSeed: 5 }]);
        evalRes = { n: r[0].n, wins: r[0].wins, newGenome: Boolean(r[0].newGenome) };
      }
      // breeding still works with injected members
      for (const region of REGIONS) for (const island of ISLANDS) {
        for (const ind of st.regions[region].islands[island].pop) if (!ind.evals.length) ind.evals.push(0.5);
        const r = nextGeneration(st.regions[region].islands[island].pop, rng, { elites: CFG.elites, prefix: "t-", nextId: st.nextId });
        if (r.pop.length !== POP) throw new Error("pop size changed");
      }
      console.log(JSON.stringify({ notes, exploitersBefore: Number(before), exploitersAfter: (st.exploiters || []).length,
        cloneOpps: (st.cloneOpps || []).length, injectedMembers: injected.length, pickCounts: counts, evalRes, gen: st.gen, maxGen: st.maxGen }));
      return;
    }
    seedChampArchiveFromHof(st, trainRegions(st), ISLANDS, packGenome);
    snapshotCurrentChamps(st, trainRegions(st), ISLANDS);
    injectionStep(st, rng);
    // Growth requested while the loop was down/restarting: apply before the first gen (st.gen = next gen to train, so the small era ends at st.gen - 1).
    try { await liveGrowth(st, st.gen - 1, pool); } catch (e) { progress(`growth step failed (ignored): ${e && e.message ? e.message : e}`); }
    const genTimes = [];
    while (!st.done && st.gen < st.maxGen) {
      applyCounterLeagueSettings(st);
      applyStaleRefresh(st, rng);
      snapshotCurrentChamps(st, trainRegions(st), ISLANDS);
      if (st.gen > 0) injectionStep(st, rng);
      const ram = await pool.checkRam();
      st.workers = ram.workers;
      if (ram.dropped) progress(`ram ${ram.avail.toFixed(0)} MB avail; dropped ${ram.dropped} worker(s), now ${ram.workers}`);
      const t0 = now();
      CUR_POOL = pool;
      await phase("train-eval", () => evalGeneration(pool, st, rng));
      await phase("gate", () => promotionGates(pool, st));
      let note = "";
      if (counterLeague(st) && CL_PICKS.total) {
        const nAct = ["points", "perfect"].reduce((n, r) => n + (((st.counterActive || {})[r] || []).length), 0);
        note += ` | counter-mix ${CL_PICKS.counter}/${CL_PICKS.total} picks = ${fmt(CL_PICKS.counter / CL_PICKS.total)} (${nAct ? "active" : "newest"} ${CL_PICKS.newest}, archive-PFSP ${CL_PICKS.counter - CL_PICKS.newest})`;
      }
      CL_PICKS.total = 0; CL_PICKS.counter = 0; CL_PICKS.newest = 0;
      if (counterLeague(st)) {
        try {
          const rows = await phase("counter-holds", () => counterLeagueMeasure(pool, st));
          if (rows.length) note += " | counter-holds " + rows.map((r) => `${r.region} newest ${r.newest == null ? "—" : fmt(r.newest)} archive ${r.archive == null ? "—" : fmt(r.archive)} (${Object.keys(r.perCounter).length} ctr, share ${r.share}${r.retired && r.retired.length ? `; retired ${r.retired.join(" ")}` : ""})`).join(" ");
        } catch (e) {
          progress(`counter-holds failed: ${e && e.message ? e.message : e}`);
        }
      }
      if (st.gen === 0 || (st.gen + 1) % CFG.validateEvery === 0) {
        const v = await phase("validate", () => validate(pool, st));
        const top = v.rows.slice().sort((a, b) => b.overall - a.overall)[0];
        note += ` | val best ${fmt(top.overall)} ${top.region}/${top.island}`;
        if (counterLeague(st)) note += counterLeagueGuard(st, v.rows);
      }
      if ((st.gen + 1) % CFG.migrateEvery === 0) {
        migrate(st);
        note += " | migrated";
      }
      if ((st.gen + 1) % CFG.reportEvery === 0) {
        if (fallbackLevel() >= 2) {
          note += " | exploiters/report skipped (loop fallback 2)";
        } else {
          if (trainRegions(st).includes(REGION.WINLOSS)) await phase("exploiters+nash", () => exploiterAndNash(pool, st, rng));
          else note += " | exploiters/nash skipped (winloss frozen)";
          if (trainV3(st).exploitCheck) {
            const ex = await phase("exploitability", () => exploitabilityCheck(pool, st, rng));
            note += " | exploitability " + ex.map((e) => `${e.region} ${fmt(e.worst)}`).join(" ");
            if (trainV3(st).exploiterPromo) {
              const er = await phase("exploiter-gate", () => exploiterChampionGates(pool, st, ex));
              const nPromo = er.filter((r) => r.action === "promo").length;
              note += ` | exploiter-gate ${nPromo}/${er.length} promo`;
            }
          }
          if (trainV3(st).crossRegionChallenge) {
            const cr = await phase("cross-region", () => crossRegionChallenge(pool, st));
            const nPromo = cr.filter((r) => r.action === "promo").length;
            note += ` | cross-region ${nPromo}/${cr.length} promo`;
          }
          const path = await phase("report", () => writeTenGenReport(pool, st));
          note += ` | report ${path.replace(ROOT, "")} nash ` + (st.nashMix ? st.nashMix.labels.map((l, i) => `${fmt(st.nashMix.weights[i])}`).join("/") : "");
        }
      }
      try { await liveGrowth(st, null, pool); } catch (e) { progress(`growth step failed (ignored, nothing changed this gen): ${e && e.message ? e.message : e}`); }
      // Diversity is measured on the evaluated parent/survivor set, before breeding.
      let diversityReport = null;
      try {
        diversityReport = recordDiversity(st, {
          gen: st.gen + 1,
          regions: trainRegions(st),
          islands: ISLANDS,
          fit: selFit,
          parentPool: (trainV3(st).parentPool ?? 6),
        });
      } catch (e) {
        progress(`diversity failed: ${e && e.message ? e.message : e}`);
      }

      // Breed each island (frozen regions are left exactly as they are)
      for (const region of trainRegions(st)) for (const island of ISLANDS) {
        const lin = (st.lineageAdapt || {})[lineageKey(region, island)];
        const r = nextGeneration(st.regions[region].islands[island].pop, rng, {
          elites: CFG.elites,
          prefix: `${region.slice(0, 2)}-${island}-`,
          nextId: st.nextId,
          lineageSigma: lin ? lin.sigma : st.config.sigmaFloor,
          sigmaFloor: st.config.sigmaFloor,
          sigmaCap: st.config.sigmaMutateCap,
          broodSigmaMultipliers: st.config.broodSigmaMultipliers,
          crossover: trainV3(st).crossover ?? 0.5,
          selection: trainV3(st).selection,
          parentPool: trainV3(st).parentPool,
          fit: selFit,
          keepId: trainV3(st).selection ? st.regions[region].islands[island].champion?.id : undefined,
        });
        st.regions[region].islands[island].pop = r.pop;
        st.nextId = r.nextId;
      }
      st.gen += 1;
      const dt = (now() - t0) / 1000;
      genTimes.push(dt);
      const recent = genTimes.slice(-8);
      st.timing.secPerGen = recent.reduce((a, b) => a + b, 0) / recent.length;
      st.timing.lastGen = dt;
      const fits = trainRegions(st).map((region) => {
        const best = Math.max(...ISLANDS.map((island) => runningFit(st.regions[region].islands[island].pop.slice().sort((a, b) => runningFit(b) - runningFit(a))[0])));
        return `${region.split("-")[0]}${region.includes("reveal") ? "R" : ""} ${fmt(best)}`;
      }).join(" ");
      progress(`gen ${st.gen} ${dt.toFixed(0)}s w=${st.workers} ram=${ram.avail.toFixed(0)}MB | ${fits}${note}`);
      if (st.config && st.config.oppInfer && st.config.oppInfer.migrated) {
        if (!st.config.oppInfer.disabled && OPPINFER_OFF()) oppInferFallback(st, "oppinfer-off file present");
        try {
          await phase("oppinfer-monitor", () => oppInferAfterGen(pool, st, dt));
        } catch (e) {
          progress(`oppinfer monitor failed: ${e && e.message ? e.message : e}`);
        }
      }
      if (diversityReport) {
        try {
          progress(diversityReport.line);
          writeFileSync(`${STATE_DIR}diversity-warning.json`, JSON.stringify(diversityReport.file, null, 2));
        } catch (e) {
          progress(`diversity persist failed: ${e && e.message ? e.message : e}`);
        }
      }
      raiseCapFromTargetFile(st);
      // NO early stop — only the cap.
      if (st.gen >= st.maxGen) {
        st.done = true;
        st.stopReason = `reached generation cap ${st.maxGen}`;
      }
      st.rngState = rng.state();
      save(st);
      green(`gen ${st.gen} saved`, true);
      status(statusLine(st, st.timing.secPerGen, ram.avail));
      ensureWatchdog();
      if (st.validations.length) writeShortSummary(st);
      // Clean hand-off point (CI job time budget, box<->CI cutover): exit right after a saved gen.
      if (existsSync(STATE_DIR + "stop-after-gen")) { progress(`stop-after-gen: clean exit after gen ${st.gen} (checkpoint saved)`); break; }
    }
    if (st.done && !flag("--no-analyze")) {
      status(statusLine(st, st.timing.secPerGen, memAvailableMb()) + " | final report…");
      await finalArtifacts(pool, st);
      save(st);
      writeShortSummary(st);
      status(statusLine(st, st.timing.secPerGen, memAvailableMb()));
    }
  } finally {
    await pool.close();
  }
}

main().catch((err) => {
  try {
    status(`ERROR: ${String(err.message || err).slice(0, 400)}`);
    appendFileSync(PROGRESS, `ERROR ${err.stack}\n`);
  } catch { /* ignore */ }
  console.error(err);
  process.exit(1);
});
