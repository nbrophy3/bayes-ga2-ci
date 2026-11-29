#!/usr/bin/env node
/**
 * CI A/B arm: run the trainer (code + state from the job's assets, no watchdog, no CI
 * shards, local workers only) for a few generations with the given flags, then report
 * the island champions and the progress log. Usage:
 *   node xit/scripts/ab-run.mjs <workdir> <out.json.gz> <gens> <minutes> [flags...]
 */
import fs from "node:fs";
import zlib from "node:zlib";
import { spawn } from "node:child_process";
const [dir, outP, gens, minutes, ...flags] = process.argv.slice(2);
const ISL = ["v1", "hard", "rusher", "champs", "mixed", "random"];
const t0 = Date.now();
const env = { ...process.env, GA2_CI: "", GA2_FALLBACK: "0", GA2_MAX_WORKERS: "4" };
delete env.GA2_CI_TOKEN; delete env.GA2_CI_TOKEN_FILE; delete env.GA2_CI_REPO;
const args = ["evolve2.js", "--resume", "--state-dir", "ab-state", "--gens", String(gens), "--workers", "4", "--train-v3", "--train-v4", ...flags];
const child = spawn(process.execPath, ["--max-old-space-size=12000", ...args], { cwd: dir, env, stdio: ["ignore", "pipe", "pipe"] });
let tail = "";
child.stdout.on("data", (d) => { tail = (tail + d).slice(-20000); });
child.stderr.on("data", (d) => { tail = (tail + d).slice(-20000); });
const killer = setTimeout(() => { child.kill("SIGTERM"); setTimeout(() => child.kill("SIGKILL"), 60_000); }, Number(minutes) * 60_000);
const code = await new Promise((r) => child.on("exit", (c, s) => r(c ?? s)));
clearTimeout(killer);
const st = JSON.parse(fs.readFileSync(`${dir}/ab-state/ckpt.json`, "utf8"));
const champs = [];
for (const region of ["points", "perfect"]) for (const island of ISL) {
  const isle = st.regions[region].islands[island];
  const c = isle.champion;
  const pop = isle.pop.slice().sort((a, b) => (b.evals.at(-1) ?? 0) - (a.evals.at(-1) ?? 0));
  champs.push({ region, island, champ: c && { id: c.id, genome: c.genome, sinceGen: c.sinceGen ?? null }, topCurrent: pop[0] && { id: pop[0].id, genome: typeof pop[0].genome === "string" ? pop[0].genome : null, fit: pop[0].evals.at(-1) } });
}
let progress = "";
for (const f of fs.readdirSync(`${dir}/logs`)) if (f.startsWith("ga2-progress")) progress += fs.readFileSync(`${dir}/logs/${f}`, "utf8");
const out = { exit: code, gen: st.gen, flags, ms: Date.now() - t0, champs, pfspStats: st.pfspStats || null, trainFlags: (st.config && st.config.trainFlags) || null, progressTail: progress.split("\n").slice(-400).join("\n"), stdoutTail: tail };
fs.writeFileSync(outP, zlib.gzipSync(Buffer.from(JSON.stringify(out))));
console.log("ab arm done", code, "gen", st.gen);
