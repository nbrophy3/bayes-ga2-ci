#!/usr/bin/env node
/**
 * node scripts/growth-judge.mjs --main <holds.jsonl> --big <holds-big.jsonl> --base-gen N [--out verdict.json]
 * node scripts/growth-judge.mjs --trigger <holds.jsonl> [--gen N]
 * Prints one JSON object. No secrets, no network.
 */
import { writeFileSync } from "node:fs";
import { readJsonl, growthVerdict, growthTrigger } from "../src/ga2/growthJudge.js";
const a = process.argv.slice(2);
const arg = (n) => { const i = a.indexOf(n); return i >= 0 ? a[i + 1] : undefined; };
let out;
if (arg("--trigger")) {
  const rows = readJsonl(arg("--trigger"));
  out = Object.fromEntries(["points", "perfect"].map((r) => [r, growthTrigger(rows, r, { gen: arg("--gen") ? Number(arg("--gen")) : null })]));
} else {
  const main = readJsonl(arg("--main")), big = readJsonl(arg("--big")), base = Number(arg("--base-gen"));
  const per = Object.fromEntries(["points", "perfect"].map((r) => [r, growthVerdict(main, big, r, base)]));
  out = { baseGen: base, regions: per, overall: Object.values(per).every((v) => v.verdict === "keep") ? "keep" : Object.values(per).some((v) => v.verdict === "keep") ? "mixed (keep only the regions marked keep)" : "rollback" };
}
console.log(JSON.stringify(out, null, 1));
if (arg("--out")) writeFileSync(arg("--out"), JSON.stringify(out, null, 1));
