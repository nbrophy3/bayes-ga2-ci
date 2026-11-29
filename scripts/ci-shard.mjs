#!/usr/bin/env node
/**
 * Runs one eval shard exactly like the local worker pool would (same src/ga2/worker.js).
 * Usage: node scripts/ci-shard.mjs <shard.json[.gz]> <out.json.gz> [workers]
 * Pure function of the shard file: same input => byte-identical results.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { gunzipSync, gzipSync } from "node:zlib";
import os from "node:os";
import { fileURLToPath } from "node:url";
import path from "node:path";
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const { Pool } = await import(`${root}/src/ga2/pool.js`);
const { unpackShard, shardDigest } = await import(`${root}/src/ga2/shardio.js`);
const [inp, out, nArg] = process.argv.slice(2);
if (!inp || !out) { console.error("usage: ci-shard.mjs <shard.json[.gz]> <out.json.gz> [workers]"); process.exit(2); }
let raw = readFileSync(inp);
if (inp.endsWith(".gz")) raw = gunzipSync(raw);
const shard = JSON.parse(raw);
const tasks = unpackShard(shard);
const n = Number(nArg) || Math.max(1, os.cpus().length);
const pool = new Pool(n, { cap: n, memMb: 1024 });
const t0 = Date.now();
const results = await pool.run(tasks);
writeFileSync(out, gzipSync(JSON.stringify({ shardId: shard.shardId, key: shard.key, digest: shardDigest(shard), node: process.version, arch: process.arch, ms: Date.now() - t0, results })));
console.log(`shard ${shard.shardId} ${tasks.length} tasks in ${Date.now() - t0} ms on ${n} workers`);
process.exit(0);
