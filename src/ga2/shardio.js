/**
 * Shard (de)serialisation for remote eval. A shard is a self-contained JSON file:
 *   { shardId, key, genomes: { g0: "<packed>", ... }, tasks: [ ...worker tasks with {"$g":"g0"} refs... ] }
 * Long packed genomes (0.5 MB each) are stored once. Pure functions, no I/O.
 */
import { createHash } from "node:crypto";

const BIG = 20000;

export function packShard(tasks, meta = {}) {
  const genomes = {};
  const byVal = new Map();
  const ref = (s) => {
    let id = byVal.get(s);
    if (!id) { id = `g${byVal.size}`; byVal.set(s, id); genomes[id] = s; }
    return { $g: id };
  };
  const walk = (v) => {
    if (typeof v === "string") return v.length > BIG ? ref(v) : v;
    if (Array.isArray(v)) return v.map(walk);
    if (v && typeof v === "object" && !ArrayBuffer.isView(v)) {
      const o = {};
      for (const [k, x] of Object.entries(v)) o[k] = walk(x);
      return o;
    }
    return v;
  };
  const body = { ...meta, genomes, tasks: tasks.map(walk) };
  return body;
}

export function unpackShard(shard) {
  const fill = (v) => {
    if (Array.isArray(v)) return v.map(fill);
    if (v && typeof v === "object") {
      if (Object.keys(v).length === 1 && "$g" in v) return shard.genomes[v.$g];
      const o = {};
      for (const [k, x] of Object.entries(v)) o[k] = fill(x);
      return o;
    }
    return v;
  };
  return shard.tasks.map(fill);
}

/** Order-stable fingerprint of the shard's inputs; the runner echoes it so results can't be mixed up. */
export function shardDigest(shard) {
  return createHash("sha256").update(JSON.stringify(shard.tasks)).update(JSON.stringify(shard.genomes)).digest("hex").slice(0, 16);
}

/** Rough relative cost of a worker task (for balancing shards). */
export function taskCost(t) {
  const n = (t.opponents || []).reduce((a, o) => a + (o.seeds ? o.seeds.length : 1), 0) || 1;
  return n * (t.pg ? 1.4 : 1) * (t.region === "points" ? 3 : 1);
}
