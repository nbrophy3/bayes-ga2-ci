import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { upsertChampArchive, seedChampArchiveFromHof, snapshotCurrentChamps, pickPastChamp, recordPastChampResults, CHAMP_ARCHIVE } from "../src/ga2/champArchive.js";

const pack = (g) => g;
const stOf = () => ({
  gen: 400,
  champArchive: {},
  sharedHof: [{ id: "sh-1", region: "points", island: "v1", gen: 100, genome: "G-sh" }],
  regions: {
    points: { islands: {
      v1: { champion: { id: "live-v1", genome: "G-live", sinceGen: 390 }, hof: [{ id: "h-old", island: "v1", gen: 50, genome: "G-old" }] },
      hard: { champion: { id: "live-hard", genome: "G-lh", sinceGen: 380 }, hof: [] },
    } },
  },
});

describe("champ archive", () => {
  it("upserts uniquely, thins evenly, never drops oldest or newest", () => {
    const st = { gen: 10, champArchive: {} };
    for (let g = 1; g <= 10; g++) upsertChampArchive(st, "points", { id: "c" + g, gen: g, genome: "g" + g }, { cap: 5 });
    const ids = st.champArchive.points.map((e) => e.id);
    assert.equal(ids.length, 5);
    assert.equal(ids[0], "c1");
    assert.equal(ids[ids.length - 1], "c10");
    assert.equal(upsertChampArchive(st, "points", { id: "c1", gen: 1, genome: "g1" }), false);
  });

  it("seeds from hof + current champs, pick excludes live and prefers low hold (PFSP)", () => {
    const st = stOf();
    const n = seedChampArchiveFromHof(st, ["points"], ["v1", "hard"], pack);
    assert.ok(n >= 3);
    snapshotCurrentChamps(st, ["points"], ["v1", "hard"]);
    const arc = st.champArchive.points;
    const old = arc.find((e) => e.id === "h-old");
    const mid = arc.find((e) => e.id === "sh-1");
    old.n = 40; old.wins = 4;   // current champs win only 10%
    mid.n = 40; mid.wins = 36;  // easy
    const rng = (() => { let i = 0; const xs = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]; return () => xs[i++ % xs.length]; })();
    const counts = { "h-old": 0, "sh-1": 0 };
    for (let k = 0; k < 200; k++) {
      const d = pickPastChamp(st, "points", Math.random);
      assert.ok(d && d.archiveId && d.kind === "net");
      assert.ok(d.archiveId !== "live-v1" && d.archiveId !== "live-hard");
      counts[d.archiveId] = (counts[d.archiveId] || 0) + 1;
    }
    assert.ok(counts["h-old"] > counts["sh-1"] * 2, `PFSP should prefer the hard old champ, got ${JSON.stringify(counts)}`);
  });

  it("recordPastChampResults accumulates vsArchive counts", () => {
    const st = stOf();
    upsertChampArchive(st, "points", { id: "h-old", gen: 50, genome: "G-old" });
    recordPastChampResults(st, "points", { "h-old": { n: 4, wins: 1 }, "missing": { n: 2, wins: 2 } });
    const e = st.champArchive.points.find((x) => x.id === "h-old");
    assert.equal(e.n, 4); assert.equal(e.wins, 1);
  });
});
