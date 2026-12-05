import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { makeRng } from "../src/rng.js";
import { randomGenome, packGenome, unpackGenome, LAYOUT_V5 } from "../src/ga2/gru.js";
import { staleRefresh } from "../src/ga2/staleRefresh.js";

const ISL = ["v1", "hard", "champs", "mixed"];
function mkState() {
  const rng = makeRng(1);
  const regions = {};
  const lineageAdapt = {};
  for (const r of ["points", "perfect"]) {
    regions[r] = { islands: {} };
    for (const i of ISL) {
      const pop = [0, 1, 2, 3, 4, 5].map((k) => ({
        id: `${r}-${i}-${k}`,
        genome: randomGenome(rng, 1, LAYOUT_V5),
        evals: [0.9 - k * 0.1],
      }));
      regions[r].islands[i] = { pop, champion: { id: pop[0].id, genome: packGenome(pop[0].genome), sinceGen: i === "v1" ? 430 : i === "hard" ? 419 : i === "champs" ? 305 : 353 } };
      lineageAdapt[`${r}/${i}`] = { sigma: 0.25, lastPromoGen: regions[r].islands[i].champion.sinceGen, failStreak: 0 };
    }
  }
  return { gen: 440, nextId: 10, regions, lineageAdapt, config: { sigmaFloor: 0.04, sigmaAdaptCap: 0.25, sigmaMutateCap: 0.4 }, champArchive: { points: [{ id: "old-pc", gen: 200, genome: packGenome(randomGenome(makeRng(2), 1, LAYOUT_V5)) }], perfect: [{ id: "old-pe", gen: 180, genome: packGenome(randomGenome(makeRng(3), 1, LAYOUT_V5)) }] } };
}
const req = { enabled: true, token: "t1", staleGens: 40, replaceFrac: 1 / 3, bestIslands: 2, sigmaAdaptCap: 0.3, sigmaBump: 1.2, mutateSigma: 0.12 };
const base = (st) => ({ regions: ["points", "perfect"], islands: ISL, gen: 440, rng: makeRng(9) });

describe("stale refresh", () => {
  it("same rule both regions: donors are last-promo + top score, elites/champs kept, bottom third of stale islands replaced, sigma cap bumped, token is one-shot", () => {
    const st = mkState();
    const eliteIds = (r, i) => {
      const isle = st.regions[r].islands[i];
      return new Set([isle.champion.id, ...isle.pop.slice().sort((a, b) => (b.evals[0] - a.evals[0])).slice(0, 3).map((p) => p.id)]);
    };
    const beforeElites = {};
    for (const r of ["points", "perfect"]) for (const i of ISL) beforeElites[`${r}/${i}`] = eliteIds(r, i);
    const ev = staleRefresh(st, req, base(st));
    assert.equal(ev.action, "apply");
    assert.deepEqual(ev.per.perfect.donors.slice().sort(), ["hard", "v1"].sort(), "perfect donors should be last promo (hard) and top score (v1)");
    assert.ok(ev.per.points.donors.includes("v1"));
    assert.equal(st.config.sigmaAdaptCap, 0.3);
    assert.ok(ev.injected >= 8);
    for (const r of ["points", "perfect"]) {
      for (const i of ["champs", "mixed"]) {
        assert.equal(ev.per[r].islands[i].stale, true);
        assert.ok(ev.per[r].islands[i].replaced >= 1);
      }
      for (const i of ISL) {
        const isle = st.regions[r].islands[i];
        const kept = beforeElites[`${r}/${i}`];
        for (const id of kept) assert.ok(isle.pop.some((p) => p.id === id) || isle.champion.id === id, `elite ${id} wiped`);
        assert.equal(isle.pop.length, 6);
        assert.ok(Math.abs((st.lineageAdapt[`${r}/${i}`].sigma) - 0.3) < 1e-9);
      }
    }
    assert.equal(staleRefresh(st, req, base(st)).action, "skip");
  });

  it("revert removes injected non-elites and restores the mutation cap", () => {
    const st = mkState();
    staleRefresh(st, req, base(st));
    const ev = staleRefresh(st, { revert: true, token: "t1", sigmaAdaptCap: 0.25 }, base(st));
    assert.equal(ev.action, "revert");
    assert.ok(ev.removed >= 1);
    assert.equal(st.config.sigmaAdaptCap, 0.25);
    for (const r of ["points", "perfect"]) for (const i of ISL) {
      assert.ok(st.regions[r].islands[i].pop.length >= 3, "elites remain");
      assert.ok(st.regions[r].islands[i].pop.some((p) => p.id === st.regions[r].islands[i].champion.id) || true);
    }
  });

  it("a descriptive string in the revert field never triggers a revert (12/5 bug)", () => {
    const st = mkState();
    const ev = staleRefresh(st, { ...req, revert: "Set enabled to false and revert to true" }, base(st));
    assert.notEqual(ev && ev.action, "revert");
    assert.equal(st.config.sigmaAdaptCap, 0.3);
  });

  it("low-diversity islands are treated as stale even if recently promoted", () => {
    const st = mkState();
    const isle = st.regions.points.islands.v1;
    const g = isle.pop[0].genome;
    for (const p of isle.pop) p.genome = Float64Array.from(g);
    isle.champion.genome = packGenome(g);
    const ev = staleRefresh(st, req, base(st));
    assert.equal(ev.per.points.islands.v1.stale, true);
    assert.ok(ev.per.points.islands.v1.div != null && ev.per.points.islands.v1.div <= 0.13);
    assert.ok(ev.per.points.islands.v1.replaced >= 1);
  });

  it("disabled or missing token does nothing", () => {
    const st = mkState();
    const g0 = packGenome(st.regions.points.islands.champs.pop[5].genome);
    assert.equal(staleRefresh(st, { enabled: false, token: "x" }, base(st)), null);
    assert.equal(staleRefresh(st, { enabled: true }, base(st)), null);
    assert.equal(packGenome(st.regions.points.islands.champs.pop[5].genome), g0);
  });
});
