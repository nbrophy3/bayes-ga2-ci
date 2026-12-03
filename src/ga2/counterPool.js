/**
 * Active vs retired counter pools. Training-only; fitness stays match wins.
 * A live / leveled-off exploiter stays in the active pool until the champs
 * beat it (Wilson CI-low of the last `retireGens` holds is >= retireCiLow);
 * only then does it move to the archive. Hourly snapshots upsert by id so
 * the pool is not flooded with near-duplicates. Same rule in both regions.
 */
export const RETIRE = { ciLow: 0.5, gens: 3 };

export function wilsonLow(wins, n, z = 1.959964) {
  if (!n) return 0;
  const p = wins / n, z2 = z * z, d = 1 + z2 / n;
  const c = p + z2 / (2 * n), h = z * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n));
  return (c - h) / d;
}

export function upsertActive(st, region, e) {
  st.counterActive = st.counterActive || {};
  const act = (st.counterActive[region] = st.counterActive[region] || []);
  const i = act.findIndex((x) => x.id === e.id);
  if (i >= 0) {
    const prev = act[i];
    act[i] = {
      ...prev,
      ...e,
      hold: prev.hold,
      n: prev.n,
      last: prev.last,
      holdWindow: prev.holdWindow || [],
      retireStrikes: e.leveledOff ? (prev.retireStrikes || 0) : 0,
    };
    return "replaced";
  }
  act.push({ hold: null, n: 0, last: null, holdWindow: [], retireStrikes: 0, ...e });
  return "added";
}

/** After a holds measurement, retire leveled-off active counters the champs have clearly beaten. */
export function retireBeaten(st, region, per, cfg = RETIRE, gen = null) {
  const retired = [];
  const act = ((st.counterActive || {})[region] || []);
  st.counterArchive = st.counterArchive || {};
  const arc = (st.counterArchive[region] = st.counterArchive[region] || []);
  const still = [];
  for (const e of act) {
    const p = per.find((x) => x.id === e.id);
    if (p && p.n) {
      const h = p.n ? p.wins / p.n : null;
      if (h != null) e.hold = e.hold == null ? h : e.hold; // EMA is applied by the caller if desired
      e.last = h;
      e.n = (e.n || 0) + p.n;
      e.holdWindow = [...(e.holdWindow || []), { wins: p.wins, n: p.n }].slice(-cfg.gens);
    }
    if (e.leveledOff && (e.holdWindow || []).length >= cfg.gens) {
      const w = e.holdWindow.reduce((a, b) => ({ wins: a.wins + b.wins, n: a.n + b.n }), { wins: 0, n: 0 });
      const lo = wilsonLow(w.wins, w.n);
      e.retireCiLow = lo;
      if (lo >= cfg.ciLow) {
        if (!arc.some((x) => x.id === e.id)) {
          arc.push({ id: e.id, src: e.src, gen: e.gen, genome: e.genome, hold: e.hold, n: e.n, last: e.last, retiredAt: gen, retiredReason: `hold CI-low ${(lo * 100).toFixed(1)}% over ${w.n} games` });
        }
        retired.push(e.id);
        continue;
      }
    }
    still.push(e);
  }
  if (st.counterActive) st.counterActive[region] = still;
  return retired;
}

/** Priority (newestShare) is uniform over the active pool when it is non-empty; otherwise newest-per-source in the archive. Rest is PFSP over the archive. */
export function pickFromPools(st, region, rng, cl) {
  const act = ((st.counterActive || {})[region] || []).filter((e) => e && e.genome);
  const arc = ((st.counterArchive || {})[region] || []).filter((e) => e && e.genome);
  if (!act.length && !arc.length) return null;
  const pfsp = (xs) => {
    const w = xs.map((e) => Math.max(cl.pfspFloor, Math.pow(1 - (e.hold == null ? 0.5 : e.hold), cl.pfspPow)));
    let u = rng() * w.reduce((a, b) => a + b, 0);
    for (let i = 0; i < xs.length; i++) { u -= w[i]; if (u <= 0) return xs[i]; }
    return xs[xs.length - 1];
  };
  if (act.length && (rng() < (cl.newestShare ?? 2 / 3) || !arc.length)) {
    return { kind: "active", entry: act[Math.floor(rng() * act.length)] };
  }
  if (!arc.length) return { kind: "active", entry: act[Math.floor(rng() * act.length)] };
  // Archive-wide robust fitness (cl.pfspAll, default on): the non-priority remainder is PFSP-hard over
  // EVERY counter (retired archive + active), weight max(floor,(1-hold)^pow), so a champ must beat all of them.
  if (cl.pfspAll !== false && act.length) return { kind: "archive", entry: pfsp([...arc, ...act.filter((e) => !arc.some((x) => x.id === e.id))]) };
  if (!act.length && rng() < (cl.newestShare ?? 2 / 3)) {
    const newest = [];
    for (const src of [...new Set(arc.map((e) => e.src))]) {
      const xs = arc.filter((e) => e.src === src);
      newest.push(xs.reduce((a, b) => ((b.gen ?? 0) >= (a.gen ?? 0) ? b : a)));
    }
    return { kind: "newest", entry: newest[Math.floor(rng() * newest.length)] };
  }
  return { kind: "archive", entry: pfsp(arc) };
}

export function allCounters(st, region) {
  const act = ((st.counterActive || {})[region] || []);
  const arc = ((st.counterArchive || {})[region] || []);
  const seen = new Set();
  const out = [];
  for (const e of [...act, ...arc]) {
    if (!e || !e.id || seen.has(e.id)) continue;
    seen.add(e.id);
    out.push(e);
  }
  return out;
}
