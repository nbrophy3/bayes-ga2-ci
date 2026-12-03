/**
 * Promotion guards (training-only; fitness stays match wins). A challenger that already won the
 * champion gate is only promoted if it also
 *  (B) does not regress vs a FIXED sample of old counters (sample persisted on
 *      st.config.counterLeague.oldSample[region], never shrinks, topped up from newly retired ones), and
 *  (D) does not drop more than `valMargin` below the current champion vs the regular (handmade)
 *      validation mix.
 * Both are one-sided CI checks on diff = p(challenger) - p(champion), unpaired SE.
 *   B blocks when diff + zOld*SE < 0            (significant regression, ~90%)
 *   D blocks when diff + zVal*SE < -valMargin   (confidently more than 2pp worse, ~80%)
 * The champion's numbers are cached per champion id + sample key, so a champion is measured once.
 */
export const PROMO_GUARD = {
  oldK: 12, oldDeals: 16, zOld: 1.2816, // 12 counters x 16 deals x 2 seats = 384 series each
  valScale: 4, zVal: 0.8416, valMargin: 0.02, // valSeeds x4 = 352 series each
};

export function diffBound(a, b, z) {
  // a, b: {n, wins}; diff = a - b
  if (!a.n || !b.n) return { diff: 0, se: Infinity, bound: Infinity };
  const pa = a.wins / a.n, pb = b.wins / b.n;
  const se = Math.sqrt((pa * (1 - pa)) / a.n + (pb * (1 - pb)) / b.n);
  return { diff: pa - pb, se, bound: pa - pb + z * se };
}

/** Fixed old-counter sample: retired archive first, then oldest active; evenly spread over age. Persisted, grows only. */
export function ensureOldSample(cl, st, region, allCounters, k = PROMO_GUARD.oldK) {
  cl.oldSample = cl.oldSample || {};
  const cur = (cl.oldSample[region] = cl.oldSample[region] || []);
  if (cur.length >= k) return cur;
  const arc = ((st.counterArchive || {})[region] || []).filter((e) => e && e.genome);
  const act = ((st.counterActive || {})[region] || []).filter((e) => e && e.genome);
  const byAge = (xs) => xs.slice().sort((a, b) => (a.gen ?? 0) - (b.gen ?? 0) || String(a.id).localeCompare(String(b.id)));
  const have = new Set(cur);
  const pool = [...byAge(arc), ...byAge(act)].filter((e) => !have.has(e.id));
  const need = k - cur.length;
  if (!pool.length) return cur;
  // evenly spaced picks across the age-ordered pool
  const picks = [];
  for (let i = 0; i < Math.min(need, pool.length); i++) picks.push(pool[Math.floor(((i + 0.5) * pool.length) / Math.min(need, pool.length))]);
  for (const e of picks) if (!have.has(e.id)) { cur.push(e.id); have.add(e.id); }
  return cur;
}

export function sampleKey(ids) { return ids.slice().sort().join(","); }

/** Pure verdict from measured counts. */
export function guardVerdict(ch, ck, cfg = PROMO_GUARD) {
  const reasons = [];
  const o = ch.old && ck.old ? diffBound(ch.old, ck.old, cfg.zOld) : null;
  const v = ch.val && ck.val ? diffBound(ch.val, ck.val, cfg.zVal) : null;
  if (o && o.bound < 0) reasons.push(`old-counters ${(o.diff * 100).toFixed(1)}pp (bound ${(o.bound * 100).toFixed(1)}pp < 0)`);
  if (v && v.bound < -cfg.valMargin) reasons.push(`handmade-val ${(v.diff * 100).toFixed(1)}pp (bound ${(v.bound * 100).toFixed(1)}pp < -${cfg.valMargin * 100}pp)`);
  return { blocked: reasons.length > 0, reasons, old: o, val: v };
}
