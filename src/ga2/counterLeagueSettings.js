/**
 * Apply a live counter-league share / newestShare request (training mix only).
 * Used by evolve2 at resume and every generation boundary, from
 * logs/ga2-counter-league.json. Does not touch the normal-play guard, the
 * per-gen holds phase, or any game rules. Fitness stays match wins only.
 *
 * Re-applies only when the requested (share, newestShare) pair changes, so a
 * later guard reduction of share is not undone until the file is updated again.
 */
export function applyRequestedCounterLeagueSettings(cl, req, { gen, at } = {}) {
  if (!cl || !req || typeof req !== "object") return { ok: false, reason: "missing" };
  const share = Number(req.share);
  const newestShare = Number(req.newestShare);
  if (!Number.isFinite(share) || share <= 0 || share > 1) return { ok: false, reason: "invalid share" };
  if (!Number.isFinite(newestShare) || newestShare < 0 || newestShare > 1) return { ok: false, reason: "invalid newestShare" };
  const prev = cl.settingsFromFile || {};
  if (prev.share === share && prev.newestShare === newestShare) return { ok: true, changed: false };
  const was = { share: cl.share, newestShare: cl.newestShare };
  cl.share = share;
  cl.newestShare = newestShare;
  cl.settingsFromFile = { share, newestShare, gen: gen ?? null, at: at ?? null };
  return { ok: true, changed: true, was, now: { share, newestShare } };
}

/**
 * Optional live handmade-share request (training mix only; same mix in every region, fitness stays match wins).
 * The counter league takes `share` of games first, which dilutes the handmade band (share 0.4 -> 0.12 * 0.6 = 7.2% of games).
 * `handmadeShare` raises the band and takes the same amount from the `islandmate` band. Idempotent, reversible
 * (set handmadeShare back to the previous value, e.g. 0.12).
 */
export function applyHandmadeShare(config, req) {
  if (!config || !config.oppMix || !req || req.handmadeShare == null) return { ok: true, changed: false };
  const hs = Number(req.handmadeShare);
  if (!Number.isFinite(hs) || hs < 0 || hs > 0.3) return { ok: false, reason: "invalid handmadeShare" };
  const m = config.oppMix;
  if (Math.abs((m.handmade ?? 0) - hs) < 1e-9) return { ok: true, changed: false };
  const delta = hs - (m.handmade ?? 0);
  const island = (m.islandmate ?? 0) - delta;
  if (island < 0.05) return { ok: false, reason: "islandmate band would drop below 0.05" };
  const was = { handmade: m.handmade, islandmate: m.islandmate };
  m.handmade = Math.round(hs * 1e6) / 1e6;
  m.islandmate = Math.round(island * 1e6) / 1e6;
  return { ok: true, changed: true, was, now: { handmade: m.handmade, islandmate: m.islandmate } };
}


const MIX_FIXED = ["clone", "elite", "hof", "nashOrExploiter"];

/**
 * Set handmadeShare and/or pastChampShare to explicit targets; islandmate absorbs the residual
 * so the mix still sums to 1 (islandmate floor 0.05). Idempotent and reversible:
 *   { handmadeShare: 0.12, pastChampShare: 0 } restores the pre-change train-v4 mix.
 * Does not touch counter share, guards, or validation.
 */
export function applyOppMixRequest(config, req) {
  if (!config || !config.oppMix || !req || typeof req !== "object") return { ok: true, changed: false };
  if (req.handmadeShare == null && req.pastChampShare == null) return { ok: true, changed: false };
  const m = config.oppMix;
  const other = MIX_FIXED.reduce((a, k) => a + (Number(m[k]) || 0), 0);
  const hm = req.handmadeShare != null ? Number(req.handmadeShare) : (m.handmade ?? 0);
  const pc = req.pastChampShare != null ? Number(req.pastChampShare) : (m.pastChamp ?? 0);
  if (!Number.isFinite(hm) || hm < 0 || hm > 0.3) return { ok: false, reason: "invalid handmadeShare" };
  if (!Number.isFinite(pc) || pc < 0 || pc > 0.3) return { ok: false, reason: "invalid pastChampShare" };
  const island = 1 - other - hm - pc;
  if (island < 0.05 - 1e-9) return { ok: false, reason: "islandmate band would drop below 0.05" };
  const rnd = (x) => Math.round(x * 1e6) / 1e6;
  const now = { handmade: rnd(hm), pastChamp: rnd(pc), islandmate: rnd(island) };
  const was = { handmade: m.handmade ?? 0, pastChamp: m.pastChamp ?? 0, islandmate: m.islandmate };
  if (Math.abs((was.handmade) - now.handmade) < 1e-9 && Math.abs((was.pastChamp) - now.pastChamp) < 1e-9 && Math.abs((was.islandmate ?? 0) - now.islandmate) < 1e-9)
    return { ok: true, changed: false };
  m.handmade = now.handmade;
  m.pastChamp = now.pastChamp;
  m.islandmate = now.islandmate;
  return { ok: true, changed: true, was, now };
}
