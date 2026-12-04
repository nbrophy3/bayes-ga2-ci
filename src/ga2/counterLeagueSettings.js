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
  if (!Number.isFinite(hs) || hs < 0.05 || hs > 0.3) return { ok: false, reason: "invalid handmadeShare" };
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
