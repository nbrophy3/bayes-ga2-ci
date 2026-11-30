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
