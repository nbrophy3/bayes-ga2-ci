/**
 * "Liar" seed policy: a thin, gene-scaled override on top of a GA2 net that
 * VERY occasionally bluffs or speculates, only when a level-2 estimate says
 * misleading the opponent is worth more than it costs.
 *
 *   card bluff    name a card from OUR hand for the opponent's face-down response.
 *                 Always wrong, so it costs one random card (it goes to them) but
 *                 reveals their response (same info as any wrong guess). A level-1
 *                 reader who trusts names concludes the card is in the pot
 *                 (from its view, a name we can't see is either ours or the pot's).
 *   speculative   name a not-held card at mid probability (a long-shot read).
 *   pot bluff     as first pot guesser, swap our weakest pot card for one of our
 *                 own hand cards (the existing "pot-bait" candidate), only when
 *                 that slot was probably wrong anyway; misleads a second guesser
 *                 who reads our guess.
 *
 * Level 2 (what the opponent believes about us): from its view the unknown cards
 * are our hand + our face-down responses + the pot, U = |hand| + |down| + 3. Before
 * our bluff it gives our named card P(pot) = 3/U; after an honest-looking name a
 * trusting reader moves that to ~1. The gain is that shift times trust times the
 * chance its pot guess still lies ahead; the cost is the card we hand over (more
 * costly with a small hand). Lie only if gain > cost, and then only with a small
 * probability. All rates scale with the "lie" gene (0 = never; the default).
 * Lie > 1 (BAY-28 v3, owner: open space up to heavy lying): looser gates, rates up to 100%.
 *
 * This is a heuristic SEED (the user asked for one) so evolution can tune or drop
 * it: the gene can mutate to 0. Fitness is still match wins only.
 */
import { PHASE } from "../engine.js";
import { parseCardId, validResponseRanks } from "../cards.js";

export const LIAR_BASE = { card: 0.04, spec: 0.025, pot: 0.2, trust: 0.6 };

function myDownCount(obs) {
  return (obs.stacks || []).filter((s) => s.response && s.response.owner === obs.viewer && !s.response.revealed).length;
}

/** Level-2: opponent's P(card in pot) for a card it can't see, before / after an honest-looking name. */
export function oppPotBeliefShift(obs) {
  const U = (obs.hand || []).length + myDownCount(obs) + 3;
  const before = 3 / Math.max(3, U);
  return { before, after: 1, shift: 1 - before, U };
}

function potGuessAhead(obs) {
  const opp = obs.viewer === 0 ? 1 : 0;
  return obs.potGuessUsed && obs.potGuessUsed[opp] ? 0 : 1;
}

/**
 * Maybe replace the net's choice. `d` = decisionInputs output, `lie` in (0,1].
 * Returns { action, kind } or null. Draws from rng only after the gates pass.
 */
export function liarOverride(obs, d, rng, lie, opts = {}) {
  if (!(lie > 0) || d.forced) return null;
  const base = { ...LIAR_BASE, ...(opts.base || {}) };
  const hand = obs.hand || [];
  // lie <= 1: the original subtle regime, gates and rates exactly as before.
  // lie > 1 (gene > 2): gates loosen and rates grow with lie, saturating at 1:
  // heavy liars accept worse trades (gain * lie vs cost), bluff from smaller hands,
  // earlier, after the opponent's pot guess, and speculate over a wider band.
  const heavy = lie > 1;
  const amp = heavy ? lie : 1;
  const rate = (b) => Math.min(1, b * lie);
  if (obs.phase === PHASE.PLAYER_TURN) {
    const turn = obs.turnNumber || 0;
    const oppN = obs.opponentHandSize || 0;
    if (heavy ? hand.length < 2 || oppN < 1 : hand.length < 4 || oppN < 2 || turn < 4 || !potGuessAhead(obs)) return null;
    const stacks = (obs.stacks || []).filter((s) => s.response && s.response.eligibleGuess);
    if (!stacks.length) return null;
    // Cards the opponent already knows we hold (it lost them to us on a wrong guess).
    const oppKnows = new Set();
    for (const ev of obs.history || []) if (ev.type === "guess_card" && ev.stolenCardId && ev.player !== obs.viewer) oppKnows.add(ev.stolenCardId);
    // Card bluff: own valid card the opponent cannot see.
    const { shift } = oppPotBeliefShift(obs);
    const cost = 0.25 + 0.5 / Math.max(1, hand.length - 2); // losing a card hurts more with a small hand
    const gainBluff = base.trust * shift * 0.6 + 0.15; // misinformation + info from the reveal
    if (gainBluff * amp > cost) {
      for (const s of stacks) {
        const vr = validResponseRanks(parseCardId(s.questionCard).rank);
        const own = hand.filter((id) => vr.includes(parseCardId(id).rank) && !oppKnows.has(id));
        if (!own.length) continue;
        if (rng() < rate(base.card)) {
          const x = own[Math.floor(rng() * own.length)];
          return { action: { type: "guess_card", stackId: s.id, namedCardId: x }, kind: "card-bluff" };
        }
        break;
      }
    }
    // Speculative guess: best not-held name in the mid-probability band.
    let best = null;
    const pLo = heavy ? 0.05 : 0.2, pHi = heavy ? 0.85 : 0.55;
    for (const c of d.cands) if (c.kind === "card-risky" && c.p >= pLo && c.p <= pHi && (!best || c.p > best.p)) best = c;
    if (best && hand.length >= (heavy ? 2 : 5)) {
      const gain = best.p * 0.6 + 0.15;
      const costS = (1 - best.p) * cost;
      if (gain * amp > costS && rng() < rate(base.spec)) return { action: best.action, kind: "card-risky" };
    }
    return null;
  }
  if (obs.phase === PHASE.POT_GUESS_FIRST) {
    const baits = d.cands.filter((c) => c.kind === "pot-bait");
    const map = d.cands.find((c) => c.kind === "pot-map");
    if (!baits.length || !map) return null;
    // Only when the dropped MAP card was likely wrong anyway (bait costs little).
    const ev = map.ev ?? 0;
    const bait = baits.reduce((a, b) => ((b.ev ?? -9) > (a.ev ?? -9) ? b : a));
    const loss = ev - (bait.ev ?? -9);
    if (loss > 0.25 * amp) return null;
    if (rng() < rate(base.pot)) return { action: bait.action, kind: "pot-bait" };
  }
  return null;
}
