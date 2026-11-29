# Groups experimental AI

A separate, observation-only bot that uses the six response groups from the study notes. It is not wired into the UI; the existing `src/ai.js` / `app.js` files are owned by another worker. Plug it in later by calling this module from the UI's difficulty switch.

## Files

| Path | Role |
| --- | --- |
| `groups.js` | Group definitions and deck-relabeling isomorphisms |
| `counts.js` | Live remaining-responder counts (shrink as cards are seen) |
| `prior.js` | Mixture response-choice prior (uniform + keep-hubs/dump-duplicates) |
| `belief.js` | Exact / sampled posterior over hidden cards, optionally reweighted by the prior |
| `pot.js` | Smart pot-guess EV, hedges, wait-vs-now, second-guess update |
| `deception.js` | Level-1 scoring of asks/responses and a conservative bluff-guess EV |
| `calibrate.js` | Calibrated opponent response prior (Brier / shrink toward uniform) |
| `v3.js` | Groups v3: one decision engine, lookahead rollouts, leave-one-out pot value |
| `groupsBot.js` | Groups v1, v2, and v3 policies, feature flags, `playGroupsGame` |
| `../../test/strategy-symmetry.test.js` | Isomorphism checks |
| `../../test/strategy-belief.test.js` | Belief validation and v1 smoke tests |
| `../../test/strategy-v2.test.js` | Counts, prior, pot EV, deception, flags |
| `../../sim-groups.js` | v2 comparison + ablations |
| `../../logs/groups-sim.md` | Compact results table |

## `chooseAction` interface (drop-in for the UI)

```js
import {
  chooseAction, groupsChoose,
  GROUPS_SPEC,      // v1, default for older callers
  GROUPS_V1_SPEC,
  GROUPS_V2_SPEC,
  GROUPS_V3_SPEC,
  withAblation,
  playGroupsGame,
} from "./src/strategy/groupsBot.js";
```

Two call shapes, both legal:

```js
// Same signature as src/ai.js chooseAction:
chooseAction(liveState, player, rng, spec?)

// Observation-only — no live state, player is obs.viewer:
chooseAction(obs, rng, spec?)
groupsChoose(obs, rng, spec?)
```

Detection: a live state has `hands` (two arrays) and `history` and does **not** have `viewer` / `opponentHandSize`. When a live state is passed, the bot calls `observe(liveState, player)` immediately and never reads hidden fields.

## Feature flags (`GROUPS_V2_SPEC`)

```js
{
  kind: "groups",
  version: 2,
  useLiveCounts: true,      // remaining possible responders shrink as cards are seen
  useDeception: true,       // level-1 ask/response scoring; bluff guess only if EV > 0
  useResponsePrior: true,   // mixture prior on how the opponent picks a hidden response
  useSmartPot: true,        // joint contest EV, decoy/hedge triples, wait-vs-now, 2nd-guess update
  guessThreshold: 0.72,
  potEvThreshold: 0.28,
  minTurnToPot: 5,
  exactMax: 60_000,
  samples: 1500,
  deceptionLambda: 0.35,
  priorMix: 0.55,
}
```

`withAblation(GROUPS_V2_SPEC, "useDeception")` returns a copy with that flag off. `GROUPS_V1_SPEC` / `GROUPS_SPEC` leave every flag off.

To hook it into the UI later: add `{ kind: "groups", version: 2 }` as a difficulty and, in the existing `chooseAction` switch, call this module. Do not give the bot the live hidden fields.

`playGroupsGame(seed, choose0, choose1)` records `_firstPotTurn` and `_stats` (`turns`, `firstCorrect`, `secondCorrect`, `immediate`) on the final state.

`v4.js` — Look-ahead tracker: v1 pot timing and honest MAP guesses, with v3 sampled look-ahead only on asks, answers, and card guesses. No deceptive pot options. `useLookahead: false` is exactly v1. Optional `useLookaheadPotVeto` may delay a voluntary v1 initiate.
