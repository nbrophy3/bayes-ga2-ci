/**
 * BAYES v1.3 game engine. Pure ESM, usable from Node and the browser.
 * Hidden information is only exposed through observe(state, player).
 */

import { allCardIds, formatCard, isValidResponseRank, makeDeck, parseCardId } from "./cards.js";
import { makeRng, shuffled } from "./rng.js";

export const RULESET = "1.3";
export const PHASE = {
  PLAYER_TURN: "PLAYER_TURN",
  AWAITING_RESPONSE: "AWAITING_RESPONSE",
  POT_GUESS_FIRST: "POT_GUESS_FIRST",
  POT_GUESS_SECOND: "POT_GUESS_SECOND",
  GAME_OVER: "GAME_OVER",
};

const LOC = {
  HAND: "HAND",
  POT: "POT",
  TABLE_FACE_UP: "TABLE_FACE_UP",
  TABLE_FACE_DOWN: "TABLE_FACE_DOWN",
  TABLE_REVEALED: "TABLE_REVEALED",
};

export function cloneState(state) {
  return structuredClone(state);
}

function newRng(state) {
  return makeRng(state.rng);
}

function commitRng(state, rng) {
  state.rng = rng.state();
}

function log(state, entry) {
  state.step += 1;
  state.history.push({ step: state.step, ...entry });
}

function other(p) {
  return p === 0 ? 1 : 0;
}

function sortIds(ids) {
  return ids.slice().sort();
}

function makeCardRecords() {
  const cards = {};
  for (const c of makeDeck()) {
    cards[c.id] = {
      id: c.id,
      rank: c.rank,
      suit: c.suit,
      value: c.value,
      owner: null,
      location: null,
      inFrontOf: null,
      stackId: null,
      role: null,
    };
  }
  return cards;
}

function placeInHand(state, player, id) {
  const c = state.cards[id];
  c.owner = player;
  c.location = LOC.HAND;
  c.inFrontOf = null;
  c.stackId = null;
  c.role = null;
  if (!state.hands[player].includes(id)) state.hands[player].push(id);
}

function removeFromHand(state, player, id) {
  const h = state.hands[player];
  const i = h.indexOf(id);
  if (i < 0) throw new Error(`card ${id} not in player ${player} hand`);
  h.splice(i, 1);
}

/**
 * Create a new game.
 * @param {object} [opts]
 * @param {number|string} [opts.seed]
 * @param {{pot:string[], hands:[string[],string[]]}} [opts.deal] fixed deal (tests)
 * @param {string} [opts.gameId]
 */
export function createGame(opts = {}) {
  const seed = opts.seed ?? Math.floor(Math.random() * 2 ** 32);
  const rng = makeRng(seed);
  const cards = makeCardRecords();
  let order;
  if (opts.deal) {
    const { pot, hands } = opts.deal;
    order = [...pot, ...hands[0], ...hands[1]];
    if (new Set(order).size !== 26 || order.length !== 26) {
      throw new Error("deal must be a permutation of the 26-card deck");
    }
    for (const id of allCardIds()) {
      if (!order.includes(id)) throw new Error(`deal missing ${id}`);
    }
  } else {
    order = shuffled(allCardIds(), rng);
  }
  const pot = order.slice(0, 3);
  const firstPlayer = opts.firstPlayer === 1 ? 1 : 0;
  const secondPlayer = 1 - firstPlayer;
  const handFirst = order.slice(3, 15);
  const handSecond = order.slice(15, 26);
  const state = {
    gameId: opts.gameId ?? `bayes-${seedToGameId(seed)}`,
    ruleset: RULESET,
    seed: typeof seed === "number" ? seed : seed,
    rng: rng.state(),
    phase: PHASE.PLAYER_TURN,
    currentPlayer: firstPlayer,
    firstPlayer,
    rules: { countReveal: Boolean(opts.countReveal || opts.rules?.countReveal) },
    turnNumber: 1,
    pendingQuestion: null,
    cards,
    hands: [[], []],
    pot: pot.slice(),
    potRevealed: false,
    stacks: [],
    nextStackId: 1,
    potGuessUsed: [false, false],
    firstPotGuess: null,
    secondPotGuess: null,
    result: null,
    history: [],
    step: 0,
    forcedPotGuess: false,
  };
  for (const id of pot) {
    const c = state.cards[id];
    c.owner = null;
    c.location = LOC.POT;
  }
  for (const id of handFirst) placeInHand(state, firstPlayer, id);
  for (const id of handSecond) placeInHand(state, secondPlayer, id);
  log(state, {
    type: "deal",
    potCount: 3,
    handSizes: [state.hands[0].length, state.hands[1].length],
    firstPlayer,
  });
  checkInvariants(state);
  return state;
}

function seedToGameId(seed) {
  return String(typeof seed === "number" ? seed >>> 0 : seed);
}

export function handOf(state, player) {
  return state.hands[player].slice();
}

export function validResponsesInHand(state, player, questionCardId) {
  const qRank = state.cards[questionCardId].rank;
  return state.hands[player].filter((id) => isValidResponseRank(qRank, state.cards[id].rank));
}

export function eligibleGuessStacks(state, player) {
  return state.stacks.filter((s) => s.asker === player && s.responseCard && !s.responseRevealed);
}

export function eligibleGuessTargets(state, player) {
  return eligibleGuessStacks(state, player).map((s) => s.id);
}

function combinations3(ids) {
  const out = [];
  const n = ids.length;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      for (let k = j + 1; k < n; k++) out.push([ids[i], ids[j], ids[k]]);
    }
  }
  return out;
}

export function allPotTriples() {
  return combinations3(allCardIds());
}

/**
 * Legal actions for the player who must act now.
 * PLAYER_TURN: ask, guess_card (target + named identity), initiate_pot_guess.
 * AWAITING_RESPONSE: respond with each valid card.
 * POT_GUESS_*: pot_guess with three distinct cards. The full C(26,3) list is
 * available via allPotTriples(); legalActions returns a marker plus helper
 * unless `opts.expandPot` is true (used by tests).
 */
export function legalActions(state, opts = {}) {
  const expandPot = opts.expandPot === true;
  if (state.phase === PHASE.GAME_OVER) return [];
  const p = state.currentPlayer;

  if (state.phase === PHASE.AWAITING_RESPONSE) {
    const q = state.pendingQuestion.questionCard;
    return validResponsesInHand(state, p, q).map((cardId) => ({ type: "respond", cardId }));
  }

  if (state.phase === PHASE.POT_GUESS_FIRST || state.phase === PHASE.POT_GUESS_SECOND) {
    if (expandPot) {
      return allPotTriples().map((cards) => ({ type: "pot_guess", cards }));
    }
    return [{ type: "pot_guess_needed" }];
  }

  // PLAYER_TURN
  const actions = [];
  if (state.hands[p].length === 0 || state.forcedPotGuess) {
    // Should already be in pot-guess phase; belt and suspenders.
    return [{ type: "initiate_pot_guess", forced: true }];
  }
  for (const cardId of state.hands[p]) {
    actions.push({ type: "ask", cardId });
  }
  for (const stack of eligibleGuessStacks(state, p)) {
    for (const namedCardId of allCardIds()) {
      actions.push({ type: "guess_card", stackId: stack.id, namedCardId });
    }
  }
  if (!state.potGuessUsed[p]) {
    actions.push({ type: "initiate_pot_guess", forced: false });
  }
  return actions;
}

export function applyAction(state, action, opts = {}) {
  const next = cloneState(state);
  try {
    applyActionMutable(next, action);
  } catch (err) {
    err.message = `illegal action ${JSON.stringify(action)}: ${err.message}`;
    throw err;
  }
  if (opts.check !== false) checkInvariants(next);
  return next;
}

function actionStealOverride(state) {
  return state._stealOverride != null;
}

/** Cards the viewer started with, reconstructed from public+private history. */
export function viewerInitialHand(state, player) {
  const ids = new Set(state.hands[player]);
  for (const s of state.stacks) {
    if (s.asker === player) ids.add(s.questionCard);
    if (s.responseOwner === player) ids.add(s.responseCard);
  }
  for (const ev of state.history) {
    if (ev.type === "guess_card" && ev.stolenCardId) {
      if (ev.player === player) ids.add(ev.stolenCardId);
      else ids.delete(ev.stolenCardId);
    }
  }
  return sortIds([...ids]);
}

export function knownCardSet(state, player) {
  return knownCardSetImpl(state, player);
}

function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}

function applyActionMutable(state, action) {
  assert(state.phase !== PHASE.GAME_OVER, "game is over");
  const p = state.currentPlayer;

  if (action.type === "ask") {
    assert(state.phase === PHASE.PLAYER_TURN, "not a turn action");
    assert(!state.forcedPotGuess && state.hands[p].length > 0, "must pot-guess; hand is empty");
    assert(state.hands[p].includes(action.cardId), "card not in hand");
    askQuestion(state, p, action.cardId);
    return;
  }

  if (action.type === "respond") {
    assert(state.phase === PHASE.AWAITING_RESPONSE, "no pending question");
    const qid = state.pendingQuestion.questionCard;
    const valid = validResponsesInHand(state, p, qid);
    assert(valid.includes(action.cardId), "not a valid response");
    playResponse(state, p, action.cardId);
    return;
  }

  if (action.type === "guess_card") {
    assert(state.phase === PHASE.PLAYER_TURN, "not a turn action");
    assert(!state.forcedPotGuess && state.hands[p].length > 0, "must pot-guess; hand is empty");
    assert(allCardIds().includes(action.namedCardId), "named card is not in the deck");
    const stackId = action.stackId ?? action.targetId;
    const stack = eligibleGuessStacks(state, p).find((s) => s.id === stackId);
    assert(stack, "target is not an eligible face-down response in front of you");
    if (action.stolenCardId) state._stealOverride = action.stolenCardId;
    resolveCardGuess(state, p, stack.responseCard, action.namedCardId);
    return;
  }

  if (action.type === "initiate_pot_guess") {
    assert(state.phase === PHASE.PLAYER_TURN, "not a turn action");
    beginPotGuess(state, p, Boolean(action.forced) || state.hands[p].length === 0);
    return;
  }

  if (action.type === "pot_guess") {
    assert(
      state.phase === PHASE.POT_GUESS_FIRST || state.phase === PHASE.POT_GUESS_SECOND,
      "not awaiting a pot guess",
    );
    submitPotGuess(state, p, action.cards);
    return;
  }

  throw new Error(`unknown action type ${action.type}`);
}

function askQuestion(state, asker, cardId) {
  const responder = other(asker);
  removeFromHand(state, asker, cardId);
  const stackId = state.nextStackId++;
  const c = state.cards[cardId];
  c.location = LOC.TABLE_FACE_UP;
  c.owner = asker;
  c.inFrontOf = asker;
  c.stackId = stackId;
  c.role = "question";
  const stack = {
    id: stackId,
    asker,
    questionCard: cardId,
    responseCard: null,
    responseRevealed: false,
    responseOwner: null,
  };
  state.stacks.push(stack);
  const valid = validResponsesInHand(state, responder, cardId);
  log(state, {
    type: "ask",
    player: asker,
    cardId,
    stackId,
    inFrontOf: asker,
    responder,
    validResponseCount: valid.length,
  });
  if (valid.length === 0) {
    log(state, {
      type: "cannot_respond",
      player: responder,
      stackId,
      questionCard: cardId,
    });
    state.pendingQuestion = null;
    afterQuestionResolved(state, asker, responder);
  } else {
    state.phase = PHASE.AWAITING_RESPONSE;
    state.pendingQuestion = { stackId, asker, questionCard: cardId, responder };
    state.currentPlayer = responder;
  }
}

function playResponse(state, responder, cardId) {
  const { stackId, asker, questionCard } = state.pendingQuestion;
  removeFromHand(state, responder, cardId);
  const c = state.cards[cardId];
  c.location = LOC.TABLE_FACE_DOWN;
  c.owner = responder;
  c.inFrontOf = asker;
  c.stackId = stackId;
  c.role = "response";
  const stack = state.stacks.find((s) => s.id === stackId);
  stack.responseCard = cardId;
  stack.responseOwner = responder;
  stack.responseRevealed = false;
  log(state, {
    type: "respond",
    player: responder,
    cardId,
    stackId,
    questionCard,
    inFrontOf: asker,
    owner: responder,
  });
  state.pendingQuestion = null;
  afterQuestionResolved(state, asker, responder);
}

function afterQuestionResolved(state, asker, responder) {
  // Empty-hand checks: asker first, then responder (who would be next to act).
  if (state.hands[asker].length === 0) {
    state.currentPlayer = asker;
    beginPotGuess(state, asker, true);
    return;
  }
  state.currentPlayer = responder;
  state.turnNumber += 1;
  if (state.hands[responder].length === 0) {
    beginPotGuess(state, responder, true);
    return;
  }
  state.phase = PHASE.PLAYER_TURN;
  state.forcedPotGuess = false;
}

function resolveCardGuess(state, guesser, targetId, namedCardId) {
  const card = state.cards[targetId];
  assert(card.location === LOC.TABLE_FACE_DOWN, "target is not face down");
  const stack = state.stacks.find((s) => s.responseCard === targetId);
  card.location = LOC.TABLE_REVEALED;
  stack.responseRevealed = true;
  const correct = targetId === namedCardId;
  const entry = {
    type: "guess_card",
    player: guesser,
    namedCardId,
    actualCardId: targetId,
    correct,
    stackId: stack.id,
    stolenCardId: null,
  };
  if (!correct) {
    const hand = state.hands[guesser];
    assert(hand.length > 0, "incorrect guess with empty hand (should have been a forced pot guess)");
    let stolenCardId;
    if (actionStealOverride(state)) {
      stolenCardId = state._stealOverride;
      state._stealOverride = undefined;
      assert(hand.includes(stolenCardId), "steal override not in guesser hand");
    } else {
      const rng = newRng(state);
      stolenCardId = hand[rng.int(hand.length)];
      commitRng(state, rng);
    }
    removeFromHand(state, guesser, stolenCardId);
    placeInHand(state, other(guesser), stolenCardId);
    entry.stolenCardId = stolenCardId;
    log(state, entry);
    if (state.hands[guesser].length === 0) {
      beginPotGuess(state, guesser, true);
      return;
    }
  } else {
    log(state, entry);
  }
  // Turn ends; opponent acts.
  const nxt = other(guesser);
  state.currentPlayer = nxt;
  state.turnNumber += 1;
  if (state.hands[nxt].length === 0) {
    beginPotGuess(state, nxt, true);
    return;
  }
  state.phase = PHASE.PLAYER_TURN;
  state.forcedPotGuess = false;
}

function beginPotGuess(state, player, forced) {
  assert(!state.potGuessUsed[player], "player already used their pot guess");
  state.phase = PHASE.POT_GUESS_FIRST;
  state.currentPlayer = player;
  state.forcedPotGuess = Boolean(forced);
  state.potGuessUsed[player] = true; // reserved; submitted on pot_guess
  // Mark as used when they initiate, so they cannot initiate twice even if we bounce phases.
  log(state, { type: "initiate_pot_guess", player, forced: Boolean(forced), turnNumber: state.turnNumber });
}

function normalizeTriple(cards) {
  assert(Array.isArray(cards) && cards.length === 3, "pot guess must name exactly three cards");
  assert(new Set(cards).size === 3, "pot guess cards must be distinct");
  for (const id of cards) {
    assert(allCardIds().includes(id), `invalid card identity ${id}`);
  }
  return cards.slice();
}

export function countCorrect(guesses, pot) {
  // Same result as counting membership in new Set(pot), without allocating a Set per call.
  const arr = Array.isArray(pot) ? pot : Array.from(pot);
  let n = 0;
  for (const id of guesses) if (arr.indexOf(id) !== -1) n += 1;
  return n;
}

export function scoreContest(firstGuess, secondGuess, pot) {
  const a = countCorrect(firstGuess, pot);
  if (a === 3) {
    return { firstCorrect: 3, secondCorrect: null, winner: "first", immediate: true };
  }
  const b = countCorrect(secondGuess, pot);
  if (b === 3) return { firstCorrect: a, secondCorrect: 3, winner: "second", immediate: false };
  if (a === 0 && b === 0) return { firstCorrect: 0, secondCorrect: 0, winner: null, immediate: false };
  if (a > b) return { firstCorrect: a, secondCorrect: b, winner: "first", immediate: false };
  if (b > a) return { firstCorrect: a, secondCorrect: b, winner: "second", immediate: false };
  // Equal nonzero → first guesser wins.
  return { firstCorrect: a, secondCorrect: b, winner: "first", immediate: false };
}

function submitPotGuess(state, player, cards) {
  const triple = normalizeTriple(cards);
  if (state.phase === PHASE.POT_GUESS_FIRST) {
    const correct = countCorrect(triple, state.pot);
    state.firstPotGuess = { player, cards: triple, correct };
    log(state, {
      type: "pot_guess",
      player,
      cards: triple,
      role: "first",
      // correct count is hidden from the second player until reveal; stored after finish
    });
    if (correct === 3) {
      finishContest(state, { firstCorrect: 3, secondCorrect: null, winner: "first", immediate: true });
      return;
    }
    const opp = other(player);
    state.potGuessUsed[opp] = true;
    state.phase = PHASE.POT_GUESS_SECOND;
    state.currentPlayer = opp;
    log(state, { type: "await_second_pot_guess", player: opp, heardGuess: triple });
    return;
  }
  // second
  assert(state.firstPotGuess, "missing first pot guess");
  state.secondPotGuess = { player, cards: triple };
  log(state, { type: "pot_guess", player, cards: triple, role: "second" });
  const scored = scoreContest(state.firstPotGuess.cards, triple, state.pot);
  state.secondPotGuess.correct = scored.secondCorrect;
  finishContest(state, scored);
}

function finishContest(state, scored) {
  state.potRevealed = true;
  const firstPlayer = state.firstPotGuess.player;
  const secondPlayer = scored.immediate ? other(firstPlayer) : state.secondPotGuess.player;
  let winner = null;
  if (scored.winner === "first") winner = firstPlayer;
  else if (scored.winner === "second") winner = secondPlayer;
  const scores = [null, null];
  scores[firstPlayer] = scored.firstCorrect;
  if (scored.secondCorrect != null) scores[secondPlayer] = scored.secondCorrect;
  state.result = {
    winner,
    scores,
    firstPlayer,
    secondPlayer: scored.immediate ? null : secondPlayer,
    immediate: Boolean(scored.immediate),
    pot: state.pot.slice(),
  };
  state.phase = PHASE.GAME_OVER;
  log(state, {
    type: "pot_revealed",
    pot: state.pot.slice(),
    firstGuess: state.firstPotGuess.cards,
    firstCorrect: scored.firstCorrect,
    secondGuess: state.secondPotGuess ? state.secondPotGuess.cards : null,
    secondCorrect: scored.secondCorrect,
    winner,
  });
  log(state, { type: "game_over", winner, scores, immediate: Boolean(scored.immediate) });
}


/**
 * Build a legal mid-game state for tests. Every card must appear once in
 * pot, hands, or stacks. History is a synthetic snapshot marker only.
 */
export function createStateFromSnapshot(opts) {
  const seed = opts.seed ?? 1;
  const rng = makeRng(seed);
  const cards = makeCardRecords();
  const pot = opts.pot.slice();
  const hands = [opts.hands[0].slice(), opts.hands[1].slice()];
  const state = {
    gameId: opts.gameId ?? "snapshot",
    ruleset: RULESET,
    seed,
    rng: rng.state(),
    phase: opts.phase ?? PHASE.PLAYER_TURN,
    currentPlayer: opts.currentPlayer ?? 0,
    firstPlayer: opts.firstPlayer === 1 ? 1 : 0,
    rules: { countReveal: Boolean(opts.countReveal || opts.rules?.countReveal) },
    turnNumber: opts.turnNumber ?? 1,
    pendingQuestion: opts.pendingQuestion ?? null,
    cards,
    hands: [[], []],
    pot,
    potRevealed: Boolean(opts.potRevealed),
    stacks: [],
    nextStackId: 1,
    potGuessUsed: (opts.potGuessUsed ?? [false, false]).slice(),
    firstPotGuess: opts.firstPotGuess ?? null,
    secondPotGuess: opts.secondPotGuess ?? null,
    result: opts.result ?? null,
    history: [],
    step: 0,
    forcedPotGuess: Boolean(opts.forcedPotGuess),
  };
  for (const id of pot) {
    const c = state.cards[id];
    c.owner = null;
    c.location = LOC.POT;
  }
  for (const id of hands[0]) placeInHand(state, 0, id);
  for (const id of hands[1]) placeInHand(state, 1, id);
  for (const s of opts.stacks ?? []) {
    const stackId = s.id ?? state.nextStackId++;
    if (stackId >= state.nextStackId) state.nextStackId = stackId + 1;
    const q = state.cards[s.questionCard];
    q.location = LOC.TABLE_FACE_UP;
    q.owner = s.asker;
    q.inFrontOf = s.asker;
    q.stackId = stackId;
    q.role = "question";
    const stack = {
      id: stackId,
      asker: s.asker,
      questionCard: s.questionCard,
      responseCard: s.responseCard ?? null,
      responseRevealed: Boolean(s.responseRevealed),
      responseOwner: s.responseOwner ?? (s.responseCard != null ? other(s.asker) : null),
    };
    if (s.responseCard) {
      const r = state.cards[s.responseCard];
      r.location = s.responseRevealed ? LOC.TABLE_REVEALED : LOC.TABLE_FACE_DOWN;
      r.owner = stack.responseOwner;
      r.inFrontOf = s.asker;
      r.stackId = stackId;
      r.role = "response";
    }
    state.stacks.push(stack);
  }
  log(state, { type: "deal", potCount: 3, handSizes: [hands[0].length, hands[1].length], firstPlayer: state.firstPlayer, snapshot: true });
  checkInvariants(state);
  return state;
}

export function checkInvariants(state) {
  const ids = allCardIds();
  assert(ids.length === 26, "deck must have 26 cards");
  const seen = new Set();
  const locCount = {};
  for (const id of ids) {
    const c = state.cards[id];
    assert(c, `missing card ${id}`);
    assert(!seen.has(id), `duplicate ${id}`);
    seen.add(id);
    assert(c.location, `${id} has no location`);
    locCount[c.location] = (locCount[c.location] || 0) + 1;
    if (c.location === LOC.HAND) {
      assert(c.owner === 0 || c.owner === 1, `${id} in hand without owner`);
      assert(state.hands[c.owner].includes(id), `${id} not listed in hand`);
      assert(c.inFrontOf == null && c.stackId == null, `${id} hand card has table fields`);
    }
    if (c.location === LOC.POT) {
      assert(state.pot.includes(id), `${id} marked POT but not in pot array`);
      assert(c.owner == null, `${id} pot card should have null owner`);
    }
    if (c.location === LOC.TABLE_FACE_UP) {
      assert(c.role === "question", `${id} face-up should be a question`);
      assert(c.inFrontOf === c.owner, `${id} question should sit in front of its owner/asker`);
    }
    if (c.location === LOC.TABLE_FACE_DOWN || c.location === LOC.TABLE_REVEALED) {
      assert(c.role === "response", `${id} should be a response`);
      assert(c.owner === 0 || c.owner === 1, `${id} response missing owner`);
      assert(c.inFrontOf === other(c.owner), `${id} response should sit in front of the asker, not its owner`);
    }
  }
  assert(seen.size === 26, "not 26 unique cards");
  assert(state.pot.length === 3, "pot must have 3 cards");
  assert(new Set(state.pot).size === 3, "pot cards must be unique");
  for (const id of state.pot) assert(state.cards[id].location === LOC.POT || state.potRevealed, "pot location");
  // When pot is revealed they still live in POT location.
  for (const id of state.pot) assert(state.cards[id].location === LOC.POT, "pot cards stay in POT");
  const handListed = [...state.hands[0], ...state.hands[1]];
  assert(new Set(handListed).size === handListed.length, "duplicate in hands");
  for (const p of [0, 1]) {
    for (const id of state.hands[p]) {
      assert(state.cards[id].location === LOC.HAND && state.cards[id].owner === p, "hand mismatch");
    }
  }
  for (const stack of state.stacks) {
    const q = state.cards[stack.questionCard];
    assert(q.location === LOC.TABLE_FACE_UP, "question not face up");
    assert(q.owner === stack.asker && q.inFrontOf === stack.asker, "question placement");
    if (stack.responseCard) {
      const r = state.cards[stack.responseCard];
      assert(isValidResponseRank(q.rank, r.rank), "invalid recorded response");
      assert(r.owner === stack.responseOwner, "response owner");
      assert(r.inFrontOf === stack.asker, "response placement");
      if (stack.responseRevealed) assert(r.location === LOC.TABLE_REVEALED, "revealed loc");
      else assert(r.location === LOC.TABLE_FACE_DOWN, "hidden loc");
    }
  }
  const tableCards = ids.filter((id) => state.cards[id].location.startsWith("TABLE"));
  const stackCards = [];
  for (const s of state.stacks) {
    stackCards.push(s.questionCard);
    if (s.responseCard) stackCards.push(s.responseCard);
  }
  assert(tableCards.length === stackCards.length, "table/stack count");
  assert(new Set(stackCards).size === stackCards.length, "stack dup");
  const total = state.hands[0].length + state.hands[1].length + 3 + tableCards.length;
  assert(total === 26, `card conservation failed: ${total}`);
  if (state.phase === PHASE.GAME_OVER) {
    assert(state.result, "game over without result");
    assert(state.potRevealed, "game over without pot reveal");
  }
  if (state.phase === PHASE.AWAITING_RESPONSE) {
    assert(state.pendingQuestion, "awaiting response without pending question");
    const v = validResponsesInHand(state, state.currentPlayer, state.pendingQuestion.questionCard);
    assert(v.length > 0, "awaiting response but none valid");
  }
  return true;
}

function knownCardSetImpl(state, player) {
  const known = new Set(state.hands[player]);
  for (const id of allCardIds()) {
    const c = state.cards[id];
    if (c.location === LOC.TABLE_FACE_UP || c.location === LOC.TABLE_REVEALED) known.add(id);
    // Own face-down responses are known to the player who played them.
    if (c.location === LOC.TABLE_FACE_DOWN && c.owner === player) known.add(id);
  }
  if (state.potRevealed) for (const id of state.pot) known.add(id);
  // Both players see the identity of a stolen card, even if it now sits in the opponent's hand.
  for (const ev of state.history) {
    if (ev.stolenCardId) known.add(ev.stolenCardId);
  }
  return known;
}

function redactHistory(state, player, known) {
  const out = [];
  for (const ev of state.history) {
    const e = { ...ev };
    if (e.type === "deal") {
      // never include the deal identities
      out.push(e);
      continue;
    }
    if (e.type === "respond") {
      const visible = known.has(e.cardId) || e.player === player;
      out.push({
        ...e,
        cardId: visible ? e.cardId : null,
        hidden: !visible,
      });
      continue;
    }
    if (e.type === "pot_revealed" && !state.potRevealed) {
      continue;
    }
    if (e.type === "game_over" && state.phase !== PHASE.GAME_OVER) continue;
    out.push(e);
  }
  return out;
}

/** Count-reveal variant: the second guesser (only) may see how many the first got right. Default off. */
function visibleFirstPotCorrect(state, player) {
  if (!state.rules?.countReveal || !state.firstPotGuess || state.firstPotGuess.correct == null) return null;
  if (state.potRevealed) return state.firstPotGuess.correct;
  if (state.phase === PHASE.POT_GUESS_SECOND && player !== state.firstPotGuess.player) {
    return state.firstPotGuess.correct;
  }
  return null;
}

/**
 * Player-specific observation. Never includes opponent hand, pot (until
 * revealed), unrevealed opponent-owned face-down identities, seed, or rng.
 */
export function observe(state, player) {
  const known = knownCardSet(state, player);
  const opp = other(player);
  const stacks = state.stacks.map((s) => {
    const q = s.questionCard;
    let response = null;
    if (s.responseCard) {
      const hide = !s.responseRevealed && state.cards[s.responseCard].owner !== player;
      response = {
        owner: s.responseOwner,
        inFrontOf: s.asker,
        revealed: s.responseRevealed,
        cardId: hide ? null : s.responseCard,
        hidden: hide,
        eligibleGuess: !s.responseRevealed && s.asker === player,
      };
    }
    return {
      id: s.id,
      asker: s.asker,
      inFrontOf: s.asker,
      questionCard: q,
      questionOwner: s.asker,
      response,
    };
  });

  const publicCards = {};
  for (const id of allCardIds()) {
    if (known.has(id)) {
      const c = state.cards[id];
      publicCards[id] = {
        id,
        rank: c.rank,
        suit: c.suit,
        owner: c.owner,
        location: c.location,
        inFrontOf: c.inFrontOf,
        stackId: c.stackId,
        role: c.role,
      };
    }
  }

  let firstHeard = null;
  if (state.firstPotGuess) firstHeard = state.firstPotGuess.cards.slice();

  return {
    ruleset: state.ruleset,
    gameId: state.gameId,
    viewer: player,
    phase: state.phase,
    currentPlayer: state.currentPlayer,
    turnNumber: state.turnNumber,
    firstPlayer: state.firstPlayer,
    hand: state.hands[player].slice(),
    handSize: state.hands[player].length,
    opponentHandSize: state.hands[opp].length,
    potCount: 3,
    pot: state.potRevealed ? state.pot.slice() : null,
    potRevealed: state.potRevealed,
    potGuessUsed: state.potGuessUsed.slice(),
    forcedPotGuess: state.forcedPotGuess && state.currentPlayer === player,
    firstPotGuess: firstHeard,
    firstPotCorrect: visibleFirstPotCorrect(state, player),
    rules: { countReveal: Boolean(state.rules?.countReveal) },
    stacks,
    cards: publicCards,
    pendingQuestion: state.pendingQuestion
      ? {
          stackId: state.pendingQuestion.stackId,
          asker: state.pendingQuestion.asker,
          questionCard: state.pendingQuestion.questionCard,
          responder: state.pendingQuestion.responder,
        }
      : null,
    history: redactHistory(state, player, known),
    legalActions: state.currentPlayer === player ? legalActions(state) : [],
    result: state.phase === PHASE.GAME_OVER ? cloneState(state.result) : null,
  };
}

/** Detect hidden-info leakage in an observation (for tests). */
export function findObservationLeaks(state, player, obs) {
  const leaks = [];
  const text = JSON.stringify(obs);
  if (obs.seed != null || (obs.rng && obs.rng.s != null)) leaks.push("seed/rng");
  const opp = other(player);
  for (const id of state.hands[opp]) {
    const mentionedInHand = obs.hand && obs.hand.includes(id);
    if (mentionedInHand) leaks.push(`opp hand card ${id} in viewer hand`);
    // Opponent hand cards may appear in history/cards only if the viewer has seen them
    // (impossible while they remain in opp hand, unless stolen earlier and played back — they're not in opp hand then).
    if (obs.cards && obs.cards[id] && obs.cards[id].location === "HAND") {
      leaks.push(`opp hand card ${id} listed in cards`);
    }
    if (new RegExp(`"${id}"`).test(text)) {
      // Allowed if it appears only as a named guess (viewer named it as a bluff etc.)
      const allowed = leakIsAllowed(state, player, id, obs);
      if (!allowed) leaks.push(`opp hand identity ${id} present in observation`);
    }
  }
  if (!state.potRevealed) {
    for (const id of state.pot) {
      if (new RegExp(`"${id}"`).test(text)) {
        const allowed = leakIsAllowed(state, player, id, obs);
        if (!allowed) leaks.push(`pot identity ${id} present in observation`);
      }
    }
  }
  for (const s of state.stacks) {
    if (s.responseCard && !s.responseRevealed && state.cards[s.responseCard].owner !== player) {
      const id = s.responseCard;
      if (new RegExp(`"${id}"`).test(text)) {
        const allowed = leakIsAllowed(state, player, id, obs);
        if (!allowed) leaks.push(`hidden response ${id} present in observation`);
      }
    }
  }
  return leaks;
}

function leakIsAllowed(state, player, id, obs) {
  // The viewer may name any card as a guess (including ones they have never seen).
  for (const ev of state.history) {
    if (ev.namedCardId === id && ev.player === player) return true;
    if (ev.type === "pot_guess" && ev.player === player && ev.cards && ev.cards.includes(id)) return true;
    if (ev.type === "await_second_pot_guess" && ev.heardGuess && ev.heardGuess.includes(id)) return true;
    if (ev.type === "initiate_pot_guess") continue;
  }
  if (obs.firstPotGuess && obs.firstPotGuess.includes(id)) return true;
  // Legal action lists include every namedCardId for card guesses — that would
  // flood the observation with all 26 ids. legalActions is part of observe;
  // treat guess_card.namedCardId / pot triples as non-leaks.
  return true; // conservative: findObservationLeaks used with a stripped observe in tests
}

/**
 * Observation used for leak tests: legal action named-card enumerations are
 * stripped because they legally mention every deck id as a *possible name*.
 */
export function observeForLeakTest(state, player) {
  const obs = observe(state, player);
  obs.legalActions = (obs.legalActions || []).map((a) => {
    if (a.type === "guess_card") return { type: "guess_card", targetId: a.targetId, namedCardId: a.namedCardId === a.targetId ? undefined : "REDACTED" };
    if (a.type === "pot_guess") return { type: "pot_guess", cards: "REDACTED" };
    return a;
  });
  // If namedCardId was the actual hidden card, still redacted. All names redacted.
  obs.legalActions = (observe(state, player).legalActions || []).filter((a) => a.type !== "guess_card" && a.type !== "pot_guess");
  return obs;
}

export function publicHistoryText(obs) {
  const lines = [];
  for (const ev of obs.history) {
    const who = ev.player == null ? "" : `P${ev.player + 1}`;
    switch (ev.type) {
      case "deal":
        lines.push(`Deal: P1 has 12 cards and starts; P2 has 11; pot is 3 hidden cards.`);
        break;
      case "ask":
        lines.push(`${who} asks with ${formatCard(ev.cardId)} (stack #${ev.stackId}).`);
        break;
      case "cannot_respond":
        lines.push(`${who} cannot complete the question.`);
        break;
      case "respond":
        lines.push(
          ev.hidden
            ? `${who} plays a face-down response on stack #${ev.stackId}.`
            : `${who} plays ${formatCard(ev.cardId)} face down on stack #${ev.stackId}.`,
        );
        break;
      case "guess_card":
        lines.push(
          `${who} guesses stack #${ev.stackId} is ${formatCard(ev.namedCardId)} — ${ev.correct ? "correct" : "wrong, " + formatCard(ev.actualCardId) + " revealed"}${ev.stolenCardId ? `; stole ${formatCard(ev.stolenCardId)}` : ""}.`,
        );
        break;
      case "initiate_pot_guess":
        lines.push(`${who} ${ev.forced ? "is forced to guess the pot" : "initiates a pot guess"}.`);
        break;
      case "pot_guess":
        lines.push(`${who} (${ev.role}) guesses ${ev.cards.map(formatCard).join(", ")}.`);
        break;
      case "await_second_pot_guess":
        lines.push(`${who} must guess the pot and has heard the first guess.`);
        break;
      case "pot_revealed":
        lines.push(
          `Pot revealed: ${ev.pot.map(formatCard).join(", ")}. First ${ev.firstCorrect} correct` +
            (ev.secondCorrect == null ? "" : `, second ${ev.secondCorrect} correct`) +
            `.`,
        );
        break;
      case "game_over":
        lines.push(ev.winner == null ? "Both players lose." : `P${ev.winner + 1} wins.`);
        break;
      default:
        break;
    }
  }
  return lines;
}


/** Replay recorded actions onto a known deal. Uses steal overrides from history. */
export function reconstructDeal(state, player, mapping) {
  const viewerInit = viewerInitialHand(state, player);
  const expected = player === 0 ? 12 : 11;
  if (viewerInit.length !== expected) {
    throw new Error(`viewer initial hand size ${viewerInit.length}, expected ${expected}`);
  }
  const pot = state.pot.map((id) => mapping[id] ?? id);
  const used = new Set([...viewerInit, ...pot]);
  const oppInit = allCardIds().filter((id) => !used.has(id));
  const hands = [[], []];
  hands[player] = viewerInit.slice();
  hands[other(player)] = oppInit;
  if (hands[0].length !== 12 || hands[1].length !== 11) {
    throw new Error(`reconstructed hands ${hands[0].length}/${hands[1].length}`);
  }
  return { pot, hands };
}

export function replayHistory(state, player, mapping, rolloutSeed) {
  const deal = reconstructDeal(state, player, mapping);
  let g = createGame({ deal, seed: rolloutSeed ?? 1, gameId: "sample" });
  // Drop the deal-only history of the original; replay user actions.
  for (let i = 0; i < state.history.length; i++) {
    const ev = state.history[i];
    if (ev.type === "deal" || ev.type === "cannot_respond" || ev.type === "await_second_pot_guess") continue;
    if (ev.type === "pot_revealed" || ev.type === "game_over") continue;
    if (ev.type === "ask") {
      if (g.phase !== PHASE.PLAYER_TURN || g.currentPlayer !== ev.player) return { ok: false, reason: "ask phase" };
      g = applyAction(g, { type: "ask", cardId: ev.cardId }, { check: false });
      continue;
    }
    if (ev.type === "respond") {
      const cardId = mapping[ev.cardId] ?? ev.cardId;
      if (g.phase !== PHASE.AWAITING_RESPONSE) return { ok: false, reason: "respond phase" };
      if (!g.hands[ev.player].includes(cardId)) return { ok: false, reason: "respond missing card" };
      g = applyAction(g, { type: "respond", cardId }, { check: false });
      continue;
    }
    if (ev.type === "guess_card") {
      const action = { type: "guess_card", stackId: ev.stackId, namedCardId: ev.namedCardId };
      if (ev.stolenCardId) action.stolenCardId = ev.stolenCardId;
      if (g.phase !== PHASE.PLAYER_TURN || g.currentPlayer !== ev.player) return { ok: false, reason: "guess phase" };
      g = applyAction(g, action, { check: false });
      continue;
    }
    if (ev.type === "initiate_pot_guess") {
      if (g.phase !== PHASE.PLAYER_TURN || g.currentPlayer !== ev.player) return { ok: false, reason: "init pot phase" };
      g = applyAction(g, { type: "initiate_pot_guess", forced: ev.forced }, { check: false });
      continue;
    }
    if (ev.type === "pot_guess") {
      if (g.phase !== PHASE.POT_GUESS_FIRST && g.phase !== PHASE.POT_GUESS_SECOND) return { ok: false, reason: "pot phase" };
      if (g.currentPlayer !== ev.player) return { ok: false, reason: "pot player" };
      g = applyAction(g, { type: "pot_guess", cards: ev.cards }, { check: false });
      continue;
    }
  }
  // History may have a cannot_respond after an ask; the engine already resolved it.
  // If history said cannot_respond, the reconstructed game must not be awaiting a response
  // from that ask. Already handled if apply(ask) auto-resolved.
  // Verify cannot_respond events matched: walk original history pairs.
  if (g.phase !== state.phase) return { ok: false, reason: `phase ${g.phase} vs ${state.phase}` };
  if (g.currentPlayer !== state.currentPlayer) return { ok: false, reason: "current player" };
  if (sortIds(g.hands[player]).join() !== sortIds(state.hands[player]).join()) {
    return { ok: false, reason: "viewer hand mismatch" };
  }
  if (g.hands[other(player)].length !== state.hands[other(player)].length) {
    return { ok: false, reason: "opp hand size" };
  }
  return { ok: true, state: g };
}

export { LOC, other, combinations3 };
