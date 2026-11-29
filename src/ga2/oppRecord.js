/**
 * Raw opponent facts carried across games within a match. Pure tallies of
 * events the viewer actually observed (public history and the revealed result
 * of each game). No style labels, no inferred intent, no hidden-hand data.
 */
import { RANKS, parseCardId } from "../cards.js";

export function emptyOppRec() {
  return {
    games: 0,
    potInits: 0, // times the opponent initiated a pot guess (voluntary or forced)
    initTurnSum: 0,
    lastInitTurn: 0,
    potResolved: 0, // games where the opponent's pot guess was scored
    potCardsSum: 0, // cards right on those guesses (revealed at game end)
    lastPotCards: 0,
    cg: 0, // card guesses the opponent made
    cgHit: 0, // ... that were correct (the target card is revealed)
    askRanks: new Array(13).fill(0), // ranks of the cards they asked with
    askN: 0,
  };
}

function rankIx(id) {
  const i = RANKS.indexOf(parseCardId(id).rank);
  return i < 0 ? 0 : i;
}

/** Update `rec` (the viewer's record of `opp`) from one finished game. */
export function updateOppRec(rec, game, opp) {
  if (!rec) return rec;
  rec.games += 1;
  const history = (game.state && game.state.history) || game.history || [];
  let sawInit = false;
  for (const ev of history) {
    if (ev.player !== opp) continue;
    if (ev.type === "ask" && ev.cardId) {
      rec.askN += 1;
      rec.askRanks[rankIx(ev.cardId)] += 1;
    } else if (ev.type === "initiate_pot_guess") {
      sawInit = true;
      rec.potInits += 1;
      rec.initTurnSum += ev.turnNumber || 0;
      rec.lastInitTurn = ev.turnNumber || 0;
    } else if (ev.type === "guess_card") {
      rec.cg += 1;
      if (ev.correct === true) rec.cgHit += 1;
    }
  }
  if (!sawInit && game.potGuesserFirst === opp && game.firstPotTurn != null) {
    rec.potInits += 1;
    rec.initTurnSum += game.firstPotTurn;
    rec.lastInitTurn = game.firstPotTurn;
  }
  let cards = null;
  if (game.potGuesserFirst === opp && game.firstCorrect != null) cards = game.firstCorrect;
  else if (game.potGuesserSecond === opp && game.secondCorrect != null) cards = game.secondCorrect;
  if (cards != null) {
    rec.potResolved += 1;
    rec.potCardsSum += cards;
    rec.lastPotCards = cards;
  }
  return rec;
}
