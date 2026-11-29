/** BAYES deck and official response table (rules v1.3). */

export const RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"];
export const SUITS = ["S", "C"];
export const SUIT_NAME = { S: "spades", C: "clubs" };
export const RANK_NAME = {
  A: "Ace",
  2: "2",
  3: "3",
  4: "4",
  5: "5",
  6: "6",
  7: "7",
  8: "8",
  9: "9",
  10: "10",
  J: "Jack",
  Q: "Queen",
  K: "King",
};
export const RANK_VALUE = {
  A: 1,
  2: 2,
  3: 3,
  4: 4,
  5: 5,
  6: 6,
  7: 7,
  8: 8,
  9: 9,
  10: 10,
  J: 11,
  Q: 12,
  K: 13,
};

/** Official table: valid response ranks for each question rank. */
export const RESPONSE_RANKS = {
  A: ["A", "9", "J"],
  2: ["2", "8", "Q"],
  3: ["3", "7", "K"],
  4: ["4", "6"],
  5: ["5"],
  6: ["4", "6"],
  7: ["3", "7"],
  8: ["2", "8"],
  9: ["A", "9"],
  10: ["10"],
  J: ["A", "J"],
  Q: ["2", "Q"],
  K: ["3", "K"],
};

export function cardId(rank, suit) {
  return `${rank}${suit}`;
}

export function parseCardId(id) {
  const suit = id[id.length - 1];
  const rank = id.slice(0, -1);
  return { id, rank, suit, value: RANK_VALUE[rank] };
}

export function allCardIds() {
  const ids = [];
  for (const rank of RANKS) {
    for (const suit of SUITS) ids.push(cardId(rank, suit));
  }
  return ids;
}

export function makeDeck() {
  return allCardIds().map((id) => {
    const { rank, suit, value } = parseCardId(id);
    return { id, rank, suit, value };
  });
}

export function isValidResponseRank(questionRank, responseRank) {
  return RESPONSE_RANKS[questionRank].includes(responseRank);
}

export function isValidResponse(questionCard, responseCard) {
  const q = typeof questionCard === "string" ? parseCardId(questionCard).rank : questionCard.rank;
  const r = typeof responseCard === "string" ? parseCardId(responseCard).rank : responseCard.rank;
  return isValidResponseRank(q, r);
}

export function validResponseRanks(questionRank) {
  return RESPONSE_RANKS[questionRank].slice();
}

/** Independent check from the three pairing rules (must match the official table). */
export function pairsByRules(qRank, rRank) {
  const a = RANK_VALUE[qRank];
  const b = RANK_VALUE[rRank];
  return a + b === 10 || Math.abs(a - b) === 10 || a === b;
}

export function formatCard(id) {
  const { rank, suit } = parseCardId(id);
  return `${RANK_NAME[rank]} of ${suit === "S" ? "Spades" : "Clubs"}`;
}

export function shortCard(id) {
  const { rank, suit } = parseCardId(id);
  return `${rank}${suit === "S" ? "♠" : "♣"}`;
}
