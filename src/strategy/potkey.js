/**
 * Canonical pot key: card ids sorted (default string order) and joined with ",".
 * Pure speedup of `cards.slice().sort().join(",")` (hot in belief/pot code): identical output,
 * no allocation for the common 3-string case.
 */
export function potKey(cards) {
  if (cards.length === 3) {
    let a = cards[0], b = cards[1], c = cards[2], t;
    if (typeof a === "string" && typeof b === "string" && typeof c === "string") {
      if (a > b) { t = a; a = b; b = t; }
      if (b > c) { t = b; b = c; c = t; }
      if (a > b) { t = a; a = b; b = t; }
      return a + "," + b + "," + c;
    }
  }
  return cards.slice().sort().join(",");
}
