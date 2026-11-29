/**
 * Play-menu opponent catalog and STE-100 descriptions.
 * Play facts come from logs/ga2-guess-timing.md (commit 7018684),
 * logs/ga2-elo.md, src/eloRatings.js, and handmade bot code.
 * Do not invent guess timing or bluff rates that were not measured.
 */
import { DIFFICULTY } from "./ai.js";
import { GROUPS_V1_SPEC, GROUPS_V2_SPEC, GROUPS_V3_SPEC, GROUPS_V4_SPEC } from "./strategy/groupsBot.js";
import { SITE_RATINGS, RATINGS_AS_OF_GEN } from "./eloRatings.js";
import { houseRating, formatHouseEloLine, HOUSE_ELO_METHOD_NOTE, displayElo as displayHouseElo, HOUSE_ELO_AS_OF_GEN } from "./houseRatings.js";
import { RUSHER_SPEC, SLOW_SPEC, blufferChooseAction, rusherChooseAction, slowChooseAction } from "./handmadeBots.js";
import { CHAMP_META } from "./ga2/champCatalog.js";
import { champLabel, champSummary, champDescription } from "./ga2/champStyle.js";

/** Round a rating to a whole Elo for display. */
export function displayElo(value) {
  if (value == null || Number.isNaN(Number(value))) return null;
  return Math.round(Number(value));
}

/** @deprecated use houseRating / formatHouseEloLine */
export function bakedElo(id, region = "winloss") {
  const row = houseRating(id, region);
  return row ? displayElo(row.rating) : null;
}

/** @deprecated summaries no longer embed a single-mode number */
export function ratingTag(id, { region = "winloss" } = {}) {
  const row = houseRating(id, region);
  if (!row) return "";
  return formatHouseEloLine(id, region) + ".";
}

export function bakedSingleGameLine(id) {
  return houseEloSentence(id, "winloss", "single-game");
}

export function ladderEloLine(idOrN, region) {
  if (typeof idOrN === "string") return houseEloSentence(idOrN, region, region === "winloss" ? "single-game" : region);
  return null;
}

export function houseEloSentence(id, region, label) {
  const row = houseRating(id, region);
  if (!row) return null;
  const elo = displayElo(row.rating);
  const ci = displayElo(row.ci95);
  const name = label || (region === "winloss" ? "single-game" : region);
  const ciBit = ci ? ` plus or minus ${ci}` : "";
  const asof = row.current ? "" : (row.gen != null ? ` at generation ${row.gen}` : "");
  return `Its house-player ${name} Elo is ${elo}${ciBit}${asof}.`;
}

export function houseEloDescriptionLines(id) {
  const lines = [];
  for (const [region, label] of [["winloss", "single-game"], ["points", "points"], ["perfect", "perfect"]]) {
    const s = houseEloSentence(id, region, label);
    if (s) lines.push(s);
  }
  if (!lines.length) lines.push("It does not yet have a house-player Elo.");
  return lines;
}

export { HOUSE_ELO_METHOD_NOTE, HOUSE_ELO_AS_OF_GEN, formatHouseEloLine, houseRating };

function bot(entry) {
  if (Array.isArray(entry.description)) {
    entry.description = entry.description.filter((s) => typeof s === "string" && s);
    if (entry.id && entry.id !== "mystery") {
      const have = entry.description.some((s) => /house-player/.test(s));
      if (!have) entry.description = entry.description.concat(houseEloDescriptionLines(entry.id));
    }
  }
  return entry;
}

export const OPPONENTS = {
  random: bot({
    id: "random",
    playable: true,
    kind: "handmade",
    group: "simple",
    groupTitle: "Handmade — simple bots",
    label: "Random",
    summary: "Plays at random. This bot is a baseline.",
    description: [
      "This bot is the random baseline.",
      "It is handmade, not a trained net.",
      "It plays at random.",
      "It picks any legal move with equal chance.",
      "That includes asks, answers, card guesses, and pot guesses.",
      "It may guess the pot at any legal moment.",
      "We do not have a measured guess time for this bot.",
    ],
    spec: () => DIFFICULTY.random,
  }),
  mystery: bot({
    id: "mystery",
    playable: true,
    mystery: true,
    kind: "handmade",
    group: "mix",
    groupTitle: "Handmade — surprise",
    label: "Mystery / random strategy",
    summary: "Picks one of the bots you check, at random, when the game starts.",
    description: [
      "This entry picks one playable bot at random when the game starts.",
      "You choose which bots may be picked.",
      "The name of the picked bot stays hidden until the game ends.",
      "This entry is handmade.",
      "It is not a trained bot.",
    ],
  }),
  easy: bot({
    id: "easy",
    playable: true,
    kind: "handmade",
    group: "simple",
    groupTitle: "Handmade — simple bots",
    label: "Rule-of-thumb (Easy)",
    summary: `Follows a short set of fixed rules.`,
    description: [
      "This bot is handmade.",
      "It is the easy rule-of-thumb bot, not a trained net.",
      "It follows a short set of fixed rules.",
      "It does not try many possible hidden deals.",
      "We do not have a measured guess time for this bot.",
      "We do not have a measured bluff rate for this bot.",
    ],
    spec: () => DIFFICULTY.easy,
  }),
  medium: bot({
    id: "medium",
    playable: true,
    kind: "handmade",
    group: "simple",
    groupTitle: "Handmade — simple bots",
    label: "Sampler (Medium)",
    summary: `Tries a sample of 32 hidden deals.`,
    description: [
      "This bot is handmade.",
      "It is the medium sampler, not a trained net.",
      "It tries a sample of 32 possible hidden deals.",
      "It tests two short plays on each sample.",
      "We do not have a measured guess time for this bot.",
      "We do not have a measured bluff rate for this bot.",
    ],
    spec: () => DIFFICULTY.medium,
  }),
  hard: bot({
    id: "hard",
    playable: true,
    kind: "handmade",
    group: "simple",
    groupTitle: "Handmade — simple bots",
    label: "Deep sampler (Hard)",
    summary: `Tries a sample of 48 hidden deals.`,
    description: [
      "This bot is handmade.",
      "It is the hard sampler, not a trained net.",
      "It uses the same method as Sampler (Medium).",
      "It tries a sample of 48 possible hidden deals.",
      "It tests three short plays on each sample.",
      "We do not have a measured guess time for this bot.",
      "We do not have a measured bluff rate for this bot.",
    ],
    spec: () => DIFFICULTY.hard,
  }),
  groups: bot({
    id: "groups",
    playable: true,
    kind: "handmade",
    group: "trackers",
    groupTitle: "Handmade — group trackers",
    label: "Group tracker (v1)",
    summary: `Waits about 5 turns and asks about 3 questions. Starts the pot in 52% of single games.`,
    description: [
      "This bot is a handmade group tracker, version 1.",
      "It is the training anchor.",
      "In single games, it waits about 5 of its own turns before it guesses the pot.",
      "It asks about 3 questions before that first guess.",
      "It starts the pot guess in 52 percent of single games.",
      "It does not use a special bluff rule.",
    ],
    spec: () => GROUPS_V1_SPEC,
  }),
  rusher: bot({
    id: "rusher",
    playable: true,
    kind: "handmade",
    group: "trackers",
    groupTitle: "Handmade — group trackers",
    label: "Rusher",
    summary: `Often guesses first after about 1.8 turns. Asks few questions.`,
    description: [
      "This bot is a handmade variant of the group tracker, version 1.",
      "The rules let it guess the pot from turn 2 with a low bar.",
      "In single games, it waits about 1.8 of its own turns before it guesses the pot.",
      "It asks about 0.5 questions before that first guess.",
      "It starts the pot guess in 91 percent of single games.",
      "It guesses on its first turn in 55 percent of those games.",
      "It does not use a special bluff rule.",
    ],
    spec: () => RUSHER_SPEC,
    choose: rusherChooseAction,
  }),
  slow: bot({
    id: "slow",
    playable: true,
    kind: "handmade",
    group: "trackers",
    groupTitle: "Handmade — group trackers",
    label: "Slow",
    summary: `Waits a long time. Starts the pot in 19% of single games.`,
    description: [
      "This bot is a handmade variant of the group tracker, version 1.",
      "The rules make it wait a long time before it guesses the pot.",
      "In single games, it waits about 7.6 of its own turns when it does guess.",
      "It asks about 5 questions before that first guess.",
      "It starts the pot guess in 19 percent of single games.",
      "It never starts the pot guess in 81 percent of single games.",
      "It does not use a special bluff rule.",
    ],
    spec: () => SLOW_SPEC,
    choose: slowChooseAction,
  }),
  bluffer: bot({
    id: "bluffer",
    playable: true,
    kind: "handmade",
    group: "trackers",
    groupTitle: "Handmade — group trackers",
    label: "Bluffer",
    summary: `Same as the group tracker, with some bluff card guesses.`,
    description: [
      "This bot is a handmade variant of the group tracker, version 1.",
      "On some turns, it names a card from its own hand as a bluff.",
      "It does this on about 35 percent of turns when it holds more than two cards.",
      "We do not have a measured pot-guess time for this bot.",
    ],
    spec: () => GROUPS_V1_SPEC,
    choose: blufferChooseAction,
  }),
  "groups-v2": bot({
    id: "groups-v2",
    playable: true,
    kind: "handmade",
    group: "trackers",
    groupTitle: "Handmade — group trackers",
    label: "Group tracker + counts (v2)",
    summary: `Group tracker with remaining-answer counts and earlier pot timing.`,
    description: [
      "This bot is a handmade group tracker, version 2.",
      "It also tracks how many answers remain for each group.",
      "The rules let it guess the pot from turn 5, with a lower bar than version 1.",
      "We do not have a measured guess time for this bot.",
      "We do not have a measured bluff rate for this bot.",
    ],
    spec: () => GROUPS_V2_SPEC,
  }),
  "groups-v3": bot({
    id: "groups-v3",
    playable: true,
    kind: "handmade",
    group: "lookahead",
    groupTitle: "Handmade — look-ahead",
    label: "Look-ahead (v3)",
    summary: `Scores each legal move with a short test of hidden deals.`,
    description: [
      "This bot is a handmade look-ahead bot, version 3.",
      "It scores each legal move by a short test of likely hidden deals.",
      "The rules let it guess the pot from turn 4.",
      "We do not have a measured guess time for this bot.",
      "We do not have a measured bluff rate for this bot.",
    ],
    spec: () => GROUPS_V3_SPEC,
  }),
  "groups-v3-match": bot({
    id: "groups-v3-match",
    playable: true,
    kind: "handmade",
    group: "lookahead",
    groupTitle: "Handmade — look-ahead",
    label: "Look-ahead, match score (v3)",
    summary: `Same look-ahead, aimed at a two-game match score.`,
    description: [
      "This bot uses the same look-ahead method as version 3.",
      "It tries to raise its card margin over a two-game match.",
      "The play page still runs one game.",
      "We do not have a measured guess time for this bot.",
      "We do not have a measured bluff rate for this bot.",
      "This rating is an estimate from version 3.",
    ],
    spec: () => ({ ...GROUPS_V3_SPEC, objective: "match", label: "groups-v3-match" }),
  }),
  "groups-v3-house": bot({
    id: "groups-v3-house",
    playable: true,
    kind: "handmade",
    group: "lookahead",
    groupTitle: "Handmade — look-ahead",
    label: "Look-ahead, house score (v3)",
    summary: `Same look-ahead, with a slight house-score bias.`,
    description: [
      "This bot uses the same look-ahead method as version 3.",
      "It still tries to raise its card margin.",
      "It also slightly prefers fewer unnamed pot cards.",
      "The play page still runs one game.",
      "We do not have a measured guess time for this bot.",
      "We do not have a measured bluff rate for this bot.",
      "This rating is an estimate from version 3.",
    ],
    spec: () => ({ ...GROUPS_V3_SPEC, objective: "house", label: "groups-v3-house" }),
  }),
  "groups-v4": bot({
    id: "groups-v4",
    playable: true,
    kind: "handmade",
    group: "lookahead",
    groupTitle: "Handmade — look-ahead",
    label: "Look-ahead tracker (v4)",
    summary: `Uses version 1 pot timing and look-ahead on other moves.`,
    description: [
      "This bot is a handmade look-ahead tracker, version 4.",
      "It uses version 1 timing for pot guesses.",
      "It names its best estimate of the pot.",
      "It uses look-ahead only for asks, answers, and card guesses.",
      "We do not have a measured guess time for this bot.",
      "We do not have a measured bluff rate for this bot.",
    ],
    spec: () => GROUPS_V4_SPEC,
  }),

  "wi-champs-8341": bot({
    id: "wi-champs-8341",
    playable: false,
    kind: "evolved",
    ladderElo: 1522,
    region: "winloss",
    group: "evolved-winloss",
    groupTitle: "Evolved — single game (not in this play file)",
    label: "wi-champs-8341",
    summary: "From a v1 seed, now on the champs island. Waits about 5 turns. Elo 1522.",
    description: [
      "This bot comes from a v1 seed.",
      "It moved to the champs island.",
      "It is not from a later clone injection.",
      "In single games, it waits about 5 of its own turns before it guesses the pot.",
      "It asks about 3.2 questions before that first guess.",
      "It starts the pot guess in 51 percent of single games.",
      "It never starts the pot guess in 49 percent of single games.",
      "This evolved bot is not in the play file, so you cannot play it here.",
    ],
  }),
  "wi-mixed-8189": bot({
    id: "wi-mixed-8189",
    playable: false,
    kind: "evolved",
    ladderElo: 1577,
    region: "winloss",
    group: "evolved-winloss",
    groupTitle: "Evolved — single game (not in this play file)",
    label: "wi-mixed-8189",
    summary: "From a mixed-island seed. Guesses on turn 1 with no questions. Elo 1577.",
    description: [
      "This bot comes from a mixed-island seed.",
      "The first teacher is not recorded.",
      "It did not move to another island.",
      "In single games, it guesses the pot on its first turn.",
      "It asks no questions before that guess.",
      "It starts the pot guess in 100 percent of single games.",
      "This evolved bot is not in the play file, so you cannot play it here.",
    ],
  }),
  "wi-hard-8321": bot({
    id: "wi-hard-8321",
    playable: false,
    kind: "evolved",
    ladderElo: 1558,
    region: "winloss",
    group: "evolved-winloss",
    groupTitle: "Evolved — single game (not in this play file)",
    label: "wi-hard-8321",
    summary: "From a hard-island seed. Guesses on turn 1 with no questions. Elo 1558.",
    description: [
      "This bot comes from a hard-island seed.",
      "It did not move to another island.",
      "In single games, it guesses the pot on its first turn.",
      "It asks no questions before that guess.",
      "It starts the pot guess in 100 percent of single games.",
      "This evolved bot is not in the play file, so you cannot play it here.",
    ],
  }),
  "po-mixed-8237": bot({
    id: "po-mixed-8237",
    playable: false,
    kind: "evolved",
    ladderElo: 1481,
    region: "points",
    group: "evolved-points",
    groupTitle: "Evolved — points (not in this play file)",
    label: "po-mixed-8237",
    summary: "Clone of v2, injected at generation 20. Waits about 4.1 turns. Elo 1481.",
    description: [
      "This bot is a clone of v2.",
      "It was injected at generation 20.",
      "It evolved on the mixed island.",
      "In the points region, it waits about 4.1 of its own turns before it guesses the pot.",
      "It asks about 1.9 questions before that first guess.",
      "It starts the pot guess in 61 percent of games.",
      "This evolved bot is not in the play file, so you cannot play it here.",
    ],
  }),
  "po-champs-8071": bot({
    id: "po-champs-8071",
    playable: false,
    kind: "evolved",
    ladderElo: 1456,
    region: "points",
    group: "evolved-points",
    groupTitle: "Evolved — points (not in this play file)",
    label: "po-champs-8071",
    summary: "From a champs-island seed. Almost never starts the pot guess. Elo 1456.",
    description: [
      "This bot comes from a champs-island seed.",
      "The first teacher is not recorded.",
      "It did not move to another island.",
      "In the points region, it almost never starts the pot guess.",
      "It starts the pot guess in 7 percent of games.",
      "When it does guess, the guess is often forced.",
      "This evolved bot is not in the play file, so you cannot play it here.",
    ],
  }),
  "po-v1-8204": bot({
    id: "po-v1-8204",
    playable: false,
    kind: "evolved",
    ladderElo: 1455,
    region: "points",
    group: "evolved-points",
    groupTitle: "Evolved — points (not in this play file)",
    label: "po-v1-8204",
    summary: "From a v1 seed. Waits about 4.6 turns. Starts the pot in 48% of games. Elo 1455.",
    description: [
      "This bot comes from a v1 seed.",
      "It is not from a later clone injection.",
      "It did not move to another island.",
      "In the points region, it waits about 4.6 of its own turns when it does guess.",
      "It asks about 2.4 questions before that first guess.",
      "It starts the pot guess in 48 percent of games.",
      "This evolved bot is not in the play file, so you cannot play it here.",
    ],
  }),
  "pe-mixed-8135": bot({
    id: "pe-mixed-8135",
    playable: false,
    kind: "evolved",
    ladderElo: 1566,
    region: "perfect",
    group: "evolved-perfect",
    groupTitle: "Evolved — perfect (not in this play file)",
    label: "pe-mixed-8135",
    summary: "Clone of slow, injected at generation 23. Almost never starts the pot. Elo 1566.",
    description: [
      "This bot is a clone of slow.",
      "It was injected at generation 23.",
      "It evolved on the mixed island.",
      "In the perfect region, it almost never starts the pot guess.",
      "It starts the pot guess in 4 percent of games.",
      "This evolved bot is not in the play file, so you cannot play it here.",
    ],
  }),
  "pe-v1-8417": bot({
    id: "pe-v1-8417",
    playable: false,
    kind: "evolved",
    ladderElo: 1563,
    region: "perfect",
    group: "evolved-perfect",
    groupTitle: "Evolved — perfect (not in this play file)",
    label: "pe-v1-8417",
    summary: "Clone of v1, injected at generation 23. Almost never starts the pot. Elo 1563.",
    description: [
      "This bot is a clone of v1.",
      "It was injected at generation 23.",
      "It evolved on the v1 island.",
      "In the perfect region, it almost never starts the pot guess.",
      "It starts the pot guess in 5 percent of games.",
      "This evolved bot is not in the play file, so you cannot play it here.",
    ],
  }),
  "pe-champs-8443": bot({
    id: "pe-champs-8443",
    playable: false,
    kind: "evolved",
    ladderElo: 1506,
    region: "perfect",
    group: "evolved-perfect",
    groupTitle: "Evolved — perfect (not in this play file)",
    label: "pe-champs-8443",
    summary: "From a champs-island seed. Almost never starts the pot guess. Elo 1506.",
    description: [
      "This bot comes from a champs-island seed.",
      "The first teacher is not recorded.",
      "It did not move to another island.",
      "In the perfect region, it almost never starts the pot guess.",
      "It starts the pot guess in 8 percent of games.",
      "This evolved bot is not in the play file, so you cannot play it here.",
    ],
  }),
};

for (const c of CHAMP_META) {
  OPPONENTS[c.id] = bot({
    id: c.id,
    playable: true,
    kind: "evolved",
    champ: true,
    region: c.region,
    island: c.island,
    sinceGen: c.sinceGen,
    group: c.region === "points" ? "ga2-points" : "ga2-perfect",
    groupTitle: c.region === "points" ? "GA2 — points champs" : "GA2 — perfect champs",
    label: champLabel(c),
    summary: champSummary(c),
    description: champDescription(c),
  });
}

for (const o of Object.values(OPPONENTS)) {
  if (o.summary) o.summary = o.summary.replace(/\s*Elo \d+\.$/, "");
}

export const PLAYABLE_GROUP_ORDER = ["simple", "trackers", "lookahead", "ga2-points", "ga2-perfect"];
export const EVOLVED_GROUP_ORDER = ["evolved-winloss", "evolved-points", "evolved-perfect"];
export const GA2_GROUP_ORDER = ["ga2-points", "ga2-perfect"];

export function opponentInfo(id) {
  return OPPONENTS[id] || OPPONENTS.medium;
}

export function descriptionText(entry) {
  const e = typeof entry === "string" ? opponentInfo(entry) : entry;
  return (e.description || []).join(" ");
}

export function groupedOpponents(groupIds) {
  const groups = [];
  const seen = new Set();
  for (const gid of groupIds) {
    const items = Object.values(OPPONENTS).filter((o) => o.group === gid);
    if (!items.length) continue;
    groups.push({ id: gid, title: items[0].groupTitle, items });
    seen.add(gid);
  }
  return groups;
}

export const PLAYABLE_GROUPS = groupedOpponents(["simple", "trackers", "lookahead"]);
export const EVOLVED_GROUPS = groupedOpponents(EVOLVED_GROUP_ORDER);
export const GA2_GROUPS = groupedOpponents(GA2_GROUP_ORDER);

const HANDMADE_PLAYABLE_IDS = [
  "random",
  "easy",
  "medium",
  "hard",
  "groups",
  "rusher",
  "slow",
  "bluffer",
  "groups-v2",
  "groups-v3",
  "groups-v3-match",
  "groups-v3-house",
  "groups-v4",
];

/** Playable bots that can actually take a turn (excludes Mystery).
 *  GA2 champs are included only for the region they were trained in. */
export function playableStrategyIds(region) {
  const ids = HANDMADE_PLAYABLE_IDS.slice();
  if (region === "points" || region === "perfect") {
    for (const c of CHAMP_META) if (c.region === region) ids.push(c.id);
  }
  return ids.filter((id) => OPPONENTS[id] && OPPONENTS[id].playable && !OPPONENTS[id].mystery);
}

export function playableStrategyBots(region) {
  return playableStrategyIds(region).map((id) => OPPONENTS[id]);
}

const HANDMADE_CAROUSEL_IDS = [
  "random",
  "mystery",
  "easy",
  "medium",
  "hard",
  "groups",
  "rusher",
  "slow",
  "bluffer",
  "groups-v2",
  "groups-v3",
  "groups-v3-match",
  "groups-v3-house",
  "groups-v4",
];

function historicalGroupFor(region) {
  if (region === "points") return "evolved-points";
  if (region === "perfect") return "evolved-perfect";
  return "evolved-winloss";
}

/** Carousel order: handmade bots, then current GA2 champs for the selected
 *  rules, then historical evolved reference slides for that same region.
 *  Points champs appear only in points mode; perfect champs only in perfect. */
export function carouselSlides(region = "winloss") {
  const playable = HANDMADE_CAROUSEL_IDS.map((id) => OPPONENTS[id]).filter(Boolean);
  const ga2 = [];
  if (region === "points" || region === "perfect") {
    for (const c of CHAMP_META) {
      if (c.region === region && OPPONENTS[c.id]) ga2.push(OPPONENTS[c.id]);
    }
  }
  const evolved = Object.values(OPPONENTS).filter((o) => o.group === historicalGroupFor(region) && !o.champ);
  return { playable: [...playable, ...ga2], evolved, all: [...playable, ...ga2, ...evolved] };
}

export function carouselGroupLabel(bot) {
  if (!bot) return "";
  if (bot.kind === "handmade" || bot.mystery) return "Handmade";
  if (bot.champ && bot.region === "points") return "GA2 · points";
  if (bot.champ && bot.region === "perfect") return "GA2 · perfect";
  if (bot.region === "winloss") return "Evolved · single game";
  if (bot.region === "points") return "Evolved · points";
  if (bot.region === "perfect") return "Evolved · perfect";
  return "Evolved";
}

/** House-player Elo for the selected match type, with a 95% CI when known. */
export function eloLine(bot, region = "winloss") {
  const entry = typeof bot === "string" ? opponentInfo(bot) : bot;
  if (!entry) return "Elo: not yet rated";
  if (entry.mystery) return "Elo: depends on the hidden bot";
  return formatHouseEloLine(entry.id, region);
}
