/**
 * Plain labels and short descriptions for baked GA2 island champions.
 * Lie bands follow the seed points: honest (~0), subtle (~0.3), moderate (~1),
 * heavy (the open range above 1.5). Read type comes from the four v5 genes.
 */
import { lieFromGene, readParamsFromGenes } from "../strategy/oppread.js";

/** Official-check style, only where a behavior report measured this id. */
const MEASURED = {
  "po-random-oiliar-20745": "In official checks it usually waited about 14 turns to guess the pot.",
  "pe-random-21555": "In official checks it usually waited about 14 turns to guess the pot.",
};

export function lieLevel(lieGene) {
  return lieFromGene(lieGene);
}

export function lieBand(lieGene) {
  const lie = lieLevel(lieGene);
  if (lie < 0.1) return "honest";
  if (lie < 0.6) return "subtle liar";
  if (lie <= 1.5) return "moderate liar";
  return "heavy liar";
}

export function readKind(genes = {}) {
  const r = readParamsFromGenes(genes.betaName, genes.betaPlay, genes.l2, genes.lie);
  const l1 = Boolean(r.betaName || r.betaPlay);
  const l2 = (r.l2 || 0) > 0.05;
  if (l1 && l2) return { short: "L1+L2 reader", l1: true, l2: true };
  if (l1) return { short: "Reader", l1: true, l2: false };
  if (l2) return { short: "L2 reader", l1: false, l2: true };
  return { short: "Trained net", l1: false, l2: false };
}

export function champLabel(c) {
  const region = c.region === "perfect" ? "Perfect" : "Points";
  const read = readKind(c.genes);
  const lie = lieBand(c.genes && c.genes.lie);
  return `${region} · ${read.short} (${lie}) · ${c.island} island · gen ${c.sinceGen}`;
}

export function champSummary(c) {
  const read = readKind(c.genes);
  const lie = lieBand(c.genes && c.genes.lie);
  return `The ${c.island}-island ${c.region} champion: ${read.short.toLowerCase()}, ${lie}, generation ${c.sinceGen}.`;
}

export function champDescription(c) {
  const read = readKind(c.genes);
  const lie = lieBand(c.genes && c.genes.lie);
  const region = c.region === "perfect" ? "perfect" : "points";
  const lines = [
    `This bot is a trained ${region} champion on the ${c.island} island.`,
    `It became the island champion at generation ${c.sinceGen}.`,
  ];
  if (read.l1 && read.l2) lines.push("It reads the opponent's plays (L1) and its own exposure (L2).");
  else if (read.l1) lines.push("It reads the opponent's names and plays (L1).");
  else if (read.l2) lines.push("It tracks how exposed its own plays look (L2).");
  if (lie === "honest") lines.push("It was seeded and trained as an honest player.");
  else lines.push(`It is a ${lie}.`);
  lines.push("It was trained after look-ahead and bluff training.");
  const measured = MEASURED[c.id];
  if (measured) lines.push(measured);
  lines.push(`Play it in a ${region} match.`);
  lines.push(`Its training name is ${c.id}.`);
  return lines;
}

export { MEASURED as CHAMP_MEASURED };
