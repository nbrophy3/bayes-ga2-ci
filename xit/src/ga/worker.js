/** worker_threads entry: runs one GA task per message. */
import { parentPort } from "node:worker_threads";
import { playMatch, collectClone } from "./players.js";
import { trainClone } from "./net.js";
import { makeRng } from "../rng.js";

parentPort.on("message", (msg) => {
  const { id, task } = msg;
  try {
    let result;
    if (task.op === "match") result = playMatch(task.a, task.b, task.seeds, { trace: task.trace });
    else if (task.op === "collect") result = collectClone(task.base, task.opp, task.seeds);
    else if (task.op === "train") {
      const r = trainClone(task.data, makeRng(task.seed), { epochs: task.epochs });
      result = { genome: r.genome, accuracy: r.accuracy };
    } else throw new Error(`unknown op ${task.op}`);
    parentPort.postMessage({ id, result });
  } catch (err) {
    parentPort.postMessage({ id, error: String(err && err.stack ? err.stack : err) });
  }
});
