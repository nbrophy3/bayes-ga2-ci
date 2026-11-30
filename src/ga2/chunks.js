/**
 * Training-ops helpers: merge chunked eval results and run tasks under a deadline that
 * does not depend only on libuv timers (after a VM snapshot restore the monotonic clock
 * can jump backwards and setTimeout/setInterval stall for hours).
 */

/** Merge evalBot results from chunks of one bot's opponent list (deep: sums numbers, concats arrays, recurses objects). */
export function mergeEvalResults(parts) {
  const xs = parts.filter(Boolean);
  if (!xs.length) return null;
  const merge = (a, b) => {
    for (const [k, v] of Object.entries(b)) {
      if (v === undefined) continue;
      if (typeof v === "number") a[k] = (typeof a[k] === "number" ? a[k] : 0) + v;
      else if (Array.isArray(v)) a[k] = (Array.isArray(a[k]) ? a[k] : []).concat(v);
      else if (v && typeof v === "object") a[k] = merge(a[k] && typeof a[k] === "object" ? a[k] : {}, v);
      else if (!(k in a)) a[k] = v;
    }
    return a;
  };
  const out = xs.reduce((acc, r) => merge(acc, r), {});
  if (!out.seat) out.seat = { first: { n: 0, wins: 0 }, second: { n: 0, wins: 0 } };
  return out;
}

/** Split an opponent list into chunks of at most `size` entries. */
export function chunkOpponents(opps, size) {
  const out = [];
  for (let i = 0; i < opps.length; i += size) out.push(opps.slice(i, i + size));
  return out;
}

/**
 * Run tasks on the pool; resolve when all settle or when `deadlineMs` has passed.
 * The deadline is checked by a timer AND on every task completion (wall clock), so a
 * stalled libuv timer cannot hold a phase open. Returns { settled, missed, failed }.
 * Tasks that miss the deadline keep running in the background; their results are dropped.
 */
export function runWithDeadline(pool, tasks, deadlineMs, { nowFn = Date.now } = {}) {
  const t0 = nowFn();
  const settled = new Array(tasks.length).fill(null);
  let left = tasks.length, failed = 0, finished = false;
  return new Promise((resolve) => {
    let timer = null;
    const finish = () => {
      if (finished) return;
      finished = true;
      if (timer) clearTimeout(timer);
      resolve({ settled, missed: settled.filter((x) => x === null).length - failed, failed });
    };
    if (!tasks.length) return finish();
    if (Number.isFinite(deadlineMs) && deadlineMs > 0) timer = setTimeout(finish, deadlineMs);
    const check = () => {
      if (left === 0 || (Number.isFinite(deadlineMs) && deadlineMs > 0 && nowFn() - t0 >= deadlineMs)) finish();
    };
    tasks.forEach((t, i) => {
      pool.run1(t).then(
        (r) => { settled[i] = r; left -= 1; check(); },
        () => { failed += 1; left -= 1; check(); },
      );
    });
  });
}
