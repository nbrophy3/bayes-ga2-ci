#!/usr/bin/env bash
# One link of the BIG-lineage side run (public repo, no secrets: the job's own GITHUB_TOKEN).
# Release "ga2-big": big-control.json {"enabled":bool,"layout":6|7,"gens":N}  (optional; default enabled, layout 6, 40 gens)
#   big-latest.json, big-state-genN.tar.gz, big-logs-genN.tar.gz, big-main-holds.jsonl (main holds log at the branch), big-verdict.json
# Priority: the MAIN loop (workflow ga2-loop). This job waits while a ga2-loop run is active and kills its own
# evolve2 (last saved gen is kept) the moment one starts, so the main run is never slowed.
set -euo pipefail
REL=ga2-big; MAIN=ga2-loop
LINK="${LINK:-0}"; FAILS="${FAILS:-0}"
SOFT=$(( ${BUDGET_SOFT_MIN:-280} * 60 )); HARD=$(( ${BUDGET_HARD_MIN:-335} * 60 ))
T0=$(date +%s)
DL="$RUNNER_TEMP/dl"; mkdir -p "$DL" ga2-big logs
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
main_active() { [[ "$(gh run list --workflow ga2-loop.yml --json status -q '[.[]|select(.status=="in_progress" or .status=="queued" or .status=="waiting")]|length' 2>/dev/null || echo 0)" != "0" ]]; }
gh release view "$REL" >/dev/null 2>&1 || gh release create "$REL" --prerelease --title "$REL" --notes "BIG-lineage side run state (managed by the trainer)." >/dev/null
CFGJ='{"enabled":true,"layout":6,"gens":40}'
gh release download "$REL" -p big-control.json -D "$DL" --clobber 2>/dev/null && CFGJ=$(cat "$DL/big-control.json")
[[ "$(jq -r '.enabled // true' <<<"$CFGJ")" == "true" ]] || { say "side run disabled; exiting"; exit 0; }
gh release download "$REL" -p big-verdict.json -D "$DL" --clobber >/dev/null 2>&1 && { say "side run already complete (big-verdict.json); delete it to rerun"; exit 0; }
LAYOUT=$(jq -r '.layout // 6' <<<"$CFGJ"); BIG_GENS=$(jq -r '.gens // 40' <<<"$CFGJ")
for i in $(seq 1 20); do main_active || break; say "main loop active; waiting ($i/20)"; sleep 30; done
if main_active; then say "main loop still active; not running (it has priority)"; exit 0; fi

if gh release download "$REL" -p big-latest.json -D "$DL" --clobber 2>/dev/null; then
  GEN0=$(jq -r .gen "$DL/big-latest.json"); ST=$(jq -r .state "$DL/big-latest.json"); SHA=$(jq -r .stateSha256 "$DL/big-latest.json")
  gh release download "$REL" -p "$ST" -D "$DL" --clobber; echo "$SHA  $DL/$ST" | sha256sum -c -
  tar -xzf "$DL/$ST"; rm -f "$DL/$ST"
  say "link $LINK resumes big lineage at gen $GEN0"
else
  say "first link: branching the big lineage (layout v$LAYOUT, $BIG_GENS gens) from the latest main checkpoint"
  gh release download "$MAIN" -p latest.json -D "$DL" --clobber
  MS=$(jq -r .state "$DL/latest.json"); ML=$(jq -r .logs "$DL/latest.json"); MSHA=$(jq -r .stateSha256 "$DL/latest.json")
  gh release download "$MAIN" -p "$MS" -D "$DL" --clobber; gh release download "$MAIN" -p "$ML" -D "$DL" --clobber
  echo "$MSHA  $DL/$MS" | sha256sum -c -
  mkdir -p "$RUNNER_TEMP/main" && tar -xzf "$DL/$MS" -C "$RUNNER_TEMP/main" && tar -xzf "$DL/$ML" -C "$RUNNER_TEMP/main" && rm -f "$DL/$MS" "$DL/$ML"
  node --max-old-space-size=10240 scripts/ga2-big-init.mjs "$RUNNER_TEMP/main/ga2-state" ga2-big --layout "$LAYOUT" --gens "$BIG_GENS"
  cp "$RUNNER_TEMP/main/logs/ga2-counter-holds.jsonl" logs/main-holds-at-branch.jsonl 2>/dev/null || : > logs/main-holds-at-branch.jsonl
  gh release upload "$REL" logs/main-holds-at-branch.jsonl#big-main-holds.jsonl --clobber
  rm -rf "$RUNNER_TEMP/main"
  GEN0=$(sed -n 2p ga2-big/ckpt.json | jq '.[1].gen')
fi
BASE=$(sed -n 2p ga2-big/ckpt.json | jq '.[1].gen'); MAXG=$(sed -n 2p ga2-big/ckpt.json | jq '.[1].maxGen')
echo "$MAXG" > ga2-big/maxgen.txt
publish() {
  local g s l sha tmp
  g=$(sed -n 2p ga2-big/ckpt.json | jq '.[1].gen'); [[ -n "$g" ]] || return 1
  s="big-state-gen$g.tar.gz"; l="big-logs-gen$g.tar.gz"
  tar -czf "$DL/$s" ga2-big
  tar -czf "$DL/$l" $(ls logs/ga2-progress-ga2-big.log logs/ga2-status-ga2-big.txt logs/ga2-counter-holds-ga2-big.jsonl logs/ga2-summary-ga2-big.md 2>/dev/null)
  sha=$(sha256sum "$DL/$s" | cut -d' ' -f1)
  gh release upload "$REL" "$DL/$s" "$DL/$l" --clobber
  jq -n --argjson gen "$g" --argjson base "$BASE" --argjson max "$MAXG" --arg state "$s" --arg logs "$l" --arg sha "$sha" --arg t "$(date -u +%FT%TZ)" \
    '{gen:$gen,baseGen:$base,maxGen:$max,state:$state,logs:$logs,stateSha256:$sha,publishedAt:$t}' > "$DL/big-latest.json"
  gh release upload "$REL" "$DL/big-latest.json" --clobber
  gh release view "$REL" --json assets -q '.assets[].name' | grep -E '^big-(state|logs)-gen[0-9]+\.tar\.gz$' | sed -E 's/^big-(state|logs)-gen([0-9]+).*/\2 &/' \
    | sort -n | awk -v keep=$((g-2)) '$1<keep{print $2}' | while read -r old; do gh release delete-asset "$REL" "$old" -y >/dev/null 2>&1 || true; done
  rm -f "$DL/$s" "$DL/$l"; say "published big gen $g"
}

REMAIN=$(( MAXG - GEN0 ))
if [[ "$REMAIN" -gt 0 ]]; then
  export GA2_CI=github GA2_CI_REPO="$GITHUB_REPOSITORY" GA2_CI_TOKEN="$GH_TOKEN" GA2_MAX_WORKERS=4 GA2_FALLBACK=0 GA2_NO_WD_RESPAWN=1 GA2_CI_POLL_MS=30000
  node --max-old-space-size=8192 evolve2.js --resume --state-dir ga2-big --gens "$REMAIN" --workers 4 --train-v3 --train-v4 --counter-league --no-analyze > "$RUNNER_TEMP/evolve2.out" 2>&1 &
  EVO=$!; say "evolve2 (big lineage) pid $EVO, gens $GEN0 -> $MAXG"
  last_m=$(stat -c %Y ga2-big/ckpt.json); yielded=0
  while kill -0 "$EVO" 2>/dev/null; do
    sleep 30; el=$(( $(date +%s) - T0 ))
    if main_active; then say "main loop started: yielding (killing big evolve2; last saved gen kept)"; kill -TERM "$EVO"; sleep 15; kill -KILL "$EVO" 2>/dev/null || true; yielded=1; break; fi
    m=$(stat -c %Y ga2-big/ckpt.json)
    if [[ "$m" != "$last_m" && ! -e ga2-big/ckpt.json.tmp ]]; then sleep 15; last_m=$(stat -c %Y ga2-big/ckpt.json); publish || say "publish failed (retry next save)"; fi
    if (( el > SOFT )) && [[ ! -e ga2-big/stop-after-gen ]]; then touch ga2-big/stop-after-gen; say "time budget: stop after the current gen"; fi
    if (( el > HARD )); then say "hard limit"; kill -TERM "$EVO"; sleep 20; kill -KILL "$EVO" 2>/dev/null || true; break; fi
  done
  set +e; wait "$EVO"; set -e
  tail -n 20 "$RUNNER_TEMP/evolve2.out" | grep -v -i token || true
  m=$(stat -c %Y ga2-big/ckpt.json)
  if [[ "$m" != "$last_m" && ! -e ga2-big/ckpt.json.tmp ]]; then publish || true; fi
  [[ "$yielded" == "1" ]] && { say "yielded to main; not chaining"; exit 0; }
fi
GEN1=$(sed -n 2p ga2-big/ckpt.json | jq '.[1].gen')
say "link $LINK done: big gen $GEN0 -> $GEN1 (max $MAXG)"
if [[ "$GEN1" -ge "$MAXG" ]]; then
  # finished: keep/rollback verdict vs the small lineage on the counters both faced
  gh release download "$MAIN" -p latest.json -D "$DL" --clobber 2>/dev/null && gh release download "$MAIN" -p "$(jq -r .logs "$DL/latest.json")" -D "$DL" --clobber 2>/dev/null \
    && mkdir -p "$DL/mainlogs" && tar -xzf "$DL/$(jq -r .logs "$DL/latest.json")" -C "$DL/mainlogs" || true
  MH="$DL/mainlogs/logs/ga2-counter-holds.jsonl"; [[ -f "$MH" ]] || { gh release download "$REL" -p big-main-holds.jsonl -D "$DL" --clobber; MH="$DL/big-main-holds.jsonl"; }
  node scripts/growth-judge.mjs --main "$MH" --big logs/ga2-counter-holds-ga2-big.jsonl --base-gen "$BASE" --out "$DL/big-verdict.json" | tail -40
  gh release upload "$REL" "$DL/big-verdict.json" --clobber; say "verdict uploaded (big-verdict.json); side run complete"; exit 0
fi
if [[ "$FAILS" -ge 3 ]]; then say "3 links without progress; stopping"; exit 1; fi
[[ "$GEN1" -le "$GEN0" ]] && FAILS=$((FAILS + 1)) || FAILS=0
gh workflow run ga2-big.yml -f link=$((LINK + 1)) -f fails="$FAILS"; say "dispatched big link $((LINK + 1))"
