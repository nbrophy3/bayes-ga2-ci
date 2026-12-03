#!/usr/bin/env bash
# One link of the GA2 self-chaining training loop on GitHub Actions (public repo, no secrets: uses the
# job's own GITHUB_TOKEN). State lives on release "ga2-loop":
#   control.json   {"enabled":true,"owner":"ci"}   written by the owner's trainer box; owner!="ci" => do nothing
#   latest.json    {"gen":N,"state":"state-genN.tar.gz","logs":"logs-genN.tar.gz","stateSha256":...}
#   state-genN.tar.gz / logs-genN.tar.gz            checkpoint + logs after gen N (last few kept)
#   in-*                                            box -> CI inputs (league counters, target gen, CI tuning)
# The job resumes evolve2 from the latest checkpoint with the same flags as the box, publishes after every
# saved gen, asks evolve2 to stop at a gen boundary after BUDGET_SOFT_MIN, then dispatches the next link.
set -euo pipefail
REL=ga2-loop
LINK="${LINK:-0}"; FAILS="${FAILS:-0}"
SOFT=$(( ${BUDGET_SOFT_MIN:-280} * 60 )); HARD=$(( ${BUDGET_HARD_MIN:-335} * 60 ))
T0=$(date +%s)
DL="$RUNNER_TEMP/dl"; mkdir -p "$DL" ga2-state logs
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
fetch() { gh release download "$REL" -p "$1" -D "$DL" --clobber; }

fetch control.json
if [[ "$(jq -r '.enabled' "$DL/control.json")" != "true" || "$(jq -r '.owner' "$DL/control.json")" != "ci" ]]; then
  say "loop disabled or owned by the box; exiting without running"; exit 0
fi
fetch latest.json
GEN0=$(jq -r .gen "$DL/latest.json"); ST=$(jq -r .state "$DL/latest.json"); LG=$(jq -r .logs "$DL/latest.json"); SHA=$(jq -r .stateSha256 "$DL/latest.json")
fetch "$ST"; fetch "$LG"
echo "$SHA  $DL/$ST" | sha256sum -c -
tar -xzf "$DL/$ST"; tar -xzf "$DL/$LG"
rm -f ga2-state/stop-after-gen
say "link $LINK resumes ckpt gen $GEN0 ($(du -h ga2-state/ckpt.json | cut -f1))"

sync_inputs() {  # box -> CI: new league counters, target gen, CI mode/tuning (atomic moves); box take-back
  local names n f
  if gh release download "$REL" -p control.json -D "$DL" --clobber 2>/dev/null; then
    if [[ "$(jq -r '.owner' "$DL/control.json")" != "ci" && ! -e ga2-state/stop-after-gen ]]; then
      touch ga2-state/stop-after-gen; say "box took the run back: stopping after the current gen"
    fi
  fi
  names=$(gh release view "$REL" --json assets -q '.assets[].name' 2>/dev/null) || return 0
  for n in $names; do
    case "$n" in
      in-inject-*.json) f="${n#in-inject-}"
        [[ -e "ga2-state/inject/$f" || -e "ga2-state/inject/consumed/$f" ]] && continue
        mkdir -p ga2-state/inject; gh release download "$REL" -p "$n" -D "$DL" --clobber && mv "$DL/$n" "ga2-state/inject/$f" && say "input: inject $f" ;;
      in-logs-*) f="${n#in-logs-}"
        gh release download "$REL" -p "$n" -D "$DL" --clobber || continue
        cmp -s "$DL/$n" "logs/$f" || { mv "$DL/$n" "logs/$f"; say "input: logs/$f updated"; } ;;
    esac
  done
}
target_gen() { local t=200; [[ -f logs/ga2-target-gen.txt ]] && t=$(tr -dc '0-9' < logs/ga2-target-gen.txt); [[ -n "$t" && "$t" -ge 200 ]] || t=200; echo "$t"; }

publish() {  # after a saved gen: upload state + logs, then move latest.json
  local g s l sha tmp
  g=$(node -e 'const fs=require("fs");const b=Buffer.alloc(200);const fd=fs.openSync("ga2-state/ckpt.json","r");fs.readSync(fd,b,0,200,0);const m=/"gen":(\d+)/.exec(b.toString());console.log(m?m[1]:"")')
  [[ -n "$g" ]] || return 1
  s="state-gen$g.tar.gz"; l="logs-gen$g.tar.gz"
  local files=(ga2-state/ckpt.json) x
  for x in ga2-state/inject ga2-state/clones2 ga2-state/*.json ga2-state/*.sent ga2-state/oppinfer-enable; do
    [[ -e "$x" && "$x" != ga2-state/ckpt.json && "$x" != ga2-state/archive-* ]] && files+=("$x")
  done
  tar -czf "$DL/$s" "${files[@]}"
  tar -czf "$DL/$l" $(ls logs/ga2-progress.log logs/ga2-status.txt logs/ga2-summary.md logs/ga2-counter-holds.jsonl logs/ga2-oppinfer-status.json logs/ga2-growth-status.json \
      logs/ga2-elo.md logs/ga2-clone.md logs/ga2-report-gen*.md logs/ga2-behavior-gen*.md logs/ga2-final*.md logs/ga2-*.svg logs/ga2-ci-status.json \
      logs/ga2-green.txt src/eloRatings.js 2>/dev/null)
  sha=$(sha256sum "$DL/$s" | cut -d' ' -f1)
  gh release upload "$REL" "$DL/$s" "$DL/$l" --clobber
  tmp="$DL/latest.json"
  jq -n --argjson gen "$g" --arg state "$s" --arg logs "$l" --arg sha "$sha" --arg run "$GITHUB_RUN_ID" --arg link "$LINK" --arg t "$(date -u +%FT%TZ)" \
    '{gen:$gen,state:$state,logs:$logs,stateSha256:$sha,runId:$run,link:($link|tonumber),publishedAt:$t}' > "$tmp"
  gh release upload "$REL" "$tmp" --clobber
  # keep the last 4 state/logs bundles on the release (the box mirror keeps its own backups)
  gh release view "$REL" --json assets -q '.assets[].name' | grep -E '^(state|logs)-gen[0-9]+\.tar\.gz$' | sed -E 's/^(state|logs)-gen([0-9]+).*/\2 &/' \
    | sort -n | awk -v keep=$((g-3)) '$1<keep{print $2}' | while read -r old; do gh release delete-asset "$REL" "$old" -y >/dev/null 2>&1 || true; done
  rm -f "$DL/$s" "$DL/$l"
  say "published gen $g (state $sha) | api $(gh api rate_limit -q '.resources.core | "\(.remaining)/\(.limit)"' 2>/dev/null || echo ?)"
}

launch_big() {  # main loop is ending without chaining: start the BIG-lineage side run (it yields to main if main restarts)
  gh release download ga2-big -p big-verdict.json -D "$DL" --clobber >/dev/null 2>&1 && { say "big side run already has a verdict; not launching"; return 0; }
  gh workflow run ga2-big.yml -f link=0 -f fails=0 >/dev/null 2>&1 && say "main idle: dispatched the ga2-big side run" || say "could not dispatch ga2-big (ignored)"
}
sync_inputs
TG=$(target_gen)
REMAIN=$(( TG - GEN0 ))
if [[ "$REMAIN" -le 0 ]]; then say "gen $GEN0 >= target $TG: nothing to run (box raises the target to continue)"; exit 0; fi

export GA2_CI=github GA2_CI_REPO="$GITHUB_REPOSITORY" GA2_CI_TOKEN="$GH_TOKEN" GA2_MAX_WORKERS=4 GA2_FALLBACK=0 GA2_NO_WD_RESPAWN=1 GA2_CI_POLL_MS=30000
node --max-old-space-size=8192 evolve2.js --resume --gens "$REMAIN" --workers 4 --train-v3 --train-v4 --counter-league > "$RUNNER_TEMP/evolve2.out" 2>&1 &
EVO=$!
say "evolve2 pid $EVO: --resume --gens $REMAIN --workers 4 --train-v3 --train-v4 --counter-league (target $TG)"
last_m=$(stat -c %Y ga2-state/ckpt.json); last_tail=0; published_any=0
while kill -0 "$EVO" 2>/dev/null; do
  sleep 30
  el=$(( $(date +%s) - T0 ))
  if (( el % 120 < 30 )); then sync_inputs || true; fi
  m=$(stat -c %Y ga2-state/ckpt.json)
  if [[ "$m" != "$last_m" && ! -e ga2-state/ckpt.json.tmp ]]; then sleep 15; last_m=$(stat -c %Y ga2-state/ckpt.json); publish && published_any=1 || say "publish failed (will retry next save)"; fi
  n=$(wc -l < logs/ga2-progress.log); if (( n > last_tail )); then tail -n $(( n - last_tail > 5 ? 5 : n - last_tail )) logs/ga2-progress.log | cut -c1-240; last_tail=$n; fi
  if (( el > SOFT )) && [[ ! -e ga2-state/stop-after-gen ]]; then touch ga2-state/stop-after-gen; say "time budget: asked evolve2 to stop after the current gen"; fi
  if (( el > HARD )); then say "hard limit: killing evolve2 mid-gen (last published gen is kept)"; kill -TERM "$EVO"; sleep 20; kill -KILL "$EVO" 2>/dev/null || true; break; fi
done
set +e; wait "$EVO"; RC=$?; set -e
tail -n 30 "$RUNNER_TEMP/evolve2.out" | grep -v -i token || true
m=$(stat -c %Y ga2-state/ckpt.json)
if [[ "$m" != "$last_m" && ! -e ga2-state/ckpt.json.tmp ]]; then publish && published_any=1; fi
GEN1=$(jq -r .gen <(gh release download "$REL" -p latest.json -O - ))
say "link $LINK done: evolve2 rc=$RC, gen $GEN0 -> $GEN1"

if [[ "$GEN1" -le "$GEN0" ]]; then FAILS=$((FAILS + 1)); else FAILS=0; fi
fetch control.json
if [[ "$(jq -r '.enabled' "$DL/control.json")" != "true" || "$(jq -r '.owner' "$DL/control.json")" != "ci" ]]; then say "loop disabled by the box; not chaining"; exit 0; fi
if [[ "$GEN1" -ge "$(target_gen)" ]]; then say "target reached; not chaining (box raises the target to continue)"; exit 0; fi
if [[ "$FAILS" -ge 3 ]]; then say "3 links in a row without a new gen; not chaining (box watchdog decides)"; exit 1; fi
gh workflow run ga2-loop.yml -f link=$((LINK + 1)) -f fails="$FAILS"
say "dispatched link $((LINK + 1))"
[[ "$RC" -eq 0 ]] || exit 1
