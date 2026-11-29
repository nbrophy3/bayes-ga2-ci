# bayes-ga2-ci

Training-compute helper for the BAYES card-game genetic algorithm. Each `ga2-shard` workflow run downloads one
self-contained shard of evaluation tasks from the `ga2-shards` release, plays the matches with the same engine code
as the trainer (`scripts/ci-shard.mjs` → `src/ga2/worker.js`), and uploads the results. Results are a pure function of
the shard, so the trainer can verify them byte-for-byte. No game rules or training logic live here beyond what the
matches need.
