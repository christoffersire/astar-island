# Competition Workflows

## Workflow 1: New Round Active

**Trigger:** Round appears on app.ainm.no, status = "active"
**Time budget:** Rounds last ~160 min — use them for testing and optimization.
**Goal:** Find the best config for THIS round's maps, then submit once with all 50 queries.

### Key Constraints

- **5 submissions total** (1 per seed) — resubmission is untested, treat every submit as final
- **50 queries** — always use all 50. Queries are worth +5.5 pts on average (measured via realistic backtest). The first 10 queries give +3.9 pts, queries 10→50 add another +1.7 pts. Never leave queries on the table.
- **No safety-net deploys** — never submit early with intent to overwrite later
- **Never submit before testing** — always backtest against similar rounds first

### Phase A: Fetch + Analyze All Seeds (0-5 min)

**Why:** Understanding all 5 maps is free (no queries, no submissions) and drives every decision after this.

1. Verify AINM_TOKEN is set
2. Fetch round detail — get all 5 initial grids, budget, time remaining
3. Analyze each seed's map: settlement count, port count, coastal features, forests
4. Check per-seed variance — are all seeds similar or is one an outlier?
5. Run `/analyze-round` — finds similar historical rounds, predicts regime, estimates expected score
6. Record the map features: `n_settlements`, `n_ports`, `n_coastal` — needed for Phase B

### Phase B: Optimize Config via GCP (5-15 min)

**Why:** Different maps benefit from different V10 configs. The round optimizer finds the best config for THIS round's maps using a two-layer approach: instant database lookup + live refinement sweep.

**Option 1: Pre-computed config database exists (preferred — ~3 min total)**

The config database (`gs://astar-island-data/experiments/config_db.json`) contains pre-computed scores for 576 V10 configs across all historical rounds. At round time, it filters to similar rounds and ranks configs instantly, then refines with a focused sweep.

```bash
# Deploy round optimizer — does DB lookup + refinement sweep
bash gcp/deploy_round_optimizer.sh <n_settlements> <n_ports> <n_coastal>
# Example: bash gcp/deploy_round_optimizer.sh 12 3 5
```

This spins up a c2-standard-60 VM, does:
1. **Instant DB lookup** (<1s): filters 576 configs by similar-round weighted score
2. **Refinement sweep** (~2 min): 625 fine-grained configs around the DB optimum, tested on similar rounds with 5 realizations on 58 cores
3. **Outputs** `round_recommendation.json` with the exact V10 constructor args

**Option 2: No config database (full live sweep — ~5 min)**

If the database hasn't been pre-computed, the optimizer falls back to a full sweep:

```bash
# Same command — auto-detects whether DB exists
bash gcp/deploy_round_optimizer.sh <n_settlements> <n_ports> <n_coastal>
```

Sweeps 576 configs × similar rounds × 5 realizations on 58 cores.

**Option 3: Emergency — no GCP available**

If you can't deploy a VM (network issues, etc.), use the default V10 config. It scores 83.55 on average — not optimal for this specific map, but solid.

### Phase C: Deploy Winning Config (15-25 min)

**Why:** Now we have evidence-backed config selection for this round. Submit with confidence.

1. Download the recommendation: `gsutil cat gs://astar-island-data/experiments/round_recommendation.json`
2. Configure V10 with the winning config parameters
3. Run `/deploy-round` — V10 uses all 50 queries internally
4. Review the prediction summary — check regime detected, confidence, per-seed stats
5. **Confirm submission** — this is final
6. Verify all 5 seeds submitted successfully

### Phase D: Monitor + Use Remaining Time (25+ min)

1. Log metadata: config used (and why), regime detected, confidence, queries used
2. Delete the optimizer VM: `gcloud compute instances delete astar-round-opt --zone=europe-north1-b --project=ai-nm26osl-1799 --quiet`
3. If significant time remains:
   - Farm replays from other completed rounds
   - Check GCP experiment results
   - Prepare for next round

### Decision Tree

```
Round active?
  ├─ <5 min remaining → Deploy V10 default immediately, skip all analysis
  ├─ 5-15 min → Quick map analysis (Phase A) → Deploy default config
  ├─ 15-30 min → Phase A → run optimizer without refinement (DB lookup only)
  └─ 30+ min → Full workflow A → B (DB lookup + refinement) → C → D
```

### Hard Deadline Rule

**Always leave a 10-min buffer before round close.** Phase C (deploying + confirming) takes ~5 min, plus margin for errors. If the optimizer is still running at T-10 min, stop and deploy with the best config you have so far (DB lookup result, or default).

### Lesson: R18

R18 was missed because 25 min were spent analyzing with only 30 min remaining. The fix is not "submit blindly early" — it's time-boxing each phase and never cutting into the submission window.

### Pre-requisite: Config Database

The config database should be pre-computed between rounds and refreshed whenever new GT data is added:

```bash
# Deploy across 5 VMs — 576 configs × all rounds × 5 realizations
# Takes ~2 min on 290 cores, auto-deletes VMs when done
bash gcp/deploy_config_db.sh 5

# After all VMs finish, merge results locally:
gsutil cp 'gs://astar-island-data/experiments/config_db_*.json' results/
python gcp/precompute_config_db.py --merge results/config_db_*.json --output results/config_db.json
gsutil cp results/config_db.json gs://astar-island-data/experiments/config_db.json
```

---

## Workflow 2: Round Completed

**Trigger:** Round status changes to "completed"
**Goal:** Extract maximum learning from this round.

### Step 0: Triage (immediate — before anything else)

**Why:** The value of post-round work depends on what's coming next. Don't spend an hour farming replays if a new round starts in 30 min.

1. Check when the next round starts (API or competition schedule)
2. Check our score — was there a scoring anomaly?
3. Route to the appropriate depth:

```
Next round in <30 min?
  → FAST: Steps 1-2 only (fetch score + update GT cache)
  → Skip replay farming — get ready for the next round

Next round in 30 min - 2 hours?
  → MEDIUM: Steps 1-3 (add replay farming, skip preprocessing)

Next round in >2 hours or no next round?
  → FULL: Steps 1-6

Score anomaly (>10 pts below expected)?
  → INVESTIGATE: Step 1 → Step 6 (log learnings) → diagnose immediately
  → Compare prediction vs GT per class, check per-seed scores
  → Don't farm replays until you understand what went wrong
```

### Step 1: Fetch Score (immediate)

```
/review-round
```

1. Check our score and rank
2. Compare to expected range from pre-round analysis
3. Note any surprises — feed back into triage routing

### Step 2: Update Ground Truth Cache (immediate)

**Why:** New GT = better training data for all future rounds. This is always worth doing (~30 seconds).

```bash
export AINM_TOKEN='...'
python cache_ground_truth.py
```

1. Fetches official GT from API for all completed rounds
2. Updates `data/ground_truth_cache.json`
3. Upload to GCS: `gsutil cp data/ground_truth_cache.json gs://astar-island-data/ground_truth/`

### Step 3: Farm Replays (within 1 hour)

**Why:** Replays give us transition data for Markov predictor and pseudo-GT for feature lookup augmentation.

```bash
python harvest_replays.py --round-id <uuid> --n-replays 100
```

1. Collect 100+ replays per seed (500+ total)
2. Upload to GCS: `gsutil -m cp -r data/replays/<round_id>/ gs://astar-island-data/replays/<round_id>/`

### Step 4: Preprocess New Round (within 1 hour)

**Why:** Preprocessed data enables fast backtesting.

```bash
# On a GCP VM with replays:
python gcp/preprocess_replays.py --round-id <uuid>
gsutil -m cp -r data/preprocessed/<uuid>/ gs://astar-island-data/preprocessed/<uuid>/
```

### Step 5: Re-run Backtest (optional, within 24 hours)

**Why:** Verify V10 performance hasn't degraded with new training data.

```bash
# On GCP VM:
python gcp/backtest_v9_v10.py
```

Compare new backtest scores to previous. If V10 regressed on the new round, investigate why.

### Step 6: Log Learnings

1. Update memory with score and any surprises
2. If strategy performed poorly, note why
3. If the round was unusual, add to anomaly list

---

## Workflow 3: Continuous Improvement (Between Rounds)

**Trigger:** No active round, want to improve strategy
**Goal:** Find and validate improvements to V10.

### Step 0: Assessment — Pick the Highest-Value Track

**Why:** Time between rounds is limited. Spending 2 hours tuning hyperparameters when you're missing replay data for 5 rounds is wasted effort — the tuning results will change once you have the data.

Run this checklist in order. **Do the first thing that triggers:**

```
1. Did the last round score >10 pts below expected?
   → Track B: Investigate + fix the weakness. This is the highest-value work
     because it addresses a known failure mode.

2. Are there completed rounds with <50 replays or missing preprocessed data?
   → Track C: Fill data gaps first. Tuning and components depend on
     complete data — doing them on incomplete data gives misleading results.

3. Were new rounds added to GT cache since last hyperparameter sweep?
   → Track A: Re-tune with the expanded dataset. New data may shift
     optimal hyperparameters, especially bandwidth and Markov weights.

4. Is there a specific hypothesis for a new component?
   → Track B: Build and test it. Only pursue concrete ideas, not
     open-ended exploration.

5. Has it been >5 rounds since last maintenance pass?
   → Track D: Clean up before technical debt slows you down.

6. None of the above?
   → Track A: Default to tuning — always has some value with more data.
```

### Track A: Hyperparameter Tuning

**When:** After collecting new rounds/replays.

1. Sync latest preprocessed data: `gsutil -m rsync -r gs://astar-island-data/preprocessed/ data/preprocessed/`
2. **Rebuild the config database** (includes new training data):
   ```bash
   bash gcp/deploy_config_db.sh 5  # 5 VMs, ~2 min, auto-deletes
   # Merge: python gcp/precompute_config_db.py --merge results/config_db_*.json --output results/config_db.json
   # Upload: gsutil cp results/config_db.json gs://astar-island-data/experiments/config_db.json
   ```
3. Check if the global best config changed — if so, update V10 defaults
4. Compare to current best (83.55 realistic baseline)
5. If improvement found, update V10 defaults and commit

### Track B: New Component Development

**When:** Have a hypothesis for a new improvement.

1. **Use brainstorming skill** to design the component
2. Build with TDD — write tests first
3. Backtest in isolation: V10 with vs without the component
4. Use realistic backtest for final validation
5. Only merge if improvement > 0.5 pts consistently

### Track C: Data Quality

**When:** Periodically (every 5 rounds).

1. Re-fetch all GT: `python cache_ground_truth.py`
2. Verify replay coverage: which rounds have <50 replays?
3. Farm replays for under-covered rounds
4. Re-preprocess any updated rounds

### Track D: Codebase Maintenance

**When:** Before major strategy changes.

1. Run full test suite: `python -m pytest tests/ -v`
2. Delete unused strategies from registry (prune underperformers)
3. Clean up GCP VMs: `gcloud compute instances list --project=ai-nm26osl-1799`
4. Archive old experiment results

---

## Workflow 4: Strategy Development

**Trigger:** Want to build a fundamentally new approach
**Goal:** Validated improvement over V10.

### Step 1: Research Phase

1. Analyze what V10 gets wrong — which rounds have low scores?
2. Examine error patterns: per-class, per-regime, spatial
3. Look at the gap between realistic and standard backtest scores
4. Identify the bottleneck: prior quality? observation efficiency? floor/normalize?

### Step 2: Design Phase

```
/brainstorm
```

1. Propose 2-3 approaches
2. Estimate expected improvement for each
3. Pick the one with highest expected value × feasibility

### Step 3: Implementation Phase

1. Create strategy in `strategies/v_new.py`
2. Register in `strategies/registry.py`
3. Write tests in `tests/test_strategy_new.py`
4. Run standard backtest for quick iteration
5. Run realistic backtest for final validation

### Step 4: Validation Gate

**Must clear ALL of these (use realistic backtest, not standard):**
- [ ] Realistic backtest mean > V10 baseline (83.55 as of 2026-03-22)
- [ ] Worst fold not significantly worse than V10 (>50)
- [ ] Improvement on both survival AND collapse rounds
- [ ] No regression on any round > 5 pts (natural variance is ~3 pts per round)
- [ ] All tests pass

**Important:** Always compare realistic-to-realistic. Standard backtest scores ~2 pts higher due to noise averaging — don't mix them.

### Step 5: Deployment

1. Update V10 defaults (or create V11)
2. Update CLAUDE.md with new baseline scores
3. Update analyze-round skill with new V10 scores
4. Commit and tag

---

## Workflow 5: Emergency Deployment

**Trigger:** Round window closing (<5 min), no submission yet
**Goal:** Get a submission in before deadline. Even budget=0 (pure prior) scores ~77 — far better than 0.

1. Skip all analysis
2. Deploy V10 with full budget=50 (V10 runs queries fast — ~2 min for all 50)
3. Do NOT wait for confirmation prompts — approve everything immediately
4. If <2 min remaining and V10 won't finish in time, deploy with reduced budget
5. Accept whatever score we get — a 77+ submission beats missing the round

**Note:** V10 with 0 queries scores ~77.4. With all 50 queries: ~83.0. Every query helps, but even the prior alone is worth submitting.

---

## Workflow 6: Experiment Management

**Trigger:** Running hyperparameter sweeps or component experiments
**Goal:** Get results efficiently without wasting compute.

### Before Running

1. Ensure preprocessed data is synced to the VM
2. Use realistic backtest mode for honest scores
3. Estimate runtime: `n_configs × n_realizations × ~2s per fold` (with preprocessed data)
4. Run on existing large VM (c2-standard-60), not new VMs

### While Running

1. Monitor: `tail -f experiment.log`
2. Don't reset VMs if SSH times out — wait or create new VM
3. Check partial results periodically

### After Completing

1. Download results
2. Compare top configs to V10 baseline
3. If improvement found: update defaults, re-run realistic backtest for confirmation
4. Delete VMs when done
5. Upload results to GCS for reference

---

## Skill Reference

| Phase | Skill | When |
|-------|-------|------|
| Round active | `/analyze-round` | Map analysis + staged detection |
| Round active | `/deploy-round` | Submit predictions |
| Round complete | `/review-round` | Fetch score + update GT |
| Improving | `/backtest` | LOO cross-validation |
| Improving | `/evaluate` | Quick approach testing |
| Building | `/brainstorm` | Design new components |
| Building | Subagent-driven dev | Implement plans |

## Future Improvements

1. **Pre-flight check before deploy** — run V10 on most recent completed round locally (~30s) to verify no regressions before deploying live
2. **Round completion monitor** — cron job or polling to detect when rounds close and auto-trigger Workflow 2
3. **Replay-based realistic backtest** — use actual replay year-50 frames from `seed_N_year50.npy` instead of sampling from GT distributions. More realistic than current `make_realistic_query_fn`
4. **Bad score investigation workflow** — when score < expected: compare prediction vs GT per class layer, check which seeds were worst, verify regime detection was correct
5. **Automated round-complete pipeline** — single script: fetch GT → farm replays → preprocess → re-backtest

## Anti-Patterns to Avoid

1. **Safety-net deploys** — never submit early with intent to overwrite later. Resubmission is untested, 5 submits total (1/seed). Submit once, make it count.
2. **Skipping queries to save time** — queries are worth +5.5 pts (measured). Always use all 50. Even the first 10 give +3.9 pts.
3. **Analysis paralysis during active rounds** — time-box analysis, always leave 5-min buffer before round close. R18 was missed this way.
4. **Creating many small VMs** — use one large VM with ProcessPoolExecutor
5. **Resetting VMs** — kills running experiments, use new VM instead
6. **Raw JSON replay parsing in sweeps** — use preprocessed .npz data
7. **Standard backtest for final validation** — use realistic mode
8. **Deploying untested strategy on high-weight rounds** — backtest first
9. **Forgetting to update GT cache** — always run cache_ground_truth.py after round closes
10. **Running experiments without preprocessed data** — preprocess first, sweep second
11. **Running backtests locally** — use GCP VMs. 280 tasks in 22s on c2-standard-60 vs 20+ min locally.
