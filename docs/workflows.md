# Competition Workflows

## Workflow 1: New Round Active

**Trigger:** Round appears on app.ainm.no, status = "active"
**Time budget:** Rounds last ~160 min. Act fast.
**Goal:** Submit best possible predictions before window closes.

### Phase A: Immediate Safety Net (0-2 min)

**Why:** R18 was missed because we spent 25 min analyzing. Always have a submission.

1. Verify AINM_TOKEN is set
2. Fetch round detail and budget
3. Deploy V10 with default config immediately (no pre-analysis)
4. This gives us a baseline submission we can improve on

```
/deploy-round
```

**Skip this phase ONLY if >60 min remaining and you want to analyze first.**

### Phase B: Map Analysis (2-7 min)

**Why:** Understanding the map lets us verify V10's config is appropriate and set expectations.

1. Run `/analyze-round` — uses RoundStrategizer
2. Review: similar historical rounds, expected score range, regime prediction
3. Check per-seed map variance (settlement count, port count across all 5 seeds)
4. Identify outlier seeds (e.g., R22 seed 3 had 5 ports while others had 0-2)

### Phase C: Detection Queries (7-12 min)

**Why:** 1 query per seed confirms regime. This costs 5 queries (10% of budget) but eliminates regime uncertainty.

1. Run 1 detection query per seed (settlement-rich viewport)
2. Compare observed survival rates across seeds
3. Check if any seed is collapse while others are survival
4. Update regime confidence

### Phase D: Re-deploy if Needed (12-15 min)

**Why:** If analysis reveals something unexpected (novel map, collapse seed), adjust config.

1. If regime confidence is high and matches V10 default → keep Phase A submission
2. If novel map → re-deploy with wider bandwidth (0.15) and more detection queries
3. If collapse detected → V10 handles this automatically, but verify
4. Re-submit overwrites the safety net submission

### Phase E: Monitor and Farm (15+ min)

**Why:** Use remaining time productively.

1. If replays available (completed rounds only): farm replays for calibration
2. Check experiment results on GCP
3. Prepare for next round

### Decision Tree

```
Round active?
  ├─ <10 min remaining → Deploy V10 immediately, no analysis
  ├─ 10-30 min → Skip safety net, do B→C→D→deploy
  └─ 30+ min → Full workflow A→B→C→D→E
```

---

## Workflow 2: Round Completed

**Trigger:** Round status changes to "completed"
**Goal:** Extract maximum learning from this round.

### Step 1: Fetch Score (immediate)

```
/review-round
```

1. Check our score and rank
2. Compare to expected range from pre-round analysis
3. Note any surprises

### Step 2: Update Ground Truth Cache (immediate)

**Why:** New GT = better training data for all future rounds.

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

### Track A: Hyperparameter Tuning

**When:** After collecting new rounds/replays.

1. Sync latest preprocessed data: `gsutil -m rsync -r gs://astar-island-data/preprocessed/ data/preprocessed/`
2. Run focused sweep on GCP:
   ```python
   from evaluation.backtest import backtest_strategy_realistic
   from strategies.v10_validated import V10Strategy
   # Test specific configs...
   ```
3. Compare to current best (84.49 standard, ~82 realistic)
4. If improvement found, update V10 defaults and commit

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

**Must clear ALL of these:**
- [ ] Realistic backtest mean > V10 (84.49)
- [ ] Worst fold not significantly worse than V10 (>50)
- [ ] Improvement on both survival AND collapse rounds
- [ ] No regression on any round > 3 pts
- [ ] All tests pass

### Step 5: Deployment

1. Update V10 defaults (or create V11)
2. Update CLAUDE.md with new baseline scores
3. Update analyze-round skill with new V10 scores
4. Commit and tag

---

## Workflow 5: Emergency Deployment

**Trigger:** Round window closing (<5 min), no submission yet
**Goal:** Get ANY submission in before deadline.

1. Skip all analysis
2. Deploy V10 with default config
3. Do NOT wait for confirmation — submit immediately
4. Accept whatever score we get — better than 0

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

1. **Analysis paralysis during active rounds** — deploy first, analyze second
2. **Creating many small VMs** — use one large VM with ProcessPoolExecutor
3. **Resetting VMs** — kills running experiments, use new VM instead
4. **Raw JSON replay parsing in sweeps** — use preprocessed .npz data
5. **Standard backtest for final validation** — use realistic mode
6. **Deploying untested strategy on high-weight rounds** — backtest first
7. **Forgetting to update GT cache** — always run cache_ground_truth.py after round closes
8. **Running experiments without preprocessed data** — preprocess first, sweep second
