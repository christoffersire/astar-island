# Session Prompt: MinXEnt Constraint Pipeline — Revisited

## Session Goal

Revisit and revise the MinXEnt constraint pipeline design (`docs/superpowers/specs/2026-03-21-minxent-constraint-pipeline-design.md`) incorporating everything learned from the v7/v8 implementation session on 2026-03-21.

The MinXEnt spec was shelved prematurely due to time pressure. The theoretical framework is sound and addresses a genuine gap in our current approach: **spatial coherence**. This session should fix the known bugs, integrate the empirically validated techniques from v7/v8, and produce a revised spec ready for implementation.

**Do NOT rush.** Take time to analyze, reason about trade-offs, and validate assumptions. Use the brainstorming skill.

## What Happened on 2026-03-21

### We built v7 (multi-scenario ensemble)
- Replay-derived per-round transition tables as anchor scenarios (8 rounds × ~88 replays/seed)
- JAX gap-fill scenarios at interpolated parameters
- v3 feature lookups (2x prior weight) + Markov predictor as additional scenarios
- Bayesian log-likelihood scoring against API observations
- Adaptive viewport planning (disagreement for calibration, entropy for correction)
- **Result: 79.5 in backtest**, matching v3

### We found critical bugs relevant to MinXEnt
1. **One-hot observation locking destroys predictions.** The MinXEnt spec (line 224-227) says `grid_dist[x, y] = one_hot(observed_class) — locked, never updated`. API observations are stochastic samples, NOT deterministic reveals. A cell with GT `[0.4, 0.3, 0.2, 0.1, 0, 0]` returns a random class each query. Locking to one-hot caused v7 to score 6.0 instead of 79.5.

2. **regime_adjust double-counts evidence.** When combined with per-cell Bayesian updates, regime_adjust rescales probabilities using the SAME observations that already shifted the per-cell posteriors. This degraded scores by ~8 points. The MinXEnt spec's regime posterior (emergent from constraint residuals) may avoid this since it's structurally different from per-cell updates — but verify carefully.

3. **prior_strength=10 is empirically optimal.** Sweep results:
   | prior_strength | Score |
   |---|---|
   | 1 | 53.78 |
   | 3 | 70.94 |
   | 5 | 75.22 |
   | **10** | **77.62** |
   | 50 | 76.61 |
   | inf | 73.09 |

   This means the prior accounts for ~90% of prediction quality. Any observation processing (IPF iterations, constraint propagation, Bayesian updates) operates on the ~10% margin. This has implications for how much compute to spend on the MinXEnt solver vs the prior construction.

### We deployed v3 for Round 13 and scored 85.6
- Round 13 had 43 isolated settlements, 0 ports, 0 coastal — structurally unique
- Claude Code map analysis correctly predicted harsh survival from map structure
- Increased detection queries from 5→10 for the unusual map
- Observed survival rate: 23.3% (harsh survival)
- 85.6 is our all-time best score, on a 1.89x weight round

### Key insight: prior quality > observation quantity
v3 with 5 queries scores 79.5. v7 with 50 queries + Bayesian updates also scores 79.5. The prior is the bottleneck, not the observation processing. The best ROI is making a better prior.

## The Case FOR MinXEnt (what v8 lacks)

### 1. Spatial coherence
v8 treats each cell independently within a scenario. If cell (5,5) is a settlement that survived, our prediction for neighbor (5,6) doesn't change — but it SHOULD. Settlement survival is spatially correlated. IPF with neighborhood constraints propagates this information.

**Concrete example:** In a survival round, if we observe a cluster of 4 settlements where 3 survived, the 4th (unobserved) is very likely to have survived too. v8 doesn't capture this — it uses the scenario prior for the unobserved cell, ignoring the nearby evidence. MinXEnt would propagate the constraint "expected settlements in this 3×3 window ≈ 3" to push the unobserved cell toward survival.

### 2. Theoretically optimal for KL scoring
Jaynes' principle: among all distributions consistent with known constraints, the MaxEnt/MinXEnt distribution makes the fewest additional assumptions. Since we're scored on KL divergence, this is the theoretically optimal prediction framework. Our weighted scenario average has no such guarantee — it might bake in assumptions (from specific past rounds) that are wrong for the current round.

### 3. Constraint-based reasoning handles novelty
v8 asks "which past round does this look like?" — pattern matching. MinXEnt asks "what constraints does the data satisfy?" — first principles. When Round 13 presented a never-before-seen map structure (all isolated, no ports), pattern matching to past rounds is weaker than reasoning from constraints.

### 4. The prior construction is independent of the solver
The MinXEnt spec's Round Primer (JAX sims) and constraint library (replay data) can be used AS the prior for the MinXEnt solver. The v8 ensemble's scenario selection could FEED INTO MinXEnt rather than replace it:

```
v8 Ensemble → selects best prior (regime identification)
     ↓
MinXEnt Solver → enforces spatial coherence on that prior
     ↓
Bayesian Updates → corrects individual cells at the margin
```

## The Case AGAINST MinXEnt (risks and costs)

### 1. IPF convergence is not guaranteed
The spec acknowledges this. With hundreds of overlapping constraints across ~1,200 dynamic cells, the fixed-point iteration may oscillate. The damped scaling helps but adds complexity (oscillation detection, constraint dropping). This is engineering risk.

### 2. Spatial constraints may not help enough at prior_strength=10
If the prior already accounts for 90% of prediction quality, and spatial constraints only affect the 10% margin, the improvement might be <1 point. Is that worth ~400 lines of solver code + convergence risk?

### 3. Constraint generalization across maps
Round 13 proved that neighborhood constraints calibrated on clustered-settlement maps would be WRONG for isolated-settlement maps. The constraint library needs to handle map-type variation, or it actively hurts.

### 4. Complexity budget
v3 = 225 lines, scores 85.6. v8 = ~400 lines, scores 79.5 in backtest. More complexity has not produced better competition results. Adding an IPF solver might add 400+ lines for marginal gain.

## Questions to Explore in This Session

### Architecture questions
1. **Should MinXEnt replace the ensemble or layer on top of it?** The synthesis approach (ensemble → MinXEnt → Bayesian) uses each for what it does best. But is that over-engineered?

2. **Can we do lightweight spatial coherence without full IPF?** For example: simple Gaussian smoothing (already in v5), or a single-pass nearest-neighbor propagation, or spatial averaging within settlement clusters. These capture 80% of the spatial signal at 10% of the complexity.

3. **Which constraints actually help?** The spec defines 4 tiers. Cell-level priors (tier 1) are essentially what v8 already uses. Global regime constraints (tier 4) are what v3's regime detection captures. The untested value is in tiers 2-3 (neighborhood/regional). Can we validate these empirically before building the solver?

### Empirical questions
4. **What's the spatial correlation in replay data?** Before building spatial constraints, measure: if a settlement survives, what's the conditional probability its neighbor survives? If this is close to the unconditional probability, spatial constraints won't help.

5. **Can we backtest spatial coherence cheaply?** Take v8's predictions, apply Gaussian smoothing with various sigmas, and re-score. If smoothing helps, there's signal in spatial coherence. If not, save the engineering effort.

6. **What's the per-round variation in constraint targets?** If "expected settlements in 3×3 window" varies from 2.1 to 2.3 across survival rounds but jumps to 0.3 for collapse, the constraint is just a proxy for regime — already captured by tier 4. If it varies meaningfully WITHIN a regime (e.g., 1.5 for Round 1 vs 2.8 for Round 5, both survival), it carries new information.

### Implementation questions
7. **How to handle the observation model in IPF?** The original spec locks observed cells to one-hot (broken). Options:
   - A: Bayesian posterior as soft constraint (observed cells get high-weight CellPrior)
   - B: Lock observed cells but with the empirical distribution from K observations (not one-hot from 1)
   - C: Don't lock at all — treat observations as additional linear constraints on cell distributions

8. **MinXEnt prior pull (eta parameter) vs prior_strength?** The spec has `grid_dist = grid_dist^(1-eta) * prior^eta` as a regularizer toward the prior. This serves a similar purpose to prior_strength in Bayesian updates. How do they interact? Should one replace the other?

9. **What convergence criterion is practical?** The spec says "max change < epsilon or 50 iterations." Given that we're operating on the 10% margin, convergence precision matters less. Maybe 5-10 iterations is enough.

## Files to Read

### The MinXEnt spec (to be revised)
- `docs/superpowers/specs/2026-03-21-minxent-constraint-pipeline-design.md` — the original v6 spec with 4-tier constraints, IPF solver, Round Primer

### The v8 spec (what works now)
- `docs/superpowers/specs/2026-03-21-v8-sim-scenario-pipeline-design.md` — ensemble approach with empirically validated parameters

### Working code (v7/v8 modules)
- `shared_types.py` — Scenario, Observation, ScoredEnsemble data structures
- `replay_scenarios.py` — per-round transition tables from replay data
- `scenario_scorer.py` — Bayesian log-likelihood scoring
- `adaptive_planner.py` — viewport selection
- `ensemble_blender.py` — weighted blend + Bayesian updates (prior_strength=10)
- `jax_scenarios.py` — JAX gap-fill scenario generation
- `pipeline_v7.py` — current orchestrator

### Reference implementations
- `pipeline.py` — v5 (Bayesian per-cell + Beta-Binomial regime, 834 lines)
- `solve_v2_r13.py` — v3 with 10-query tweak (deployed for Round 13, scored 85.6)
- `bayesian_predictor.py` — Dirichlet per-cell model used by v5
- `feature_predictor.py` — v3's context-based lookups

### Data and results
- `data/replays/` — 3.6GB replay data, 8 rounds, ~88 replays per seed
- `data/ground_truth_cache.json` — ground truth for 8 completed rounds (40 seeds)
- `backtest_v7.py` / `backtest_v4_vs_v5.py` — evaluation frameworks

### Memory files
- `.claude/projects/*/memory/project_scores_and_strategy.md` — per-round scores, key findings
- `.claude/projects/*/memory/project_competition.md` — competition mechanics
- `.claude/projects/*/memory/reference_replay_endpoint.md` — replay API details

## Suggested Approach

1. **Start with empirical validation** before any design work:
   - Measure spatial correlation in replay data (question 4)
   - Test if spatial smoothing improves v8 predictions (question 5)
   - Analyze constraint target variance across rounds (question 6)

2. **If spatial signal exists**, design a MinXEnt layer that sits on top of v8's ensemble prior. Fix the known bugs (observation model, convergence). Keep the constraint set minimal (maybe just tier 1 cell priors + tier 4 global + one carefully chosen neighborhood constraint).

3. **If spatial signal is weak**, document the finding and close the MinXEnt spec as superseded by v8. The theoretical argument doesn't matter if the empirical data doesn't support it with our limited training set.

4. **Either way**, the Round Primer (JAX sims on THIS grid) from the MinXEnt spec should be properly integrated into v8 — it's the most valuable idea from that spec and isn't fully implemented yet.

## Competition Context
- NM i AI 2026, Astar Island challenge
- 40×40 Norse civilization simulator, 6-class terrain predictions
- Scored on entropy-weighted KL divergence: `score = 100 * exp(-3 * weighted_KL)`
- 50 queries per seed, 5 seeds, 15×15 viewports, ~160 minutes per round
- Current rank ~45/207, best score 85.6 (Round 13)
- Replay data: 9+ rounds in GCS (`gs://astar-island-data`)
- Unlimited GCP compute (L4 GPU for JAX, high-CPU VMs for calibration)
