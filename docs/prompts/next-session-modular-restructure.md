# Session Prompt: Modular Strategy Architecture + Claude Code Skills

## Context

We're competing in NM i AI 2026 (Astar Island challenge). We predict 6-class terrain probability distributions on a 40x40 Norse civilization simulator. Scored on entropy-weighted KL divergence: `score = 100 * exp(-3 * weighted_KL)`. Higher is better.

**Current state:** We have multiple strategies (v3, v5, v7) that all score ~79.5 in backtest. The codebase is monolithic — solver files in the root directory, scattered predictors, no common interface. We deployed v3 for Round 13 manually.

**The opportunity we're missing:** Each round gives us ~160 minutes and unlimited GCP compute. We currently submit within 60 seconds using v3 and waste the remaining 159 minutes. We also have ~3,500 replays from 8+ completed rounds in GCS (`gs://astar-island-data`).

**What we want to build:** A modular codebase where Claude Code acts as a strategic coordinator — analyzing maps, dispatching simulations, selecting strategies — while the strategies themselves run as deterministic Python code.

## What to build (two parts)

### Part 1: Modular Codebase Restructure

Restructure the current flat codebase into a modular architecture:

```
astar-island/
├── core/                           # Shared infrastructure
│   ├── api.py                      # All API interactions (query, submit, rounds, budget)
│   ├── types.py                    # Shared types: Scenario, Observation, etc.
│   ├── scoring.py                  # KL divergence, weighted scoring, competition metric
│   └── grid.py                     # Grid analysis: context extraction, clustering,
│                                   #   settlement patterns, coastal detection, quadrants
│
├── strategies/                     # Pluggable prediction strategies
│   ├── base.py                     # Abstract interface (see below)
│   ├── v3_regime.py                # Regime-specific feature lookup (proven 79.5 avg)
│   ├── v5_bayesian.py              # Dual Bayesian + Beta-Binomial blend
│   ├── v7_ensemble.py              # Multi-scenario ABC ensemble
│   └── registry.py                 # Strategy registry: names, metadata, backtest scores
│
├── components/                     # Reusable building blocks (strategies compose these)
│   ├── feature_lookup.py           # Context-based transition tables
│   ├── bayesian_predictor.py       # Dirichlet-Categorical per-cell model
│   ├── markov_predictor.py         # Replay transition matrices
│   ├── regime_detection.py         # Binary, Beta-Binomial, EM regime detection
│   ├── viewport_planning.py        # Entropy, disagreement, importance-based placement
│   └── post_processing.py          # Smoothing, floor enforcement, normalization
│
├── simulation/                     # Compute-heavy simulation
│   ├── local_sim.py                # CPU simulator
│   ├── local_sim_jax.py            # JAX GPU simulator
│   ├── replay_scenarios.py         # Replay-derived transition tables
│   └── gcp_runner.py               # Launch/monitor GCP VMs for simulation
│
├── data/
│   ├── replays/                    # Raw replay JSON files
│   ├── ground_truth/               # ground_truth_cache.json
│   └── results/                    # NEW: tracked results
│       ├── backtest/               # Per-strategy backtest scores (JSON)
│       └── rounds/                 # Per-round: strategy used, score, predictions
│
└── evaluation/
    ├── backtest.py                 # Leave-one-out framework
    └── compare.py                  # Head-to-head strategy comparison
```

#### Strategy Interface

Every strategy must implement:

```python
class Strategy(ABC):
    name: str
    description: str

    def analyze_map(self, grid: np.ndarray) -> dict:
        """Return map analysis relevant to this strategy.
        E.g., settlement density, cluster structure, regime prediction."""

    def predict(self, round_id: str, initial_states: list,
                query_fn: Callable, n_queries: int = 50) -> list[np.ndarray]:
        """Generate predictions for all seeds.
        query_fn(round_id, seed_index, vx, vy, vw, vh) -> observed_grid
        Returns list of (40, 40, 6) arrays, one per seed."""

    def backtest_scores(self) -> dict:
        """Return known backtest performance.
        E.g., {'overall': 79.5, 'collapse': 69.0, 'harsh_survival': 83.0}"""

    def recommended_for(self, map_analysis: dict) -> float:
        """Return confidence 0-1 that this strategy is best for this map.
        Based on map characteristics + known backtest performance."""
```

#### Results Tracking

Every submission should log to `data/results/rounds/{round_id}.json`:
```json
{
  "round_id": "7b4bda99",
  "strategy": "v3_regime",
  "parameters": {"detection_queries": 10},
  "map_analysis": {"n_settlements": 43, "n_ports": 0, "all_isolated": true},
  "regime_detected": "survival",
  "survival_rate_observed": 0.233,
  "score": null,
  "submitted_at": "2026-03-21T08:45:00Z"
}
```
Score gets filled in after round closes. This builds a dataset for strategy selection over time.

### Part 2: Claude Code Skills

Build skills that make Claude Code an effective round coordinator. The flow:

```
Round activates (160 min)
         │
         ▼
  /analyze-round          ← Claude Code analyzes map, compares to history
         │
         ▼
  /simulate-round         ← Dispatch parallel JAX sims on GCP
         │
         ▼
  /select-strategy        ← Compare strategies, pick best for this map
         │
         ▼
  /deploy-round           ← Execute selected strategy, review, submit
         │
         ▼
  /review-round           ← After round closes, log score, update knowledge
```

#### Skill: /analyze-round
- Fetch active round info (map, seeds, time remaining, budget)
- Analyze map: terrain distribution, settlement patterns (isolated vs clustered, coastal vs inland, ports), forest adjacency, mountain barriers, quadrant balance
- Compare to ALL past rounds: find closest matches by settlement count, structure, terrain mix
- Flag anything unusual ("zero ports — never seen before", "all isolated settlements")
- Predict likely regime based on map similarity to known rounds
- Output: structured map analysis dict + natural language summary

#### Skill: /simulate-round
- Take the current map and dispatch JAX sims on GCP
- Run under multiple parameter sets (survival-like, collapse-like, interpolated)
- Monitor completion, pull results
- Analyze sim results: per-cell distributions, regime profiles, settlement survival rates
- Compare sim predictions to replay-derived scenarios
- Output: list of Scenario objects ready for the ensemble pipeline

#### Skill: /select-strategy
- Load all available strategies from registry
- For each strategy: call `analyze_map()` and `recommended_for()`
- Cross-reference with backtest scores and past round results
- Consider map-specific factors (e.g., "all isolated → v3's global adjustment is well-suited")
- Present recommendation with reasoning
- Allow human override
- Output: selected strategy + parameters

#### Skill: /deploy-round
- Execute the selected strategy's `predict()` method
- Show prediction summary before submitting (regime detected, survival rate, query usage)
- Require confirmation before submitting (safety gate)
- Log everything to results tracking
- Output: submission confirmation

#### Skill: /review-round
- After round closes, fetch the score
- Compare to predictions and backtest expectations
- Log to results tracking
- If score was surprisingly good/bad, analyze why
- Update strategy recommendations based on new data
- Output: round retrospective

## Key principles

1. **Strategies are deterministic code.** Claude Code picks which to run, not how they run internally.
2. **Claude Code reasons about maps, not pixels.** The grid analysis turns the map into structured data Claude Code can reason about.
3. **Parallel dispatch is a superpower.** Claude Code can launch 3-4 simulation agents on GCP simultaneously while it reasons about the map.
4. **Results compound.** Every round's results improve future strategy selection. The `data/results/` directory is the learning signal.
5. **Safety first.** /deploy-round has a confirmation gate. No accidental submissions.
6. **Skills are the playbook.** They encode the workflow so every round follows the same disciplined process, even at 3am.

## What we know from experience

From today's session (Round 13, 2026-03-21):
- v3 scores 79.5 avg, v7 also ~79.5 after bug fixes
- Map analysis correctly predicted harsh survival (23.3% observed)
- Isolated settlements + no ports = unusual map, needed more detection queries
- The 160-minute window was completely unused (submitted in 60s)
- Parallel agent dispatch works well (5 modules built simultaneously)
- Replay data (3.6GB in GCS) is underutilized — per-round transition tables are valuable
- Key backtest scores to beat: v3 79.5 mean, 69.0 collapse worst, 83.0 harsh survival best
- regime_adjust.py double-counts evidence when used with Bayesian observation updates — disable it when doing per-cell updates

## Files to read for context
- `docs/superpowers/specs/2026-03-21-v7-sim-powered-ensemble-pipeline-design.md` — v7 architecture
- `pipeline.py` — v5 implementation (834 lines, current test branch)
- `solve_v2_r13.py` — v3 implementation with 10-query tweak (just deployed on Round 13)
- `shared_types.py` — v7 data structures
- `replay_scenarios.py` — per-round transition tables from replay data
- `scenario_scorer.py` — Bayesian scenario scoring
- `calibrate_from_replays.py` — parameter fitting from replays
- `local_sim_jax.py` — JAX GPU simulator
- Memory files in `.claude/projects/*/memory/` — competition context, scores, strategies

## Start with brainstorming

Use the brainstorming skill to validate and refine this architecture before implementing. Key questions to explore:
1. Is the strategy interface right? What methods are missing?
2. Should components be strategies' internal concern or shared?
3. How should the results tracking integrate with strategy selection?
4. What's the MVP — what's the minimum restructure needed to enable the skills?
5. Can we restructure incrementally (keep old code working while building new structure)?
