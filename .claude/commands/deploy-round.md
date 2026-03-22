---
name: deploy-round
description: Execute a prediction strategy on the active Astar Island competition round and submit predictions. Includes safety gates requiring explicit confirmation before API submission. Use when the user says "deploy", "submit", "run the solver", "predict this round", or wants to submit predictions for an active round.
argument-hint: [strategy-name]
allowed-tools:
  - Read
  - Write
  - Edit
  - Bash
  - Grep
  - Glob
---

# Deploy Round: Execute Strategy and Submit Predictions

Execute the selected strategy on the active round. This skill has mandatory safety gates — predictions are never submitted without explicit user confirmation.

**CRITICAL CONSTRAINTS:**
- Only 5 submissions allowed per round (1 per seed)
- Resubmission is untested — treat every submit as FINAL
- Always use all 50 queries (+5.5 pts vs pure prior)
- Never submit as a "safety net" with intent to overwrite later

## Step 1: Pre-flight Checks

Verify everything is ready before running:

```python
import os, sys
sys.path.insert(0, '.')

# 1. Check token
TOKEN = os.environ.get("AINM_TOKEN", "")
if not TOKEN:
    print("BLOCKED: AINM_TOKEN not set")
    sys.exit(1)

# 2. Check for active round
from core.api import AstarAPI
api = AstarAPI()
round_info = api.get_active_round()
if not round_info:
    print("BLOCKED: No active round")
    sys.exit(1)

# 3. Check budget
budget = api.get_budget()
queries_left = budget["queries_max"] - budget["queries_used"]
print(f"Round: {round_info['id'][:8]}")
print(f"Seeds: {len(round_info.get('initial_states', []))}")
print(f"Budget: {queries_left} queries remaining")

if queries_left < 50:
    print(f"⚠️  WARNING: Only {queries_left} queries remaining (expected 50)")
    print(f"   Queries may have been spent on manual detection. V10 works best with 50.")
```

## Step 2: Select Strategy

Map `$ARGUMENTS` to a strategy. Default to `v10_validated` (best validated strategy):

```python
from strategies.registry import get_strategy

strategy_name = "$ARGUMENTS".strip() or "v10_validated"
strategy = get_strategy(strategy_name)
min_q, max_q = strategy.query_budget()
print(f"Strategy: {strategy.name}")
print(f"Query budget: {min_q}-{max_q}")
```

## Step 3: Run Strategy

```python
detail = api.get_round_detail(round_info["id"])
initial_states = detail["initial_states"]

def query_fn(round_id, seed_index, vx, vy, vw, vh):
    return api.simulate(round_id, seed_index, vx, vy, vw, vh)

result = strategy.predict(round_info["id"], initial_states, query_fn, budget=queries_left)
```

## Step 4: Show Prediction Summary — REQUIRE CONFIRMATION

Before submitting, show the user what they're about to submit:

```
=== PREDICTION SUMMARY ===
Round: <id>
Strategy: <name>
Regime detected: <result.regime_detected>
Survival rate observed: <result.survival_rate_observed>
Queries used: <result.queries_used> / <queries_left>

Per-seed prediction stats:
  Seed 0: settlement_prob_mean=<X>, entropy_mean=<X>
  ...

⚠️  THIS IS A ONE-TIME SUBMISSION — resubmission is untested.
⚠️  SUBMIT THESE PREDICTIONS? (yes/no)
```

**DO NOT submit without explicit "yes" from the user.** This is a non-negotiable safety gate.

## Step 5: Submit and Log

Only after user confirmation:

```python
import json, time
from datetime import datetime

for i, pred in enumerate(result.predictions):
    np.save(f"predictions/{round_info['id']}/seed_{i}.npy", pred)
    resp = api.submit(round_info["id"], i, pred)
    print(f"  Seed {i}: submitted — {resp}")
    time.sleep(0.5)

# Log to results tracking
log = {
    "round_id": round_info["id"],
    "strategy": strategy.name,
    "regime_detected": result.regime_detected,
    "survival_rate_observed": result.survival_rate_observed,
    "queries_used": result.queries_used,
    "submitted_at": datetime.utcnow().isoformat() + "Z",
    "score": None,
}
os.makedirs("data/results/rounds", exist_ok=True)
with open(f"data/results/rounds/{round_info['id']}.json", "w") as f:
    json.dump(log, f, indent=2)
```

## Step 6: Post-submission

After submission:
1. Confirm all 5 seeds were submitted successfully
2. Show remaining query budget
3. Remind user to run `/review-round` after the round closes
4. If significant time remaining, suggest farming replays via `gcp/deploy_fetch_replays.sh`
