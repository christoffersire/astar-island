---
name: analyze-round
description: Analyze the current active round's map for the Astar Island competition. Examines settlement patterns, ports, coastal features, and compares to historical rounds to predict likely regime and recommend a strategy. Use this at the start of every new round, when the user says "new round", "analyze the map", "what's this round like", or wants to understand a round's characteristics before deploying.
argument-hint: [round-id]
allowed-tools:
  - Read
  - Write
  - Edit
  - Bash
  - Grep
  - Glob
---

# Analyze Round: Staged Analysis and Deployment

Analyze a round using the staged approach: map analysis → detection queries → regime confirmation → deployment recommendation.

**IMPORTANT**: If the round window is closing (<10 min remaining), skip analysis and deploy V10 immediately. Deploy first, analyze second.

## Step 1: Fetch Round and Run RoundStrategizer

```python
import os, json, sys, numpy as np
sys.path.insert(0, '.')

TOKEN = os.environ.get("AINM_TOKEN", "")
if not TOKEN:
    print("ERROR: AINM_TOKEN not set")
    sys.exit(1)

from core.api import AstarAPI
api = AstarAPI()
round_info = api.get_active_round()
detail = api.get_round_detail(round_info['id'])
budget = api.get_budget()

print(f"Round: {round_info['id']}")
print(f"Seeds: {len(detail['initial_states'])}")
print(f"Budget: {budget['queries_used']}/{budget['queries_max']} used")

# Save for deployment
import json
with open('/tmp/current_round_detail.json', 'w') as f:
    json.dump(detail, f)
```

## Step 2: Map Analysis with RoundStrategizer

```python
from components.round_strategizer import RoundStrategizer

rs = RoundStrategizer()
# V10 backtest scores (19 rounds, standard mock)
rs.v10_scores = {
    '2a341ace': 91.41, '324fde07': 86.12, '36e581f1': 64.76,
    '3eb0c25d': 90.70, '597e60cf': 92.05, '71451d74': 83.71,
    '75e625c3': 89.15, '76909e29': 90.79, '795bfb1f': 54.68,
    '7b4bda99': 90.20, '8e839974': 91.88, '8f664aed': 81.21,
    'ae78003a': 83.61, 'b0f9d1bf': 77.96, 'c5cdf100': 93.88,
    'cc5442dd': 91.04, 'd0a2c894': 77.84, 'f1dac9a9': 87.17,
    'fd3c92ff': 80.82,
}

grid = detail['initial_states'][0]['grid']
analysis = rs.analyze(grid)
print(analysis.summary())
```

This gives: similar historical rounds with V10 scores, predicted regime, confidence, expected score range, and strategy recommendations (detection queries, bandwidth, cross_seed_weight).

## Step 3: Per-Seed Map Summary

Show how seeds differ — critical for identifying outlier seeds:

```python
from core.grid import analyze_map

print("\nPer-seed breakdown:")
for si, state in enumerate(detail['initial_states']):
    a = analyze_map(np.array(state['grid']))
    print(f"  Seed {si}: {a.n_settlements} settl, {a.n_ports} ports, "
          f"{a.n_forests} forests, {a.coastal_settlements} coastal")
```

## Step 4: Detection Queries — All Seeds

Spend 1 query per seed to check settlement survival across ALL seeds. This reveals per-seed regime variation (some seeds may be collapse while others are survival).

```python
from core.types import H, W
from components.regime_detection import select_regime_detection_viewports

for seed_idx in range(len(detail['initial_states'])):
    grid = np.array(detail['initial_states'][seed_idx]['grid'])
    vps = select_regime_detection_viewports(grid, n_viewports=1)
    vx, vy, vw, vh = vps[0]
    vw, vh = min(vw, W-vx), min(vh, H-vy)

    result = api.simulate(round_info['id'], seed_idx, vx, vy, vw, vh)

    n_init = n_surv = 0
    for dy in range(len(result['grid'])):
        for dx in range(len(result['grid'][0])):
            gy, gx = vy + dy, vx + dx
            if 0 <= gy < H and 0 <= gx < W:
                if grid[gy, gx] in (1, 2):
                    n_init += 1
                    if result['grid'][dy][dx] in (1, 2):
                        n_surv += 1

    pct = n_surv / max(n_init, 1) * 100
    print(f"  Seed {seed_idx}: {n_surv}/{n_init} survived ({pct:.0f}%)")
```

## Step 5: Decision Point

Present findings and ask user to confirm deployment:

```
=== ROUND ANALYSIS COMPLETE ===
Round: <id>
Map: <settlements> settlements, <ports> ports
Regime: <survival/collapse> (confidence: <high/low>)
Per-seed survival: [<seed0%>, <seed1%>, ...]
Expected V10 score: <mean> (range <min>–<max>)
Queries used for analysis: <n>
Remaining budget: <50-n>

Ready to deploy V10? (yes/no)
```

**DO NOT deploy without user confirmation.**

## Step 6: Deploy V10

Only after user confirms:

```python
from strategies.v10_validated import V10Strategy

strategy = V10Strategy()
remaining = budget['queries_max'] - api.get_budget()['queries_used']

def query_fn(rid, seed_index, vx, vy, vw, vh):
    return api.simulate(rid, seed_index, vx, vy, vw, vh)

result = strategy.predict(round_info['id'], detail['initial_states'], query_fn, budget=remaining)

for i, pred in enumerate(result.predictions):
    resp = api.save_and_submit(round_info['id'], i, np.array(pred))
    print(f"Seed {i}: {resp['status']}")
```
