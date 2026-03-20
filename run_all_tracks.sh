#!/bin/bash
# Run all 5 strategy tracks in parallel with output logging.
# Usage: ./run_all_tracks.sh [results_dir]
set -euo pipefail

RESULTS_DIR="${1:-results_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$RESULTS_DIR"

echo "============================================================"
echo "  ASTAR ISLAND — PARALLEL STRATEGY EVALUATION"
echo "  Results dir: $RESULTS_DIR"
echo "  Started: $(date)"
echo "============================================================"

# Track A: CatBoost + SHAP + Isotonic Calibration
echo "[Track A] Launching CatBoost + SHAP + calibration..."
python3 track_a_shap_catboost.py > "$RESULTS_DIR/track_a.log" 2>&1 &
PID_A=$!

# Track B: Minimum Variance Ensemble (Markowitz)
echo "[Track B] Launching Markowitz ensemble..."
python3 track_b_ensemble.py > "$RESULTS_DIR/track_b.log" 2>&1 &
PID_B=$!

# Track C: Spatial Smoothing + GP
echo "[Track C] Launching spatial smoothing + GP..."
python3 track_c_spatial.py > "$RESULTS_DIR/track_c.log" 2>&1 &
PID_C=$!

# Track D: Info-Theoretic Viewport Planning
echo "[Track D] Launching info-theoretic viewport planning..."
python3 track_d_info_viewport.py > "$RESULTS_DIR/track_d.log" 2>&1 &
PID_D=$!

# Track E: EM Regime Discovery
echo "[Track E] Launching EM regime discovery..."
python3 track_e_regime.py > "$RESULTS_DIR/track_e.log" 2>&1 &
PID_E=$!

echo ""
echo "All 5 tracks launched. PIDs: A=$PID_A B=$PID_B C=$PID_C D=$PID_D E=$PID_E"
echo "Monitoring... (tail -f $RESULTS_DIR/track_*.log to watch)"
echo ""

# Wait for all and report
FAILED=0
for TRACK in A B C D E; do
    VAR="PID_$TRACK"
    PID=${!VAR}
    LOWER=$(echo "$TRACK" | tr 'A-Z' 'a-z')
    if wait "$PID"; then
        echo "[Track $TRACK] COMPLETED — see $RESULTS_DIR/track_${LOWER}.log"
    else
        echo "[Track $TRACK] FAILED (exit $?) — see $RESULTS_DIR/track_${LOWER}.log"
        FAILED=$((FAILED + 1))
    fi
done

echo ""
echo "============================================================"
echo "  ALL TRACKS DONE — $FAILED failures"
echo "  Finished: $(date)"
echo "============================================================"

# Print summary from each log
echo ""
echo "=== RESULTS SUMMARY ==="
for LOWER in a b c d e; do
    UPPER=$(echo "$LOWER" | tr 'a-z' 'A-Z')
    echo ""
    echo "--- Track $UPPER ---"
    if [ -f "$RESULTS_DIR/track_${LOWER}.log" ]; then
        # Extract SUMMARY or last 20 lines
        if grep -q "SUMMARY" "$RESULTS_DIR/track_${LOWER}.log"; then
            sed -n '/SUMMARY/,$p' "$RESULTS_DIR/track_${LOWER}.log" | head -30
        else
            tail -20 "$RESULTS_DIR/track_${LOWER}.log"
        fi
    else
        echo "  (no output)"
    fi
done

exit $FAILED
