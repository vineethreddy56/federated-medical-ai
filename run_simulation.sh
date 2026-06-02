#!/bin/bash
# run_simulation.sh — Launch the full FL simulation
# =====================================================
# This script starts the server + 5 hospital clients
# in separate terminal processes on a single machine.
#
# In production, each hospital would run client.py on their own servers.
#
# Usage:
#   chmod +x run_simulation.sh
#   ./run_simulation.sh
#
# Optional flags:
#   --use-dp       Enable differential privacy on all clients
#   --non-iid      Use non-IID data splits
#   --blockchain   Log rounds to local Ethereum node

NUM_CLIENTS=5
NUM_ROUNDS=10
SERVER_ADDR="127.0.0.1:8080"

echo "========================================"
echo "  Federated Medical AI — Simulation"
echo "  Clients: $NUM_CLIENTS | Rounds: $NUM_ROUNDS"
echo "========================================"

# Start the aggregation server in the background
echo "[*] Starting aggregation server..."
python server.py \
    --num-rounds $NUM_ROUNDS \
    --num-clients $NUM_CLIENTS \
    --min-clients $NUM_CLIENTS \
    --server-address "0.0.0.0:8080" &

SERVER_PID=$!
echo "[*] Server PID: $SERVER_PID"

# Give the server 2 seconds to start up
sleep 2

# Start each hospital client in the background
for i in $(seq 0 $((NUM_CLIENTS - 1))); do
    echo "[*] Starting Hospital $i..."
    python client.py \
        --client-id $i \
        --num-clients $NUM_CLIENTS \
        --server-address $SERVER_ADDR \
        $@ &   # Pass any extra flags (--use-dp, --non-iid, etc.)
done

# Wait for all background processes
echo "[*] All processes started. Waiting for completion..."
wait

echo ""
echo "========================================"
echo "  Simulation complete!"
echo "  Check global_model_round_*.pt for saved checkpoints"
echo "========================================"
