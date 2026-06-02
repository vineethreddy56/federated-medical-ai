# Decentralized Federated Learning for Privacy-Preserving Medical AI

A production-grade simulation of federated learning across 5 simulated hospitals,
with differential privacy and an Ethereum blockchain audit trail.

---

## What this project does

Five simulated hospitals collaboratively train an X-ray classification model
**without ever sharing patient data**. Only model weight updates travel the network.
Every training round is cryptographically logged to a smart contract.

| Capability | Technology |
|---|---|
| Federated learning | Flower (flwr) + FedAvg |
| CNN model | PyTorch |
| Differential privacy | Opacus |
| Malicious client detection | Z-score gradient norm analysis |
| Blockchain logging | Ethereum (Hardhat) + Web3.py |
| Smart contract | Solidity 0.8.19 |

---

## Project structure

```
federated-medical-ai/
├── main.py              ← Single-command simulation entry point  (Phase 5)
├── model.py             ← CNN architecture shared by all clients (Phase 2)
├── client.py            ← Hospital node — trains locally         (Phase 2/3)
├── server.py            ← Aggregator — FedAvg + security         (Phase 2)
├── privacy.py           ← Differential privacy module            (Phase 3)
├── blockchain.py        ← Ethereum interface via Web3.py         (Phase 4)
├── utils/
│   └── data_utils.py    ← MNIST partitioning (IID + Non-IID)    (Phase 2)
├── contracts/
│   └── FLLogger.sol     ← Solidity audit contract                (Phase 4)
├── scripts/
│   └── deploy.js        ← Hardhat deployment script              (Phase 4)
├── hardhat.config.js    ← Local Ethereum node config             (Phase 4)
└── requirements.txt
```

---

## Quick start (5 minutes)

### 1. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the simulation (no blockchain needed)
```bash
python main.py --rounds 5
```

You'll see accuracy climb from ~10% to ~95% over 5 rounds.

### 3. Run with differential privacy
```bash
python main.py --rounds 10 --use-dp
```

### 4. Run with non-IID data (more realistic)
```bash
python main.py --rounds 10 --use-dp --non-iid
```

---

## Full stack with blockchain

### Prerequisites
- Node.js 18+ (`node --version`)
- npm

### Setup
```bash
# Install Hardhat
npm install --save-dev hardhat @nomicfoundation/hardhat-toolbox

# Terminal 1: start local Ethereum node (keep running)
npx hardhat node

# Terminal 2: deploy the smart contract
npx hardhat run scripts/deploy.js --network localhost

# Terminal 2: run simulation with blockchain logging
python main.py --rounds 10 --use-dp --use-blockchain
```

### Query the audit trail
```bash
python blockchain.py --query
```

### Verify model integrity
```bash
python blockchain.py --verify 5 --model-path global_model_round_5.pt
```

---

## CLI reference

```
python main.py [options]

  --rounds N          Number of FL rounds (default: 10)
  --num-clients N     Number of hospital clients (default: 5)
  --use-dp            Enable differential privacy (Opacus)
  --dp-epsilon FLOAT  Privacy budget target (default: 10.0)
  --dp-noise FLOAT    Noise multiplier σ (default: 1.1)
  --dp-clip FLOAT     Gradient clip norm C (default: 1.0)
  --use-blockchain    Log to local Ethereum node
  --non-iid           Non-IID data split (harder, realistic)
  --plan-only         Show DP budget plan and exit
```

---

## Expected results

| Mode | Rounds | Final accuracy |
|---|---|---|
| No DP, IID | 10 | ~97% |
| DP ε=10, IID | 10 | ~94% |
| DP ε=10, Non-IID | 10 | ~88% |
| DP ε=1, IID | 10 | ~86% |

---

## Architecture

```
┌─────────────────── CLIENT LAYER ───────────────────┐
│  Hospital A   Hospital B   Hospital C   Hospital D  │
│  local data   local data   local data   local data  │
│    + DP         + DP         + DP         + DP      │
└──────────────────────┬─────────────────────────────┘
                       │ model weights only (no data)
                       ▼
┌─────────────── AGGREGATION LAYER ──────────────────┐
│  FedAvg + malicious client detection               │
│  w_global = Σ (n_k / N) × w_k                     │
└──────────────────────┬─────────────────────────────┘
                       │ SHA-256 hash + accuracy
                       ▼
┌─────────────── BLOCKCHAIN LAYER ───────────────────┐
│  FLLogger.sol  →  immutable round logs             │
│  round | hash | participants | accuracy | timestamp │
└────────────────────────────────────────────────────┘
```

---

## Key design decisions

**Why Flower over PySyft/TFF?**
Framework-agnostic, actively maintained, works with PyTorch or Keras,
production-ready. PySyft has had years of API instability.

**Why differential privacy at the client?**
Gradient inversion attacks (Zhu et al. 2019) can reconstruct training images
from weight updates alone. DP noise makes reconstruction mathematically
infeasible with a provable guarantee: Pr[M(D) ∈ S] ≤ e^ε × Pr[M(D') ∈ S].

**Why blockchain vs a database?**
A database can be edited by whoever controls the server. Blockchain entries
are append-only and tamper-proof — even the contract owner cannot delete
or modify a logged round. Critical for HIPAA audit trails.

**Why Hardhat over mainnet Ethereum?**
Zero gas costs, instant transactions, 20 pre-funded test accounts.
Identical smart contract code runs on Sepolia testnet or mainnet
with only a config change.

---

## Extending to real X-ray data

Replace MNIST with NIH Chest X-Ray dataset:

```python
# utils/data_utils.py — swap this:
trainset = datasets.MNIST(...)

# with this:
from torchvision.datasets import ImageFolder
trainset = ImageFolder(
    root="./chest_xray/train",
    transform=transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
)
```

And change `MedicalCNN(num_classes=10)` to `MedicalCNN(num_classes=2)`
(normal vs pneumonia).

---

## Privacy parameters guide

| ε target | σ noise | Expected accuracy | Use case |
|---|---|---|---|
| 0.1 | ~4.0 | ~75% | Strongest privacy, research |
| 1.0 | ~2.0 | ~88% | Strong, clinical research |
| 10.0 | ~1.1 | ~94% | Practical medical FL |
| ∞ | 0 | ~97% | No privacy (baseline) |

---

## License

MIT — free for academic and commercial use.
