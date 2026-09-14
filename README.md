# Posterior-Weighted Pricing Counterexamples: Exact Verification

This repository reproduces three analytical counterexamples from the Dümbgen–Rogers
framework, demonstrating that **posterior-weighted derivative pricing** — where model
weights are updated using physical likelihoods and derivative values are taken under
model-specific risk-neutral measures — can violate dynamic no-arbitrage (Exp 1) and
recursive consistency / tower property (Exp 2 & 3).

## Experiments

### Exp 1 — Continuous-State Two-Period Counterexample

**Goal**: Show that posterior-weighted pricing in a continuous-state two-period model
with two lognormal models generates a deterministic downward drift and hence a
tradable dynamic arbitrage.

**Key Results**:
- `pi_1^1 = S_1 / (1 + S_1)` (closed form from physical densities)
- `V_1^1(H) = 1`, `V_1^2(H) = 2 + S_1`
- **`V_1(H) = 2`** pathwise (constant, regardless of S_1)
- `V_0(H) = 5/2` (mixed time-0 price)
- **Arbitrage**: Short at 5/2, buy back at 2 → deterministic profit **1/2**

### Exp 2 — Finite-State Counterexample I (Non-Martingale Posterior)

**Goal**: Verify tower-property failure `V_0(V_1(H)) ≠ V_0(H)` with unequal priors
(π₀(p₁)=1/4) in a trinomial tree, where posterior weights are NOT martingales
under the risk-neutral measures.

**Key Results**:
- Branchwise posteriors: π₁(p₁) = 1/2 (u), 1/4 (m), 1/10 (d)
- `V_0(H) = 31/256`
- `V_0(V_1(H)) = 55/512`
- **Gap = 7/512**

### Exp 3 — Finite-State Counterexample II (Martingale Posterior)

**Goal**: Verify that tower-property failure persists even when the posterior weight
process IS a martingale under BOTH risk-neutral measures (equal priors, call option).

**Key Results**:
- Branchwise posteriors: π₁(p₁) = 3/4 (u), 1/2 (m), 1/4 (d)
- `V_0(C) = 553/128`
- `V_0(V_1(C)) = 2245/512`
- **Gap = 33/512**

## Repository Structure

```
.
├── data/                   # (empty — no external data required)
├── src/
│   ├── exp1_continuous_state.py    # Exp 1: symbolic + numerical verification
│   ├── exp2_finite_state_1.py      # Exp 2: exact rational arithmetic
│   └── exp3_finite_state_2.py      # Exp 3: exact rational arithmetic
├── exp/
│   ├── run_exp1.py         # Run Exp 1
│   ├── run_exp2.py         # Run Exp 2
│   └── run_exp3.py         # Run Exp 3
├── tests/
│   ├── test_exp1.py        # Pytest tests for Exp 1
│   ├── test_exp2.py        # Pytest tests for Exp 2
│   └── test_exp3.py        # Pytest tests for Exp 3
├── results/
│   ├── RESULTS.md          # Summary of all results and metrics
│   ├── exp1_results.png    # Plots for Exp 1
│   ├── exp1_arbitrage_wealth.png
│   ├── exp2_results.png    # Plots for Exp 2
│   └── exp3_results.png    # Plots for Exp 3
├── README.md
└── .gitignore
```

## Usage

### Run all experiments

```bash
python exp/run_exp1.py
python exp/run_exp2.py
python exp/run_exp3.py
```

### Run tests

```bash
pytest tests/ -v
```

## Dependencies

All experiments use only the Python standard library and these packages:
- `sympy` — symbolic simplification (Exp 1)
- `numpy` — numerical grid checks (Exp 1)
- `scipy` — numerical integration verification (Exp 1)
- `matplotlib` — visualisation
- `pandas` — tabular display
- `fractions` (stdlib) — exact rational arithmetic (Exp 2 & 3)
- `pytest` — test framework

No market data are required. All computations are fully synthetic and analytical.
