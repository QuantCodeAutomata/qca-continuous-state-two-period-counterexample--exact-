# Experiment Results — Posterior-Weighted Pricing Counterexamples

Generated: 2026-09-14  
Test suite: **138 / 138 passed** (0 failures)

---

## Summary

Three analytical counterexamples from the Dümbgen–Rogers framework are verified exactly.
All results are reproduced symbolically (via `sympy`) and/or with exact rational arithmetic
(via `fractions.Fraction`), with no simulation or approximation.

| Exp | Setting | Phenomenon verified | Key failure |
|-----|---------|---------------------|-------------|
| 1 | Continuous-state, 2 periods, 2 lognormal models | Dynamic no-arbitrage violation | V₀(H) > V₁(H) pathwise → profit ½ |
| 2 | Finite-state trinomial, unequal priors | Tower property failure, non-martingale posterior | V₀(H) ≠ V₀(V₁(H)) |
| 3 | Finite-state trinomial, equal priors | Tower property failure, martingale posterior | V₀(C) ≠ V₀(V₁(C)) |

---

## Experiment 1 — Continuous-State Dynamic Arbitrage

### Setup
- Time grid: t ∈ {0, 1, 2}, S₀ = 2, rₓ = 0, J = 2 models
- Physical densities: p₁(x′) = exp(2x′ − eˣ′), p₂(x′) = exp(x′ − eˣ′)
- Risk-neutral: log R | S_{t-1}=s ~ N(−½σⱼ²(s), σⱼ²(s));  σ₁² = log 2, σ₂²(s) = log(3+s)
- Payoff: H = (R₂ − 1)²
- Prior weights: π₀¹ = π₀² = ½

### Key Results

| Quantity | Exact value | Verified |
|----------|-------------|---------|
| π₁¹(s) | s/(1+s) | ✓ symbolic |
| π₁²(s) | 1/(1+s) | ✓ symbolic |
| V₁¹(H) | 1 | ✓ symbolic |
| V₁²(H) | 2 + S₁ | ✓ symbolic |
| V₀¹(H) | 1 | ✓ |
| V₀²(H) | 4 | ✓ |
| **V₀(H)** | **5/2 = 2.5** | ✓ |
| **V₁(H)** | **2 (constant, pathwise)** | ✓ symbolic + numerical grid (1000 pts) |
| Max |V₁(H)−2| | 8.88×10⁻¹⁶ (machine ε) | ✓ |
| f₁ integral | 1.0 (Gamma(2,1)) | ✓ |
| f₂ integral | 1.0 (Exp(1)) | ✓ |
| p₁/p₂ ratio | s (= eˣ′) | ✓ symbolic |

### Arbitrage Wealth Table

| Time | Action | Wealth |
|------|--------|--------|
| 0 | Short 1 derivative at V₀(H) = 5/2; invest in bank | 0 |
| 1 | Buy back derivative at V₁(H) = 2; collect profit | **1/2** |
| 2 | Hold bank account | 1/2 |

**Conclusion:** Posterior-weighted pricing generates a deterministic downward drift
V₀(H) = 5/2 > V₁(H) = 2 on **every path**, yielding a riskless profit of **½**.
This constitutes a dynamic arbitrage contradicting the no-free-lunch principle.

**Beta robustness:** For any β ∈ (0, 1], because l₀ʲ = 0, the score at time 1
equals β · 0 + log pⱼ − Q̃₁, and the common calibration term Q̃₁ cancels in
normalization, so π₁ is independent of β. Verified symbolically.

---

## Experiment 2 — Finite-State Counterexample I (Non-Martingale Posterior)

### Setup
- Two-period trinomial: Ω = {u, m, d}², S₀ = 100
- Return factors: u = 1.1, m = 1, d = 0.9
- Physical: p₁ = (3/8, 1/2, 1/8), p₂ = (1/8, 1/2, 3/8)
- Risk-neutral: q₁ = (1/4, 1/2, 1/4), q₂ = (3/8, 1/4, 3/8)
- **Prior weights: π₀(p₁) = 1/4, π₀(p₂) = 3/4** (unequal)
- Claim: H = 1_{S₂=121} = 1_{(u,u)}

### Branchwise Posterior Weights

| ξ₁ | π₁(p₁) | π₁(p₂) | E_Q₁[H\|F₁] | E_Q₂[H\|F₁] | V₁(H) |
|----|---------|---------|-------------|-------------|-------|
| u  | 1/2     | 1/2     | 1/4         | 3/8         | 5/16  |
| m  | 1/4     | 3/4     | 0           | 0           | 0     |
| d  | 1/10    | 9/10    | 0           | 0           | 0     |

### Non-Martingale Verification

| Quantity | Computed | Expected (π₀) | Martingale? |
|----------|----------|---------------|-------------|
| E_Q₁[π₁(p₁)\|F₀] | **11/40** | 1/4 | ✗ |
| E_Q₂[π₁(p₁)\|F₀] | **23/80** | 1/4 | ✗ |

### Valuation Results

| Quantity | Exact value | Float |
|----------|-------------|-------|
| V₀(H) (direct) | **31/256** | 0.12109375 |
| V₁(H) on u | 5/16 | 0.3125 |
| V₁(H) on m, d | 0 | 0 |
| V₀(V₁(H)) (iterated) | **55/512** | 0.107421875 |
| **Gap V₀(H) − V₀(V₁(H))** | **7/512** | 0.013671875 |

**Conclusion:** V₀(H) ≠ V₀(V₁(H)) — the tower property (law of iterated
expectations) fails for the posterior-weighted valuation operator. Gap = **7/512**.

---

## Experiment 3 — Finite-State Counterexample II (Martingale Posterior)

### Setup
- Same market structure as Exp 2
- **Prior weights: π₀(p₁) = π₀(p₂) = 1/2** (equal)
- Claim: C = (S₂ − 100)⁺ (European call, at-the-money strike)

### Call Option Payoffs

| Path | S₁ | S₂ | C = (S₂−100)⁺ |
|------|-----|-----|---------------|
| (u,u) | 110 | 121 | 21 |
| (u,m) | 110 | 110 | 10 |
| (u,d) | 110 |  99 |  0 |
| (m,u) | 100 | 110 | 10 |
| (m,m) | 100 | 100 |  0 |
| (m,d) | 100 |  90 |  0 |
| (d,u) |  90 |  99 |  0 |
| (d,m) |  90 |  90 |  0 |
| (d,d) |  90 |  81 |  0 |

### Branchwise Posterior Weights

| ξ₁ | π₁(p₁) | π₁(p₂) | E_Q₁[C\|F₁] | E_Q₂[C\|F₁] | V₁(C) |
|----|---------|---------|-------------|-------------|-------|
| u  | 3/4     | 1/4     | 41/4        | 83/8        | 329/32 |
| m  | 1/2     | 1/2     | 5/2         | 15/4        | 25/8  |
| d  | 1/4     | 3/4     | 0           | 0           | 0     |

### Martingale Verification (Posterior IS Martingale)

| Quantity | Computed | Expected (π₀) | Martingale? |
|----------|----------|---------------|-------------|
| E_Q₁[π₁(p₁)\|F₀] | **1/2** | 1/2 | ✓ |
| E_Q₂[π₁(p₁)\|F₀] | **1/2** | 1/2 | ✓ |

### Valuation Results

| Quantity | Exact value | Float |
|----------|-------------|-------|
| E_Q₁[C] | 61/16 | 3.8125 |
| E_Q₂[C] | 309/64 | 4.828125 |
| V₀(C) (direct) | **553/128** | 4.3203125 |
| V₁(C) on u | 329/32 | 10.28125 |
| V₁(C) on m | 25/8 | 3.125 |
| V₁(C) on d | 0 | 0 |
| V₀(V₁(C)) (iterated) | **2245/512** | 4.384765625 |
| **Gap V₀(V₁(C)) − V₀(C)** | **33/512** | 0.064453125 |

**Conclusion:** V₀(C) ≠ V₀(V₁(C)) — the tower property fails even when the
posterior weight process is a **martingale under both Q₁ and Q₂**. Gap = **33/512**.
This is the stronger claim of the appendix: the martingale property of the
posterior weights is necessary but not sufficient for recursive consistency.

---

## Test Suite Summary

```
tests/test_exp1.py  —  46 tests passed
tests/test_exp2.py  —  39 tests passed
tests/test_exp3.py  —  53 tests passed
Total              — 138 tests passed, 0 failed
```

### Coverage of verified identities

- ✅ Physical density positivity (p₁, p₂ > 0 everywhere on ℝ)
- ✅ Induced spot densities integrate to 1 (Gamma(2,1) and Exp(1))
- ✅ Posterior formula π₁¹ = S₁/(1+S₁) (symbolic + numerical)
- ✅ Posterior sums to 1 on all branches
- ✅ V₁¹(H) = 1, V₁²(H) = 2+S₁ (symbolic)
- ✅ V₁(H) = 2 pathwise (symbolic + 1000-point grid, max error < 10⁻¹⁵)
- ✅ V₀(H) = 5/2 (continuous model)
- ✅ Arbitrage wealth: W₀=0, W₁=W₂=1/2
- ✅ Beta-independence of π₁ (symbolic)
- ✅ Branchwise posteriors (Exp 2): 1/2, 1/4, 1/10
- ✅ Posterior NOT martingale (Exp 2): E_Q₁ = 11/40, E_Q₂ = 23/80
- ✅ V₀(H) = 31/256, V₀(V₁(H)) = 55/512, gap = 7/512 (Exp 2)
- ✅ Branchwise posteriors (Exp 3): 3/4, 1/2, 1/4
- ✅ Posterior IS martingale (Exp 3): E_Q₁ = E_Q₂ = 1/2
- ✅ V₀(C) = 553/128, V₀(V₁(C)) = 2245/512, gap = 33/512 (Exp 3)
- ✅ All call payoffs by path

---

## Artifacts

| File | Description |
|------|-------------|
| `results/exp1_results.png` | Posterior weights, model prices, and spot densities (Exp 1) |
| `results/exp1_arbitrage_wealth.png` | Deterministic arbitrage wealth process |
| `results/exp2_results.png` | Posterior bar chart and tower-property comparison (Exp 2) |
| `results/exp3_results.png` | Posterior bar chart, V₁(C) by branch, tower-property comparison (Exp 3) |
