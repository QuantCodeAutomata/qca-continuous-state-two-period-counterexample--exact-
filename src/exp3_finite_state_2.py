"""
Experiment 3: Finite-State Appendix Counterexample II.

Two-period trinomial tree showing that posterior-weighted valuation can
violate the tower property V_0(V_1(C)) = V_0(C) even when the posterior
model weight process IS a martingale under BOTH risk-neutral measures.

Claim: C = (S_2 - 100)^+  (European call at-the-money).
Prior weights: pi_0(p_1) = pi_0(p_2) = 1/2  (equal priors).

All arithmetic is exact using Python's fractions.Fraction.

# Custom — Context7 found no library equivalent for exact finite-state posterior
# tower-property verification with martingale weights (paper-specific construction)
"""

from __future__ import annotations

import itertools
from fractions import Fraction
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


# ── State space (same market as Exp 2) ───────────────────────────────────────

STATES = ("u", "m", "d")
PATHS  = list(itertools.product(STATES, STATES))

RETURN = {"u": Fraction(11, 10), "m": Fraction(1), "d": Fraction(9, 10)}

S0 = Fraction(100)


def stock_price(path: Tuple[str, str]) -> Tuple[Fraction, Fraction]:
    """
    Compute (S_1, S_2) for a given two-step path.

    Args:
        path: Tuple of states, e.g. ('u', 'm').

    Returns:
        (S_1, S_2) as exact Fractions.
    """
    xi1, xi2 = path
    S1 = S0 * RETURN[xi1]
    S2 = S1 * RETURN[xi2]
    return S1, S2


# ── Physical probabilities (same as Exp 2) ────────────────────────────────────

P1 = {"u": Fraction(3, 8), "m": Fraction(1, 2), "d": Fraction(1, 8)}
P2 = {"u": Fraction(1, 8), "m": Fraction(1, 2), "d": Fraction(3, 8)}

# ── Risk-neutral probabilities (same as Exp 2) ────────────────────────────────

Q1 = {"u": Fraction(1, 4), "m": Fraction(1, 2), "d": Fraction(1, 4)}
Q2 = {"u": Fraction(3, 8), "m": Fraction(1, 4), "d": Fraction(3, 8)}

# ── Equal prior weights (different from Exp 2) ────────────────────────────────

PI0_P1 = Fraction(1, 2)
PI0_P2 = Fraction(1, 2)


# ── Posterior update with equal priors ───────────────────────────────────────

def posterior_update(obs: str) -> Tuple[Fraction, Fraction]:
    """
    Bayesian posterior after observing xi_1 = obs with equal priors.

    pi_1(p_j) = p_j(obs) / (p_1(obs) + p_2(obs))  (equal priors cancel).

    Args:
        obs: Observed first-step state.

    Returns:
        (pi_1(p_1), pi_1(p_2)) as exact Fractions.
    """
    denom = P1[obs] + P2[obs]
    return P1[obs] / denom, P2[obs] / denom


# ── Call option payoff ────────────────────────────────────────────────────────

def payoff_call(path: Tuple[str, str], strike: Fraction = Fraction(100)) -> Fraction:
    """
    Compute call payoff C = (S_2 - K)^+ for a given path.

    Args:
        path: Two-step path.
        strike: Strike price (default 100).

    Returns:
        Call payoff as Fraction.
    """
    _, S2 = stock_price(path)
    return max(S2 - strike, Fraction(0))


# ── All path payoffs ──────────────────────────────────────────────────────────

def all_path_payoffs() -> dict:
    """
    Compute call payoff for every path in the two-period tree.

    Returns:
        Dict mapping path -> (S_1, S_2, payoff).
    """
    return {
        path: (*stock_price(path), payoff_call(path))
        for path in PATHS
    }


# ── Direct time-0 valuation V_0(C) ───────────────────────────────────────────

def E_Qj_call(q: dict) -> Fraction:
    """
    Compute E_{Q_j}[C] as a sum over all paths with product measure.

    Args:
        q: Risk-neutral one-step probabilities.

    Returns:
        Expected call value as Fraction.
    """
    total = Fraction(0)
    for path in PATHS:
        xi1, xi2 = path
        prob = q[xi1] * q[xi2]
        total += prob * payoff_call(path)
    return total


def V0_C() -> Fraction:
    """
    Direct time-0 posterior-weighted value of the call C.

    V_0(C) = pi_0(p_1)*E_{Q_1}[C] + pi_0(p_2)*E_{Q_2}[C].

    Returns:
        V_0(C) as exact Fraction.
    """
    return PI0_P1 * E_Qj_call(Q1) + PI0_P2 * E_Qj_call(Q2)


# ── Branchwise time-1 conditional Q-expectations ─────────────────────────────

def E_Qj_call_given_xi1(obs: str, q: dict) -> Fraction:
    """
    Compute E_{Q_j}[C | xi_1 = obs].

    C depends only on xi_2 given xi_1, so sum over xi_2 only.

    Args:
        obs: First-step state.
        q: Risk-neutral one-step probabilities.

    Returns:
        Conditional expected call as Fraction.
    """
    total = Fraction(0)
    for xi2 in STATES:
        path = (obs, xi2)
        prob = q[xi2]
        total += prob * payoff_call(path)
    return total


# ── Branchwise time-1 mixed price V_1(C) ─────────────────────────────────────

def V1_C_by_obs() -> dict:
    """
    Compute V_1(C) for each first-step state xi_1.

    V_1(C | xi_1 = obs) = pi_1(p_1)*E_{Q_1}[C|xi_1=obs] + pi_1(p_2)*E_{Q_2}[C|xi_1=obs].

    Returns:
        Dict mapping state -> V_1(C) as Fraction.
    """
    result = {}
    for obs in STATES:
        pi1_p1, pi1_p2 = posterior_update(obs)
        e_q1 = E_Qj_call_given_xi1(obs, Q1)
        e_q2 = E_Qj_call_given_xi1(obs, Q2)
        result[obs] = pi1_p1 * e_q1 + pi1_p2 * e_q2
    return result


# ── Iterated valuation V_0(V_1(C)) ───────────────────────────────────────────

def V0_of_V1_C() -> Fraction:
    """
    Iterated time-0 valuation of V_1(C).

    V_0(V_1(C)) = pi_0(p_1)*E_{Q_1}[V_1(C)] + pi_0(p_2)*E_{Q_2}[V_1(C)].
    E_{Q_j}[V_1(C)] = sum_{xi_1} q_j(xi_1) * V_1(C)(xi_1).

    Returns:
        V_0(V_1(C)) as exact Fraction.
    """
    v1 = V1_C_by_obs()
    eq1 = sum(Q1[xi] * v1[xi] for xi in STATES)
    eq2 = sum(Q2[xi] * v1[xi] for xi in STATES)
    return PI0_P1 * eq1 + PI0_P2 * eq2


# ── Martingale checks ─────────────────────────────────────────────────────────

def verify_stock_martingale() -> dict:
    """
    Verify E_{Q_j}[xi] = 1 under each risk-neutral measure.

    Returns:
        Dict with computed expectations.
    """
    e_q1 = sum(RETURN[xi] * Q1[xi] for xi in STATES)
    e_q2 = sum(RETURN[xi] * Q2[xi] for xi in STATES)
    return {"E_Q1_xi": e_q1, "E_Q2_xi": e_q2}


def verify_posterior_IS_martingale() -> dict:
    """
    Verify that pi_1(p_1) IS a martingale under BOTH Q_1 and Q_2
    in the equal-prior case.

    E_{Q_j}[pi_1(p_1) | F_0] should equal pi_0(p_1) = 1/2.

    Returns:
        Dict with expectations and martingale check results.
    """
    e_q1_pi1 = sum(Q1[xi] * posterior_update(xi)[0] for xi in STATES)
    e_q2_pi1 = sum(Q2[xi] * posterior_update(xi)[0] for xi in STATES)
    return {
        "E_Q1_pi1_p1":    e_q1_pi1,                    # should be 1/2
        "E_Q2_pi1_p1":    e_q2_pi1,                    # should be 1/2
        "Q1_martingale":  e_q1_pi1 == PI0_P1,          # should be True
        "Q2_martingale":  e_q2_pi1 == PI0_P1,          # should be True
    }


# ── Branch summary table ──────────────────────────────────────────────────────

def branch_table() -> pd.DataFrame:
    """
    Build a summary DataFrame with posterior weights, Q-conditional values,
    and mixed V_1(C) for each first-step state.

    Returns:
        Pandas DataFrame.
    """
    rows = []
    v1_map = V1_C_by_obs()
    for obs in STATES:
        pi1_p1, pi1_p2 = posterior_update(obs)
        e_q1 = E_Qj_call_given_xi1(obs, Q1)
        e_q2 = E_Qj_call_given_xi1(obs, Q2)
        rows.append({
            "xi_1":       obs,
            "pi_1(p_1)":  str(pi1_p1),
            "pi_1(p_2)":  str(pi1_p2),
            "E_Q1[C|F1]": str(e_q1),
            "E_Q2[C|F1]": str(e_q2),
            "V_1(C)":     str(v1_map[obs]),
        })
    return pd.DataFrame(rows)


def payoff_table() -> pd.DataFrame:
    """
    Build full path payoff table for the call option.

    Returns:
        Pandas DataFrame.
    """
    rows = []
    for path in PATHS:
        xi1, xi2 = path
        S1, S2, payoff = all_path_payoffs()[path]
        rows.append({
            "path":    str(path),
            "xi_1":    xi1,
            "xi_2":    xi2,
            "S_1":     str(S1),
            "S_2":     str(S2),
            "C=(S2-100)+": str(payoff),
        })
    return pd.DataFrame(rows)


# ── Main execution ────────────────────────────────────────────────────────────

def run_experiment() -> dict:
    """
    Run the full Experiment 3 verification and return a summary dict.
    """
    print("=" * 70)
    print("Experiment 3: Finite-State Counterexample II — Martingale Posterior")
    print("=" * 70)

    # 1. Path payoff table
    print("\n[Call Option Payoffs by Path]")
    print(payoff_table().to_string(index=False))

    # 2. Branchwise posteriors
    posteriors = {obs: posterior_update(obs) for obs in STATES}
    print("\n[Branchwise Posterior Weights pi_1(p_1)]")
    expected_pi = {"u": Fraction(3, 4), "m": Fraction(1, 2), "d": Fraction(1, 4)}
    for obs, (pi1, _) in posteriors.items():
        match = pi1 == expected_pi[obs]
        print(f"  xi_1={obs}: pi_1(p_1) = {pi1}  (expected {expected_pi[obs]}): {match}")

    # 3. Stock martingale
    mg = verify_stock_martingale()
    print(f"\n[Stock Martingale] E_Q1[xi] = {mg['E_Q1_xi']}  E_Q2[xi] = {mg['E_Q2_xi']}")

    # 4. Posterior IS martingale
    pm = verify_posterior_IS_martingale()
    print(f"\n[Posterior Martingale Check]")
    print(f"  E_Q1[pi_1(p_1)|F_0] = {pm['E_Q1_pi1_p1']}  (= pi_0(p_1)={PI0_P1}): {pm['Q1_martingale']}")
    print(f"  E_Q2[pi_1(p_1)|F_0] = {pm['E_Q2_pi1_p1']}  (= pi_0(p_1)={PI0_P1}): {pm['Q2_martingale']}")

    # 5. E_Q1[C] and E_Q2[C]
    eq1_c = E_Qj_call(Q1)
    eq2_c = E_Qj_call(Q2)
    print(f"\n[E_Q1[C]] = {eq1_c}  E_Q2[C] = {eq2_c}")

    # 6. V_0(C)
    v0 = V0_C()
    print(f"\n[Direct V_0(C)] = {v0}  (expected 553/128 = {Fraction(553,128)}): {v0 == Fraction(553,128)}")

    # 7. V_1(C) branchwise
    v1_map = V1_C_by_obs()
    print("\n[Branchwise V_1(C)]")
    expected_v1 = {"u": Fraction(329, 32), "m": Fraction(25, 8), "d": Fraction(0)}
    for obs in STATES:
        match = v1_map[obs] == expected_v1[obs]
        print(f"  xi_1={obs}: V_1(C) = {v1_map[obs]}  (expected {expected_v1[obs]}): {match}")

    print("\n[Branch Summary Table]")
    print(branch_table().to_string(index=False))

    # 8. V_0(V_1(C))
    v0_v1 = V0_of_V1_C()
    print(f"\n[Iterated V_0(V_1(C))] = {v0_v1}  (expected 2245/512 = {Fraction(2245,512)}): {v0_v1 == Fraction(2245,512)}")

    # 9. Tower property failure
    gap = v0_v1 - v0
    print(f"\n[Tower Property]  V_0(V_1(C)) - V_0(C) = {v0_v1} - {v0} = {gap}")
    print(f"  Expected gap = 33/512 = {Fraction(33,512)}: {gap == Fraction(33,512)}")
    print(f"  Tower property FAILS: {v0 != v0_v1}")
    print("\nConclusion: Recursive consistency fails EVEN WHEN the posterior")
    print("weight process is a martingale under both Q_1 and Q_2.")

    return {
        "posteriors":           {obs: posteriors[obs][0] for obs in STATES},
        "stock_martingale":     mg,
        "posterior_martingale": pm,
        "E_Q1_C":               eq1_c,
        "E_Q2_C":               eq2_c,
        "V0_C":                 v0,
        "V1_C_by_obs":          v1_map,
        "V0_V1_C":              v0_v1,
        "tower_gap":            gap,
        "tower_property_fails": v0 != v0_v1,
    }


def plot_results(results: dict, output_dir: Path = Path("results")) -> None:
    """
    Generate and save visualisation plots for Experiment 3.

    Args:
        results: Output dict from run_experiment().
        output_dir: Directory to save plots.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # --- Posterior weights ---
    ax = axes[0]
    obs_labels = ["u", "m", "d"]
    pi1_vals = [float(results["posteriors"][obs]) for obs in obs_labels]
    pi2_vals = [1 - v for v in pi1_vals]
    x = range(len(obs_labels))
    ax.bar(x, pi1_vals, label=r"$\pi_1(p_1)$", color="steelblue")
    ax.bar(x, pi2_vals, bottom=pi1_vals, label=r"$\pi_1(p_2)$", color="orange")
    ax.axhline(float(PI0_P1), color="red", linestyle="--", label=r"$\pi_0(p_1)=1/2$")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"$\\xi_1={o}$" for o in obs_labels])
    ax.set_ylabel("Posterior weight")
    ax.set_title("Branchwise Posterior Weights (Exp 3)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- V_1(C) by branch ---
    ax = axes[1]
    v1_vals = [float(results["V1_C_by_obs"][obs]) for obs in obs_labels]
    ax.bar(x, v1_vals, color=["steelblue", "orange", "green"])
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"$\\xi_1={o}$" for o in obs_labels])
    ax.set_ylabel("Value")
    ax.set_title("Branchwise $V_1(C)$ (Exp 3)")
    for xi, v in zip(x, v1_vals):
        ax.text(xi, v + 0.1, f"{v:.4f}", ha="center", fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- Tower property comparison ---
    ax = axes[2]
    v0_val   = float(results["V0_C"])
    v0v1_val = float(results["V0_V1_C"])
    bars = ax.bar(["$V_0(C)$", "$V_0(V_1(C))$"], [v0_val, v0v1_val],
                  color=["steelblue", "tomato"])
    for bar, val in zip(bars, [v0_val, v0v1_val]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.5f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Value")
    ax.set_title("Tower Property Failure (Exp 3)")
    ax.annotate(f"Gap = {results['tower_gap']} ≈ {float(results['tower_gap']):.6f}",
                xy=(0.5, 0.85), xycoords="axes fraction", ha="center", fontsize=10,
                color="darkred")
    ax.grid(True, alpha=0.3)

    plt.suptitle("Experiment 3: Finite-State Counterexample II", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_dir / "exp3_results.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot saved to {output_dir}/exp3_results.png")


if __name__ == "__main__":
    results = run_experiment()
    plot_results(results)
