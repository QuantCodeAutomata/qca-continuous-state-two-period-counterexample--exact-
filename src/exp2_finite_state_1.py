"""
Experiment 2: Finite-State Appendix Counterexample I.

Two-period trinomial tree showing that posterior-weighted valuation violates
the tower property V_0(V_1(H)) = V_0(H) when posterior weights are NOT
martingales under the risk-neutral measures.

Claim: H = 1_A where A = {(u, u)}, i.e., S_2 = 121.
Prior weights: pi_0(p_1) = 1/4, pi_0(p_2) = 3/4.

All arithmetic is exact using Python's fractions.Fraction.

# Custom — Context7 found no library equivalent for exact finite-state posterior
# tower-property verification (paper-specific construction)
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


# ── State space ───────────────────────────────────────────────────────────────

STATES = ("u", "m", "d")
PATHS  = list(itertools.product(STATES, STATES))  # 9 two-period paths

# Gross return factors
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


# ── Physical probabilities ────────────────────────────────────────────────────

P1 = {"u": Fraction(3, 8), "m": Fraction(1, 2), "d": Fraction(1, 8)}
P2 = {"u": Fraction(1, 8), "m": Fraction(1, 2), "d": Fraction(3, 8)}

# ── Risk-neutral probabilities ────────────────────────────────────────────────

Q1 = {"u": Fraction(1, 4), "m": Fraction(1, 2), "d": Fraction(1, 4)}
Q2 = {"u": Fraction(3, 8), "m": Fraction(1, 4), "d": Fraction(3, 8)}

# ── Prior weights ─────────────────────────────────────────────────────────────

PI0_P1 = Fraction(1, 4)
PI0_P2 = Fraction(3, 4)


# ── Posterior update ──────────────────────────────────────────────────────────

def posterior_update(
    obs: str,
    prior_p1: Fraction = PI0_P1,
    prior_p2: Fraction = PI0_P2,
) -> Tuple[Fraction, Fraction]:
    """
    Bayesian posterior after observing xi_1 = obs.

    pi_1(p_j) = p_j(obs) * pi_0(p_j) / (p_1(obs)*pi_0(p_1) + p_2(obs)*pi_0(p_2)).

    Args:
        obs: Observed state ('u', 'm', or 'd').
        prior_p1: Prior weight on model 1.
        prior_p2: Prior weight on model 2.

    Returns:
        (pi_1(p_1), pi_1(p_2)) as exact Fractions.
    """
    numer1 = P1[obs] * prior_p1
    numer2 = P2[obs] * prior_p2
    denom  = numer1 + numer2
    return numer1 / denom, numer2 / denom


# ── Claim definition ──────────────────────────────────────────────────────────

def claim_H(path: Tuple[str, str]) -> Fraction:
    """
    Indicator claim H = 1_A where A = {S_2 = 121} = {(u, u)}.

    Args:
        path: Two-step path.

    Returns:
        1 if path == ('u', 'u'), else 0, as Fraction.
    """
    return Fraction(1) if path == ("u", "u") else Fraction(0)


# ── Direct time-0 valuation V_0(H) ───────────────────────────────────────────

def V0_H() -> Fraction:
    """
    Direct time-0 posterior-weighted value of H.

    V_0(H) = pi_0(p_1) * Q_1(A) + pi_0(p_2) * Q_2(A)
    where Q_j(A) = Q_j((u,u)) = q_j(u)^2.

    Returns:
        V_0(H) as exact Fraction.
    """
    Q1_A = Q1["u"] * Q1["u"]
    Q2_A = Q2["u"] * Q2["u"]
    return PI0_P1 * Q1_A + PI0_P2 * Q2_A


# ── Branchwise time-1 conditional Q-values ────────────────────────────────────

def E_Qj_H_given_xi1(obs: str, q: dict) -> Fraction:
    """
    E_{Q_j}[H | xi_1 = obs].

    Since H = 1_{xi_2 = u, xi_1 = u}:
      - If obs != 'u', the event A is impossible, return 0.
      - If obs == 'u', return q['u'] (probability xi_2 = u under Q_j).

    Args:
        obs: First-step observation.
        q: Risk-neutral one-step probabilities (Q1 or Q2).

    Returns:
        Conditional expectation as Fraction.
    """
    if obs != "u":
        return Fraction(0)
    return q["u"]


# ── Branchwise time-1 mixed price V_1(H) ─────────────────────────────────────

def V1_H_by_obs() -> dict:
    """
    Compute V_1(H) for each first-step state xi_1.

    Returns:
        Dict mapping state -> V_1(H) as Fraction.
    """
    result = {}
    for obs in STATES:
        pi1_p1, pi1_p2 = posterior_update(obs)
        e_q1 = E_Qj_H_given_xi1(obs, Q1)
        e_q2 = E_Qj_H_given_xi1(obs, Q2)
        result[obs] = pi1_p1 * e_q1 + pi1_p2 * e_q2
    return result


# ── Iterated valuation V_0(V_1(H)) ───────────────────────────────────────────

def V0_of_V1_H() -> Fraction:
    """
    Iterated time-0 valuation of V_1(H).

    V_0(V_1(H)) = pi_0(p_1)*E_{Q_1}[V_1(H)] + pi_0(p_2)*E_{Q_2}[V_1(H)].

    E_{Q_j}[V_1(H)] = sum_{xi_1} q_j(xi_1) * V_1(H)(xi_1).

    Returns:
        V_0(V_1(H)) as exact Fraction.
    """
    v1 = V1_H_by_obs()
    eq1 = sum(Q1[xi] * v1[xi] for xi in STATES)
    eq2 = sum(Q2[xi] * v1[xi] for xi in STATES)
    return PI0_P1 * eq1 + PI0_P2 * eq2


# ── Martingale check for stock under each Q_j ────────────────────────────────

def verify_stock_martingale() -> dict:
    """
    Verify E_{Q_j}[xi] = 1 under each risk-neutral measure.

    Returns:
        Dict with computed expectations.
    """
    e_q1 = sum(RETURN[xi] * Q1[xi] for xi in STATES)
    e_q2 = sum(RETURN[xi] * Q2[xi] for xi in STATES)
    return {"E_Q1_xi": e_q1, "E_Q2_xi": e_q2}


# ── Posterior martingale check ────────────────────────────────────────────────

def verify_posterior_NOT_martingale() -> dict:
    """
    Verify that the posterior weight pi_1(p_1) is NOT a martingale
    under Q_1 or Q_2 in the unequal-prior case.

    E_{Q_j}[pi_1(p_1) | F_0] should NOT equal pi_0(p_1) = 1/4.

    Returns:
        Dict with expectations and martingale check results.
    """
    e_q1_pi1 = sum(Q1[xi] * posterior_update(xi)[0] for xi in STATES)
    e_q2_pi1 = sum(Q2[xi] * posterior_update(xi)[0] for xi in STATES)
    return {
        "E_Q1_pi1_p1": e_q1_pi1,   # should be 11/40, not 1/4
        "E_Q2_pi1_p1": e_q2_pi1,   # should be 23/80, not 1/4
        "Q1_martingale_holds": e_q1_pi1 == PI0_P1,
        "Q2_martingale_holds": e_q2_pi1 == PI0_P1,
    }


# ── Branch summary table ──────────────────────────────────────────────────────

def branch_table() -> pd.DataFrame:
    """
    Build a summary DataFrame with posterior weights, Q-conditional values,
    and mixed V_1(H) for each first-step state.

    Returns:
        Pandas DataFrame with exact-fraction strings for display.
    """
    rows = []
    v1_map = V1_H_by_obs()
    for obs in STATES:
        pi1_p1, pi1_p2 = posterior_update(obs)
        e_q1 = E_Qj_H_given_xi1(obs, Q1)
        e_q2 = E_Qj_H_given_xi1(obs, Q2)
        rows.append({
            "xi_1":       obs,
            "pi_1(p_1)":  str(pi1_p1),
            "pi_1(p_2)":  str(pi1_p2),
            "E_Q1[H|F1]": str(e_q1),
            "E_Q2[H|F1]": str(e_q2),
            "V_1(H)":     str(v1_map[obs]),
        })
    return pd.DataFrame(rows)


# ── Main execution ────────────────────────────────────────────────────────────

def run_experiment() -> dict:
    """
    Run the full Experiment 2 verification and return a summary dict.
    """
    print("=" * 70)
    print("Experiment 2: Finite-State Counterexample I — Non-Martingale Posterior")
    print("=" * 70)

    # 1. Branchwise posteriors
    posteriors = {obs: posterior_update(obs) for obs in STATES}
    print("\n[Branchwise Posterior Weights pi_1(p_1)]")
    for obs, (pi1, _) in posteriors.items():
        expected = {"u": Fraction(1, 2), "m": Fraction(1, 4), "d": Fraction(1, 10)}
        match = pi1 == expected[obs]
        print(f"  xi_1={obs}: pi_1(p_1) = {pi1}  (expected {expected[obs]}): {match}")

    # 2. Stock martingale
    mg = verify_stock_martingale()
    print(f"\n[Stock Martingale] E_Q1[xi] = {mg['E_Q1_xi']}  E_Q2[xi] = {mg['E_Q2_xi']}")

    # 3. Posterior NOT martingale
    pm = verify_posterior_NOT_martingale()
    print(f"\n[Posterior Martingale Check]")
    print(f"  E_Q1[pi_1(p_1)|F_0] = {pm['E_Q1_pi1_p1']}  (expected != 1/4={PI0_P1})")
    print(f"  E_Q2[pi_1(p_1)|F_0] = {pm['E_Q2_pi1_p1']}  (expected != 1/4={PI0_P1})")
    print(f"  Q1 martingale holds: {pm['Q1_martingale_holds']}  (should be False)")
    print(f"  Q2 martingale holds: {pm['Q2_martingale_holds']}  (should be False)")

    # 4. V_0(H)
    v0 = V0_H()
    print(f"\n[Direct V_0(H)]  {v0}  (expected 31/256 = {Fraction(31,256)}): {v0 == Fraction(31,256)}")

    # 5. V_1(H)
    v1_map = V1_H_by_obs()
    print("\n[Branchwise V_1(H)]")
    expected_v1 = {"u": Fraction(5, 16), "m": Fraction(0), "d": Fraction(0)}
    for obs in STATES:
        match = v1_map[obs] == expected_v1[obs]
        print(f"  xi_1={obs}: V_1(H) = {v1_map[obs]}  (expected {expected_v1[obs]}): {match}")

    # 6. V_0(V_1(H))
    v0_v1 = V0_of_V1_H()
    print(f"\n[Iterated V_0(V_1(H))]  {v0_v1}  (expected 55/512 = {Fraction(55,512)}): {v0_v1 == Fraction(55,512)}")

    # 7. Tower property failure
    gap = v0 - v0_v1
    print(f"\n[Tower Property]  V_0(H) - V_0(V_1(H)) = {v0} - {v0_v1} = {gap}")
    print(f"  Expected gap = 7/512 = {Fraction(7,512)}: {gap == Fraction(7,512)}")
    print(f"  Tower property FAILS: {v0 != v0_v1}")

    # 8. Branch table
    print("\n[Branch Summary Table]")
    print(branch_table().to_string(index=False))

    return {
        "posteriors": {obs: posteriors[obs][0] for obs in STATES},
        "stock_martingale": mg,
        "posterior_martingale": pm,
        "V0_H": v0,
        "V1_H_by_obs": v1_map,
        "V0_V1_H": v0_v1,
        "tower_gap": gap,
        "tower_property_fails": v0 != v0_v1,
    }


def plot_results(results: dict, output_dir: Path = Path("results")) -> None:
    """
    Generate and save visualisation plots for Experiment 2.

    Args:
        results: Output dict from run_experiment().
        output_dir: Directory to save plots.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # --- Posterior weights bar chart ---
    ax = axes[0]
    obs_labels = ["u", "m", "d"]
    pi1_vals = [float(results["posteriors"][obs]) for obs in obs_labels]
    pi2_vals = [1 - v for v in pi1_vals]
    x = range(len(obs_labels))
    ax.bar(x, pi1_vals, label=r"$\pi_1(p_1)$", color="steelblue")
    ax.bar(x, pi2_vals, bottom=pi1_vals, label=r"$\pi_1(p_2)$", color="orange")
    ax.axhline(float(PI0_P1), color="red", linestyle="--", label=r"$\pi_0(p_1)=1/4$")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"$\\xi_1={o}$" for o in obs_labels])
    ax.set_ylabel("Posterior weight")
    ax.set_title("Branchwise Posterior Weights (Exp 2)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- Tower property comparison ---
    ax = axes[1]
    v0_val  = float(results["V0_H"])
    v0v1_val = float(results["V0_V1_H"])
    bars = ax.bar(["$V_0(H)$", "$V_0(V_1(H))$"], [v0_val, v0v1_val],
                  color=["steelblue", "tomato"])
    for bar, val in zip(bars, [v0_val, v0v1_val]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0005,
                f"{val:.6f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Value")
    ax.set_title("Tower Property Failure (Exp 2)")
    gap_pct = abs(v0_val - v0v1_val)
    ax.set_ylim(0, max(v0_val, v0v1_val) * 1.2)
    ax.annotate(f"Gap = {results['tower_gap']} ≈ {float(results['tower_gap']):.6f}",
                xy=(0.5, 0.85), xycoords="axes fraction", ha="center", fontsize=10,
                color="darkred")
    ax.grid(True, alpha=0.3)

    plt.suptitle("Experiment 2: Finite-State Counterexample I", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_dir / "exp2_results.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot saved to {output_dir}/exp2_results.png")


if __name__ == "__main__":
    results = run_experiment()
    plot_results(results)
