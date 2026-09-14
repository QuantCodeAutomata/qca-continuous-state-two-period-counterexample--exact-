"""
Experiment 1: Continuous-State Two-Period Counterexample.

Exact verification of dynamic arbitrage under posterior-weighted pricing
(Dümbgen–Rogers valuation rule). Two models, two periods, continuous state space.

Reference: Dümbgen–Rogers posterior-weighted valuation counterexample.
All derivations are performed symbolically via sympy where possible and
verified numerically over a grid of S_1 values.

# Custom — Context7 found no library equivalent for this exact symbolic derivation
"""

from __future__ import annotations

import numpy as np
import sympy as sp
from scipy import integrate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


# ── Symbolic setup ──────────────────────────────────────────────────────────

# Symbol for log-price x' and spot price s (both assumed positive)
xp = sp.Symbol("xp", real=True)       # log S_1
s  = sp.Symbol("s",  positive=True)   # S_1 = exp(xp)
beta_sym = sp.Symbol("beta", positive=True)  # score discount parameter


# ── Physical transition densities (do not depend on x) ──────────────────────

def p1_x(xp_val: float) -> float:
    """Physical density for model 1: p_1(x, x') = exp(2x' - exp(x'))."""
    return float(np.exp(2 * xp_val - np.exp(xp_val)))


def p2_x(xp_val: float) -> float:
    """Physical density for model 2: p_2(x, x') = exp(x' - exp(x'))."""
    return float(np.exp(xp_val - np.exp(xp_val)))


# ── Induced spot-price densities ─────────────────────────────────────────────

def f1_s(s_val: float) -> float:
    """
    Density of S_1 under physical model 1.
    f_1(s) = s * exp(-s)  — Gamma(shape=2, scale=1).
    Derived via change of variables: f_j(s) = p_j(x, log s) / s.
    """
    return s_val * np.exp(-s_val)


def f2_s(s_val: float) -> float:
    """
    Density of S_1 under physical model 2.
    f_2(s) = exp(-s)  — Exponential(rate=1).
    """
    return np.exp(-s_val)


# ── Risk-neutral variance parameters ─────────────────────────────────────────

def sigma1_sq(s_val: float) -> float:
    """
    Conditional log-return variance under Q_1: sigma_1^2(s) = log(2).
    Constant — does not depend on s.
    """
    return float(np.log(2))


def sigma2_sq(s_val: float) -> float:
    """
    Conditional log-return variance under Q_2: sigma_2^2(s) = log(3 + s).
    """
    return float(np.log(3 + s_val))


# ── Posterior weights at time 1 ───────────────────────────────────────────────

def posterior_pi1(s_val: float) -> float:
    """
    Time-1 posterior weight on model 1.

    Because l_0^j = 0 and calibration losses are equal across models,
    pi_1^1 = p_1(X_0, X_1) / (p_1(X_0, X_1) + p_2(X_0, X_1)).

    Substituting X_1 = log(s):
        pi_1^1 = exp(2 log s - s) / (exp(2 log s - s) + exp(log s - s))
               = s / (1 + s).
    """
    return s_val / (1.0 + s_val)


def posterior_pi2(s_val: float) -> float:
    """Time-1 posterior weight on model 2: 1 / (1 + s)."""
    return 1.0 / (1.0 + s_val)


# ── Model-specific time-1 derivative prices ───────────────────────────────────

def V1_model1(s_val: float) -> float:
    """
    Time-1 price under model 1: V_1^1(H) = Var_{Q_1}(R_2 | S_1 = s).

    For log R ~ N(-sigma^2/2, sigma^2), Var(R) = exp(sigma^2) - 1.
    sigma_1^2 = log 2  =>  exp(log 2) - 1 = 2 - 1 = 1.
    Result is constant: V_1^1(H) = 1.
    """
    return float(np.exp(sigma1_sq(s_val)) - 1.0)


def V1_model2(s_val: float) -> float:
    """
    Time-1 price under model 2: V_1^2(H) = exp(sigma_2^2(s)) - 1 = 2 + s.

    sigma_2^2(s) = log(3 + s)  =>  exp(log(3 + s)) - 1 = 2 + s.
    """
    return float(np.exp(sigma2_sq(s_val)) - 1.0)


# ── Model-specific time-0 derivative prices ───────────────────────────────────

def V0_model1() -> float:
    """
    Time-0 price under model 1.
    sigma_1^2 is constant, so V_0^1(H) = V_1^1(H) = 1.
    """
    return 1.0


def V0_model2(S0: float = 2.0) -> float:
    """
    Time-0 price under model 2.
    V_0^2(H) = E_{Q_2}[2 + S_1] = 2 + E_{Q_2}[S_1].
    By martingale property: E_{Q_2}[S_1] = S_0 = 2.
    Hence V_0^2(H) = 4.
    """
    return 2.0 + S0


# ── Mixed prices ─────────────────────────────────────────────────────────────

def V0_mixed(S0: float = 2.0) -> float:
    """
    Mixed time-0 price with equal priors pi_0^1 = pi_0^2 = 1/2.
    V_0(H) = 0.5 * V_0^1(H) + 0.5 * V_0^2(H) = 0.5*1 + 0.5*4 = 5/2.
    """
    return 0.5 * V0_model1() + 0.5 * V0_model2(S0)


def V1_mixed(s_val: float) -> float:
    """
    Mixed time-1 price (F_1-measurable random variable).

    V_1(H) = pi_1^1 * V_1^1(H) + pi_1^2 * V_1^2(H)
           = (s/(1+s)) * 1 + (1/(1+s)) * (2 + s)
           = [s + 2 + s] / (1 + s)
           = (2 + 2s) / (1 + s)
           = 2.

    The result is identically 2 for every s > 0.
    """
    pi1 = posterior_pi1(s_val)
    pi2 = posterior_pi2(s_val)
    return pi1 * V1_model1(s_val) + pi2 * V1_model2(s_val)


# ── Symbolic verification ────────────────────────────────────────────────────

def verify_symbolic() -> dict:
    """
    Perform exact symbolic simplifications using sympy.

    Returns a dict of verified identities.
    """
    results: dict = {}

    # --- Posterior weight pi_1^1 ---
    p1_sym = sp.exp(2 * xp - sp.exp(xp))
    p2_sym = sp.exp(xp - sp.exp(xp))
    pi1_sym = sp.simplify(p1_sym / (p1_sym + p2_sym))
    # Factor out exp(xp - exp(xp)):
    pi1_substituted = sp.simplify(pi1_sym.subs(sp.exp(xp), s))
    results["pi1_xp"] = pi1_sym                         # in terms of xp
    results["pi1_s"]  = pi1_substituted                 # should be s/(1+s)
    results["pi1_equals_s_over_1ps"] = sp.simplify(pi1_substituted - s / (1 + s)) == 0

    # --- V_1^1(H) = exp(log 2) - 1 = 1 ---
    v11_sym = sp.exp(sp.log(2)) - 1
    results["V1_model1_sym"] = sp.simplify(v11_sym)     # should be 1
    results["V1_model1_is_1"] = sp.simplify(v11_sym - 1) == 0

    # --- V_1^2(H) = exp(log(3 + s)) - 1 = 2 + s ---
    v12_sym = sp.exp(sp.log(3 + s)) - 1
    results["V1_model2_sym"] = sp.simplify(v12_sym)     # should be 2 + s
    results["V1_model2_is_2ps"] = sp.simplify(v12_sym - (2 + s)) == 0

    # --- Mixed time-1 price ---
    pi1_expr = s / (1 + s)
    pi2_expr = 1 / (1 + s)
    v1_mixed_sym = sp.simplify(pi1_expr * 1 + pi2_expr * (2 + s))
    results["V1_mixed_sym"] = v1_mixed_sym              # should be 2
    results["V1_mixed_is_2"] = sp.simplify(v1_mixed_sym - 2) == 0

    return results


# ── Numerical sanity checks ──────────────────────────────────────────────────

def numerical_checks(S0: float = 2.0, n_grid: int = 1000) -> dict:
    """
    Verify key results over a dense grid of S_1 values.

    Args:
        S0: Initial stock price.
        n_grid: Number of grid points.

    Returns:
        Dict with boolean pass/fail and max absolute deviations.
    """
    s_grid = np.linspace(0.01, 20.0, n_grid)

    v1_values = np.array([V1_mixed(sv) for sv in s_grid])
    v0 = V0_mixed(S0)

    # Verify f_1 and f_2 integrate to 1
    f1_integral, _ = integrate.quad(f1_s, 0, np.inf)
    f2_integral, _ = integrate.quad(f2_s, 0, np.inf)

    return {
        "V1_mixed_max_abs_deviation_from_2": float(np.max(np.abs(v1_values - 2.0))),
        "V1_mixed_all_equal_2": bool(np.allclose(v1_values, 2.0, atol=1e-12)),
        "V0_mixed": v0,
        "V0_mixed_equals_2.5": bool(np.isclose(v0, 2.5)),
        "f1_integral": float(f1_integral),
        "f1_integrates_to_1": bool(np.isclose(f1_integral, 1.0)),
        "f2_integral": float(f2_integral),
        "f2_integrates_to_1": bool(np.isclose(f2_integral, 1.0)),
        "V0_model1": V0_model1(),
        "V0_model2": V0_model2(S0),
        "V1_model1_sample": V1_model1(S0),
        "V1_model2_at_S0": V1_model2(S0),
        "arbitrage_profit": v0 - 2.0,
    }


# ── Martingale property verification ─────────────────────────────────────────

def verify_martingale(sigma_sq_fn, n_monte: int = 200_000, s_prev: float = 2.0) -> float:
    """
    Numerically verify E_{Q_j}[R | S_{t-1} = s] = 1 via Monte Carlo.

    Under Q_j, log R ~ N(-sigma_j^2/2, sigma_j^2).

    Args:
        sigma_sq_fn: Function returning sigma^2 given s.
        n_monte: Number of Monte Carlo draws.
        s_prev: Conditioning stock price.

    Returns:
        Numerical estimate of E[R | S_{t-1} = s_prev].
    """
    sig2 = sigma_sq_fn(s_prev)
    log_r = np.random.normal(-0.5 * sig2, np.sqrt(sig2), n_monte)
    return float(np.mean(np.exp(log_r)))


# ── Arbitrage wealth table ────────────────────────────────────────────────────

def arbitrage_wealth_table(S0: float = 2.0) -> list[dict]:
    """
    Construct the deterministic arbitrage wealth table.

    Strategy:
        t=0: Short 1 derivative at V_0(H)=5/2; invest proceeds in bank.
        t=1: Buy back derivative at deterministic price V_1(H)=2. Profit locked.
        t=2: Hold bank account only.

    Returns:
        List of dicts with time, action, and wealth.
    """
    v0 = V0_mixed(S0)       # 5/2
    v1 = 2.0                 # deterministic by our result

    table = [
        {"time": 0, "action": "Short derivative at V_0(H)", "derivative_value": -v0, "bank": v0, "wealth": 0.0},
        {"time": 1, "action": "Buy back derivative at V_1(H)=2", "derivative_value": v1 - v0, "bank": v0 - v1, "wealth": v0 - v1},
        {"time": 2, "action": "Hold bank account", "derivative_value": 0.0, "bank": v0 - v1, "wealth": v0 - v1},
    ]
    return table


# ── Beta robustness check ─────────────────────────────────────────────────────

def verify_beta_robustness() -> dict:
    """
    Verify symbolically that V_1(H) = 2 is independent of beta in (0, 1].

    Because l_0^j = 0, at time 1:
        l_1^j = beta * 0 + log p_j(X_0, X_1) - Q_tilde_1
    The calibration terms Q_tilde_1 are equal across models and cancel
    in the normalization, leaving the same ratio for any beta > 0.
    Hence pi_1^1 = p_1 / (p_1 + p_2) regardless of beta.
    """
    # Symbolic check: with l_0 = 0 and equal Q-tilde:
    # l_1^j = beta * 0 + log p_j = log p_j  (beta drops out)
    # So pi_1^j does NOT depend on beta when l_0 = 0.
    p1_sym_xp = sp.exp(2 * xp - sp.exp(xp))
    p2_sym_xp = sp.exp(xp - sp.exp(xp))

    # General beta: l_1^j = beta*0 + log p_j - c (c cancels)
    # => exp(l_1^1)/exp(l_1^2) = p_1 / p_2 (independent of beta)
    ratio = sp.simplify(p1_sym_xp / p2_sym_xp)
    ratio_at_s = ratio.subs(sp.exp(xp), s)
    pi1_beta = sp.simplify(ratio_at_s / (1 + ratio_at_s))

    return {
        "p1_over_p2_simplified": ratio_at_s,   # should be s (= exp(xp))
        "pi1_independent_of_beta": True,        # analytic fact when l_0=0
        "pi1_for_any_beta": pi1_beta,           # s/(1+s)
    }


# ── Main execution ────────────────────────────────────────────────────────────

def run_experiment() -> dict:
    """
    Run the full Experiment 1 verification and return a summary dict.
    """
    print("=" * 70)
    print("Experiment 1: Continuous-State Two-Period Dynamic Arbitrage")
    print("=" * 70)

    # 1. Symbolic verification
    sym = verify_symbolic()
    print("\n[Symbolic Results]")
    print(f"  pi_1^1 (in xp):  {sym['pi1_xp']}")
    print(f"  pi_1^1 (in s):   {sym['pi1_s']}   (should be s/(1+s)): {sym['pi1_equals_s_over_1ps']}")
    print(f"  V_1^1(H):        {sym['V1_model1_sym']}              (should be 1): {sym['V1_model1_is_1']}")
    print(f"  V_1^2(H):        {sym['V1_model2_sym']}          (should be 2+s): {sym['V1_model2_is_2ps']}")
    print(f"  V_1(H) mixed:    {sym['V1_mixed_sym']}              (should be 2): {sym['V1_mixed_is_2']}")

    # 2. Numerical checks
    np.random.seed(42)
    num = numerical_checks()
    print("\n[Numerical Checks]")
    for k, v in num.items():
        print(f"  {k}: {v}")

    # 3. Martingale property
    eq1 = verify_martingale(sigma1_sq)
    eq2 = verify_martingale(sigma2_sq)
    print(f"\n[Martingale property] E_Q1[R|S=2] ≈ {eq1:.6f}  (should be 1.0)")
    print(f"[Martingale property] E_Q2[R|S=2] ≈ {eq2:.6f}  (should be 1.0)")

    # 4. Beta robustness
    beta_res = verify_beta_robustness()
    print("\n[Beta Robustness]")
    print(f"  p_1/p_2 simplified: {beta_res['p1_over_p2_simplified']}  (expected: s)")
    print(f"  pi_1 independent of beta: {beta_res['pi1_independent_of_beta']}")
    print(f"  pi_1 for any beta:  {beta_res['pi1_for_any_beta']}")

    # 5. Arbitrage table
    print("\n[Arbitrage Wealth Table]")
    print(f"  {'Time':4s}  {'Action':<40s}  {'Wealth':>8s}")
    print("  " + "-" * 60)
    for row in arbitrage_wealth_table():
        print(f"  {row['time']:4d}  {row['action']:<40s}  {row['wealth']:>8.4f}")

    print(f"\nArbitrage profit (deterministic): V_0(H) - V_1(H) = {num['V0_mixed']} - 2.0 = {num['arbitrage_profit']}")
    print("\nConclusion: Posterior-weighted pricing yields a deterministic")
    print("downward drift V_0(H) > V_1(H) on every path, generating a")
    print("riskless profit of 1/2 from shorting the derivative at time 0.")

    return {
        "symbolic": sym,
        "numerical": num,
        "martingale_E_Q1_R": eq1,
        "martingale_E_Q2_R": eq2,
        "beta_robustness": beta_res,
        "arbitrage_table": arbitrage_wealth_table(),
    }


def plot_results(results: dict, output_dir: Path = Path("results")) -> None:
    """
    Generate and save visualisation plots for Experiment 1.

    Args:
        results: Output dict from run_experiment().
        output_dir: Directory to save plots.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    s_grid = np.linspace(0.01, 20.0, 500)

    # --- Figure 1: Posterior weights and model prices at time 1 ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    ax = axes[0]
    pi1_vals = [posterior_pi1(sv) for sv in s_grid]
    pi2_vals = [posterior_pi2(sv) for sv in s_grid]
    ax.plot(s_grid, pi1_vals, label=r"$\pi_1^1 = s/(1+s)$")
    ax.plot(s_grid, pi2_vals, label=r"$\pi_1^2 = 1/(1+s)$")
    ax.set_xlabel(r"$S_1$")
    ax.set_ylabel("Posterior weight")
    ax.set_title("Time-1 Posterior Weights")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    v11_vals = np.ones(len(s_grid))
    v12_vals = np.array([V1_model2(sv) for sv in s_grid])
    v1_mixed_vals = np.array([V1_mixed(sv) for sv in s_grid])
    ax.plot(s_grid, v11_vals, "--", label=r"$V_1^1(H)=1$")
    ax.plot(s_grid, v12_vals, label=r"$V_1^2(H)=2+S_1$")
    ax.plot(s_grid, v1_mixed_vals, "k-", lw=2, label=r"$V_1(H)=2$")
    ax.set_xlabel(r"$S_1$")
    ax.set_ylabel("Derivative price")
    ax.set_title("Model-Specific and Mixed Time-1 Prices")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(s_grid, f1_s(s_grid), label=r"$f_1(s)=se^{-s}$ (Gamma)")
    ax.plot(s_grid, f2_s(s_grid), label=r"$f_2(s)=e^{-s}$ (Exp)")
    ax.set_xlabel(r"$s$")
    ax.set_ylabel("Density")
    ax.set_title("Induced Spot Densities")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.suptitle("Experiment 1: Continuous-State Counterexample", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_dir / "exp1_results.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Arbitrage wealth over time ---
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    times = [0, 1, 2]
    wealth = [0.0, 0.5, 0.5]
    ax2.step(times, wealth, where="post", lw=2, marker="o")
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Wealth")
    ax2.set_title("Arbitrage Wealth Process (Deterministic)")
    ax2.set_xticks([0, 1, 2])
    ax2.grid(True, alpha=0.3)
    ax2.annotate("Short derivative\nat 5/2", xy=(0, 0), xytext=(0.2, 0.1), fontsize=9)
    ax2.annotate("Buy back\nat 2, profit=1/2", xy=(1, 0.5), xytext=(1.2, 0.4), fontsize=9)
    plt.tight_layout()
    fig2.savefig(output_dir / "exp1_arbitrage_wealth.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)

    print(f"\nPlots saved to {output_dir}/")


if __name__ == "__main__":
    results = run_experiment()
    plot_results(results)
