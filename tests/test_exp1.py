"""
Tests for Experiment 1: Continuous-State Two-Period Dynamic Arbitrage Counterexample.

Validates exact reproduction of all key mathematical identities from the paper.
"""

import numpy as np
import pytest
import sympy as sp
from scipy import integrate

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.exp1_continuous_state import (
    p1_x, p2_x,
    f1_s, f2_s,
    sigma1_sq, sigma2_sq,
    posterior_pi1, posterior_pi2,
    V1_model1, V1_model2,
    V0_model1, V0_model2,
    V0_mixed, V1_mixed,
    verify_symbolic, numerical_checks, verify_beta_robustness,
    arbitrage_wealth_table,
)


# ── Density tests ──────────────────────────────────────────────────────────────

class TestPhysicalDensities:
    """Tests for the physical transition densities p_1 and p_2."""

    def test_p1_positive_everywhere(self):
        """p_1(x, x') must be strictly positive for all x' in R."""
        for xp_val in np.linspace(-5, 5, 100):
            assert p1_x(xp_val) > 0, f"p1_x({xp_val}) = {p1_x(xp_val)} is not positive"

    def test_p2_positive_everywhere(self):
        """p_2(x, x') must be strictly positive for all x' in R."""
        for xp_val in np.linspace(-5, 5, 100):
            assert p2_x(xp_val) > 0, f"p2_x({xp_val}) = {p2_x(xp_val)} is not positive"

    def test_p1_at_specific_value(self):
        """Verify p1_x formula at xp=0: exp(0 - 1) = exp(-1)."""
        expected = np.exp(0 - np.exp(0))  # exp(2*0 - exp(0)) = exp(-1)
        assert np.isclose(p1_x(0.0), expected)

    def test_p2_at_specific_value(self):
        """Verify p2_x formula at xp=0: exp(0 - 1) = exp(-1)."""
        expected = np.exp(0 - np.exp(0))  # exp(0 - exp(0)) = exp(-1)
        assert np.isclose(p2_x(0.0), expected)

    def test_p1_ratio_to_p2_equals_exp_xp(self):
        """p_1(x') / p_2(x') = exp(x') for all x'."""
        for xp_val in np.linspace(-3, 3, 50):
            ratio = p1_x(xp_val) / p2_x(xp_val)
            assert np.isclose(ratio, np.exp(xp_val), rtol=1e-10), \
                f"Ratio at xp={xp_val}: {ratio} vs {np.exp(xp_val)}"


class TestInducedSpotDensities:
    """Tests for induced spot densities f_1 and f_2."""

    def test_f1_integrates_to_one(self):
        """f_1(s) = s*exp(-s) must integrate to 1 over (0, inf)."""
        result, _ = integrate.quad(f1_s, 0, np.inf)
        assert np.isclose(result, 1.0, atol=1e-10), f"f1 integral = {result}"

    def test_f2_integrates_to_one(self):
        """f_2(s) = exp(-s) must integrate to 1 over (0, inf)."""
        result, _ = integrate.quad(f2_s, 0, np.inf)
        assert np.isclose(result, 1.0, atol=1e-10), f"f2 integral = {result}"

    def test_f1_positive(self):
        """f_1(s) > 0 for s > 0."""
        for sv in np.linspace(0.01, 20, 100):
            assert f1_s(sv) > 0

    def test_f2_positive(self):
        """f_2(s) > 0 for s > 0."""
        for sv in np.linspace(0.01, 20, 100):
            assert f2_s(sv) > 0

    def test_f1_is_gamma_mode(self):
        """f_1(s) = Gamma(2,1) — mode at s=1."""
        # Derivative of s*exp(-s): exp(-s)*(1-s) = 0 at s=1
        from scipy.stats import gamma
        f1_scipy = lambda sv: gamma.pdf(sv, a=2, scale=1)
        for sv in np.linspace(0.1, 10, 50):
            assert np.isclose(f1_s(sv), f1_scipy(sv), rtol=1e-10)

    def test_f2_is_exponential(self):
        """f_2(s) = Exp(1) density."""
        from scipy.stats import expon
        f2_scipy = lambda sv: expon.pdf(sv, scale=1)
        for sv in np.linspace(0.1, 10, 50):
            assert np.isclose(f2_s(sv), f2_scipy(sv), rtol=1e-10)


# ── Posterior weight tests ────────────────────────────────────────────────────

class TestPosteriorWeights:
    """Tests for time-1 posterior weights."""

    def test_posterior_pi1_formula(self):
        """pi_1^1 = s/(1+s) for a range of s values."""
        for sv in np.linspace(0.1, 20, 100):
            expected = sv / (1 + sv)
            assert np.isclose(posterior_pi1(sv), expected, rtol=1e-12)

    def test_posterior_pi2_formula(self):
        """pi_1^2 = 1/(1+s) for a range of s values."""
        for sv in np.linspace(0.1, 20, 100):
            expected = 1.0 / (1 + sv)
            assert np.isclose(posterior_pi2(sv), expected, rtol=1e-12)

    def test_posteriors_sum_to_one(self):
        """pi_1^1 + pi_1^2 = 1 for all s > 0."""
        for sv in np.linspace(0.01, 100, 200):
            total = posterior_pi1(sv) + posterior_pi2(sv)
            assert np.isclose(total, 1.0, atol=1e-14)

    def test_posteriors_positive(self):
        """Both posterior weights are strictly positive."""
        for sv in np.linspace(0.01, 100, 100):
            assert posterior_pi1(sv) > 0
            assert posterior_pi2(sv) > 0

    def test_posterior_derived_from_densities(self):
        """Verify pi_1^1 matches ratio p_1/(p_1+p_2) when s=exp(xp)."""
        for sv in np.linspace(0.5, 10, 50):
            xp_val = np.log(sv)
            p1 = p1_x(xp_val)
            p2 = p2_x(xp_val)
            expected = p1 / (p1 + p2)
            assert np.isclose(posterior_pi1(sv), expected, rtol=1e-10)


# ── Risk-neutral variance tests ───────────────────────────────────────────────

class TestRiskNeutralVariances:
    """Tests for risk-neutral variance parameters."""

    def test_sigma1_sq_is_log2(self):
        """sigma_1^2(s) = log(2) is constant."""
        for sv in [0.1, 1.0, 5.0, 20.0]:
            assert np.isclose(sigma1_sq(sv), np.log(2))

    def test_sigma2_sq_formula(self):
        """sigma_2^2(s) = log(3 + s)."""
        for sv in np.linspace(0.1, 20, 100):
            assert np.isclose(sigma2_sq(sv), np.log(3 + sv))


# ── Model-specific derivative price tests ────────────────────────────────────

class TestModelSpecificPrices:
    """Tests for model-specific time-1 and time-0 derivative prices."""

    def test_V1_model1_is_1(self):
        """V_1^1(H) = exp(log 2) - 1 = 1 for all s > 0."""
        for sv in np.linspace(0.1, 20, 100):
            assert np.isclose(V1_model1(sv), 1.0, atol=1e-14)

    def test_V1_model2_equals_2_plus_s(self):
        """V_1^2(H) = 2 + s for all s > 0."""
        for sv in np.linspace(0.1, 20, 100):
            assert np.isclose(V1_model2(sv), 2.0 + sv, rtol=1e-12)

    def test_V0_model1_is_1(self):
        """V_0^1(H) = 1."""
        assert V0_model1() == 1.0

    def test_V0_model2_is_4(self):
        """V_0^2(H) = 4 when S_0 = 2."""
        assert np.isclose(V0_model2(S0=2.0), 4.0)

    def test_V0_model2_general(self):
        """V_0^2(H) = 2 + S_0 by martingale property."""
        for S0 in [1.0, 2.0, 5.0]:
            assert np.isclose(V0_model2(S0=S0), 2.0 + S0)


# ── Mixed price tests ─────────────────────────────────────────────────────────

class TestMixedPrices:
    """Tests for the mixed posterior-weighted derivative prices."""

    def test_V0_mixed_is_5_over_2(self):
        """V_0(H) = 0.5*1 + 0.5*4 = 5/2 = 2.5."""
        assert np.isclose(V0_mixed(S0=2.0), 2.5, atol=1e-14)

    def test_V1_mixed_is_2_everywhere(self):
        """V_1(H) = 2 for every S_1 > 0 (deterministic constant)."""
        s_grid = np.linspace(0.01, 100.0, 1000)
        for sv in s_grid:
            assert np.isclose(V1_mixed(sv), 2.0, atol=1e-10), \
                f"V1_mixed({sv}) = {V1_mixed(sv)} != 2.0"

    def test_V1_mixed_exactly_2_symbolic(self):
        """Symbolic verification: (s/(1+s))*1 + (1/(1+s))*(2+s) = 2."""
        s_sym = sp.Symbol("s", positive=True)
        expr = (s_sym / (1 + s_sym)) * 1 + (1 / (1 + s_sym)) * (2 + s_sym)
        simplified = sp.simplify(expr)
        assert simplified == 2

    def test_arbitrage_profit_is_half(self):
        """V_0(H) - V_1(H) = 5/2 - 2 = 1/2."""
        profit = V0_mixed(S0=2.0) - 2.0
        assert np.isclose(profit, 0.5, atol=1e-14)


# ── Arbitrage strategy tests ──────────────────────────────────────────────────

class TestArbitrageStrategy:
    """Tests for the self-financing arbitrage strategy."""

    def test_initial_wealth_zero(self):
        """Strategy starts with zero initial wealth."""
        table = arbitrage_wealth_table()
        assert np.isclose(table[0]["wealth"], 0.0)

    def test_wealth_at_time_1_is_half(self):
        """Wealth at time 1 equals 1/2."""
        table = arbitrage_wealth_table()
        assert np.isclose(table[1]["wealth"], 0.5)

    def test_wealth_at_time_2_is_half(self):
        """Wealth at time 2 equals 1/2 (held in bank account)."""
        table = arbitrage_wealth_table()
        assert np.isclose(table[2]["wealth"], 0.5)

    def test_wealth_nonnegative(self):
        """Wealth is nonnegative at all times."""
        table = arbitrage_wealth_table()
        for row in table:
            assert row["wealth"] >= 0.0


# ── Symbolic verification tests ───────────────────────────────────────────────

class TestSymbolicVerification:
    """Tests for symbolic identity checks via sympy."""

    def test_pi1_equals_s_over_1ps(self):
        """Symbolic: pi_1^1 simplifies to s/(1+s)."""
        sym = verify_symbolic()
        assert sym["pi1_equals_s_over_1ps"] is True

    def test_V1_model1_symbolic_is_1(self):
        """Symbolic: exp(log 2) - 1 = 1."""
        sym = verify_symbolic()
        assert sym["V1_model1_is_1"] is True

    def test_V1_model2_symbolic_is_2ps(self):
        """Symbolic: exp(log(3+s)) - 1 = 2 + s."""
        sym = verify_symbolic()
        assert sym["V1_model2_is_2ps"] is True

    def test_V1_mixed_symbolic_is_2(self):
        """Symbolic: mixed time-1 price simplifies to 2."""
        sym = verify_symbolic()
        assert sym["V1_mixed_is_2"] is True


# ── Beta robustness tests ─────────────────────────────────────────────────────

class TestBetaRobustness:
    """Tests for beta-independence of the time-1 posterior."""

    def test_pi1_independent_of_beta(self):
        """pi_1 does not depend on beta when l_0 = 0."""
        result = verify_beta_robustness()
        assert result["pi1_independent_of_beta"] is True

    def test_p1_over_p2_is_s(self):
        """p_1(x') / p_2(x') = exp(x') = s (the spot price)."""
        result = verify_beta_robustness()
        s_sym = sp.Symbol("s", positive=True)
        # The ratio in terms of s should simplify to s
        diff = sp.simplify(result["p1_over_p2_simplified"] - s_sym)
        assert diff == 0


# ── Numerical checks integration test ────────────────────────────────────────

class TestNumericalChecks:
    """Integration tests using numerical_checks() function."""

    def test_all_checks_pass(self):
        """All numerical checks should pass."""
        np.random.seed(0)
        checks = numerical_checks()
        assert checks["V1_mixed_all_equal_2"] is True
        assert checks["V0_mixed_equals_2.5"] is True
        assert checks["f1_integrates_to_1"] is True
        assert checks["f2_integrates_to_1"] is True
        assert np.isclose(checks["V1_mixed_max_abs_deviation_from_2"], 0.0, atol=1e-10)

    def test_V0_model_values(self):
        """Model-specific V_0 values are correct."""
        checks = numerical_checks()
        assert np.isclose(checks["V0_model1"], 1.0)
        assert np.isclose(checks["V0_model2"], 4.0)


# ── Edge case tests ───────────────────────────────────────────────────────────

class TestEdgeCases:
    """Edge case and boundary tests."""

    def test_posterior_at_very_small_s(self):
        """At s → 0+, pi_1^1 → 0 and pi_1^2 → 1."""
        sv = 1e-8
        assert posterior_pi1(sv) < 0.01
        assert posterior_pi2(sv) > 0.99

    def test_posterior_at_very_large_s(self):
        """At s → ∞, pi_1^1 → 1 and pi_1^2 → 0."""
        sv = 1e6
        assert posterior_pi1(sv) > 0.999999
        assert posterior_pi2(sv) < 1e-6

    def test_V1_mixed_at_very_small_s(self):
        """V_1(H) = 2 even for very small s."""
        assert np.isclose(V1_mixed(1e-6), 2.0, atol=1e-8)

    def test_V1_mixed_at_very_large_s(self):
        """V_1(H) = 2 even for very large s."""
        assert np.isclose(V1_mixed(1e6), 2.0, atol=1e-8)

    def test_f1_at_boundary_values(self):
        """f_1(s) for extreme but valid s values."""
        assert f1_s(1e-6) >= 0
        assert np.isfinite(f1_s(1.0))

    def test_sigma2_sq_increases_with_s(self):
        """sigma_2^2(s) = log(3+s) is monotone increasing in s."""
        s_vals = np.linspace(0.1, 20, 50)
        sigma_vals = np.array([sigma2_sq(sv) for sv in s_vals])
        assert np.all(np.diff(sigma_vals) > 0)
