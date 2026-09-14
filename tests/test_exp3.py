"""
Tests for Experiment 3: Finite-State Counterexample II.

Validates exact rational arithmetic results for the martingale-posterior
tower-property failure example with a European call option.
"""

import pytest
from fractions import Fraction
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.exp3_finite_state_2 import (
    STATES, PATHS, RETURN, S0,
    P1, P2, Q1, Q2, PI0_P1, PI0_P2,
    stock_price, posterior_update, payoff_call,
    all_path_payoffs, E_Qj_call, V0_C,
    E_Qj_call_given_xi1, V1_C_by_obs, V0_of_V1_C,
    verify_stock_martingale, verify_posterior_IS_martingale,
    branch_table, payoff_table,
)


# ── Market structure tests ────────────────────────────────────────────────────

class TestMarketStructure:
    """Tests for the basic market setup in Experiment 3."""

    def test_equal_priors(self):
        """Prior weights are equal: pi_0(p_1) = pi_0(p_2) = 1/2."""
        assert PI0_P1 == Fraction(1, 2)
        assert PI0_P2 == Fraction(1, 2)
        assert PI0_P1 + PI0_P2 == Fraction(1)

    def test_path_count(self):
        """Two-period trinomial tree has exactly 9 paths."""
        assert len(PATHS) == 9

    def test_stock_prices_uu(self):
        """S_2 = 121 on path (u, u)."""
        _, S2 = stock_price(("u", "u"))
        assert S2 == Fraction(121)

    def test_stock_prices_um(self):
        """S_2 = 110 on path (u, m)."""
        _, S2 = stock_price(("u", "m"))
        assert S2 == Fraction(110)

    def test_stock_prices_ud(self):
        """S_2 = 99 on path (u, d)."""
        _, S2 = stock_price(("u", "d"))
        assert S2 == Fraction(99)

    def test_stock_prices_mu(self):
        """S_2 = 110 on path (m, u)."""
        _, S2 = stock_price(("m", "u"))
        assert S2 == Fraction(110)

    def test_stock_prices_dd(self):
        """S_2 = 81 on path (d, d)."""
        _, S2 = stock_price(("d", "d"))
        assert S2 == Fraction(81)


# ── Call option payoff tests ──────────────────────────────────────────────────

class TestCallPayoffs:
    """Tests for European call option payoffs C = (S_2 - 100)^+."""

    def test_payoff_uu(self):
        """C = 21 on path (u, u)."""
        assert payoff_call(("u", "u")) == Fraction(21)

    def test_payoff_um(self):
        """C = 10 on path (u, m)."""
        assert payoff_call(("u", "m")) == Fraction(10)

    def test_payoff_ud(self):
        """C = 0 on path (u, d). S_2 = 99 < 100."""
        assert payoff_call(("u", "d")) == Fraction(0)

    def test_payoff_mu(self):
        """C = 10 on path (m, u). S_2 = 110."""
        assert payoff_call(("m", "u")) == Fraction(10)

    def test_payoff_mm(self):
        """C = 0 on path (m, m). S_2 = 100, so (100-100)^+ = 0."""
        assert payoff_call(("m", "m")) == Fraction(0)

    def test_payoff_md(self):
        """C = 0 on path (m, d)."""
        assert payoff_call(("m", "d")) == Fraction(0)

    def test_payoff_du(self):
        """C = 0 on path (d, u). S_2 = 99 < 100."""
        assert payoff_call(("d", "u")) == Fraction(0)

    def test_payoff_dm(self):
        """C = 0 on path (d, m). S_2 = 90."""
        assert payoff_call(("d", "m")) == Fraction(0)

    def test_payoff_dd(self):
        """C = 0 on path (d, d). S_2 = 81."""
        assert payoff_call(("d", "d")) == Fraction(0)

    def test_all_payoffs_nonnegative(self):
        """All call payoffs are nonnegative."""
        for path in PATHS:
            assert payoff_call(path) >= 0

    def test_positive_payoff_paths(self):
        """Only paths (u,u), (u,m), and (m,u) have positive payoff."""
        positive_paths = {p for p in PATHS if payoff_call(p) > 0}
        assert positive_paths == {("u", "u"), ("u", "m"), ("m", "u")}


# ── Posterior weight tests ────────────────────────────────────────────────────

class TestPosteriorWeightsExp3:
    """Tests for equal-prior posterior weights in Experiment 3."""

    def test_posterior_at_u(self):
        """pi_1(p_1) = 3/4 when xi_1 = u (equal priors)."""
        pi1, pi2 = posterior_update("u")
        assert pi1 == Fraction(3, 4)
        assert pi2 == Fraction(1, 4)

    def test_posterior_at_m(self):
        """pi_1(p_1) = 1/2 when xi_1 = m."""
        pi1, pi2 = posterior_update("m")
        assert pi1 == Fraction(1, 2)
        assert pi2 == Fraction(1, 2)

    def test_posterior_at_d(self):
        """pi_1(p_1) = 1/4 when xi_1 = d."""
        pi1, pi2 = posterior_update("d")
        assert pi1 == Fraction(1, 4)
        assert pi2 == Fraction(3, 4)

    def test_posteriors_sum_to_one(self):
        """Posterior weights sum to 1 for all observations."""
        for obs in STATES:
            pi1, pi2 = posterior_update(obs)
            assert pi1 + pi2 == Fraction(1)

    def test_posteriors_positive(self):
        """All posterior weights are strictly positive."""
        for obs in STATES:
            pi1, pi2 = posterior_update(obs)
            assert pi1 > 0
            assert pi2 > 0


# ── Martingale tests ──────────────────────────────────────────────────────────

class TestMartingaleConditionsExp3:
    """Tests verifying stock and posterior martingale conditions."""

    def test_stock_martingale_Q1(self):
        """E_{Q_1}[xi] = 1."""
        mg = verify_stock_martingale()
        assert mg["E_Q1_xi"] == Fraction(1)

    def test_stock_martingale_Q2(self):
        """E_{Q_2}[xi] = 1."""
        mg = verify_stock_martingale()
        assert mg["E_Q2_xi"] == Fraction(1)

    def test_posterior_IS_martingale_Q1(self):
        """E_{Q_1}[pi_1(p_1)|F_0] = 1/2 = pi_0(p_1)."""
        pm = verify_posterior_IS_martingale()
        assert pm["E_Q1_pi1_p1"] == Fraction(1, 2)
        assert pm["Q1_martingale"] is True

    def test_posterior_IS_martingale_Q2(self):
        """E_{Q_2}[pi_1(p_1)|F_0] = 1/2 = pi_0(p_1)."""
        pm = verify_posterior_IS_martingale()
        assert pm["E_Q2_pi1_p1"] == Fraction(1, 2)
        assert pm["Q2_martingale"] is True


# ── Direct valuation tests ────────────────────────────────────────────────────

class TestDirectValuationExp3:
    """Tests for direct time-0 call valuation."""

    def test_E_Q1_C_exact(self):
        """E_{Q_1}[C] = 61/16.

        Note: the methodology text contains a typo ('41/16'), but the correct
        value consistent with V_0(C)=553/128 is 61/16 (three contributing paths:
        (u,u) at 21*(1/16), (u,m) at 10*(1/8), and (m,u) at 10*(1/8)).
        """
        assert E_Qj_call(Q1) == Fraction(61, 16)

    def test_E_Q2_C_exact(self):
        """E_{Q_2}[C] = 309/64."""
        assert E_Qj_call(Q2) == Fraction(309, 64)

    def test_V0_C_exact(self):
        """V_0(C) = 553/128 exactly."""
        assert V0_C() == Fraction(553, 128)

    def test_V0_C_is_positive(self):
        """V_0(C) > 0."""
        assert V0_C() > 0

    def test_V0_C_is_fraction(self):
        """V_0(C) is a Fraction."""
        assert isinstance(V0_C(), Fraction)


# ── Branchwise time-1 conditional expectations ────────────────────────────────

class TestConditionalExpectations:
    """Tests for E_{Q_j}[C | xi_1] on each branch."""

    def test_E_Q1_C_given_u(self):
        """E_{Q_1}[C | xi_1 = u] = 21*(1/4) + 10*(1/2) = 41/4."""
        e = E_Qj_call_given_xi1("u", Q1)
        assert e == Fraction(41, 4)

    def test_E_Q2_C_given_u(self):
        """E_{Q_2}[C | xi_1 = u] = 21*(3/8) + 10*(1/4) = 83/8."""
        e = E_Qj_call_given_xi1("u", Q2)
        assert e == Fraction(83, 8)

    def test_E_Q1_C_given_m(self):
        """E_{Q_1}[C | xi_1 = m] = 10*(1/4) = 5/2."""
        e = E_Qj_call_given_xi1("m", Q1)
        assert e == Fraction(5, 2)

    def test_E_Q2_C_given_m(self):
        """E_{Q_2}[C | xi_1 = m] = 10*(3/8) = 15/4."""
        e = E_Qj_call_given_xi1("m", Q2)
        assert e == Fraction(15, 4)

    def test_E_Q1_C_given_d(self):
        """E_{Q_1}[C | xi_1 = d] = 0."""
        e = E_Qj_call_given_xi1("d", Q1)
        assert e == Fraction(0)

    def test_E_Q2_C_given_d(self):
        """E_{Q_2}[C | xi_1 = d] = 0."""
        e = E_Qj_call_given_xi1("d", Q2)
        assert e == Fraction(0)


# ── Branchwise V_1(C) tests ───────────────────────────────────────────────────

class TestV1C:
    """Tests for branchwise time-1 mixed call valuation."""

    def test_V1_C_at_u(self):
        """V_1(C | xi_1 = u) = 329/32."""
        v1 = V1_C_by_obs()
        assert v1["u"] == Fraction(329, 32)

    def test_V1_C_at_m(self):
        """V_1(C | xi_1 = m) = 25/8."""
        v1 = V1_C_by_obs()
        assert v1["m"] == Fraction(25, 8)

    def test_V1_C_at_d(self):
        """V_1(C | xi_1 = d) = 0."""
        v1 = V1_C_by_obs()
        assert v1["d"] == Fraction(0)

    def test_V1_C_nonnegative(self):
        """V_1(C) >= 0 on all branches."""
        v1 = V1_C_by_obs()
        for obs in STATES:
            assert v1[obs] >= 0

    def test_V1_C_u_computed_correctly(self):
        """Manually verify V_1(C|u) = (3/4)(41/4) + (1/4)(83/8) = 329/32."""
        pi1 = Fraction(3, 4)
        pi2 = Fraction(1, 4)
        e_q1 = Fraction(41, 4)
        e_q2 = Fraction(83, 8)
        expected = pi1 * e_q1 + pi2 * e_q2
        assert expected == Fraction(329, 32)
        v1 = V1_C_by_obs()
        assert v1["u"] == expected

    def test_V1_C_m_computed_correctly(self):
        """Manually verify V_1(C|m) = (1/2)(5/2) + (1/2)(15/4) = 25/8."""
        pi1 = Fraction(1, 2)
        pi2 = Fraction(1, 2)
        e_q1 = Fraction(5, 2)
        e_q2 = Fraction(15, 4)
        expected = pi1 * e_q1 + pi2 * e_q2
        assert expected == Fraction(25, 8)
        v1 = V1_C_by_obs()
        assert v1["m"] == expected


# ── Iterated valuation and tower property tests ───────────────────────────────

class TestTowerPropertyExp3:
    """Tests for the tower-property failure in Experiment 3."""

    def test_V0_V1_C_exact(self):
        """V_0(V_1(C)) = 2245/512 exactly."""
        assert V0_of_V1_C() == Fraction(2245, 512)

    def test_tower_property_fails(self):
        """V_0(C) != V_0(V_1(C)) despite posterior being a martingale."""
        assert V0_C() != V0_of_V1_C()

    def test_tower_gap_is_33_over_512(self):
        """Gap = V_0(V_1(C)) - V_0(C) = 33/512."""
        gap = V0_of_V1_C() - V0_C()
        assert gap == Fraction(33, 512)

    def test_V0_V1_C_larger_than_V0_C(self):
        """V_0(V_1(C)) > V_0(C) in this example."""
        assert V0_of_V1_C() > V0_C()

    def test_V0_C_as_common_denominator(self):
        """V_0(C) = 553/128 = 2212/512 for comparison."""
        assert V0_C() == Fraction(553, 128)
        # Verify equivalent fraction
        assert Fraction(553, 128) == Fraction(2212, 512)


# ── Branch and payoff table tests ─────────────────────────────────────────────

class TestTablesExp3:
    """Tests for branch and payoff tables."""

    def test_branch_table_shape(self):
        """Branch table has 3 rows and 6 columns."""
        df = branch_table()
        assert df.shape[0] == 3
        assert df.shape[1] == 6

    def test_payoff_table_shape(self):
        """Payoff table has 9 rows (one per path)."""
        df = payoff_table()
        assert df.shape[0] == 9

    def test_branch_table_has_all_states(self):
        """Branch table contains all three first-step states."""
        df = branch_table()
        assert set(df["xi_1"].values) == {"u", "m", "d"}


# ── Regression tests ─────────────────────────────────────────────────────────

class TestRegressionValuesExp3:
    """Regression tests against the paper's exact stated values."""

    def test_all_key_values(self):
        """Simultaneous check of all paper targets for Experiment 3."""
        # Posteriors
        assert posterior_update("u")[0] == Fraction(3, 4)
        assert posterior_update("m")[0] == Fraction(1, 2)
        assert posterior_update("d")[0] == Fraction(1, 4)

        # Posterior IS martingale
        pm = verify_posterior_IS_martingale()
        assert pm["E_Q1_pi1_p1"] == Fraction(1, 2)
        assert pm["E_Q2_pi1_p1"] == Fraction(1, 2)

        # Direct valuation
        assert V0_C() == Fraction(553, 128)

        # V_1(C) branchwise
        v1 = V1_C_by_obs()
        assert v1["u"] == Fraction(329, 32)
        assert v1["m"] == Fraction(25, 8)
        assert v1["d"] == Fraction(0)

        # Iterated valuation
        assert V0_of_V1_C() == Fraction(2245, 512)

        # Gap
        assert V0_of_V1_C() - V0_C() == Fraction(33, 512)

    def test_V0_C_decimal_approx(self):
        """V_0(C) ≈ 4.3203125 (decimal check)."""
        assert abs(float(V0_C()) - 553 / 128) < 1e-14

    def test_V0_V1_C_decimal_approx(self):
        """V_0(V_1(C)) ≈ 4.384765625 (decimal check)."""
        assert abs(float(V0_of_V1_C()) - 2245 / 512) < 1e-14

    def test_gap_decimal_approx(self):
        """Gap = 33/512 ≈ 0.06445 (decimal check)."""
        gap = V0_of_V1_C() - V0_C()
        assert abs(float(gap) - 33 / 512) < 1e-14
