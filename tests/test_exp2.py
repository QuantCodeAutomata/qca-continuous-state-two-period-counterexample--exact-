"""
Tests for Experiment 2: Finite-State Counterexample I.

Validates exact rational arithmetic results for the non-martingale posterior
tower-property failure example.
"""

import pytest
from fractions import Fraction
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.exp2_finite_state_1 import (
    STATES, PATHS, RETURN, S0,
    P1, P2, Q1, Q2, PI0_P1, PI0_P2,
    stock_price, posterior_update, claim_H,
    V0_H, E_Qj_H_given_xi1, V1_H_by_obs, V0_of_V1_H,
    verify_stock_martingale, verify_posterior_NOT_martingale,
    branch_table,
)


# ── Market structure tests ────────────────────────────────────────────────────

class TestMarketStructure:
    """Tests for the basic finite-state market setup."""

    def test_path_count(self):
        """Two-period trinomial tree has exactly 9 paths."""
        assert len(PATHS) == 9

    def test_stock_prices_at_uu(self):
        """S_2 = 121 on path (u, u)."""
        S1, S2 = stock_price(("u", "u"))
        assert S1 == Fraction(110)
        assert S2 == Fraction(121)

    def test_stock_prices_at_dd(self):
        """S_2 = 81 on path (d, d)."""
        S1, S2 = stock_price(("d", "d"))
        assert S1 == Fraction(90)
        assert S2 == Fraction(81)

    def test_stock_S2_equals_121_only_uu(self):
        """S_2 = 121 if and only if path = (u, u)."""
        for path in PATHS:
            _, S2 = stock_price(path)
            if path == ("u", "u"):
                assert S2 == Fraction(121)
            else:
                assert S2 != Fraction(121)

    def test_claim_H_at_uu(self):
        """H = 1 on path (u, u)."""
        assert claim_H(("u", "u")) == Fraction(1)

    def test_claim_H_elsewhere(self):
        """H = 0 on all paths except (u, u)."""
        for path in PATHS:
            if path != ("u", "u"):
                assert claim_H(path) == Fraction(0)

    def test_physical_probabilities_sum_to_one(self):
        """Physical probabilities p_1 and p_2 each sum to 1."""
        assert sum(P1.values()) == Fraction(1)
        assert sum(P2.values()) == Fraction(1)

    def test_risk_neutral_probabilities_sum_to_one(self):
        """Risk-neutral probabilities q_1 and q_2 each sum to 1."""
        assert sum(Q1.values()) == Fraction(1)
        assert sum(Q2.values()) == Fraction(1)

    def test_prior_weights_sum_to_one(self):
        """Prior weights sum to 1."""
        assert PI0_P1 + PI0_P2 == Fraction(1)


# ── Posterior weight tests ────────────────────────────────────────────────────

class TestPosteriorWeights:
    """Tests for branchwise posterior weights in Experiment 2."""

    def test_posterior_at_u(self):
        """pi_1(p_1) = 1/2 when xi_1 = u."""
        pi1, pi2 = posterior_update("u")
        assert pi1 == Fraction(1, 2)
        assert pi2 == Fraction(1, 2)

    def test_posterior_at_m(self):
        """pi_1(p_1) = 1/4 when xi_1 = m."""
        pi1, pi2 = posterior_update("m")
        assert pi1 == Fraction(1, 4)
        assert pi2 == Fraction(3, 4)

    def test_posterior_at_d(self):
        """pi_1(p_1) = 1/10 when xi_1 = d."""
        pi1, pi2 = posterior_update("d")
        assert pi1 == Fraction(1, 10)
        assert pi2 == Fraction(9, 10)

    def test_posteriors_sum_to_one(self):
        """Posterior weights sum to 1 for all first-step observations."""
        for obs in STATES:
            pi1, pi2 = posterior_update(obs)
            assert pi1 + pi2 == Fraction(1)

    def test_posteriors_are_positive(self):
        """All posterior weights are strictly positive."""
        for obs in STATES:
            pi1, pi2 = posterior_update(obs)
            assert pi1 > 0
            assert pi2 > 0

    def test_posterior_is_exact_fraction(self):
        """Posterior outputs are Fraction objects."""
        pi1, pi2 = posterior_update("u")
        assert isinstance(pi1, Fraction)
        assert isinstance(pi2, Fraction)


# ── Martingale tests ──────────────────────────────────────────────────────────

class TestMartingaleConditions:
    """Tests for stock and posterior martingale conditions."""

    def test_stock_is_martingale_under_Q1(self):
        """E_{Q_1}[xi] = 1 (stock is martingale under Q_1)."""
        mg = verify_stock_martingale()
        assert mg["E_Q1_xi"] == Fraction(1)

    def test_stock_is_martingale_under_Q2(self):
        """E_{Q_2}[xi] = 1 (stock is martingale under Q_2)."""
        mg = verify_stock_martingale()
        assert mg["E_Q2_xi"] == Fraction(1)

    def test_posterior_NOT_martingale_under_Q1(self):
        """E_{Q_1}[pi_1(p_1)|F_0] = 11/40 != 1/4 = pi_0(p_1)."""
        pm = verify_posterior_NOT_martingale()
        assert pm["E_Q1_pi1_p1"] == Fraction(11, 40)
        assert not pm["Q1_martingale_holds"]

    def test_posterior_NOT_martingale_under_Q2(self):
        """E_{Q_2}[pi_1(p_1)|F_0] = 23/80 != 1/4 = pi_0(p_1)."""
        pm = verify_posterior_NOT_martingale()
        assert pm["E_Q2_pi1_p1"] == Fraction(23, 80)
        assert not pm["Q2_martingale_holds"]


# ── Direct valuation tests ────────────────────────────────────────────────────

class TestDirectValuation:
    """Tests for direct time-0 and branchwise time-1 valuations."""

    def test_V0_H_exact(self):
        """V_0(H) = 31/256 exactly."""
        assert V0_H() == Fraction(31, 256)

    def test_V0_H_is_fraction(self):
        """V_0(H) is a Fraction."""
        assert isinstance(V0_H(), Fraction)

    def test_V0_H_is_positive(self):
        """V_0(H) > 0."""
        assert V0_H() > 0

    def test_E_Q1_H_given_xi1_u(self):
        """E_{Q_1}[H | xi_1 = u] = q_1(u) = 1/4."""
        assert E_Qj_H_given_xi1("u", Q1) == Fraction(1, 4)

    def test_E_Q1_H_given_xi1_m(self):
        """E_{Q_1}[H | xi_1 = m] = 0."""
        assert E_Qj_H_given_xi1("m", Q1) == Fraction(0)

    def test_E_Q1_H_given_xi1_d(self):
        """E_{Q_1}[H | xi_1 = d] = 0."""
        assert E_Qj_H_given_xi1("d", Q1) == Fraction(0)

    def test_E_Q2_H_given_xi1_u(self):
        """E_{Q_2}[H | xi_1 = u] = q_2(u) = 3/8."""
        assert E_Qj_H_given_xi1("u", Q2) == Fraction(3, 8)


# ── Branchwise V_1(H) tests ───────────────────────────────────────────────────

class TestV1H:
    """Tests for branchwise time-1 mixed valuation."""

    def test_V1_H_at_u(self):
        """V_1(H | xi_1 = u) = 5/16."""
        v1 = V1_H_by_obs()
        assert v1["u"] == Fraction(5, 16)

    def test_V1_H_at_m(self):
        """V_1(H | xi_1 = m) = 0."""
        v1 = V1_H_by_obs()
        assert v1["m"] == Fraction(0)

    def test_V1_H_at_d(self):
        """V_1(H | xi_1 = d) = 0."""
        v1 = V1_H_by_obs()
        assert v1["d"] == Fraction(0)

    def test_V1_H_nonnegative(self):
        """V_1(H) >= 0 on all branches."""
        v1 = V1_H_by_obs()
        for obs in STATES:
            assert v1[obs] >= 0


# ── Iterated valuation and tower property tests ───────────────────────────────

class TestTowerProperty:
    """Tests for the tower-property failure in Experiment 2."""

    def test_V0_V1_H_exact(self):
        """V_0(V_1(H)) = 55/512 exactly."""
        assert V0_of_V1_H() == Fraction(55, 512)

    def test_tower_property_fails(self):
        """V_0(H) != V_0(V_1(H))."""
        assert V0_H() != V0_of_V1_H()

    def test_tower_gap_is_7_over_512(self):
        """Gap = V_0(H) - V_0(V_1(H)) = 7/512."""
        gap = V0_H() - V0_of_V1_H()
        assert gap == Fraction(7, 512)

    def test_V0_H_larger_than_V0_V1_H(self):
        """V_0(H) > V_0(V_1(H)) (direct valuation exceeds iterated)."""
        assert V0_H() > V0_of_V1_H()


# ── Branch table tests ────────────────────────────────────────────────────────

class TestBranchTable:
    """Tests for the branch summary table."""

    def test_branch_table_shape(self):
        """Branch table has correct shape (3 rows, 6 columns)."""
        df = branch_table()
        assert df.shape[0] == 3
        assert df.shape[1] == 6

    def test_branch_table_has_all_states(self):
        """Branch table contains all three first-step states."""
        df = branch_table()
        assert set(df["xi_1"].values) == {"u", "m", "d"}


# ── Regression tests with known exact outcomes ────────────────────────────────

class TestRegressionValues:
    """Regression tests against the paper's exact stated values."""

    def test_all_key_values(self):
        """Simultaneous check of all key paper values."""
        # Posteriors
        assert posterior_update("u")[0] == Fraction(1, 2)
        assert posterior_update("m")[0] == Fraction(1, 4)
        assert posterior_update("d")[0] == Fraction(1, 10)

        # Non-martingale
        pm = verify_posterior_NOT_martingale()
        assert pm["E_Q1_pi1_p1"] == Fraction(11, 40)
        assert pm["E_Q2_pi1_p1"] == Fraction(23, 80)

        # Direct valuation
        assert V0_H() == Fraction(31, 256)

        # V_1(H)
        v1 = V1_H_by_obs()
        assert v1["u"] == Fraction(5, 16)
        assert v1["m"] == Fraction(0)
        assert v1["d"] == Fraction(0)

        # Iterated
        assert V0_of_V1_H() == Fraction(55, 512)

        # Gap
        assert V0_H() - V0_of_V1_H() == Fraction(7, 512)
