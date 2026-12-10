"""The product MDP and the synthesis pipeline on the default map."""
import numpy as np
import pytest

from formalship import simulate, solvers
from formalship.mdp.product_mdp import FAIL, GOAL


class TestProductConstruction:
    def test_initial_state_is_home_with_full_tank(self, solved):
        w = solved.mdp.world
        pos, fuel, _, _ = solved.mdp.states[solved.mdp.s0]
        assert (pos, fuel) == (w.home, w.cfg.max_fuel)

    def test_initial_automaton_state_reads_the_home_label(self, solved):
        # Lecture form: (s0, δ(q0, L(s0))).
        w = solved.mdp.world
        q = solved.mdp.states[solved.mdp.s0][2]
        assert q == solved.mdp.delta((0,) * w.K, w.home)

    @pytest.mark.parametrize("a", range(5))
    def test_transition_rows_are_distributions(self, solved, a):
        m = solved.mdp
        sums = np.asarray(m.P[a].sum(axis=1)).ravel()
        assert np.allclose(sums[m.avail[a]], 1.0)


class TestAttractor:
    def test_goal_is_inside(self, solved):
        assert solved.at.attr[GOAL]

    def test_fail_is_outside(self, solved):
        assert not solved.at.attr[FAIL]

    def test_start_is_inside_with_full_tank(self, solved):
        assert solved.at.attr[solved.mdp.s0]

    @pytest.mark.parametrize("a", range(5))
    def test_safe_actions_never_leave_the_attractor(self, solved, a):
        outside = (~solved.at.attr).astype(float)
        leak = (solved.mdp.P[a] @ outside)[solved.at.safe[a]]
        assert np.all(leak < 1e-12)

    def test_every_non_goal_state_inside_has_a_safe_action(self, solved):
        inside = solved.at.attr & ~solved.F
        assert solved.at.safe[:, inside].any(axis=0).all()


@pytest.fixture(scope="module")
def switching_run(solved_fuel15):
    """600 Monte Carlo missions of the switching policy (min-fuel inside Attr(F), MaxSat outside)."""
    s = solved_fuel15
    _, pi_fuel = solvers.min_fuel_policy(s.mdp, s.at.safe, s.F)
    pi = solvers.switching_policy(pi_fuel, s.at.attr, s.ms.policy)
    return simulate.evaluate(s.mdp, simulate.table_policy(s.mdp, pi), n=600, seed=3, max_steps=400)


class TestMaxSat:
    def test_start_is_outside_attractor_with_small_tank(self, solved_fuel15):
        assert not solved_fuel15.at.attr[solved_fuel15.mdp.s0]

    def test_pr_max_is_strictly_between_0_and_1(self, solved_fuel15):
        assert 0 < solved_fuel15.ms.pr_max[solved_fuel15.mdp.s0] < 1

    def test_switching_policy_success_matches_pr_max(self, solved_fuel15, switching_run):
        p, n = solved_fuel15.ms.pr_max[solved_fuel15.mdp.s0], 600
        assert switching_run["success_rate"] == pytest.approx(p, abs=4 * np.sqrt(p * (1 - p) / n))

    def test_switching_policy_never_times_out(self, switching_run):
        assert "timeout" not in switching_run["outcomes"]


class TestSoftmax:
    def test_tau_bound_with_default_costs(self, solved):
        bound = solvers.softmax_tau_bound(solved.mdp, solved.at.safe, solved.F)
        assert bound == pytest.approx(1 / np.log(5))

    def test_converges_below_the_bound(self, solved):
        solvers.softmax_policy(solved.mdp, solved.at.safe, solved.F, tau=0.5)

    def test_raises_instead_of_returning_a_diverged_value(self, solved):
        with pytest.raises(RuntimeError, match="did not converge"):
            solvers.softmax_policy(solved.mdp, solved.at.safe, solved.F, tau=2.0, max_iter=3000)
