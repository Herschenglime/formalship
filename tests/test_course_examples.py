"""The solvers on the course's own worked examples, checked against the known answers."""
import pytest

from formalship import solvers


class TestLecture14MaxSat:
    """Lecture_MaxSat.pdf worked example: push beats retreat at state 2, although retreat has the
    larger one-step reward."""

    def test_attractor(self, lecture14):
        m = lecture14.mdp
        assert {s for s in m.states if lecture14.at.attr[m.idx[s]]} == {0, 1, "g"}

    def test_value_of_state_2(self, lecture14):
        # push: 0.3 / (1 - 0.6) = 0.75; retreat: 0.4 / (1 - 0.3) ≈ 0.571.
        assert lecture14.ms.V_hat[lecture14.mdp.idx[2]] == pytest.approx(0.75)

    def test_policy_at_state_2_is_push(self, lecture14):
        m = lecture14.mdp
        assert m.actions[lecture14.ms.policy[m.idx[2]]] == "push"

    def test_q_of_retreat(self, lecture14):
        m = lecture14.mdp
        assert lecture14.ms.Q_hat[m.act("retreat"), m.idx[2]] == pytest.approx(0.4 + 0.3 * 0.75)

    @pytest.mark.parametrize("state, floor, expected", [
        (2, 0.7, True), (2, 0.75, True), (2, 0.8, False), (0, 1.0, True), ("t", 0.1, False),
    ], ids=["below Pr_max", "exactly Pr_max", "above Pr_max", "inside Attr(F)", "hopeless"])
    def test_reaches_floor(self, lecture14, state, floor, expected):
        ex = lecture14
        assert solvers.reaches_floor(ex.mdp, ex.at.attr, ex.mdp.idx[state], floor) == expected

    def test_floor_check_stops_before_convergence(self, lecture14):
        ex = lecture14
        R = solvers._maxsat_reward(ex.mdp, ex.at.attr)
        s2 = ex.mdp.idx[2]
        _, early, converged = solvers._maxsat_sweeps(ex.mdp, R, ex.at.attr, 1e-10, 10_000,
                                                     stop=lambda V: V[s2] >= 0.7)
        _, full, _ = solvers._maxsat_sweeps(ex.mdp, R, ex.at.attr, 1e-10, 10_000)
        assert not converged and early < full


class TestLecture13Chain:
    """Lecture_AlmostSureReachability.pdf chain: only the slow action a is almost-sure safe."""

    def test_attractor(self, lecture13_chain):
        m = lecture13_chain.mdp
        assert {s for s in m.states if lecture13_chain.at.attr[m.idx[s]]} == {0, 1, 2, 3}

    @pytest.mark.parametrize("state", [0, 1, 2])
    @pytest.mark.parametrize("action, safe", [("a", True), ("b", False)])
    def test_safe_actions(self, lecture13_chain, state, action, safe):
        m = lecture13_chain.mdp
        assert lecture13_chain.at.safe[m.act(action), m.idx[state]] == safe

    @pytest.mark.parametrize("state", [0, 1, 2])
    def test_min_fuel_policy_uses_only_safe_action(self, lecture13_chain, state):
        ex = lecture13_chain
        _, policy = solvers.min_fuel_policy(ex.mdp, ex.at.safe, ex.F)
        assert policy[ex.mdp.idx[state]] == ex.mdp.act("a")

    @pytest.mark.parametrize("state", [0, 1, 2])
    def test_softmax_puts_no_mass_on_unsafe_action(self, lecture13_chain, state):
        ex = lecture13_chain
        _, probs = solvers.softmax_policy(ex.mdp, ex.at.safe, ex.F, tau=0.5)
        assert probs[ex.mdp.act("b"), ex.mdp.idx[state]] == 0.0
