"""The incremental Attr(F) against the lecture-literal reference: same region, ranks and A_safe,
and witnesses that satisfy APre (docs/methods.md, section 4)."""
import numpy as np
import pytest

from formalship import Config, ProductMDP, World, map_patrols, solvers

CASES = ["default", "patrol", "fuel15", "open_ports", "lecture14", "lecture13_chain"]


@pytest.fixture(scope="module")
def open_ports_product(open_ports_map):
    mdp = ProductMDP(World(Config(open_ports_map, patrols=map_patrols(open_ports_map),
                                    dead_end_ports=False)))
    return mdp, mdp.goal_mask()


@pytest.fixture(scope="module")
def patrol_product(patrol_world):
    mdp = ProductMDP(patrol_world)
    return mdp, mdp.goal_mask()


@pytest.fixture(params=CASES)
def case(request):
    name = request.param
    if name == "default":
        ex = request.getfixturevalue("solved")
        return ex.mdp, ex.F
    if name == "fuel15":
        ex = request.getfixturevalue("solved_fuel15")
        return ex.mdp, ex.F
    if name == "patrol":
        return request.getfixturevalue("patrol_product")
    if name == "open_ports":
        return request.getfixturevalue("open_ports_product")
    ex = request.getfixturevalue(name)
    return ex.mdp, ex.F


@pytest.fixture
def both(case):
    mdp, F = case
    return mdp, F, solvers.almost_sure_attractor(mdp, F), solvers.almost_sure_attractor_reference(mdp, F)


def test_same_attractor(both):
    _, _, fast, ref = both
    np.testing.assert_array_equal(fast.attr, ref.attr)


def test_same_ranks(both):
    _, _, fast, ref = both
    np.testing.assert_array_equal(fast.rank, ref.rank)


def test_same_safe_actions(both):
    _, _, fast, ref = both
    np.testing.assert_array_equal(fast.safe, ref.safe)


def test_witness_satisfies_apre(both):
    """Outside F, the witness keeps the state in Attr(F) and reaches a strictly lower rank."""
    mdp, F, fast, _ = both
    lower = np.zeros(mdp.n, dtype=bool)
    for s in np.flatnonzero(fast.attr & ~F):
        a = fast.witness[s]
        assert a >= 0 and fast.safe[a, s]
        lower[:] = fast.attr & (fast.rank < fast.rank[s])
        assert (mdp.P[a] @ lower.astype(float))[s] > 0


def test_some_state_needs_rank_above_one(both):
    # Guards against a vacuous comparison: the incremental rounds are actually exercised.
    assert both[2].rank.max() > 1
