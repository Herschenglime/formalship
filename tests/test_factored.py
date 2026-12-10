"""The factored product MDP against the explicit one (docs/methods.md, section 5). The explicit ProductMDP is the lecture-shaped reference: every explicit state must exist
in the factored grid, and on those states the two must agree on P[a] @ v, P[a].T @ u, avail, C
and the solver results."""
import numpy as np
import pytest

from formalship import FAIL, GOAL, Config, FactoredProductMDP, ProductMDP, World, map_patrols, solvers

TWO_LANES = {0: [(4, 4), (4, 5), (4, 6)], 1: [(6, 3), (6, 4), (6, 5)]}


def _world(name, default_map, open_ports_map):
    if name == "stationary":
        return World(Config(default_map))
    if name == "patrol":
        return World(Config(default_map, patrols=map_patrols(default_map)))
    if name == "two_lanes":
        return World(Config(default_map, patrols=TWO_LANES))
    if name == "fuel15":
        return World(Config(default_map, max_fuel=15))
    if name == "open_ports":
        return World(Config(open_ports_map, patrols=map_patrols(open_ports_map), dead_end_ports=False))
    raise ValueError(name)


CASES = ["stationary", "patrol", "two_lanes", "fuel15", "open_ports"]


@pytest.fixture(scope="module", params=CASES)
def pair(request, default_map, open_ports_map):
    """(explicit, factored, map) where map[i] is the factored index of explicit state i."""
    world = _world(request.param, default_map, open_ports_map)
    ex, fa = ProductMDP(world), FactoredProductMDP(world)
    m = np.array([GOAL, FAIL] + [fa.index[st] for st in ex.states[2:]])
    return ex, fa, m


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_every_explicit_state_is_a_distinct_factored_state(pair):
    ex, fa, m = pair
    assert len(np.unique(m)) == ex.n and m.max() < fa.n


def test_states_round_trip(pair):
    ex, fa, m = pair
    assert all(fa.states[m[i]] == ex.states[i] for i in range(2, ex.n, 97))


def test_initial_state(pair):
    ex, fa, m = pair
    assert m[ex.s0] == fa.s0


@pytest.mark.parametrize("a", range(5))
def test_matvec_matches_explicit(pair, rng, a):
    ex, fa, m = pair
    v = rng.random(fa.n)
    np.testing.assert_allclose((fa.P[a] @ v)[m], ex.P[a] @ v[m], atol=1e-12)


@pytest.mark.parametrize("a", range(5))
def test_transpose_matvec_matches_explicit(pair, rng, a):
    ex, fa, m = pair
    u_ex = rng.random(ex.n)
    u = np.zeros(fa.n)
    u[m] = u_ex
    out = fa.P[a].T @ u
    np.testing.assert_allclose(out[m], ex.P[a].T @ u_ex, atol=1e-12)


@pytest.mark.parametrize("a", range(5))
def test_transpose_reaches_only_explicit_states(pair, rng, a):
    """The explicit product is closed under successors, so mass from it stays on it."""
    ex, fa, m = pair
    u = np.zeros(fa.n)
    u[m] = rng.random(ex.n)
    off = np.ones(fa.n, dtype=bool)
    off[m] = False
    assert not (fa.P[a].T @ u)[off].any()


def test_avail_matches(pair):
    ex, fa, m = pair
    np.testing.assert_array_equal(fa.avail[:, m], ex.avail)


def test_cost_matches(pair):
    ex, fa, m = pair
    np.testing.assert_allclose(fa.C[:, m], ex.C)


@pytest.mark.parametrize("a", range(5))
def test_rows_are_stochastic(pair, a):
    _, fa, _ = pair
    np.testing.assert_allclose(fa.P[a] @ np.ones(fa.n), fa.avail[a].astype(float), atol=1e-12)


def test_captured_grid_states_are_bad_and_lead_to_fail(pair, rng):
    """Grid states where an enemy already sits within capture range never occur as states of the
    explicit product; the factored one treats them as copies of FAIL."""
    _, fa, _ = pair
    bad = ~fa.not_bad_mask()
    bad[FAIL] = False
    if not bad.any():
        pytest.skip("no captured combinations on this map")
    v = rng.random(fa.n)
    for a in range(fa.A):
        np.testing.assert_allclose((fa.P[a] @ v)[bad], v[FAIL])


def test_masks(pair):
    ex, fa, m = pair
    np.testing.assert_array_equal(fa.goal_mask()[m], ex.goal_mask())
    np.testing.assert_array_equal(fa.not_bad_mask()[m], ex.not_bad_mask())


def test_successors_match(pair):
    ex, fa, _ = pair
    st = ex.states[ex.s0]
    assert fa.successors(st, "E") == ex.successors(st, "E")


@pytest.fixture(scope="module")
def solved_pair(pair):
    ex, fa, m = pair
    at_ex = solvers.almost_sure_attractor(ex, ex.goal_mask())
    at_fa = solvers.almost_sure_attractor_reference(fa, fa.goal_mask())
    return ex, fa, m, at_ex, at_fa


def test_same_attractor_on_explicit_states(solved_pair):
    _, _, m, at_ex, at_fa = solved_pair
    np.testing.assert_array_equal(at_fa.attr[m], at_ex.attr)


def test_same_ranks_on_explicit_states(solved_pair):
    _, _, m, at_ex, at_fa = solved_pair
    np.testing.assert_array_equal(at_fa.rank[m], at_ex.rank)


def test_same_pr_max_at_start(solved_pair):
    ex, fa, _, at_ex, at_fa = solved_pair
    assert solvers.maxsat(fa, at_fa.attr).pr_max[fa.s0] == pytest.approx(
        solvers.maxsat(ex, at_ex.attr).pr_max[ex.s0], abs=1e-9)


def test_same_min_fuel_at_start(solved_pair):
    ex, fa, _, at_ex, at_fa = solved_pair
    if not at_ex.attr[ex.s0]:
        pytest.skip("start outside Attr(F)")
    v_ex, _ = solvers.min_fuel_policy(ex, at_ex.safe, ex.goal_mask())
    v_fa, _ = solvers.min_fuel_policy(fa, at_fa.safe, fa.goal_mask())
    assert v_fa[fa.s0] == pytest.approx(v_ex[ex.s0], abs=1e-6)


def test_stores_less_than_explicit_when_enemies_move(pair):
    """The point of the factoring: stored entries grow with ship transitions, not with product
    ones. (With stationary enemies there is nothing to save: the ship part is then a superset of
    the explicit product, which capture prunes.)"""
    ex, fa, _ = pair
    if all(len(c) == 1 for c in fa.enemy_cells):
        pytest.skip("stationary enemies")
    stored = sum(T.nnz for T in fa.ship_P)
    assert stored < sum(P.nnz for P in ex.P)


# ------------------------------------------- task 3: incremental Attr(F) on the factored product
def _targets(fa, rng, kind):
    grid = rng.choice(np.arange(2, fa.n), size=min(200, fa.n - 2), replace=False)
    return {"grid": grid, "with_goal": np.r_[GOAL, grid], "with_fail": np.r_[FAIL, grid],
            "goal": np.array([GOAL]), "fail": np.array([FAIL])}[kind]


@pytest.mark.parametrize("kind", ["grid", "with_goal", "with_fail", "goal", "fail"])
@pytest.mark.parametrize("a", range(5))
def test_predecessors_match_matvec(pair, rng, a, kind):
    _, fa, _ = pair
    t = _targets(fa, rng, kind)
    ind = np.zeros(fa.n)
    ind[t] = 1.0
    expected = np.flatnonzero(fa.P[a] @ ind > 0)  # (P ind)[s] = P(targets | s, a)
    np.testing.assert_array_equal(np.unique(fa.predecessors(a, t)), expected)


def test_incremental_attractor_on_factored_matches_reference(solved_pair):
    _, fa, _, _, at_ref = solved_pair
    at = solvers.almost_sure_attractor(fa, fa.goal_mask())
    for field in ("attr", "rank", "safe"):
        np.testing.assert_array_equal(getattr(at, field), getattr(at_ref, field), err_msg=field)


def test_incremental_attractor_on_factored_matches_explicit(solved_pair):
    _, fa, m, at_ex, _ = solved_pair
    at = solvers.almost_sure_attractor(fa, fa.goal_mask())
    np.testing.assert_array_equal(at.attr[m], at_ex.attr)
    np.testing.assert_array_equal(at.rank[m], at_ex.rank)


# ------------------------------------- union over home candidates (map generator)
PROTO = """# # # # # # #
# . . E . . #
# . # # # . F
a . . . . . #
# . # # # . #
# A # # # # #
patrol 0: 1,3 1,4
"""
CANDIDATES = [(0, 1), (0, 3), (0, 5), (5, 5)]  # (0, 3) starts within capture range;
# the patrol can reach (1, 4), next to (0, 5), so a ship docked there is not safe


@pytest.fixture(scope="module")
def union():
    w = World(Config(PROTO, homes=CANDIDATES, dead_end_ports=False, max_fuel=30,
                     patrols=map_patrols(PROTO)))
    fa = FactoredProductMDP(w, all_starts=True)
    return fa, solvers.almost_sure_attractor(fa, fa.goal_mask())


def _exact(h):
    fa = FactoredProductMDP(World(Config(PROTO, homes=[h], max_fuel=30, patrols=map_patrols(PROTO))))
    return fa, solvers.almost_sure_attractor(fa, fa.goal_mask())


def test_union_has_a_start_for_every_uncaptured_candidate(union):
    fa, _ = union
    assert set(fa.starts) == {(0, 1), (0, 5), (5, 5)}


@pytest.mark.parametrize("h", [(0, 1), (0, 5), (5, 5)])
def test_union_start_is_the_candidates_initial_state(union, h):
    fa, _ = union
    assert fa.states[fa.starts[h]] == (h, 30, (0,), ((1, 3),))


@pytest.mark.parametrize("h", [(0, 1), (0, 5), (5, 5)])
def test_union_attractor_contains_every_winning_start(union, h):
    """Soundness of the pruning solve: Attr(F_h) at s0_h implies the union's Attr at s0_h."""
    fa_u, at_u = union
    fa, at = _exact(h)
    assert not at.attr[fa.s0] or at_u.attr[fa_u.starts[h]]


def test_some_candidate_wins_and_some_loses():
    """Guards against a vacuous soundness test on this map."""
    wins = {h: bool(at.attr[fa.s0]) for h in [(0, 1), (0, 5), (5, 5)] for fa, at in [_exact(h)]}
    assert any(wins.values()) and not all(wins.values())


@pytest.mark.parametrize("a", range(5))
def test_union_rows_are_stochastic(union, a):
    fa, _ = union
    np.testing.assert_allclose(fa.P[a] @ np.ones(fa.n), fa.avail[a].astype(float), atol=1e-12)


@pytest.mark.parametrize("a", range(5))
def test_union_predecessors_of_goal_match_matvec(union, a):
    fa, _ = union
    ind = np.zeros(fa.n)
    ind[GOAL] = 1.0
    np.testing.assert_array_equal(np.unique(fa.predecessors(a, [GOAL])), np.flatnonzero(fa.P[a] @ ind > 0))
