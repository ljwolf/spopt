from itertools import combinations

import numpy
import pulp
import pytest

from spopt.locate import LSCP, MCLP, PCenter, PDispersion, PMedian, ScenarioManager

SOLVER = pulp.PULP_CBC_CMD(msg=False)
N_SITES = 7
PLANS = [list(plan) for plan in combinations(range(N_SITES), 2)]


@pytest.fixture
def scenarios():
    """Three scenarios with different clients, but the same candidate sites."""
    rng = numpy.random.default_rng(1234)
    sites = rng.random((N_SITES, 2))
    scenarios = []
    for n_clients in (8, 11, 14):
        offsets = rng.random((n_clients, 2))[:, None] - sites[None]
        cost = numpy.sqrt((offsets**2).sum(axis=2))
        scenarios.append((cost, rng.integers(1, 100, n_clients).astype(float)))
    return scenarios


def open_sites(model):
    return [j for j, var in enumerate(model.fac_vars) if var.value() > 0.5]


def median_cost(cost, weights, plan):
    return weights @ cost[:, plan].min(axis=1)


def center_cost(cost, _, plan):
    return cost[:, plan].min(axis=1).max()


def coverage(cost, weights, plan):
    return weights[cost[:, plan].min(axis=1) <= 0.3].sum()


def p_medians(scenarios, **kwargs):
    return [
        PMedian.from_cost_matrix(c, w, p_facilities=2, **kwargs) for c, w in scenarios
    ]


def p_centers(scenarios):
    return [PCenter.from_cost_matrix(c, p_facilities=2) for c, _ in scenarios]


def mclps(scenarios):
    return [
        MCLP.from_cost_matrix(c, w, service_radius=0.3, p_facilities=2)
        for c, w in scenarios
    ]


MODELS = [
    (p_medians, median_cost, min),
    (p_centers, center_cost, min),
    (mclps, coverage, max),
]


@pytest.mark.parametrize("build, measure, best", MODELS)
def test_finds_the_best_plan_on_average(scenarios, build, measure, best):
    importances = numpy.array([5, 3, 2])

    def average(plan):
        return importances @ [measure(c, w, plan) for c, w in scenarios] / 10

    manager = ScenarioManager(build(scenarios), importances).solve(SOLVER)
    sites = open_sites(manager)
    assert average(sites) == pytest.approx(best(map(average, PLANS)))
    assert manager.problem.objective.value() == pytest.approx(average(sites))
    for (c, w), objective in zip(scenarios, manager.scenario_objectives, strict=True):
        assert objective.value() == pytest.approx(measure(c, w, sites))


@pytest.mark.parametrize("build, measure, best", MODELS)
def test_finds_the_best_plan_in_the_worst_scenario(scenarios, build, measure, best):
    worst_of = max if best is min else min

    def worst_case(plan):
        return worst_of(measure(c, w, plan) for c, w in scenarios)

    manager = ScenarioManager(build(scenarios))
    worst = pulp.LpVariable("worst")
    manager.problem.setObjective(worst)
    for s, objective in enumerate(manager.scenario_objectives):
        rule = objective <= worst if best is min else objective >= worst
        manager.add_constraint(rule, f"worst_{s}")
    manager.solve(SOLVER)
    assert worst.value() == pytest.approx(best(map(worst_case, PLANS)))


def test_lscp_covers_every_scenario(scenarios):
    # the smallest radius that lets every client be covered
    radius = max(c.min(axis=1).max() for c, _ in scenarios)

    def covers(plan):
        return all((c[:, plan].min(axis=1) <= radius).all() for c, _ in scenarios)

    fewest = next(
        k
        for k in range(1, N_SITES + 1)
        if any(covers(list(plan)) for plan in combinations(range(N_SITES), k))
    )
    models = [LSCP.from_cost_matrix(c, radius) for c, _ in scenarios]
    sites = open_sites(ScenarioManager(models).solve(SOLVER))
    assert len(sites) == fewest
    assert covers(sites)


def test_capacities_are_met_in_every_scenario(scenarios):
    capacity = max(w.sum() for _, w in scenarios) / 1.8
    models = p_medians(
        scenarios,
        facility_capacities=numpy.full(N_SITES, capacity),
        split_demand=True,
    )
    manager = ScenarioManager(models)
    names = manager.problem.constraints
    assert "p_facilities" in names
    assert all(f"capacity_0_s{s}" in names for s in range(3))
    manager.solve(SOLVER)
    for (_, w), model in zip(scenarios, manager.models, strict=True):
        shares = numpy.array([[z.value() for z in row] for row in model.cli_assgn_vars])
        assert (w @ shares <= capacity + 1e-4).all()


def test_allocations_follow_the_costs_unless_they_are_shared(scenarios):
    (cost, weights), *_ = scenarios
    costs = [cost, cost[::-1]]
    separate = ScenarioManager(
        [PMedian.from_cost_matrix(c, weights, p_facilities=2) for c in costs]
    ).solve(SOLVER)
    sites = open_sites(separate)
    for c, model in zip(costs, separate.models, strict=True):
        closest = [[sites[j]] for j in c[:, sites].argmin(axis=1)]
        assert model.cli2fac == closest

    shared = ScenarioManager(
        [PMedian.from_cost_matrix(c, weights, p_facilities=2) for c in costs],
        shared=("location", "allocation"),
    ).solve(SOLVER)
    assert shared.models[0].cli2fac == shared.models[1].cli2fac
    average = numpy.mean(costs, axis=0)
    assert shared.problem.objective.value() == pytest.approx(
        min(median_cost(average, weights, plan) for plan in PLANS)
    )


def test_sharing_allocations_is_smaller_when_only_demand_changes(scenarios):
    (cost, weights), *_ = scenarios
    demands = [weights, weights[::-1]]

    def manage(**kwargs):
        models = [PMedian.from_cost_matrix(cost, w, p_facilities=2) for w in demands]
        return ScenarioManager(models, **kwargs).solve(SOLVER)

    separate, shared = manage(), manage(shared=("location", "allocation"))
    assert shared.problem.numVariables() == N_SITES * (len(weights) + 1)
    assert shared.problem.numVariables() < separate.problem.numVariables()
    assert shared.problem.objective.value() == pytest.approx(
        separate.problem.objective.value()
    )


def test_your_own_variables_are_not_copied(scenarios):
    models = p_medians(scenarios)
    extra = pulp.LpVariable("extra", lowBound=0)
    for model in models:
        model.add_constraint(extra <= 3, "extra_limit")
    models[1].add_constraint(extra >= 2 * pulp.lpSum(models[1].fac_vars[:6]), "pay")
    manager = ScenarioManager(models)
    assert sum(var is extra for var in manager.problem.variables()) == 1
    assert "extra_limit" in manager.problem.constraints
    assert "extra_limit_s1" not in manager.problem.constraints
    manager.solve(SOLVER)
    assert 6 in open_sites(manager)
    assert extra.value() == pytest.approx(2)

    for model in models[:2]:
        model.add_constraint(pulp.LpVariable("late") >= 1, "late")
    with pytest.raises(ValueError, match="same name: \\['late'\\]"):
        ScenarioManager(models)


def test_a_rule_or_fixed_site_in_one_scenario_holds_for_all(scenarios):
    c, w = scenarios[1]
    models = p_medians(scenarios)
    models[1] = PMedian.from_cost_matrix(
        c, w, p_facilities=2, predefined_facilities_arr=numpy.eye(N_SITES)[3]
    )
    models[2].add_constraint(models[2].fac_vars[5] == 1, "open_5")
    assert open_sites(ScenarioManager(models).solve(SOLVER)) == [3, 5]


def test_models_are_never_changed(scenarios):
    models = p_medians(scenarios)
    before = [model.problem.to_dict() for model in models]
    manager = ScenarioManager(models)
    manager.add_constraint(manager.fac_vars[0] == 1, "open_0")
    manager.models[1].cli_assgn_vars[0, 0].upBound = 0
    manager.solve(SOLVER)
    assert [model.problem.to_dict() for model in models] == before
    assert not hasattr(models[0], "cli2fac")
    for (c, w), model in zip(scenarios, models, strict=True):
        model.solve(SOLVER)
        assert model.problem.objective.value() == pytest.approx(
            min(median_cost(c, w, plan) for plan in PLANS)
        )


def test_editing_a_model_only_affects_later_managers(scenarios):
    models = p_medians(scenarios)
    first = ScenarioManager(models).solve(SOLVER)
    value = first.problem.objective.value()
    closed = open_sites(first)[0]
    models[1].add_constraint(models[1].fac_vars[closed] == 0, "closed")
    second = ScenarioManager(models).solve(SOLVER)
    assert second.problem.objective.value() == pytest.approx(
        min(
            numpy.mean([median_cost(c, w, plan) for c, w in scenarios])
            for plan in PLANS
            if closed not in plan
        )
    )
    assert first.solve(SOLVER).problem.objective.value() == pytest.approx(value)


def test_the_same_models_can_be_shared_differently(scenarios):
    (cost, weights), *_ = scenarios
    costs = [cost, cost[::-1]]
    models = [PMedian.from_cost_matrix(c, weights, p_facilities=2) for c in costs]
    ScenarioManager(models, shared=("location", "allocation")).solve(SOLVER)
    separate = ScenarioManager(models).solve(SOLVER)
    assert separate.problem.objective.value() == pytest.approx(
        min(numpy.mean([median_cost(c, weights, p) for c in costs]) for p in PLANS)
    )


@pytest.mark.parametrize("importances", [[1, 2], [1, -1, 1], [0, 0, 0]])
def test_importances_are_checked(scenarios, importances):
    with pytest.raises(ValueError, match="importance"):
        ScenarioManager(p_medians(scenarios), importances)


def test_models_are_checked(scenarios):
    models = p_medians(scenarios)
    with pytest.raises(ValueError, match="At least one"):
        ScenarioManager([])
    with pytest.raises(ValueError, match="its own model"):
        ScenarioManager([models[0], models[0]])
    with pytest.raises(ValueError, match="minimize, or all maximize"):
        ScenarioManager([models[0], mclps(scenarios)[1]])
    with pytest.raises(ValueError, match="'location' variables must be the same"):
        ScenarioManager(
            [models[0], PMedian.from_cost_matrix(numpy.ones((4, 3)), numpy.ones(4), 2)]
        )
    with pytest.raises(ValueError, match="'allocation' variables must be the same"):
        ScenarioManager(models, shared=("location", "allocation"))
    with pytest.raises(ValueError, match="MCLP has no 'allocation' variables"):
        ScenarioManager(mclps(scenarios), shared=("location", "allocation"))


def test_a_model_without_clients_has_no_client_results(scenarios):
    distances = [numpy.abs(c[:N_SITES] - c[:N_SITES].T) for c, _ in scenarios]
    models = [PDispersion.from_cost_matrix(d, p_facilities=2) for d in distances]
    manager = ScenarioManager(models).solve(SOLVER)
    assert len(open_sites(manager)) == 2
    assert not hasattr(manager.models[0], "cli2fac")
