from collections import Counter
from collections.abc import Iterable
from copy import copy

import numpy as np
import pulp

from .base import LocateSolver


def _flatten(value) -> list:
    """List the variables in a variable, or a (nested) list, array or dict."""
    if isinstance(value, pulp.LpVariable):
        return [value]
    if isinstance(value, dict):
        value = value.values()
    elif isinstance(value, np.ndarray):
        value = value.flat if value.dtype == object else ()
    elif not isinstance(value, list | tuple):
        return []
    return [var for part in value for var in _flatten(part)]


def _swap(value, copies: dict):
    """Replace each variable in a (nested) list, array or dict with its copy."""
    if isinstance(value, pulp.LpVariable):
        return copies[id(value)]
    if isinstance(value, dict):
        return {key: _swap(part, copies) for key, part in value.items()}
    if isinstance(value, np.ndarray):
        swapped = np.empty_like(value)
        swapped.flat = [_swap(part, copies) for part in value.flat]
        return swapped
    return [_swap(part, copies) for part in value]


def _rewrite(expression, copies: dict) -> pulp.LpAffineExpression:
    """Copy an expression, writing it in the copies of its variables."""
    return pulp.LpAffineExpression(
        [(copies.get(id(var), var), coef) for var, coef in expression.items()],
        constant=expression.constant,
    )


def _is_same(constraint, other, copies: dict) -> bool:
    """Check whether a constraint would match another one, once rewritten."""
    return (
        constraint.sense == other.sense
        and constraint.constant == other.constant
        and len(constraint) == len(other)
        and all(
            other.get(copies.get(id(var), var), None) == coef
            for var, coef in constraint.items()
        )
    )


class ScenarioManager(LocateSolver):
    """
    Choose one set of facilities for several scenarios.

    Each scenario is a model that is built (but not solved), such as a
    ``PMedian`` or an ``MCLP``. The scenarios can have different clients,
    demand, costs, capacities or service radii, but they must all choose from
    the same candidate facilities, in the same order.

    The models are copied into one combined problem, and are never changed. So,
    editing a model later does nothing to the ``ScenarioManager``, and editing
    the combined ``problem`` does nothing to the models. To change a scenario,
    edit its model and create a new ``ScenarioManager``.

    Parameters
    ----------

    models : collections.abc.Iterable
        One model for each scenario. They must all minimize, or all maximize.
    importances : numpy.ndarray (default None)
        How important each scenario is, on any scale. This can be how likely
        it is, but it doesn't have to be. If ``None``, all of the scenarios
        are equally important. A scenario with an importance of zero doesn't
        affect the objective, but its constraints must still be met.
    shared : tuple (default ("location",))
        The kinds of decisions that must be the same in every scenario, from
        the keys of each model's ``decision_vars``. Every other decision can
        be different in each scenario. With ``("location", "allocation")``,
        each client also has the same facility in every scenario, so the
        scenarios must have the same clients.
    name : str (default 'scenarios')
        The name of the problem.

    Attributes
    ----------

    problem : pulp.LpProblem
        The combined problem. Its objective is the average of the scenarios'
        objectives, weighted by their importances.
    models : list
        A copy of each scenario's model, written in the variables of the
        combined problem. Once it is solved, these have the results of each
        scenario, such as ``scenarios.models[0].cli2fac``.
    fac_vars : list
        The location decision variables, shared by every scenario.
    importances : numpy.ndarray
        The importance of each scenario, scaled to add up to one.
    scenario_objectives : list
        The objective of each scenario, as an expression in the model's
        variables. These can be used to write other objectives.

    Notes
    -----

    Variables and constraints that belong to one scenario are named with the
    scenario as a suffix, like ``capacity_3_s0``. Any ``pulp.LpVariable`` that
    you add to a model yourself is not copied. So, if you add the same one to
    several models, it is shared between them.

    Examples
    --------

    Choose two facilities that minimize the average cost in two scenarios of
    demand, where the second is three times as important as the first:

    >>> models = [
    ...     PMedian.from_cost_matrix(cost, weights, p_facilities=2)
    ...     for weights in (weights_today, weights_later)
    ... ]
    >>> scenarios = ScenarioManager(models, importances=[1, 3])
    >>> scenarios.solve(pulp.PULP_CBC_CMD(msg=False))

    To minimize the worst cost instead, replace the objective before solving:

    >>> worst = pulp.LpVariable("worst")
    >>> scenarios.problem.setObjective(worst)
    >>> for s, objective in enumerate(scenarios.scenario_objectives):
    ...     scenarios.add_constraint(objective <= worst, f"worst_{s}")

    For models that maximize, such as ``MCLP``, the worst scenario is the one
    with the smallest objective, so use ``objective >= worst``.

    Only the worst scenario affects this objective, so the allocations in the
    other scenarios may not be the best ones for the chosen facilities.

    """

    def __init__(
        self,
        models: Iterable,
        importances: np.ndarray = None,
        shared: tuple = ("location",),
        name: str = "scenarios",
    ):
        models = list(models)
        self._validate(models)
        self.importances = self._scale(importances, len(models))
        shared_vars = self._share(models, shared)

        problem = pulp.LpProblem(name, models[0].problem.sense)
        super().__init__(name, problem)
        rules = problem.constraints
        self.models = []
        self.scenario_objectives = []
        for s, model in enumerate(models):
            decisions = {
                attribute: value
                for attribute, value in vars(model).items()
                if _flatten(value)
            }
            copies = dict(shared_vars[s])
            own = set()  # the variables that only this scenario has
            for var in _flatten(decisions):
                if id(var) not in copies:
                    copies[id(var)] = pulp.LpVariable(
                        f"{var.name}_s{s}", var.lowBound, var.upBound, var.cat
                    )
                    own.add(id(var))

            for constraint_name, constraint in model.problem.constraints.items():
                if any(id(var) in own for var in constraint):
                    constraint_name = f"{constraint_name}_s{s}"
                elif constraint_name in rules:
                    # a rule about the shared decisions is only needed once
                    if _is_same(constraint, rules[constraint_name], copies):
                        continue
                    constraint_name = f"{constraint_name}_s{s}"
                problem += (
                    pulp.LpConstraint(
                        _rewrite(constraint, copies), sense=constraint.sense
                    ),
                    constraint_name,
                )
            self.scenario_objectives.append(_rewrite(model.problem.objective, copies))

            scenario = copy(model)
            scenario.problem = problem
            for attribute, value in decisions.items():
                setattr(scenario, attribute, _swap(value, copies))
            self.models.append(scenario)

        for kind in shared:
            attribute = models[0].decision_vars[kind]
            setattr(self, attribute, getattr(self.models[0], attribute))
        problem.setObjective(
            pulp.lpSum(
                importance * objective
                for importance, objective in zip(
                    self.importances, self.scenario_objectives, strict=True
                )
            )
        )
        names = Counter(var.name for var in problem.variables())
        repeated = [name for name, count in names.items() if count > 1]
        if repeated:
            raise ValueError(
                f"Different variables have the same name: {repeated}. Use one "
                "variable to share it between the scenarios, or give each a name."
            )

    @staticmethod
    def _validate(models: list) -> None:
        """Check that the models can be combined."""
        if not models:
            raise ValueError("At least one model is needed.")
        for model in models:
            if not isinstance(getattr(model, "problem", None), pulp.LpProblem):
                raise ValueError(
                    f"A {type(model).__name__} can't be used as a scenario, since "
                    "its problem is not built until it is solved."
                )
        if len({id(model) for model in models}) < len(models):
            raise ValueError("Each scenario needs its own model.")
        if len({model.problem.sense for model in models}) > 1:
            raise ValueError("The models must all minimize, or all maximize.")

    @staticmethod
    def _scale(importances: np.ndarray, n_models: int) -> np.ndarray:
        """Scale the importances so that they add up to one."""
        if importances is None:
            importances = np.ones(n_models)
        importances = np.asarray(importances, dtype=float)
        if importances.shape != (n_models,):
            raise ValueError(
                f"Expected an importance for each of the {n_models} scenarios."
            )
        if (importances < 0).any() or importances.sum() == 0:
            raise ValueError("The importances can't be negative, or all be zero.")
        return importances / importances.sum()

    @staticmethod
    def _share(models: list, shared: tuple) -> list:
        """Make one copy of each shared variable, and match it to every model."""
        copies = [{} for _ in models]
        for kind in shared:
            matches = []
            for model in models:
                attribute = model.decision_vars.get(kind, "")
                if not hasattr(model, attribute):
                    raise ValueError(
                        f"This {type(model).__name__} has no {kind!r} variables."
                    )
                matches.append(_flatten(getattr(model, attribute)))
                if [v.name for v in matches[-1]] != [v.name for v in matches[0]]:
                    raise ValueError(
                        f"The {kind!r} variables must be the same in every scenario."
                    )
            for versions in zip(*matches, strict=True):
                # the bounds differ if a facility is predefined in one scenario
                lows = [v.lowBound for v in versions if v.lowBound is not None]
                highs = [v.upBound for v in versions if v.upBound is not None]
                var = pulp.LpVariable(
                    versions[0].name,
                    max(lows, default=None),
                    min(highs, default=None),
                    versions[0].cat,
                )
                for s, version in enumerate(versions):
                    copies[s][id(version)] = var
        return copies

    def solve(
        self,
        solver: pulp.LpSolver,
        results: bool = True,
        raise_on_failure: bool = True,
    ):
        """
        Solve the combined problem.

        Parameters
        ----------

        solver : pulp.LpSolver
            A solver supported by ``pulp``.
        results : bool (default True)
            If ``True``, set ``fac2cli`` and ``cli2fac`` on the model of each
            scenario, for models that have clients.
        raise_on_failure : bool (default True)
            If ``True``, raise ``NotSolvedError`` when the solve doesn't end
            with an optimal solution. If ``False``, return the model anyway,
            without results, and with its outcome in ``.status``.

        Returns
        -------

        spopt.locate.scenarios.ScenarioManager

        """
        self.problem.solve(solver)
        if not self.check_status(raise_on_failure):
            return self
        if results:
            for model in self.models:
                if hasattr(model, "facility_client_array"):
                    model.facility_client_array()
                    model.client_facility_array()
        return self
