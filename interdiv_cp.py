#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""ATTENTION: this is currently a pure overlay on top of round_robin_cp.py, so almost all
replicated code (unmaintainable).  TODO: merge the two files to support both flavors of
bracket generation (through command line args)!!!
"""

from math import sqrt
from os import environ
import sys

from ortools.sat.python import cp_model

from common import (MeanLinRef, TeamDiv, Bracket, validate_bracket, print_bracket_csv,
                    snake, mod_snake, sym_snake, alternate)

#################
# constants/env #
#################

DFLT_PREC_MULT = 10  # appears to work well

DEBUG       = int(environ.get('CP_DEBUG') or 0)
MAX_TIME    = int(environ.get('CP_MAX_TIME') or 0)
PREC_MULT   = int(environ.get('CP_PREC_MULT') or DFLT_PREC_MULT)
SKIP_CONSTR = environ.get('CP_SKIP_CONSTR')

#################
# build_bracket #
#################

DIV_ASSIGN = {
    'snake'    : snake,
    'mod_snake': mod_snake,
    'sym_snake': sym_snake,
    'alternate': alternate
}

def build_bracket(nteams: int, nrounds: int, div_scheme: str = 'snake', xd_max: int = 0) \
        -> tuple[Bracket, TeamDiv]:
    """Attempt to build a bracket with the specified configuration.  Bracket output format
    is a list (rounds) of lists (tables) of 2-tuple (teams).  Returns `None` if solver is
    unable to come up with a solution given the specified parameters and/or bounds.

    If the number of teams is odd, then a "ghost" team is created to pair with the bye
    team for each round.

    NOTE: this function currently only works for nrounds < nteams (see constraint #3)

    Constraints:

    1. Each table seats exactly 2 teams (including the ghost, if exists) in every round

    2. Each team (including the ghost) sits at exactly one table in every round

    3. Pairs of teams may not sit at the same table in more than one round (including the
       ghost)

    3a. Each team can only play `xd_max` cross-division games, at most (not including
        ghost pairings)

    4. Ensure that top teams get the byes (if any)

    5. Ensure that more top-half teams face more lower-ranked opponents, and vice versa
       for bottom-half teams [skippable]

    6. Ensure that strength of schedule monotonically decreases as we walk down the seed
       ladder [skippable]

    7. Optimize for measured linearity (in addition to minimum MSE of aggregate opponent
       stength relative to an ideal linear reference) [skippable]
    """
    assert nteams > nrounds
    div_assign = DIV_ASSIGN[div_scheme]

    nopps   = nteams - 1
    ntables = nopps // 2 + 1
    nghosts = ntables * 2 - nteams
    tteams  = nteams + nghosts
    assert nghosts <= 1
    assert tteams & 0x01 == 0

    teams     = range(nteams)
    rounds    = range(nrounds)
    tables    = range(ntables)
    all_teams = range(tteams)  # includes ghosts
    ghosts    = all_teams[nteams:]
    assert len(ghosts) == nghosts

    model = cp_model.CpModel()
    skip_constr = SKIP_CONSTR.split(',') if SKIP_CONSTR else []
    if skip_constr:
        print(f"Skipping constraints: {skip_constr}", file=sys.stderr)

    # Constraint #0 - specify domain for (team, round, table)
    seats = {}
    for t in all_teams:
        for r in rounds:
            for b in tables:
                seats[(t, r, b)] = model.new_bool_var(f'seat_t{t}_r{r}_b{b}')

    # Build cross-div relationship between teams (with ghosts excluded)
    team_div = {t-1: div for t, (div, _) in div_assign(nteams).items()}
    x_div = {t1: {t2: int(team_div[t2] != team_div[t1]) for t2 in teams} for t1 in teams}
    if ghosts:
        assert len(ghosts) == 1
        g = ghosts[0]
        assert g not in x_div
        x_div[g] = {t: 0 for t in teams}
        for t in all_teams:
            assert g not in x_div[t]
            x_div[t][g] = 0

    # Build variables and maps related to meetings
    mtgs_map = {t1: {t2: None for t2 in all_teams} for t1 in all_teams}
    xd_mtgs_map = {t1: {t2: None for t2 in all_teams} for t1 in all_teams}
    for t1 in all_teams[:-1]:
        for t2 in all_teams[t1 + 1:]:
            assert t2 > t1
            assert mtgs_map[t1][t2] is None
            mtgs = []
            xd_mtgs = []
            for r in rounds:
                for b in tables:
                    mtg = model.new_bool_var(f'mtg_t{t1}_t{t2}_r{r}_b{b}')
                    model.add_multiplication_equality(mtg, [seats[(t1, r, b)], seats[(t2, r, b)]])
                    mtgs.append(mtg)
                    xd_mtg = model.new_bool_var(f'xd_mtg_t{t1}_t{t2}_r{r}_b{b}')
                    model.add_multiplication_equality(xd_mtg, [seats[(t1, r, b)], seats[(t2, r, b)],
                                                               x_div[t1][t2]])
                    xd_mtgs.append(xd_mtg)
            mtgs_map[t1][t2] = sum(mtgs)
            xd_mtgs_map[t1][t2] = sum(xd_mtgs)

    # Validate and create inverse mappings
    for t1 in all_teams:
        assert mtgs_map[t1][t1] is None
        for t2 in all_teams[:t1]:
            assert t2 < t1
            assert mtgs_map[t1][t2] is None
            assert mtgs_map[t2][t1].num_exprs == nrounds * ntables
            mtgs_map[t1][t2] = mtgs_map[t2][t1]
            xd_mtgs_map[t1][t2] = xd_mtgs_map[t2][t1]

    # Build map representing strength of schedule for each team
    sched_strgth = {t: None for t in all_teams}
    for t1 in all_teams:
        assert sched_strgth[t1] is None
        opp_strgth = []
        for t2 in all_teams:
            if t2 == t1:
                continue
            # NOTE: we have to add 1 here to avoid a type error (the backend is too clever
            # in presumptively creating constant linear expressions for zeros, which are
            # then incompatible with the sum() operation)--IMPORTANT: the offset used in
            # constructing `lin_ref` (below) must accord with this number!!!
            opp_strgth.append(mtgs_map[t1][t2] * (t2 + 1))
        sched_strgth[t1] = sum(opp_strgth)

    # Constraint #1 - for every round, each table seats 2 teams
    for r in rounds:
        for b in tables:
            model.add(sum(seats[(t, r, b)] for t in all_teams) == 2)

    # Constraint #2 - every team sits at one table per round
    for t in all_teams:
        for r in rounds:
            model.add(sum(seats[(t, r, b)] for b in tables) == 1)

    # Constraint #3 - every pair of teams meets no more than once across all rounds
    for t1 in all_teams[:-1]:
        for t2 in all_teams[t1 + 1:]:
            assert t2 > t1
            model.add(mtgs_map[t1][t2] < 2)

    # Constraint #3b - set max number of inter-div matches for any one team (ghosts/byes
    # not counted)
    for t1 in teams:
        model.add(sum(xd_mtgs_map[t1][t2] for t2 in teams if t2 != t1) < xd_max + 1)

    # Constraint #4 - if there are byes, ensure that the top seeds get them
    if ghosts:
        assert len(ghosts) == 1
        g = ghosts[0]
        for t in teams[:nrounds]:
            model.add(mtgs_map[t][g] == 1)

    # Constraint #5 - for top-half teams, ensure that at least half of opponents are lower
    # in rank; and vice versa for bottom-half teams
    if '5' not in skip_constr:
        halfway = tteams // 2
        for t1 in all_teams[:halfway]:
            lo_teams = all_teams[t1 + 1:]
            hi_teams = all_teams[:t1]
            lo_seeds = sum(mtgs_map[t1][t2] for t2 in lo_teams)
            hi_seeds = sum(mtgs_map[t1][t2] for t2 in hi_teams)
            model.add(lo_seeds >= hi_seeds)

        for t1 in all_teams[halfway:]:
            lo_teams = all_teams[t1 + 1:]
            hi_teams = all_teams[:t1]
            lo_seeds = sum(mtgs_map[t1][t2] for t2 in lo_teams)
            hi_seeds = sum(mtgs_map[t1][t2] for t2 in hi_teams)
            model.add(hi_seeds >= lo_seeds)

    # Constraint #6 - ensure that the average opponent seed level (across all rounds) goes
    # up (strictly) monotonically as we walk down the seed ladder
    if '6' not in skip_constr:
        for t in all_teams[:-1]:
            model.add(sched_strgth[t] > sched_strgth[t + 1])

    # Constraint #7 - optimize for measured linearity (in addition to minimum MSE of
    # aggregate opponent stength relative to an ideal linear reference)

    # Error (and hence RMSE) calculations need higher resolution than accorded by integer
    # math, so we use a multiplier to get the precision we need
    mult = PREC_MULT

    lin_ref  = MeanLinRef(tteams, nrounds, offset=1)
    ref_data = lin_ref.y_vals(range(tteams))
    ref_max  = round(ref_data[0] * nrounds)
    errs     = []
    err_sqs  = []
    ref_vals = []

    if '7' not in skip_constr:
        # create "target" linear reference between actual endpoints
        tgt_first   = sched_strgth[0]
        tgt_last    = sched_strgth[tteams - 1]
        tgt_slope   = model.new_int_var(-ref_max, 0, f'tgt_slope')
        # note: we are *not* dividing by `tteams - 1`, so representation of slope will be
        # high by a multiplicative factor of `slope_mult`
        model.add(tgt_slope == tgt_last - tgt_first)
        slope_mult  = tteams - 1
        tgt_intcpt  = tgt_first * slope_mult          # normalize to slope
        tgt_errs    = []
        tgt_err_sqs = []
        tgt_vals    = []

    for t in all_teams:
        # convert mean ref_data to ideal value for the sum
        ref_val = round(ref_data[t] * nrounds * mult)
        # compute err^2 against ideal linear reference
        err = model.new_int_var(-ref_max * mult, ref_max * mult, f'err{t}')
        err_sq = model.new_int_var(0, (ref_max * mult) ** 2, f'err_sq{t}')
        model.add(err == sched_strgth[t] * mult - ref_val)
        model.add_multiplication_equality(err_sq, [err, err])
        errs.append(err)
        err_sqs.append(err_sq)
        ref_vals.append(ref_val)

        if '7' not in skip_constr:
            # compute linear target value for the sum
            tgt_num = model.new_int_var(0, ref_max * slope_mult * mult, f'tgt_num{t}')
            tgt_val = model.new_int_var(0, ref_max * mult, f'tgt_val{t}')
            model.add(tgt_num == tgt_slope * t * mult + tgt_intcpt * mult)
            model.add_division_equality(tgt_val, tgt_num, slope_mult)
            # compute err^2 against linear target reference
            tgt_err = model.new_int_var(-ref_max * mult, ref_max * mult, f'tgt_err{t}')
            tgt_err_sq = model.new_int_var(0, (ref_max * mult) ** 2, f'tgt_err_sq{t}')
            model.add(tgt_err == sched_strgth[t] * mult - tgt_val)
            model.add_multiplication_equality(tgt_err_sq, [tgt_err, tgt_err])
            tgt_errs.append(tgt_err)
            tgt_err_sqs.append(tgt_err_sq)
            tgt_vals.append(tgt_val)

    if '7' not in skip_constr:
        model.minimize(sum(err_sqs + tgt_err_sqs))
    else:
        model.minimize(sum(err_sqs))

    validation = model.validate()
    if validation:
        print(f"Validation Error: {validation}", file=sys.stderr)

    solver = cp_model.CpSolver()
    if DEBUG:
        solver.parameters.log_search_progress = True
        if DEBUG > 1:
            solver.parameters.log_subsolver_statistics = True
    if MAX_TIME:
        solver.parameters.max_time_in_seconds = MAX_TIME
    status = solver.solve(model)
    print(f"Status: {status} ({solver.status_name(status)})", file=sys.stderr)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, None

    obj_val = solver.objective_value

    v = solver.value
    err_sq_sum = 0
    for t in all_teams:
        err_sq_sum += v(err_sqs[t])
        # sched_strgth and ref_vals have multiplers of (mult * nrounds)
        print(f"{v(sched_strgth[t]) * mult:5d} {ref_vals[t]:5d} {v(errs[t]):5d} "
              f"{v(err_sqs[t]):5d}", file=sys.stderr)
    err_sq_norm = err_sq_sum / nrounds ** 2 / mult ** 2
    rmse = sqrt(err_sq_norm / tteams)
    print(f"MSE: {err_sq_norm:.3f}, RMSE: {rmse:.3f}", file=sys.stderr)

    if '7' not in skip_constr:
        err_sq_sum = 0
        for t in all_teams:
            err_sq_sum += v(tgt_err_sqs[t])
            # sched_strgth and ref_vals have multiplers of (mult * nrounds)
            print(f"{v(sched_strgth[t]) * mult:5d} {v(tgt_vals[t]):5d} {v(tgt_errs[t]):5d} "
                  f"{v(tgt_err_sqs[t]):5d}", file=sys.stderr)
        err_sq_norm = err_sq_sum / nrounds ** 2 / mult ** 2
        rmse = sqrt(err_sq_norm / tteams)
        print(f"MSE: {err_sq_norm:.3f}, RMSE: {rmse:.3f}", file=sys.stderr)

    bracket = []
    for r in rounds:
        bracket.append([])
        for b in tables:
            seating = tuple(t + 1 for t in all_teams if solver.value(seats[(t, r, b)]))
            bracket[-1].append(seating)

    team_div_1 = {t+1: div for t, div in team_div.items()}
    if ghosts:
        assert len(ghosts) == 1
        g = ghosts[0]
        team_div_1[g+1] = 0
    if not validate_bracket(bracket, tteams, nrounds, team_div_1):
        raise RuntimeError("Generated bracket fails validation")

    print("\nSolver Stats", file=sys.stderr)
    print(f"- Conflicts: {solver.num_conflicts}", file=sys.stderr)
    print(f"- Branches:  {solver.num_branches}", file=sys.stderr)
    print(f"- Wall time: {solver.wall_time:.2f} secs", file=sys.stderr)
    return bracket, team_div_1

########
# main #
########

from ckautils import parse_argv

def main() -> int:
    """Usage::

      $ python -m interdiv_cp <nteams> <nrounds> [div_scheme=<scheme>] [xd_max=<n>]

    where:
      - `div_scheme` is one of "snake" (dflt), "mod_snake", "sym_snake", or "alternate"
      - `xd_max` represents the max number of inter-divisional games for a team (dflt: 0)
    """
    usage = lambda x: x + "\n\n" + main.__doc__
    if len(sys.argv) < 3:
        return usage("Missing args")
    nteams = int(sys.argv[1])
    nrounds = int(sys.argv[2])
    args, kwargs = parse_argv(sys.argv[3:])  # pick up additional args
    if args:
        return usage("Unknown args: " + ' '.join(args))

    bracket, team_div = build_bracket(nteams, nrounds, **kwargs)
    if not bracket:
        return "Unable to build bracket"

    print_bracket_csv(bracket, team_div)
    return 0

if __name__ == "__main__":
    sys.exit(main())
