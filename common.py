# -*- coding: utf-8 -*-

"""Common types and utility functions to support round robin bracket generation and
analysis.  Includes provisions/considerations for closed (i.e. independent) divisions, as
well as inter-divisional play.
"""

from statistics import mean, median
from math import sqrt
from collections.abc import Iterable
from typing import Iterator
from itertools import islice
from os import makedirs
import os.path
import csv

import numpy as np
from scipy.stats import linregress
from scipy.stats._stats_py import LinregressResult

##############
# math stuff #
##############

class MeanLinRef:
    """Reference linear equation for mean opponent seeds
    """
    nteams:  int
    nrounds: int
    offset:  int
    lin_res: LinregressResult

    def __init__(self, nteams: int, nrounds: int, offset: int = 0):
        """`offset` represents number for highest ranked seed (typically 0 or 1)
        """
        min_y = sum(range(0, nrounds)) / nrounds + offset
        max_y = sum(range(nteams - nrounds, nteams)) / nrounds + offset
        ref_x = [0, nteams - 1]
        ref_y = [max_y, min_y]
        lin_res = linregress(ref_x, ref_y)

        self.nteams  = nteams
        self.nrounds = nrounds
        self.offset  = offset
        self.lin_res = lin_res

    @property
    def slope(self) -> float:
        return self.lin_res.slope

    @property
    def intercept(self) -> float:
        return self.lin_res.intercept

    def y_vals(self, x_vals: Iterable[float]) -> np.typing.NDArray:
        ref_val = lambda x: self.slope * x + self.intercept
        ref_func = np.vectorize(ref_val)
        return ref_func(np.array(x_vals))

class MeanLinTgt(MeanLinRef):
    """Target linear equation for mean opponent seeds (based on endpoints)
    """
    y_range: tuple[int, int]

    def __init__(self, nteams: int, y_range: tuple[int, int]):
        ref_x = [0, nteams - 1]
        ref_y = list(y_range)
        lin_res = linregress(ref_x, ref_y)

        self.nteams  = nteams
        self.y_range = y_range
        self.lin_res = lin_res

##################
# file/dir stuff #
##################

DATA_DELIM   = '---'

FILE_DIR     = os.path.dirname(os.path.realpath(__file__))
BASE_DIR     = FILE_DIR
DATA_DIR     = os.path.join(BASE_DIR, 'data')
BRACKETS_DIR = os.path.join(BASE_DIR, 'brackets')

def DataFile(file_name: str, rel_path: str | list[str] = DATA_DIR) -> str:
    """Given name of file, return full path name (in DATA_DIR, or specified list of path
    directories relative to project BASE_DIR)
    """
    if isinstance(rel_path, str):
        rel_path = [rel_path]
    file_dir = os.path.join(BASE_DIR, *rel_path)
    makedirs(file_dir, exist_ok=True)
    return os.path.join(file_dir, file_name)

def BracketsFile(file_name: str, file_dir: str = BRACKETS_DIR) -> str:
    """Convenience wrapper around DataFile
    """
    return DataFile(file_name, file_dir)

# check if row from `csv.reader` is empty (or contains no data)
empty_row = lambda x: not ''.join(x)

# remove trailing empty values from `csv.reader` row
prune_row = lambda x: x[:x.index('')] if x[-1] == '' else x

def bracket_reader(bracket_file: str) -> Iterator[list[str]]:
    """Iterate the specified bracket file, yielding the bracket data (as lists of strings)
    and returning any documentation in the file (see https://stackoverflow.com/a/34073559
    for making this accessible to the caller).

    NOTE: this is stolen from the `euchmgr` project.
    """
    bracket_info = []
    with open(BracketsFile(bracket_file), newline='') as f:
        while line := f.readline():
            if line.strip() == DATA_DELIM:
                break
            bracket_info.append(line)
            continue

        reader = csv.reader(f)
        for row in reader:
            if empty_row(row):  # signifies end of data
                break
            yield row

        # REVISIT: for now, we ignore anything in the file after the bracket data--perhaps
        # later, we would keep reading and append any additional notes to `bracket_info`!!!
        pass

    return ''.join(bracket_info) or None

#################
# bracket stuff #
#################

DivAssign  = tuple[int, int]              # (div_num, div_seed)
TeamAssign = dict[int, DivAssign]         # team_seed: div_assign
TeamDiv    = dict[int, int]               # team_seed: div_num
DivMap     = dict[int, int]               # div_seed: team_seed
DivMaps    = dict[int, DivMap]            # div_num: div_map
Bracket    = list[list[tuple[int, int]]]  # rounds, tables, (team1, team2)

def load_bracket(bracket_file: str, nteams: int, nrounds: int) -> tuple[Bracket, TeamDiv]:
    """Load specified bracket file and return just the parsed bracket information
    (e.g. for analysis).
    """
    bye_seed = nteams + 1
    rnd_tables = {rnd: None for rnd in range(1, nrounds + 1)}
    team_div = None

    rnd = 0
    reader = bracket_reader(bracket_file)
    for row in reader:
        data = prune_row(row)
        if len(data) == 2:
            team_div = {}
            assert (nteams, nrounds) == tuple(int(x) for x in data)
            for _ in range(nteams):  # process team-div mappings
                data = prune_row(next(reader))
                assert len(data) == 2
                team, div = (int(x) for x in data)
                assert team not in team_div
                team_div[team] = div
            data = prune_row(next(reader))

        matchups = []
        seats = (int(x) for x in data)
        while table := list(islice(seats, 0, 2)):
            # byes can be specified by pairing with `bye_div_seed` (pseudo-team whose
            # value is number of teams plus 1), or implied by an unpaired team at the
            # end of a row
            if len(table) == 1:
                table += [bye_seed]
            if bye_seed in table:
                t1, t2 = sorted(table)
                assert t2 == bye_seed
                matchups.append((t1, t2))
            else:
                matchups.append(tuple(table))
        rnd += 1
        assert rnd in rnd_tables
        assert rnd_tables[rnd] is None
        rnd_tables[rnd] = matchups

    return rnd_tables.values(), team_div

def merged_bracket(team_assign: TeamAssign, nrounds: int) -> Bracket:
    """Return value is a list of rounds, with each round representing a list of tables
    (tuple of team seeds).
    """
    bye_seed = len(team_assign) + 1  # same for both divisions
    div_maps = get_div_maps(team_assign)
    rnd_tables = {rnd: [] for rnd in range(1, nrounds + 1)}
    for div, div_map in div_maps.items():
        brckt_teams = len(div_map)
        bye_div_seed = brckt_teams + 1  # TODO: only if odd number of teams!!!
        bracket_file = f'rr-{brckt_teams}-{nrounds}.brckt'
        reader = bracket_reader(bracket_file)
        for rnd_j, row in enumerate(reader):
            assert rnd_j + 1 in rnd_tables
            seats = (int(x) for x in row)
            while table := list(islice(seats, 0, 2)):
                # byes can be specified by pairing with `bye_div_seed` (pseudo-team whose
                # value is number of teams plus 1), or implied by an unpaired team at the
                # end of a row
                if len(table) == 1:
                    table += [bye_div_seed]
                if bye_div_seed in table:
                    t1, t2 = sorted(table)
                    assert t2 == bye_div_seed
                    rnd_tables[rnd_j+1].append((div_map[t1], bye_seed))
                else:
                    t1, t2 = table
                    rnd_tables[rnd_j+1].append((div_map[t1], div_map[t2]))

    return rnd_tables.values()

def validate_bracket(bracket: Bracket, nteams: int, nrounds: int,
                     team_div: TeamDiv = None) -> bool:
    """Return `True` if bracket is correct (i.e. integrity conditions met), `False`
    otherwise.  Note that additional constraints and/or optimizations used for bracket
    generation must be checked separately.

    Also prints out detailed bracket information/analysis.
    """
    assert nrounds == len(bracket)

    # NOTE: everything in this function is 1-based
    team_opps = {t: [] for t in range(1, nteams + 1)}
    all_teams = set(team_opps.keys())
    div_teams = {}
    if team_div:
        for t, div in team_div.items():
            if div not in div_teams:
                div_teams[div] = []
            div_teams[div].append(t)

    for round in bracket:
        for table in round:
            assert len(table) == 2
            t1, t2 = table
            team_opps[t1].append(t2)
            team_opps[t2].append(t1)
    assert len(team_opps) == nteams

    opp_stats = {}
    print("\nOpponents by Round")

    if div_teams:
        for div, teams in div_teams.items():
            print(f"Div {div}")
            for seed in teams:
                opps = team_opps[seed]
                uniq = set(opps)
                assert len(uniq) == len(opps)
                my_teams = set(teams)
                no_play = my_teams - uniq - set([seed])
                opp = lambda x: f"{x}*" if x not in my_teams else str(x)
                my_opps = '[' + ', '.join([opp(x) for x in opps]) + ']'
                print(f"{seed:2d}: play: {my_opps}, no play: {sorted(no_play)}")
                assert seed not in opp_stats
                opp_stats[seed] = (min(opps), max(opps), median(opps), mean(opps))
    else:
        for seed, opps in team_opps.items():
            uniq = set(opps)
            assert len(uniq) == len(opps)
            no_play = all_teams - uniq - set([seed])
            print(f"{seed:2d}: play: {opps}, no play: {sorted(no_play)}")
            assert seed not in opp_stats
            opp_stats[seed] = (min(opps), max(opps), median(opps), mean(opps))

    assert sorted(opp_stats.keys()) == list(range(1, nteams + 1))
    stats_list = [st for _, st in sorted(opp_stats.items())]

    lin_ref = MeanLinRef(nteams, nrounds, offset=1)
    ref_data = lin_ref.y_vals(range(nteams))
    ref_err_sq_sum = 0.0

    tgt_range = (stats_list[0][3], stats_list[-1][3])
    lin_tgt = MeanLinTgt(nteams, tgt_range)
    tgt_data = lin_tgt.y_vals(range(nteams))
    tgt_err_sq_sum = 0.0

    print("\n                      Opponent Stats"
          "\n    Min  Max  Median  Mean    Ref   R-Err   Tgt   T-Err"
          "\n    ---  ---  ------  -----  -----  -----  -----  -----")
    for i, st in enumerate(stats_list):
        act_val = st[3]
        ref_val = float(ref_data[i])
        ref_err = act_val - ref_val
        ref_err_sq_sum += ref_err * ref_err
        tgt_val = float(tgt_data[i])
        tgt_err = act_val - tgt_val
        tgt_err_sq_sum += tgt_err * tgt_err
        print(f"{i+1:2d}  {st[0]:3d}  {st[1]:3d}  {st[2]:6.2f}  {st[3]:5.2f}  "
              f"{ref_val:5.2f}  {ref_err:5.2f}  {tgt_val:5.2f}  {tgt_err:5.2f}")

    assert len(stats_list) == nteams
    opp_data = np.array([st[3] for st in stats_list])
    lin_regr = linregress(range(nteams), opp_data)
    slope_diff_ref = (lin_regr.slope - lin_ref.slope) / lin_ref.slope * 100.0
    slope_diff_tgt = (lin_regr.slope - lin_tgt.slope) / lin_tgt.slope * 100.0
    regr_val = lambda x: lin_regr.slope * x + lin_regr.intercept

    ref_mse = ((opp_data - ref_data) ** 2).mean()
    ref_rmse = np.sqrt(ref_mse)
    tgt_mse = ((opp_data - tgt_data) ** 2).mean()
    tgt_rmse = np.sqrt(tgt_mse)

    print("\nFairness (vs Ref)")
    print(f"- MSE:       {ref_err_sq_sum:.3f}")
    print(f"- RMSE:      {ref_rmse:.3f}")

    print("\nFitness (vs Tgt)")
    print(f"- MSE:       {tgt_err_sq_sum:.3f}")
    print(f"- RMSE:      {tgt_rmse:.3f}")

    print("\nRegression Stats")
    print(f"- Slope:     {lin_regr.slope:.3f}")
    print(f"  - vs Ref:  {slope_diff_ref:.1f}% (value: {lin_ref.slope:.3f})")
    print(f"  - vs Tgt:  {slope_diff_tgt:.1f}% (value: {lin_tgt.slope:.3f})")
    print(f"- Opps Min:  {regr_val(0):.2f}")
    print(f"- Opps Max:  {regr_val(nteams-1):.2f}")
    print(f"- R-Squared: {lin_regr.rvalue ** 2:.3f}")

    # LATER: validate strict ordering of schedule difficulty!!!
    return True

def print_bracket(bracket: Bracket) -> None:
    """Print human-readable representation of the generated backed (internal format).
    """
    print("")
    for i, round in enumerate(bracket):
        print(f"\nRound {i + 1}:")
        for j, table in enumerate(round):
            print(f"  Table {j + 1}: {[t for t in table]}")

def print_bracket_csv(bracket: Bracket, team_div: TeamDiv = None) -> None:
    """Print CSV for generated bracket, compatible with input format expected by
    `euchmgr`.
    """
    print("\n" + DATA_DELIM)
    if team_div:
        nteams = len(team_div)
        nrounds = len(bracket)
        # always remove the ghost team from `team_div` (note: there has got to be a nicer
        # way of doing this!)
        if team_div[nteams] == 0:
            team_div = team_div.copy()
            del team_div[nteams]
            nteams -= 1
        print(f"{nteams},{nrounds}")
        for team, div in team_div.items():
            print(f"{team},{div}")
    for round in bracket:
        print(','.join(str(t) for table in round for t in table))

##################
# div assignment #
##################

def snake(nteams: int) -> TeamAssign:
    """Assign teams to divisions using a snake fashion (1-2-2-1-1-2-2-1-...).  Note that
    team numbers, div numbers, and div seeds are all 1-based.
    """
    div_map = {0: 1,
               1: 2,
               2: 2,
               3: 1}
    team_assign = {}
    for idx in range(nteams):
        team_assign[idx+1] = (div_map[idx % 4], idx // 2 + 1)

    return team_assign

def mod_snake(nteams: int) -> TeamAssign:
    """Assign teams to divisions in a modified snake fashion (1-2-2-1-2-1-1-2-...).  Note
    that team numbers, div numbers, and div seeds are all 1-based.
    """
    div_map = {0: 1,
               1: 2,
               2: 2,
               3: 1,
               4: 2,
               5: 1,
               6: 1,
               7: 2}
    team_assign = {}
    for idx in range(nteams):
        team_assign[idx+1] = (div_map[idx % 8], idx // 2 + 1)

    return team_assign

def sym_snake(nteams: int) -> TeamAssign:
    """Assign teams to divisions in a symmetric snake fashion (1-2-2-1-...-1-2-2-1, with
    the middle part assignment determined by `nteams % 4`).  Note that team numbers, div
    numbers, and div seeds are all 1-based.
    """
    div_map = {0: 1,
               1: 2,
               2: 2,
               3: 1}
    tteams = nteams + (nteams % 2)
    team_assign = alternate(tteams)

    nseqs = tteams // 2 // 4  # number of div_map sequences in the top half

    for idx in range(nseqs * 4):
        team_assign[idx+1] = (div_map[idx % 4], idx // 2 + 1)

    offset = tteams - nseqs * 4 + 1
    for idx, seed in enumerate(range(offset, tteams + 1)):
        team_assign[seed] = (div_map[idx % 4], (seed - 1) // 2 + 1)

    if tteams > nteams:
        del team_assign[tteams]
    return team_assign

def alternate(nteams: int) -> TeamAssign:
    """Assign teams to divisions in an alternating fashion (1-2-1-2-...).  Note that team
    numbers, div numbers, and div seeds are all 1-based.
    """
    team_assign = {}
    for idx in range(nteams):
        team_assign[idx+1] = (idx % 2 + 1, idx // 2 + 1)

    return team_assign

def get_div_maps(team_assign: TeamAssign) -> DivMaps:
    """For each division (top-level key), return map of team_nums indexed by div_seed.
    """
    div_maps = {}
    for t, div_assign in team_assign.items():
        div_num, div_seed = div_assign
        if div_num not in div_maps:
            div_maps[div_num] = {}
        assert div_seed not in div_maps[div_num]
        div_maps[div_num][div_seed] = t

    return div_maps
