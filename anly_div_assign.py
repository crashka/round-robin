#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Analyze division assignment schemes for overall fairness.  This assumes two divisions,
and utilizes pre-computed per-division brackets.
"""

from typing import Iterator
from itertools import islice
from os import makedirs
import os.path
import csv

from round_robin_cp import validate_bracket

#################
# bracket utils #
#################

# TODO: move this into a shared file for reuse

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

def BracketsFile(file_name: str) -> str:
    """Convenience wrapper around DataFile
    """
    return DataFile(file_name, BRACKETS_DIR)

DATA_DELIM = '---'

# check if row from `csv.reader` is empty (or contains no data)
empty_row = lambda x: not ''.join(x)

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

DivAssign  = tuple[int, int]              # (div_num, div_seed)
TeamAssign = dict[int, DivAssign]         # team_seed: div_assign
DivMap     = dict[int, int]               # div_seed: team_seed
DivMaps    = dict[int, DivMap]            # div_num: div_map
Bracket    = list[list[tuple[int, int]]]  # rounds, tables, (team1, team2)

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
            tbl_k = 0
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

########
# main #
########

import sys

def main() -> int:
    """Usage::

      $ python -m anly_div_assign <nteams> <nrounds>
    """
    usage = lambda x: x + "\n\n" + main.__doc__ 
    if len(sys.argv) != 3:
        return usage("Unexpected number of arguments")
    nteams = int(sys.argv[1])
    nrounds = int(sys.argv[2])
    tteams = nteams if nteams % 4 == 0 else nteams + 1

    print("\nSnake Assign")
    print("------------")
    team_assign = snake(nteams)
    bracket = merged_bracket(team_assign, nrounds)
    validate_bracket(bracket, tteams, nrounds)

    print("\nModified Snake Assign")
    print("---------------------")
    team_assign = mod_snake(nteams)
    bracket = merged_bracket(team_assign, nrounds)
    validate_bracket(bracket, tteams, nrounds)

    print("\nAlternating Assign")
    print("------------------")
    team_assign = alternate(nteams)
    bracket = merged_bracket(team_assign, nrounds)
    validate_bracket(bracket, tteams, nrounds)

    return 0

if __name__ == "__main__":
    sys.exit(main())
