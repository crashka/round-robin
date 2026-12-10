#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Analyze division assignment schemes for overall fairness.  This assumes two divisions,
and utilizes pre-computed per-division brackets.
"""

import sys

from common import snake, mod_snake, sym_snake, alternate, merged_bracket
from round_robin_cp import validate_bracket, print_bracket_csv

########
# main #
########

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
    print_bracket_csv(bracket)

    print("\nModified Snake Assign")
    print("---------------------")
    team_assign = mod_snake(nteams)
    bracket = merged_bracket(team_assign, nrounds)
    validate_bracket(bracket, tteams, nrounds)
    print_bracket_csv(bracket)

    print("\nSymmetric Snake Assign")
    print("---------------------")
    team_assign = sym_snake(nteams)
    bracket = merged_bracket(team_assign, nrounds)
    validate_bracket(bracket, tteams, nrounds)
    print_bracket_csv(bracket)

    '''
    print("\nAlternate Assign")
    print("------------------")
    team_assign = alternate(nteams)
    bracket = merged_bracket(team_assign, nrounds)
    validate_bracket(bracket, tteams, nrounds)
    print_bracket_csv(bracket)
    '''

    return 0

if __name__ == "__main__":
    sys.exit(main())
