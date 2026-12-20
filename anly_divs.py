#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Analyze division assignment schemes for overall fairness.  This assumes two divisions,
and utilizes pre-computed per-division brackets.
"""

import sys

from ckautils import parse_argv

from common import (snake, mod_snake, sym_snake, alternate, merged_bracket,
                    validate_bracket, print_bracket_csv)

########
# main #
########

DFLT_SCHEME = 'snake'

DIV_ASSIGN = {
    'snake'    : snake,
    'mod_snake': mod_snake,
    'sym_snake': sym_snake,
    'alternate': alternate
}

def main() -> int:
    """Usage::

      $ python -m anly_divs <nteams> <nrounds> [div_scheme=<scheme>]
    """
    usage = lambda x: x + "\n\n" + main.__doc__ 
    if len(sys.argv) < 3:
        return usage("Missing args")
    nteams = int(sys.argv[1])
    nrounds = int(sys.argv[2])
    args, kwargs = parse_argv(sys.argv[3:])  # pick up additional args
    if args:
        return usage("Unknown args: " + ' '.join(args))

    div_scheme = kwargs.get('div_scheme', DFLT_SCHEME)
    div_assign = DIV_ASSIGN[div_scheme]
    tteams = nteams if nteams % 4 == 0 else nteams + 1

    team_assign = div_assign(nteams)
    team_div = {t: div_info[0] for t, div_info in team_assign.items()}
    bracket = merged_bracket(team_assign, nrounds)
    if tteams > nteams:
        assert tteams not in team_div
        team_div[tteams] = 0
    validate_bracket(bracket, tteams, nrounds, team_div)
    print_bracket_csv(bracket, team_div)

    return 0

if __name__ == "__main__":
    sys.exit(main())
