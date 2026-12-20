#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Analyze round robin bracket for fairness and linearity.  This assumes a single
(i.e. non-divisional) bracket.
"""

import sys

from common import Bracket, load_bracket, validate_bracket, print_bracket_csv

########
# main #
########

def main() -> int:
    """Usage::

      $ python -m anly_rr <bracket_file> <nteams> <nrounds>
    """
    usage = lambda x: x + "\n\n" + main.__doc__ 
    if len(sys.argv) != 4:
        return usage("Unexpected number of arguments")
    brckt_file = sys.argv[1]
    nteams = int(sys.argv[2])
    nrounds = int(sys.argv[3])
    tteams = nteams + (nteams % 2)

    bracket, team_div = load_bracket(brckt_file, nteams, nrounds)
    validate_bracket(bracket, tteams, nrounds, team_div)
    print_bracket_csv(bracket, team_div)

    return 0

if __name__ == "__main__":
    sys.exit(main())
