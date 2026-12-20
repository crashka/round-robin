#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Quick script to convert Ray's brackets to standard bracket format (for analysis and/or
utilization by `euchmgr`).
"""

import csv
import sys

########
# util #
########

DFLT_ROUNDS = 8

DATA_DELIM = '---'

# check if row from `csv.reader` is empty (or contains no data)
empty_row = lambda x: not ''.join(x)

# remove trailing empty values from `csv.reader` row
prune_row = lambda x: x[:x.index('')] if x[-1] == '' else x

########
# main #
########

def main() -> int:
    """Usage::

      $ python -m convert_brackets <input_file>

    Output files will be created for each bracket in the input file, with the output
    filenames based on the name of the bracket.
    """
    usage = lambda x: x + "\n\n" + main.__doc__ 
    if len(sys.argv) != 2:
        return usage("Unexpected number of arguments")
    input_file = sys.argv[1]

    with open(input_file, newline='') as f:
        reader = csv.reader(f)
        for row in reader:  # iterate brackets
            data = prune_row(row)
            assert len(data) == 1
            brckt_name = data[0]
            output_file = f"{brckt_name}.brckt"
            print(f"Writing file '{output_file}'")
            with open(output_file, 'w') as brcktf:
                print(DATA_DELIM, file=brcktf)

                nrounds = DFLT_ROUNDS
                team_info = {}
                data = prune_row(next(reader))  # process bracket
                if len(data) == 2:
                    nteams, nrounds = (int(x) for x in data)
                    print(f"{nteams},{nrounds}", file=brcktf)

                    for _ in range(nteams):  # process team-div mappings
                        data = prune_row(next(reader))
                        assert len(data) == 3
                        team, seed, div = data  # note: all string values!
                        assert team not in team_info
                        team_info[team] = (seed, div)
                        print(f"{seed},{div}", file=brcktf)

                    for i, row in enumerate(reader):  # process matchups (divs)
                        if empty_row(row):
                            assert i == nrounds
                            break
                        data = prune_row(row)
                        assert len(data) in (nteams, nteams + 1)
                        matchups = ','.join(team_info[t][0] for t in data)  # type(t) == string
                        print(matchups, file=brcktf)
                else:
                    print(','.join(data), file=brcktf)
                    for i, row in enumerate(reader):  # process matchups (no divs)
                        if empty_row(row):
                            assert i == nrounds - 1
                            break
                        data = prune_row(row)
                        matchups = ','.join(data)  # copy verbatim
                        print(matchups, file=brcktf)

    return 0

if __name__ == "__main__":
    sys.exit(main())
