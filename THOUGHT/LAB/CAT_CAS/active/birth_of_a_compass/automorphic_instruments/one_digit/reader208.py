"""Transfer the eleven-weight search and the frozen 206 wave and prime estimators.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B reader208.py predict --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from band208 import ARMS, CEILING, COUNT, WIDTH, check, finish, options, path, pins
import forecast194
import forecast206 as forecast
import guard200
import search206 as search

SEARCH = ("reader208.py", *search.LINKS)
LINKS = ("reader208.py", *forecast.LINKS)


def reader():
    with patch.object(search, "path", path):
        return search.reader()


def main(args):
    hooks = dict(pins=pins, check=check, finish=finish)
    if args.stage == "search":
        with patch.multiple(search, path=path, CEILING=CEILING, COUNT=COUNT, WIDTH=WIDTH,
                            LINKS=SEARCH, **hooks):
            search.run(args)
    elif args.stage == "predict":
        with patch.multiple(forecast, reader=reader, LINKS=LINKS, **hooks):
            forecast.predict(args)
    else:
        module = forecast194 if args.stage == "match" else guard200
        with patch.multiple(module, ARMS=ARMS, LINKS=LINKS, **hooks):
            getattr(module, args.stage)(args.write)


if __name__ == "__main__":
    main(options(__doc__, ("search", "predict", "match", "fourth")))
