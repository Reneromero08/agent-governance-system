"""Freeze the original and corrected estimates without consulting the catalogue.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forecast196.py fit --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch

from band196 import ARMS, COUNT, WIDTH, P, CEILING, check, finish, options, pins, require
from choose188 import blind_map, loan
from forecast188 import forecast
from profiles import BoundedContour
import forecast194 as base
import shared194

LINKS = ("forecast196.py","shared194.py","SHARED194.md",*base.LINKS)


@contextmanager
def search_band():
    with patch.multiple(base,CEILING=CEILING,COUNT=COUNT,WIDTH=WIDTH,
                        cached=lru_cache(maxsize=COUNT)(base.factors)):
        yield


def predict(packet, contour):
    original = base.predict(packet,"moving",contour)
    initial = original["fit"]["wide"]
    estimates = shared194.predict((packet,initial))
    shared = estimates["values"]["shared"]
    x, receipt = loan([z/10**6 for z in packet])
    joint = dict(receipt=receipt,wide=dict(raw=shared["raw"],r=initial["r"]+shared["extra"]))
    improved = forecast(x,joint,contour)
    for row in (original,improved):
        w = row["fit"]["wide"]["raw"]
        row["signs"] = [v>=0 for v in w[:2]]
        row["message"] = base.messages(w[0])
    return original,improved,estimates


def fit(args):
    src = pins(*LINKS)
    data = check("public.json")
    packets = data["packets"]
    require(tuple(data["primes"])==P and len(packets)>=10 and
            all(len(x)==12 and all(type(y) is int for y in x) for x in packets),"Public input")
    contour = BoundedContour.build(1.50,1216)
    with search_band():
        results = blind_map(lambda x: predict(x,contour),packets,args)
    a,b,fits = map(list,zip(*results,strict=True))
    finish("predictions.json",src,args.write,rows=dict(moving=a,shared=b),fits=fits)


if __name__ == "__main__":
    args = options(__doc__,("fit","match","fourth"))
    if args.stage == "fit":
        fit(args)
    else:
        with patch.multiple(base,pins=pins,check=check,finish=finish,ARMS=ARMS,LINKS=LINKS):
            (base.match if args.stage=="match" else base.fourth)(args.write)
