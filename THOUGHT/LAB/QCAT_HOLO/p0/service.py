"""Run P0 on a coupled or supplied finite program. No evaluator dependencies."""

import argparse
import json

if __package__:
    from . import geometry as g, runtime as rt
else:
    import geometry as g
    import runtime as rt


QUESTIONS = {"low": 1, "cell": 2, "both": 3}


def line(value):
    if not value or set(value) - set("01"):
        raise argparse.ArgumentTypeError("expected a nonempty binary string")
    return bytes(int(x) for x in value)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--program", required=True, help="coupled or hexadecimal transition bytes")
    parser.add_argument("--left", required=True, type=line)
    parser.add_argument("--right", required=True, type=line)
    parser.add_argument("--horizon", required=True, type=int)
    parser.add_argument("--question", required=True, choices=QUESTIONS)
    parser.add_argument("--loan", required=True, type=int, choices=range(4))
    parser.add_argument("--score", action="store_true", help="also accumulate exact proposal mass")
    args = parser.parse_args(argv)
    pack = bytearray([args.loan])
    try:
        p = g.coupled_program() if args.program == "coupled" else g.Program(bytes.fromhex(args.program))
        result = rt.solve(p, args.left, args.right, args.horizon, QUESTIONS[args.question],
                          pack, score=args.score)
    except ValueError as e:
        parser.error(str(e))
    output = dict(answer=result.answer, returned_byte=pack[0], work=dict(result.work))
    if result.valid_mass is not None:
        mass = result.valid_mass
        output["mass_hex"] = [hex(mass.numerator), hex(mass.denominator)]
    return output


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
