"""Summarize saved Gemma adapter scores. This entry point runs no generation."""
from pathlib import Path
import sys
import argparse
import json

_LAB = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(_LAB))
try:
    from EIGEN_HOLO.holo.weights.lib.gemma import load_gemma
finally:
    sys.path.pop(0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", type=Path,
                        default=Path(__file__).with_name("adapter_results.json"))
    with parser.parse_args(argv).report.open(encoding="utf-8") as stream:
        res = json.load(stream)
    print(f"Saved attention cosine over {len(res['results'])} reported layers "
          f"(K={res['k_K']}, V={res['k_V']})")
    print(f"PCA={res['avg_pca']:.4f}, adapter={res['avg_ada']:.4f}, "
          f"delta={res['avg_ada']-res['avg_pca']:+.4f}")
    print("No generation ran. See ADAPTER_REPORT.md for the separate generation check.")


if __name__ == "__main__":
    main()
