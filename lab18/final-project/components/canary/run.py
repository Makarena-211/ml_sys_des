"""Run either implementation; print JSON to stdout, create no files."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from contract import Plan
from data.make_data import make_stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impl", choices=("src", "reference"), default="src")
    parser.add_argument("--scenario", choices=("healthy", "errors", "drift", "latency", "all"), default="all")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--full", action="store_true", help="print complete decision journal")
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("lab_rollout", Path(__file__).parent / args.impl / "rollout.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scenarios = ("healthy", "errors", "drift", "latency") if args.scenario == "all" else (args.scenario,)
    output = {}
    for scenario in scenarios:
        result = module.run_rollout(make_stream(scenario, seed=args.seed), Plan())
        if not args.full:
            result = {"status": result["status"], "active_share": result["active_share"],
                      "windows": len(result["journal"]), "last": result["journal"][-1]}
        output[scenario] = result
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
