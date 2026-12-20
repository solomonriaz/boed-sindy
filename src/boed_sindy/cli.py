"""CLI entrypoint for boed-sindy."""

from __future__ import annotations

import argparse

from boed_sindy.benchmark import run_full_benchmark
from boed_sindy.viz import generate_all_assets


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="boed-sindy", description="Active causal discovery in nonlinear ODEs.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_b = sub.add_parser("benchmark", help="Run multi-seed active discovery benchmark.")
    p_b.add_argument("--out-json", default="results/benchmark.json")
    p_b.add_argument("--seeds", type=int, default=5)
    p_b.add_argument("--budget", type=int, default=8)
    p_p = sub.add_parser("plot", help="Render dark-slate figures and discovery GIF.")
    p_p.add_argument("--report-json", default="results/benchmark.json")
    p_p.add_argument("--assets-dir", default="assets")
    args = parser.parse_args(argv)
    if args.cmd == "benchmark":
        run_full_benchmark(args.out_json, n_seeds=args.seeds, budget=args.budget)
    elif args.cmd == "plot":
        generate_all_assets(args.report_json, args.assets_dir)


if __name__ == "__main__":
    main()
