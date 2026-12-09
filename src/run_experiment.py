"""
Параметризований запуск обчислювального експерименту (ПЗ 10).
Зберігає сирі результати порівняння чисельного та аналітичного розв'язків у CSV.
"""

import argparse
import csv
import time
from pathlib import Path
import numpy as np

from heat_solver import analytical_radial_cylinder, solve_radial_fdm


def main():
    parser = argparse.ArgumentParser(description="Run cylindrical rod heat experiment")
    parser.add_argument("--grids", nargs="+", type=int, default=[21, 41, 81, 161])
    parser.add_argument("--biots", nargs="+", type=float, default=[0.05, 0.5, 2.0])
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=1.2e-5)
    parser.add_argument("--t-end", type=float, default=30.0)
    parser.add_argument("--n-steps", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("results/raw_results.csv"))
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for biot in args.biots:
        for n_r in args.grids:
            dr = args.radius / (n_r - 1)
            t0 = time.perf_counter()
            r_grid, theta_num = solve_radial_fdm(
                n_r=n_r,
                radius=args.radius,
                alpha=args.alpha,
                biot=biot,
                t_end=args.t_end,
                n_steps=args.n_steps,
            )
            elapsed = time.perf_counter() - t0

            theta_an = analytical_radial_cylinder(
                r_grid=r_grid,
                radius=args.radius,
                alpha=args.alpha,
                biot=biot,
                t_end=args.t_end,
            )

            rmse = float(np.sqrt(np.mean((theta_num - theta_an) ** 2)))
            max_err = float(np.max(np.abs(theta_num - theta_an)))

            rows.append(
                {
                    "biot": biot,
                    "n_r": n_r,
                    "dr": dr,
                    "n_steps": args.n_steps,
                    "rmse": rmse,
                    "max_err": max_err,
                    "elapsed_sec": elapsed,
                }
            )

    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
