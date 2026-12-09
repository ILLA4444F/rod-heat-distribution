"""
Обробка результатів експерименту та побудова графіків публікаційної якості (ПЗ 11).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from heat_solver import analytical_radial_cylinder, solve_radial_fdm


def main():
    csv_path = Path("results/raw_results.csv")
    fig_dir = Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)

    # 1. Графік збіжності RMSE за кроком сітки для кожного числа Біо
    plt.figure(figsize=(6.5, 4.2))
    for biot, grp in df.groupby("biot"):
        grp = grp.sort_values("n_r")
        plt.loglog(grp["dr"], grp["rmse"], marker="o", label=f"Bi = {biot}")

    plt.gca().invert_xaxis()
    plt.xlabel("Крок радіальної сітки dr, м")
    plt.ylabel("Середньоквадратична похибка RMSE")
    plt.title("Збіжність чисельного розв'язку до аналітичного")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "convergence_plot.png", dpi=300)
    plt.close()

    # 2. Радіальні профілі температури для різних Bi
    radius = 0.05
    alpha = 1.2e-5
    t_end = 30.0

    plt.figure(figsize=(6.5, 4.2))
    for biot in [0.05, 0.5, 2.0]:
        r, theta_num = solve_radial_fdm(81, radius, alpha, biot, t_end, 500)
        theta_an = analytical_radial_cylinder(r, radius, alpha, biot, t_end)
        plt.plot(r / radius, theta_an, "-", label=f"Аналітика (Bi={biot})")
        plt.plot(r / radius, theta_num, "--", label=f"FDM (Bi={biot})")

    plt.xlabel("Безрозмірний радіус r / R")
    plt.ylabel("Безрозмірна температура θ")
    plt.title("Радіальний розподіл температури при t = 30 с")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "radial_profiles.png", dpi=300)
    plt.close()

    print("Plots saved to figures/")


if __name__ == "__main__":
    main()
