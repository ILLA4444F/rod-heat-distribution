"""
Модуль моделювання нестаціонарного розподілу тепла в циліндричному стрижні:
- радіальна осесиметрична скінченно-різницева модель (неявна схема)
- аналітичний розв'язок у рядах Фур'є-Бесселя для верифікації
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import j0, j1


def bessel_roots(biot: float, n_roots: int = 40) -> np.ndarray:
    """Знаходить перші n_roots додатних коренів рівняння mu * J1(mu) = Bi * J0(mu)."""
    def eq(mu: float) -> float:
        return mu * j1(mu) - biot * j0(mu)

    roots = []
    step = 0.25
    left = 1e-6
    right = left + step
    f_left = eq(left)

    while len(roots) < n_roots:
        f_right = eq(right)
        if f_left * f_right <= 0:
            root = brentq(eq, left, right)
            roots.append(root)
        left = right
        right += step
        f_left = f_right

    return np.array(roots, dtype=float)


def analytical_radial_cylinder(
    r_grid: np.ndarray,
    radius: float,
    alpha: float,
    biot: float,
    t_end: float,
    n_roots: int = 40,
) -> np.ndarray:
    """
    Аналітичний розв'язок для безрозмірної температури theta(r, t) = (T - T_inf)/(T_0 - T_inf)
    у циліндричному стрижні з однорідною початковою температурою
    та конвективним теплообміном на бічній поверхні r = R.
    """
    fo = alpha * t_end / (radius ** 2)
    rho = r_grid / radius
    roots = bessel_roots(biot=biot, n_roots=n_roots)

    theta = np.zeros_like(rho, dtype=float)
    for mu in roots:
        c_n = (2.0 * biot) / ((mu ** 2 + biot ** 2) * j0(mu))
        theta += c_n * np.exp(-(mu ** 2) * fo) * j0(mu * rho)

    return theta


def solve_radial_fdm(
    n_r: int,
    radius: float,
    alpha: float,
    biot: float,
    t_end: float,
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Неявна скінченно-різницева схема для осесиметричного рівняння теплопровідності
    в радіальному напрямку з умовою симетрії при r=0 та конвекцією при r=R.
    """
    r = np.linspace(0.0, radius, n_r)
    dr = radius / (n_r - 1)
    dt = t_end / n_steps
    sigma = alpha * dt / (dr ** 2)

    theta = np.ones(n_r, dtype=float)

    a_diag = np.zeros(n_r)
    b_diag = np.zeros(n_r)
    c_diag = np.zeros(n_r)

    # Вісь симетрії r = 0
    b_diag[0] = 1.0 + 4.0 * sigma
    c_diag[0] = -4.0 * sigma

    # Внутрішні вузли 1 .. n_r - 2
    for i in range(1, n_r - 1):
        a_diag[i] = -sigma * (1.0 - dr / (2.0 * r[i]))
        b_diag[i] = 1.0 + 2.0 * sigma
        c_diag[i] = -sigma * (1.0 + dr / (2.0 * r[i]))

    # Зовнішня межа r = R
    ghost_factor = 1.0 + dr / (2.0 * radius)
    a_diag[-1] = -2.0 * sigma
    b_diag[-1] = 1.0 + 2.0 * sigma * (1.0 + (biot * dr / radius) * ghost_factor)

    mat = np.zeros((n_r, n_r), dtype=float)
    np.fill_diagonal(mat, b_diag)
    np.fill_diagonal(mat[1:], a_diag[1:])
    np.fill_diagonal(mat[:, 1:], c_diag[:-1])

    for _ in range(n_steps):
        theta = np.linalg.solve(mat, theta)

    return r, theta
