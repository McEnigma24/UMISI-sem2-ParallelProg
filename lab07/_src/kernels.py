"""Numba CPU kernels: lockstep Metropolis (jak v2)."""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def try_flip(spins: np.ndarray, i: int, j: int, u: float, w4: float, w8: float) -> bool:
    L = spins.shape[1]
    jl = j - 1 if j > 0 else L - 1
    jr = j + 1 if j < L - 1 else 0
    s = spins[i, j]
    nb = spins[i - 1, j] + spins[i + 1, j] + spins[i, jl] + spins[i, jr]
    dE = 2 * s * nb
    if dE <= 0 or (dE == 4 and u < w4) or (dE == 8 and u < w8):
        spins[i, j] = -s
        return True
    return False


@njit(cache=True)
def run_until_edge(
    spins: np.ndarray,
    sites: np.ndarray,
    U: np.ndarray,
    k: int,
    w4: float,
    w8: float,
) -> tuple[int, int, bool, int]:
    """Próby od indeksu k do trafienia w wiersz 1 lub h pasu. Zwraca (k_next, edge, accepted_at_edge, n_accepted)."""
    h = spins.shape[0] - 2
    L = spins.shape[1]
    n = sites.shape[0]
    n_accepted = 0
    accepted_at_edge = False
    while k < n:
        i = sites[k] // L + 1
        j = sites[k] % L
        if try_flip(spins, i, j, U[k], w4, w8):
            n_accepted += 1
            accepted_at_edge = True
        else:
            accepted_at_edge = False
        k += 1
        if i == 1:
            return k, 1, accepted_at_edge, n_accepted
        if i == h:
            return k, 2, accepted_at_edge, n_accepted
    return k, 0, accepted_at_edge, n_accepted


@njit(cache=True)
def local_energy_magnetization(spins: np.ndarray, L: int) -> tuple[float, float]:
    h = spins.shape[0] - 2
    e = 0.0
    m = 0.0
    for i in range(1, h + 1):
        for j in range(L):
            s = spins[i, j]
            m += s
            e -= s * spins[i, (j + 1) % L]
            e -= s * spins[i + 1, j]
    return e, m


def warmup_jit(L: int = 8, h: int = 4) -> None:
    spins = np.ones((h + 2, L), dtype=np.int8)
    sites = np.array([0, 1], dtype=np.int32)
    U = np.array([0.5, 0.5], dtype=np.float64)
    run_until_edge(spins, sites, U, 0, 0.5, 0.5)
    local_energy_magnetization(spins, L)