#!/usr/bin/env python3
"""Równoległy algorytm Metropolisa dla modelu Isinga 2D (lab 7).

Przykładowe uruchomienie na czterech procesach
    mpiexec -n 4 python ising_mpi.py --L 256 --beta 0.4 --mcs 10000 --snapshot out/b0.4.npz

Każdy spin ma czterech sąsiadów. Przyjmujemy J = k_B = 1 i brak pola
zewnętrznego. Jeden krok Monte Carlo (MCS) to L*L prób obrotu w całej sieci.

Proces trzyma h = L/P wierszy i dwa „duchy”, czyli kopie brzegów sąsiadów.
W poziomie zawijamy kolumny, a w pionie procesy tworzą pierścień.
"""

import argparse
import csv
import os
import sys

import numpy as np
from mpi4py import MPI

try:
    from numba import njit

    USE_NUMBA = os.environ.get("NUMBA_DISABLE_JIT", "0") != "1"
except ImportError:
    USE_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return lambda f: f


@njit
def try_flip(spins, i, j, u, w4, w8):
    L = spins.shape[1]
    jl = j - 1 if j > 0 else L - 1
    jr = j + 1 if j < L - 1 else 0
    s = spins[i, j]
    nb = spins[i - 1, j] + spins[i + 1, j] + spins[i, jl] + spins[i, jr]
    dE = 2 * s * nb
    if dE <= 0 or (dE == 4 and u < w4) or (dE == 8 and u < w8):
        spins[i, j] = -s


@njit
def run_border(spins, sites, U, k, w4, w8):
    
    h = spins.shape[0] - 2
    L = spins.shape[1]
    n = sites.shape[0]
    while k < n:
        i = sites[k] // L + 1  # +1 bo wiersz 0 to duch
        j = sites[k] % L
        try_flip(spins, i, j, U[k], w4, w8)
        k += 1
        if i == 1:
            return k, 1
        if i == h:
            return k, 2
    return k, 0


class Strip:
    """Pas jednego procesu wraz z kopiami brzegów sąsiadów."""

    def __init__(self, comm, L, init, rng_init):
        self.comm = comm
        self.P = comm.Get_size()
        self.rank = comm.Get_rank()
        self.L = L
        self.h = L // self.P
        self.up = (self.rank - 1) % self.P
        self.down = (self.rank + 1) % self.P
        self.spins = np.ones((self.h + 2, L), dtype=np.int8)
        if init == "random":
            self.spins[1:-1] = rng_init.choice(
                np.array([-1, 1], dtype=np.int8), size=(self.h, L)
            )
        # Bufory MPI to widoki na wiersze. Odebrany brzeg trafia od razu do self.spins.
        self.ghost_top = self.spins[0]
        self.top = self.spins[1]
        self.bottom = self.spins[self.h]
        self.ghost_bot = self.spins[self.h + 1]
        self.n_sync = 0
        self.t_comm = 0.0  # Wliczamy czekanie na sąsiada w Sendrecv.
        self.exchange_halo()

    def send_top(self):
        t = MPI.Wtime()
        if self.P == 1:  # Przy jednym procesie kopiujemy brzeg na drugi koniec pasa.
            self.ghost_bot[:] = self.top
        else:
            # Wspólne wywołanie wysyłki i odbioru zapobiega zakleszczeniu w pierścieniu.
            self.comm.Sendrecv(
                self.top, dest=self.up, recvbuf=self.ghost_bot, source=self.down
            )
        self.t_comm += MPI.Wtime() - t

    def send_bottom(self):
        t = MPI.Wtime()
        if self.P == 1:
            self.ghost_top[:] = self.bottom
        else:
            self.comm.Sendrecv(
                self.bottom, dest=self.down, recvbuf=self.ghost_top, source=self.up
            )
        self.t_comm += MPI.Wtime() - t

    def exchange_halo(self):
        self.send_top()
        self.send_bottom()

    def sweep_border(self, sites, U, w4, w8):
        k, n = 0, len(sites)
        while k < n:
            k, edge = run_border(self.spins, sites, U, k, w4, w8)
            if edge == 1:
                self.send_top()
                self.n_sync += 1
            elif edge == 2:
                self.send_bottom()
                self.n_sync += 1

    def energy_magnetization(self):
        """Energia i magnetyzacja na spin. Do pomiaru potrzebne są aktualne duchy."""
        own = self.spins[1:-1].astype(np.int64)
        below = self.spins[2:].astype(np.int64)
        # Bierzemy sąsiadów z prawej i z dołu, żeby każde wiązanie policzyć raz.
        e_loc = -np.sum(own * np.roll(own, -1, axis=1)) - np.sum(own * below)
        loc = np.array([e_loc, own.sum()], dtype=np.int64)
        tot = np.empty_like(loc)
        self.comm.Allreduce(loc, tot, op=MPI.SUM)
        N = self.L * self.L
        return tot[0] / N, tot[1] / N

    def gather(self):
        full = np.empty((self.L, self.L), dtype=np.int8) if self.rank == 0 else None
        self.comm.Gather(self.spins[1:-1], full, root=0)
        return full


def warmup_jit():
    # Numba
    s = np.ones((4, 4), dtype=np.int8)
    sites = np.zeros(2, dtype=np.int32)
    U = np.zeros(2)
    run_border(s, sites, U, 0, 0.5, 0.5)


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--L",
        type=int,
        default=256,
        help="bok sieci (L musi być podzielne przez liczbę procesów)",
    )
    p.add_argument("--beta", type=float, default=1.0, help="beta = 1/(kT)")
    p.add_argument(
        "--mcs", type=int, default=10000, help="liczba kroków MC (1 MCS = L*L prób)"
    )
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument(
        "--init",
        choices=["random", "up"],
        default="random",
        help="stan początkowy: losowy (gorący start) albo wszystkie +1",
    )
    p.add_argument(
        "--measure-every",
        type=int,
        default=0,
        help="zapis energii i magnetyzacji co tyle MCS (0 = tylko na końcu)",
    )
    p.add_argument(
        "--chunk",
        type=int,
        default=1 << 20,
        help="liczba iteracji w jednym bloku liczb losowych",
    )
    p.add_argument(
        "--snapshot", help="plik .npz z końcowym stanem sieci i przebiegiem e(t), m(t)"
    )
    p.add_argument(
        "--timing-csv", help="plik CSV, do którego dopisać wynik pomiaru czasu"
    )
    p.add_argument("--rep", type=int, default=0, help="numer powtórzenia (do CSV)")
    return p.parse_args()


def main():
    args = parse_args()
    comm = MPI.COMM_WORLD
    rank, P = comm.Get_rank(), comm.Get_size()
    L = args.L
    if L % P != 0 or L // P < 2:
        if rank == 0:
            print(
                f"Błąd: L={L} musi być podzielne przez P={P} i L/P >= 2",
                file=sys.stderr,
            )
        sys.exit(1)

    # Procesy losują te same pozycje. Każdy osobno losuje stan początkowy
    # i liczby do akceptacji obrotów.
    root = np.random.SeedSequence(args.seed)
    ss_site, ss_init, ss_acc = root.spawn(3)
    rng_site = np.random.default_rng(ss_site)
    rng_init = np.random.default_rng(ss_init.spawn(P)[rank])
    rng_acc = np.random.default_rng(ss_acc.spawn(P)[rank])

    strip = Strip(comm, L, args.init, rng_init)
    h = strip.h
    w4, w8 = np.exp(-4.0 * args.beta), np.exp(-8.0 * args.beta)
    warmup_jit()

    def run_mcs(n_mcs):
        remaining = n_mcs * h * L
        while remaining > 0:
            n = min(remaining, args.chunk)
            sites = rng_site.integers(0, h * L, size=n, dtype=np.int32)
            U = rng_acc.random(n)
            strip.sweep_border(sites, U, w4, w8)
            remaining -= n

    t_ser, e_ser, m_ser = [], [], []

    def measure(t):
        e, m = strip.energy_magnetization()
        t_ser.append(t)
        e_ser.append(e)
        m_ser.append(m)

    comm.Barrier()
    strip.t_comm, strip.n_sync = 0.0, 0  # Pomijamy wymianę brzegów z inicjalizacji.
    t0 = MPI.Wtime()
    done = 0
    if args.measure_every > 0:
        measure(0)
    while done < args.mcs:
        step = args.mcs - done
        if args.measure_every > 0:
            step = min(step, args.measure_every)
        run_mcs(step)
        done += step
        if args.measure_every > 0:
            measure(done)
    t_loop = MPI.Wtime() - t0
    t_comm = strip.t_comm

    e_fin, m_fin = strip.energy_magnetization()
    t_max = comm.reduce(t_loop, op=MPI.MAX, root=0)
    tc_max = comm.reduce(t_comm, op=MPI.MAX, root=0)
    tc_sum = comm.reduce(t_comm, op=MPI.SUM, root=0)
    full = strip.gather() if args.snapshot else None

    if rank == 0:
        print(
            f"L={L} P={P} beta={args.beta} mcs={args.mcs} numba={USE_NUMBA} "
            f"time={t_max:.3f}s comm_max={tc_max:.3f}s syncs={strip.n_sync} "
            f"e={e_fin:.5f} m={m_fin:+.5f}",
            flush=True,
        )
        if args.snapshot:
            os.makedirs(os.path.dirname(os.path.abspath(args.snapshot)), exist_ok=True)
            np.savez_compressed(
                args.snapshot,
                spins=full,
                beta=args.beta,
                L=L,
                P=P,
                mcs=args.mcs,
                seed=args.seed,
                init=args.init,
                time=t_max,
                t=np.array(t_ser),
                e=np.array(e_ser),
                m=np.array(m_ser),
            )
        if args.timing_csv:
            new = not os.path.exists(args.timing_csv)
            with open(args.timing_csv, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(
                        [
                            "L",
                            "P",
                            "beta",
                            "mcs",
                            "seed",
                            "rep",
                            "numba",
                            "time_s",
                            "comm_max_s",
                            "comm_mean_s",
                            "n_sync",
                            "e",
                            "m",
                        ]
                    )
                w.writerow(
                    [
                        L,
                        P,
                        args.beta,
                        args.mcs,
                        args.seed,
                        args.rep,
                        int(USE_NUMBA),
                        f"{t_max:.6f}",
                        f"{tc_max:.6f}",
                        f"{tc_sum / P:.6f}",
                        strip.n_sync,
                        f"{e_fin:.6f}",
                        f"{m_fin:.6f}",
                    ]
                )


if __name__ == "__main__":
    main()
