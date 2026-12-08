"""Równoległy Metropolis 2D Ising — lockstep, dekompozycja pozioma, mpi4py."""

from __future__ import annotations

import argparse
import json
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kernels import local_energy_magnetization, run_until_edge, warmup_jit

DEFAULT_CHUNK = 1 << 20
_EMPTY_ROW: np.ndarray | None = None


def _empty_row() -> np.ndarray:
    global _EMPTY_ROW
    if _EMPTY_ROW is None:
        _EMPTY_ROW = np.empty(0, dtype=np.int8)
    return _EMPTY_ROW


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2D Ising Metropolis (MPI, lockstep)")
    p.add_argument("--L", type=int, required=True, help="bok siatki L×L")
    p.add_argument("--steps", type=int, required=True, help="liczba MCS (t)")
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--sync", choices=("border", "smart"), default="border")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--platform", choices=("local", "grid"), default="local")
    p.add_argument("--init", choices=("random", "up"), default="random")
    p.add_argument(
        "--measure-every",
        type=int,
        default=0,
        help="co ile MCS zapisać E,M (0=tylko koniec)",
    )
    p.add_argument("--snapshot-every", type=int, default=0)
    p.add_argument("--chunk", type=int, default=DEFAULT_CHUNK, help="rozmiar bloku RNG")
    p.add_argument("--quiet", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


class Strip:
    """Pas procesu z wierszami-duchami (pierścień MPI)."""

    def __init__(
        self,
        comm: MPI.Intracomm,
        L: int,
        init: str,
        rng_init: np.random.Generator,
    ) -> None:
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
        self.ghost_top = self.spins[0]
        self.top = self.spins[1]
        self.bottom = self.spins[self.h]
        self.ghost_bot = self.spins[self.h + 1]
        self.n_sync = 0
        self.n_msgs = 0
        self.t_comm = 0.0
        self.exchange_halo(border=True, accepted=True)

    def _timed(self) -> float:
        t = MPI.Wtime()
        return t

    def send_top(self, border: bool, accepted: bool) -> None:
        t0 = MPI.Wtime()
        send_data = border or accepted
        if self.P == 1:
            if send_data:
                self.ghost_bot[:] = self.top
            if border or accepted:
                self.n_sync += 1
            self.n_msgs += 1
        else:
            if send_data:
                self.comm.Sendrecv(
                    self.top,
                    dest=self.up,
                    sendtag=10,
                    recvbuf=self.ghost_bot,
                    source=self.down,
                    recvtag=10,
                )
                self.n_sync += 1
            else:
                status = MPI.Status()
                self.comm.Sendrecv(
                    sendbuf=_empty_row(),
                    dest=self.up,
                    sendtag=10,
                    recvbuf=self.ghost_bot,
                    source=self.down,
                    recvtag=10,
                    status=status,
                )
            self.n_msgs += 1
        self.t_comm += MPI.Wtime() - t0

    def send_bottom(self, border: bool, accepted: bool) -> None:
        t0 = MPI.Wtime()
        send_data = border or accepted
        if self.P == 1:
            if send_data:
                self.ghost_top[:] = self.bottom
            if border or accepted:
                self.n_sync += 1
            self.n_msgs += 1
        else:
            if send_data:
                self.comm.Sendrecv(
                    self.bottom,
                    dest=self.down,
                    sendtag=11,
                    recvbuf=self.ghost_top,
                    source=self.up,
                    recvtag=11,
                )
                self.n_sync += 1
            else:
                status = MPI.Status()
                self.comm.Sendrecv(
                    sendbuf=_empty_row(),
                    dest=self.down,
                    sendtag=11,
                    recvbuf=self.ghost_top,
                    source=self.up,
                    recvtag=11,
                    status=status,
                )
            self.n_msgs += 1
        self.t_comm += MPI.Wtime() - t0

    def exchange_halo(self, border: bool = True, accepted: bool = True) -> None:
        self.send_top(border=border, accepted=accepted)
        self.send_bottom(border=border, accepted=accepted)

    def sweep(
        self,
        sites: np.ndarray,
        U: np.ndarray,
        w4: float,
        w8: float,
        border: bool,
    ) -> tuple[int, int]:
        accepted = 0
        attempted = 0
        k, n = 0, len(sites)
        while k < n:
            k0 = k
            k, edge, acc_edge, n_acc = run_until_edge(self.spins, sites, U, k, w4, w8)
            accepted += n_acc
            attempted += k - k0
            if edge == 1:
                self.send_top(border=border, accepted=acc_edge)
            elif edge == 2:
                self.send_bottom(border=border, accepted=acc_edge)
        return accepted, attempted

    def run_mcs(
        self,
        n_mcs: int,
        rng_site: np.random.Generator,
        rng_acc: np.random.Generator,
        chunk: int,
        w4: float,
        w8: float,
        border: bool,
    ) -> tuple[int, int]:
        total_acc = 0
        total_att = 0
        remaining = n_mcs * self.h * self.L
        last_sites: np.ndarray | None = None
        while remaining > 0:
            blk = min(remaining, chunk)
            # int32 high przy P=1 i dużym L (L² > 2³¹) — ValueError
            sites = rng_site.integers(0, self.h * self.L, size=blk, dtype=np.int64)
            U = rng_acc.random(blk)
            acc, att = self.sweep(sites, U, w4, w8, border)
            total_acc += acc
            total_att += att
            remaining -= blk
            last_sites = sites
        return total_acc, total_att, last_sites

    def energy_magnetization(self) -> tuple[float, float]:
        e_loc, m_loc = local_energy_magnetization(self.spins, self.L)
        loc = np.array([e_loc, m_loc], dtype=np.float64)
        tot = np.empty(2, dtype=np.float64)
        self.comm.Allreduce(loc, tot, op=MPI.SUM)
        return float(tot[0]), float(tot[1])

    def gather(self) -> np.ndarray | None:
        local = self.spins[1:-1]
        if self.P == 1:
            return local.copy() if self.rank == 0 else None
        if local.size > 2**31 - 1:
            return None
        if self.rank == 0:
            full = np.empty((self.L, self.L), dtype=np.int8)
        else:
            full = None
        self.comm.Gather(local, full, root=0)
        return full


def main() -> None:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    args = parse_args()
    L = args.L
    if L % size != 0:
        if rank == 0:
            raise SystemExit(f"L={L} musi być podzielne przez P={size}")
        comm.Abort(1)
    h = L // size
    if h < 2:
        if rank == 0:
            raise SystemExit(f"Każdy pas musi mieć h>=2, mam h={h}")
        comm.Abort(1)

    border_mode = args.sync == "border"
    warmup_jit(L=min(8, L), h=min(4, h))
    comm.Barrier()

    root = np.random.SeedSequence(args.seed)
    ss_site, ss_init, ss_acc = root.spawn(3)
    rng_site = np.random.default_rng(ss_site)
    rng_init = np.random.default_rng(ss_init.spawn(size)[rank])
    rng_acc = np.random.default_rng(ss_acc.spawn(size)[rank])

    strip = Strip(comm, L, args.init, rng_init)
    w4 = float(np.exp(-4.0 * args.beta))
    w8 = float(np.exp(-8.0 * args.beta))

    measure_every = args.measure_every or args.steps
    snap_every = args.snapshot_every
    history_E: list[float] = []
    history_M: list[float] = []
    history_t: list[int] = []
    snapshots: list[np.ndarray] = []
    snap_ts: list[int] = []

    total_accepted = 0
    total_attempted = 0
    last_sites: np.ndarray | None = None

    if rank == 0 and not args.quiet:
        print(
            f"L={L} P={size} h={h} steps={args.steps} beta={args.beta} sync={args.sync}",
            flush=True,
        )

    comm.Barrier()
    strip.t_comm = 0.0
    strip.n_sync = 0
    strip.n_msgs = 0
    t0 = MPI.Wtime()
    done = 0
    if measure_every > 0 and measure_every < args.steps:
        e, m = strip.energy_magnetization()
        if rank == 0:
            history_E.append(e)
            history_M.append(m)
            history_t.append(0)

    while done < args.steps:
        n_step = args.steps - done
        if args.measure_every > 0:
            n_step = min(n_step, measure_every)
        acc, att, last_sites = strip.run_mcs(
            n_step,
            rng_site,
            rng_acc,
            args.chunk,
            w4,
            w8,
            border_mode,
        )
        total_accepted += acc
        total_attempted += att
        done += n_step

        if args.measure_every > 0 and done % measure_every == 0:
            e, m = strip.energy_magnetization()
            if rank == 0:
                history_E.append(e)
                history_M.append(m)
                history_t.append(done)

        if snap_every and done % snap_every == 0:
            snap = strip.gather()
            if rank == 0 and snap is not None:
                snapshots.append(snap)
                snap_ts.append(done)

    t_loop = MPI.Wtime() - t0
    wall_time = comm.allreduce(t_loop, op=MPI.MAX)
    comm_time = strip.t_comm
    n_sync = strip.n_sync
    n_msgs = strip.n_msgs

    energy, magnetization = strip.energy_magnetization()
    if measure_every == args.steps or args.measure_every == 0:
        if rank == 0:
            if not history_t or history_t[-1] != args.steps:
                history_E.append(energy)
                history_M.append(magnetization)
                history_t.append(args.steps)

    acc_global = comm.allreduce(total_accepted, op=MPI.SUM)
    att_global = comm.allreduce(total_attempted, op=MPI.SUM)

    lattice = strip.gather()

    if rank != 0:
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    workers = size
    accept_rate = acc_global / max(att_global, 1)
    stride = max(1, L // 2048)
    lattice_out = np.array([], dtype=np.int8)
    if lattice is not None:
        lattice_out = lattice[::stride, ::stride].astype(np.int8)

    rows_out = np.array([], dtype=np.int32)
    cols_out = np.array([], dtype=np.int32)
    if last_sites is not None and len(last_sites) > 0:
        local_row = last_sites // L
        cols_out = (last_sites % L).astype(np.int32)
        rows_out = (rank * h + local_row).astype(np.int32)

    np.savez_compressed(
        args.out_dir / "data.npz",
        lattice=lattice_out,
        history_t=np.array(history_t, dtype=np.int32),
        history_E=np.array(history_E, dtype=np.float64),
        history_M=np.array(history_M, dtype=np.float64),
        snapshot_ts=np.array(snap_ts, dtype=np.int32),
        snapshots=(
            np.stack(snapshots, axis=0).astype(np.int8)
            if snapshots
            else np.zeros((0, L, L), dtype=np.int8)
        ),
        rows=rows_out,
        cols=cols_out,
        lattice_stride=stride if lattice is not None else 1,
    )

    N = L * L
    meta = {
        "platform": args.platform,
        "L": L,
        "steps": args.steps,
        "beta": args.beta,
        "sync": args.sync,
        "seed": args.seed,
        "init": args.init,
        "workers": workers,
        "mpi_size": size,
        "h": h,
        "wall_time": wall_time,
        "compute_time_rank0": max(0.0, wall_time - comm_time),
        "comm_time_rank0": comm_time,
        "n_sync": n_sync,
        "n_msgs": n_msgs,
        "sync_per_mcs": n_sync / args.steps,
        "msgs_per_mcs": n_msgs / args.steps,
        "energy": float(energy),
        "energy_per_spin": float(energy) / N,
        "magnetization": float(magnetization),
        "accept_rate": float(accept_rate),
        "attempts_local_sum": int(att_global),
        "accepted_sum": int(acc_global),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"L={L} P={workers} sync={args.sync} wall={wall_time:.4f}s "
        f"E={energy:.2f} M={magnetization:.0f} sync/MCS={meta['sync_per_mcs']:.1f}"
    )
    print(f"Zapisano: {args.out_dir}")


if __name__ == "__main__":
    main()