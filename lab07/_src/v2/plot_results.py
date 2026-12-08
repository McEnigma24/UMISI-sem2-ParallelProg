#!/usr/bin/env python3
"""Wykresy i tabele do labu 7.

W katalogu labu skopiuj wyniki z Aresa i uruchom skrypt.
    scp -r plgaghkbaran@ares.cyfronet.pl:~/AR/lab07/results .
    python plot_results.py

Wykresy trafiają do figures/ (PNG i PDF), a tabele do tables/.
"""
import argparse
import csv
import glob
import math
import os
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator  # noqa: E402

INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894"]
MARKERS = ["o", "s", "^"]
SPIN_UP, SPIN_DOWN = "#257de0", "#ec4647"
REF = "#a8a8a8"
# Użyty węzeł Aresa ma 2 procesory po 24 rdzenie i 4 domeny NUMA po 12 rdzeni.
NUMA_CORES, SOCKET_CORES = 12, 24

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": AXIS, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "lines.linewidth": 1.8, "lines.markersize": 5.5, "lines.solid_capstyle": "round",
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def pl(x, fmt="g"):
    return format(x, fmt).replace(".", ",").replace("-", "−")


def pl_int(n):
    return f"{int(n):,}".replace(",", " ")


PLFMT = FuncFormatter(lambda v, _: pl(v))


def log10_axis(ax):
    """Na osi logarytmicznej podpisujemy 1, 2 i 5 w każdej dekadzie."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(PLFMT)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())


def procesy(n):
    n = int(n)
    if n == 1:
        return "1 proces"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return f"{n} procesy"
    return f"{n} procesów"


def save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  zapisano {outdir}/{name}.png i .pdf")


def p_axis(ax, Ps, label=True, show=None):
    """Zaznaczamy wszystkie zmierzone P. Lista show pozwala ograniczyć podpisy."""
    show = set(Ps if show is None else show)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(Ps))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v))}" if int(round(v)) in show else ""))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(True, which="major")
    if label:
        ax.set_xlabel("Liczba procesów P")


def ellipk(k):
    """Liczymy całkę K(k) metodą średniej arytmetyczno-geometrycznej."""
    a, b = 1.0, math.sqrt(1.0 - k * k)
    while abs(a - b) > 1e-15 * a:
        a, b = 0.5 * (a + b), math.sqrt(a * b)
    return math.pi / (2.0 * a)


# Wzory dla nieskończonej sieci przy J = 1 i k_B = 1.
def onsager_energy(beta):
    k = 2.0 * math.sinh(2 * beta) / math.cosh(2 * beta) ** 2
    t2 = math.tanh(2 * beta) ** 2
    return -1.0 / math.tanh(2 * beta) * (1.0 + 2.0 / math.pi * (2.0 * t2 - 1.0) * ellipk(k))


BETA_C = math.log(1 + math.sqrt(2)) / 2


def onsager_magnetization(beta):
    return (1.0 - math.sinh(2 * beta) ** -4) ** 0.125 if beta > BETA_C else 0.0


def load_snapshots(resdir):
    snaps = {}
    for f in glob.glob(os.path.join(resdir, "snap_b*.npz")):
        d = np.load(f)
        snaps[float(d["beta"])] = d
    order = [b for b in (1.0, 0.4, 4.0) if b in snaps] + sorted(b for b in snaps if b not in (1.0, 0.4, 4.0))
    return [(b, snaps[b]) for b in order]


def fig_snapshots(snaps, outdir):
    n = len(snaps)
    fig, axs = plt.subplots(1, n, figsize=(2.55 * n, 3.0))
    axs = np.atleast_1d(axs)
    cmap = ListedColormap([SPIN_DOWN, SPIN_UP])
    for ax, (beta, d) in zip(axs, snaps):
        s = d["spins"]
        ax.imshow(s, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(AXIS)
            sp.set_linewidth(0.8)
        ax.set_title(f"β = {pl(beta)}   (kT = {pl(1 / beta, '.3g')})")
        ax.set_xlabel(f"t = {pl_int(d['mcs'])} MCS,  m = {pl(s.mean(), '+.3f')}", color=INK2)
    L, P = int(snaps[0][1]["L"]), int(snaps[0][1]["P"])
    fig.legend(handles=[Patch(color=SPIN_UP, label="spin +1"), Patch(color=SPIN_DOWN, label="spin −1")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.13))
    fig.suptitle(f"Stan sieci {L}×{L} po długiej symulacji ({procesy(P)})", y=1.02)
    fig.tight_layout()
    save(fig, outdir, "fig1_stany_ukladu")


def fig_timeseries(snaps, outdir):
    fig, (ae, am) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for idx, (beta, d) in enumerate(snaps):
        t, e, m = d["t"], d["e"], d["m"]
        if len(t) == 0:
            continue
        sel = t > 0
        col = SERIES[idx % len(SERIES)]
        lab = f"β = {pl(beta)}"
        ae.plot(t[sel], e[sel], color=col, lw=1.4, label=lab)
        am.plot(t[sel], np.abs(m[sel]), color=col, lw=1.4, label=lab)
        ae.axhline(onsager_energy(beta), color=REF, lw=1, zorder=0)
        am.axhline(onsager_magnetization(beta), color=REF, lw=1, zorder=0)
    for ax in (ae, am):
        ax.set_xscale("log")
        ax.set_xlabel("t [MCS]")
        ax.yaxis.set_major_formatter(PLFMT)
    ae.set_ylabel("energia na spin e")
    am.set_ylabel("|m|, magnetyzacja na spin")
    ae.set_title("(a) Energia")
    am.set_title("(b) Magnetyzacja")
    handles, labels = ae.get_legend_handles_labels()
    handles.append(Line2D([], [], color=REF, lw=1))
    labels.append("rozwiązanie dokładne (Onsager, L → ∞)")
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, outdir, "fig2_przebiegi_e_m")


def block_mean(x, nblocks=10):
    blocks = np.array_split(np.asarray(x), nblocks)
    means = np.array([b.mean() for b in blocks])
    return means.mean(), means.std(ddof=1) / math.sqrt(len(means))


def table_verify(resdir, tabdir, t_eq=1000):
    rows = []
    for f in glob.glob(os.path.join(resdir, "verify_b*_P*.npz")):
        d = np.load(f)
        beta, P = float(d["beta"]), int(d["P"])
        sel = d["t"] >= t_eq
        e, de = block_mean(d["e"][sel])
        m, dm = block_mean(np.abs(d["m"][sel]))
        rows.append((beta, P, e, de, onsager_energy(beta), m, dm, onsager_magnetization(beta), int(d["L"])))
    if not rows:
        return
    rows.sort()
    os.makedirs(tabdir, exist_ok=True)
    md = ["| β | P | ⟨e⟩ symulacja | e Onsager | ⟨\\|m\\|⟩ symulacja | m Onsager (L → ∞) |",
          "|---|---|---|---|---|---|"]
    with open(os.path.join(tabdir, "weryfikacja_onsager.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["beta", "P", "L", "e_mean", "e_err", "e_onsager", "absm_mean", "absm_err", "m_onsager"])
        for beta, P, e, de, eo, m, dm, mo, L in rows:
            w.writerow([beta, P, L, f"{e:.5f}", f"{de:.5f}", f"{eo:.5f}", f"{m:.5f}", f"{dm:.5f}", f"{mo:.5f}"])
            md.append(f"| {pl(beta)} | {P} | {pl(e, '.4f')} ± {pl(de, '.4f')} | {pl(eo, '.4f')} "
                      f"| {pl(m, '.4f')} ± {pl(dm, '.4f')} | {pl(mo, '.4f')} |")
    text = "\n".join(md)
    with open(os.path.join(tabdir, "weryfikacja_onsager.md"), "w") as fh:
        fh.write(text + "\n")
    print(f"\nWeryfikacja (sieć {rows[0][8]}×{rows[0][8]}, średnie dla t ≥ {t_eq} MCS, błąd z 10 bloków):")
    print(text)


def load_timing(resdir):
    groups = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(resdir, "timing*.csv"))):
        with open(f) as fh:
            for r in csv.DictReader(fh):
                # Starsze wyniki mogą mieć kolumnę sync. Zostawiamy z nich tylko border.
                if r.get("sync", "border") != "border":
                    continue
                groups[(int(r["L"]), int(r["P"]))].append(r)
    stats = {}
    for key, rs in groups.items():
        t = np.array([float(r["time_s"]) for r in rs])
        stats[key] = dict(
            t=t.mean(), sd=t.std(ddof=1) if len(t) > 1 else 0.0, n=len(t),
            comm=np.mean([float(r["comm_mean_s"]) for r in rs]),
            mcs=int(rs[0]["mcs"]), nsync=np.mean([int(r["n_sync"]) for r in rs]),
            numba=all(r["numba"] == "1" for r in rs))
    return stats


def metrics(stats, L):
    Ps = sorted(P for (l, P) in stats if l == L)
    if 1 not in Ps:
        return None
    T = np.array([stats[(L, P)]["t"] for P in Ps])
    P = np.array(Ps, dtype=float)
    S = T[0] / T
    E = S / P
    with np.errstate(divide="ignore", invalid="ignore"):
        KF = np.where(P > 1, (1 / S - 1 / P) / (1 - 1 / P), np.nan)
    return dict(
        P=P, T=T, S=S, E=E, KF=KF,
        sd=np.array([stats[(L, p)]["sd"] for p in Ps]),
        comm=np.array([stats[(L, p)]["comm"] for p in Ps]),
        nsync=np.array([stats[(L, p)]["nsync"] for p in Ps]),
        n=np.array([stats[(L, p)]["n"] for p in Ps]),
        mcs=stats[(L, 1)]["mcs"])


def series_style(idx, L, mcs):
    return dict(color=SERIES[idx % len(SERIES)], marker=MARKERS[idx % len(MARKERS)],
                markeredgecolor="white", markeredgewidth=1.0,
                label=f"L = {pl_int(L)}  ({pl_int(mcs)} MCS)")


def fig_perf(stats, outdir):
    Ls = sorted({L for (L, P) in stats})
    allP = sorted({P for (L, P) in stats})
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8))
    (a_t, a_s), (a_e, a_k) = axs
    kf_all = []
    for idx, L in enumerate(Ls):
        m = metrics(stats, L)
        if m is None:
            print(f"  pomijam L={L}: brak pomiaru dla P = 1")
            continue
        kw = series_style(idx, L, m["mcs"])
        a_t.errorbar(m["P"], m["T"], yerr=m["sd"], elinewidth=1, capsize=0, **kw)
        a_s.plot(m["P"], m["S"], **kw)
        a_e.plot(m["P"], m["E"], **kw)
        a_k.plot(m["P"][1:], m["KF"][1:], **kw)
        kf_all.extend(m["KF"][1:])
    a_s.plot(allP, allP, color=REF, lw=1, zorder=0, label="idealne S = P")
    a_e.axhline(1.0, color=REF, lw=1, zorder=0)
    for ax in axs.flat:
        p_axis(ax, allP)
    p_axis(a_k, [p for p in allP if p > 1])
    log10_axis(a_t)
    a_t.set_ylabel("czas T(P) [s]")
    a_t.set_title("(a) Czas wykonania")
    a_s.set_yscale("log", base=2)
    a_s.yaxis.set_major_formatter(PLFMT)
    a_s.set_ylabel("S(P) = T(1) / T(P)")
    a_s.set_title("(b) Przyspieszenie")
    a_e.set_ylim(0, max(1.1, a_e.get_ylim()[1]))
    a_e.yaxis.set_major_formatter(PLFMT)
    a_e.set_ylabel("E(P) = S(P) / P")
    a_e.set_title("(c) Efektywność")
    kf_min, kf_max = min(kf_all + [0.0]), max(kf_all + [0.0])
    pad = 0.08 * (kf_max - kf_min if kf_max > kf_min else 1.0)
    a_k.set_ylim(kf_min - pad if kf_min < 0 else 0, kf_max + pad)
    a_k.axhline(0.0, color=REF, lw=1, zorder=0)
    a_k.yaxis.set_major_formatter(PLFMT)
    a_k.set_ylabel("e(P)")
    a_k.set_title("(d) Metryka Karpa-Flatta")
    handles, labels = a_s.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Wydajność w funkcji liczby procesów", y=0.995)
    save(fig, outdir, "fig3_wydajnosc")


def fig_comm(stats, outdir):
    allP = sorted({P for (L, P) in stats})
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    for idx, L in enumerate(sorted({L for (L, P) in stats})):
        m = metrics(stats, L)
        if m is None:
            continue
        ax.plot(m["P"][1:], 100 * m["comm"][1:] / m["T"][1:], **series_style(idx, L, m["mcs"]))
    p_axis(ax, [p for p in allP if p > 1])
    ax.set_ylim(0, 100)
    for x in (NUMA_CORES, SOCKET_CORES):
        ax.axvline(x, color=REF, lw=1, zorder=0)
    ax.set_ylabel("komunikacja + czekanie [% czasu]")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=REF, lw=1))
    labels.append(f"granice: węzeł NUMA (P = {NUMA_CORES}), procesor (P = {SOCKET_CORES})")
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.17))
    fig.tight_layout()
    save(fig, outdir, "fig4_udzial_komunikacji")


def tables_perf(stats, tabdir):
    os.makedirs(tabdir, exist_ok=True)
    md = ["| L | P | T [s] | S | E | e (Karp-Flatt) | synchr. / MCS | komunikacja [%] |",
          "|---|---|---|---|---|---|---|---|"]
    rows = []
    model = ["", "| L | czas 1 próby (P = 1) | koszt 1 synchronizacji | ile to prób | T(P) ≈ A/P + C: C | S max ≈ T(1)/C |",
             "|---|---|---|---|---|---|"]
    for L in sorted({L for (L, P) in stats}):
        m = metrics(stats, L)
        if m is None:
            continue
        for i, P in enumerate(m["P"]):
            kf = "" if P == 1 else pl(m["KF"][i], ".3f")
            md.append(f"| {pl_int(L)} | {int(P)} | {pl(m['T'][i], '.3f')} ± {pl(m['sd'][i], '.3f')} "
                      f"| {pl(m['S'][i], '.2f')} | {pl(m['E'][i], '.2f')} | {kf} "
                      f"| {pl(m['nsync'][i] / m['mcs'], '.1f')} | {pl(100 * m['comm'][i] / m['T'][i], '.0f')} |")
            rows.append([L, int(P), m["mcs"], int(m["n"][i]), f"{m['T'][i]:.6f}", f"{m['sd'][i]:.6f}",
                         f"{m['S'][i]:.4f}", f"{m['E'][i]:.4f}", "" if P == 1 else f"{m['KF'][i]:.5f}",
                         f"{m['nsync'][i] / m['mcs']:.2f}", f"{m['comm'][i] / m['T'][i]:.4f}"])
        # W modelu T(P) = A/P + C zakładamy stały łączny narzut synchronizacji.
        sel = m["P"] > 1
        if sel.sum() >= 2:
            X = np.column_stack([1 / m["P"][sel], np.ones(sel.sum())])
            (A, C), *_ = np.linalg.lstsq(X, m["T"][sel], rcond=None)
            t_try = m["T"][0] / (m["mcs"] * L * L)
            if C <= 0:  # Koszt synchronizacji ma sens tylko dla C > 0.
                model.append(f"| {pl_int(L)} | {pl(t_try * 1e9, '.0f')} ns | nie dotyczy "
                             f"| (przyspieszenie superliniowe) | | |")
                continue
            t_sync = C / np.mean(m["nsync"][sel])
            model.append(f"| {pl_int(L)} | {pl(t_try * 1e9, '.0f')} ns | {pl(t_sync * 1e6, '.2f')} µs "
                         f"| {pl(t_sync / t_try, '.0f')} | {pl(C, '.2f')} s | {pl(m['T'][0] / C, '.1f')} |")
    text = "\n".join(md + model)
    with open(os.path.join(tabdir, "wydajnosc.md"), "w") as fh:
        fh.write(text + "\n")
    with open(os.path.join(tabdir, "wydajnosc.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["L", "P", "mcs", "n_rep", "T_mean_s", "T_sd_s", "S", "E", "karp_flatt",
                    "sync_per_mcs", "comm_fraction"])
        w.writerows(rows)
    print("\n" + text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--tables", default="tables")
    a = ap.parse_args()

    snaps = load_snapshots(a.results)
    if snaps:
        print("Stany układu i przebiegi:")
        fig_snapshots(snaps, a.figures)
        fig_timeseries(snaps, a.figures)
    table_verify(a.results, a.tables)

    stats = load_timing(a.results)
    if stats:
        if not all(v["numba"] for v in stats.values()):
            print("UWAGA: część pomiarów była bez Numby (numba=0), czasy nie są porównywalne!")
        print("\nWydajność:")
        fig_perf(stats, a.figures)
        fig_comm(stats, a.figures)
        tables_perf(stats, a.tables)


if __name__ == "__main__":
    main()
