#!/usr/bin/env python3
"""Rysuje wykresy z JSON-a Google Benchmark - czas operacji w funkcji rozmiaru tablicy.

Wolane automatycznie z production.sh po ./bench.bexe, ale dziala tez samodzielnie:
    python3 scripts/bench_plot.py _bench/results/bench.json _bench/results/bench.png

Bierze tylko agregaty (mean/median/stddev/cv), wiec benchmark musi byc zarejestrowany
z ->Repetitions(N) i z argumentem rozmiaru (->Range() / ->DenseRange()).
"""

import json
import sys
from collections import OrderedDict

import matplotlib

matplotlib.use("Agg")  # w kontenerze nie ma X11 - renderujemy wprost do pliku

import matplotlib.pyplot as plt

WANTED_AGGREGATES = ("mean", "median", "stddev", "cv")

MATRIX_BENCH_FAMILIES = frozenset(
    {
        "BM_matrix_square_multiply",
        "BM_matrix_multiply_row_by_column",
        "BM_attention",
    }
)

FAMILY_LABELS = {
    "BM_matrix_square_multiply": "mnożenie (N×N)·(N×N)",
    "BM_matrix_multiply_row_by_column": "K(N×N)·Q(N×1)",
    "BM_attention": "attention",
}

BYTES_PER_FLOAT = 4


def size_from_run_name(run_name):
    """Z 'BM_x/72/...' albo 'BM_x/N:1024/...' wyciaga rozmiar N na osi X."""
    for part in run_name.split("/")[1:]:
        if part.isdigit():
            return int(part)
        if ":" in part:
            suffix = part.split(":", 1)[1]
            if suffix.isdigit():
                return int(suffix)
    return None


def peak_buffer_bytes(family, n):
    """Szacunek buforów float utrzymywanych w pętli (bez narzutu std::vector)."""
    nf = n * n
    if family == "BM_matrix_square_multiply":
        return 3 * nf * BYTES_PER_FLOAT
    if family == "BM_matrix_multiply_row_by_column":
        return (2 * nf + 2 * n) * BYTES_PER_FLOAT
    if family == "BM_attention":
        return (2 * nf + 4 * n) * BYTES_PER_FLOAT
    return 0


def counter_value_to_bytes(entry, key):
    """Odczyt licznika z wiersza JSON (B lub KiB w nazwie pola)."""
    if key not in entry:
        return None
    value = float(entry[key])
    unit_key = f"{key}_unit"
    unit = entry.get(unit_key, "")
    if unit == "KiB":
        return value * 1024.0
    if unit == "MiB":
        return value * 1024.0 * 1024.0
    if unit == "kB":
        return value * 1000.0
    return value


def load_measurements(json_path):
    with open(json_path, encoding="utf-8") as handle:
        raw = json.load(handle)

    families = OrderedDict()
    memory_mib = OrderedDict()
    unit = "ns"

    for entry in raw.get("benchmarks", []):
        aggregate = entry.get("aggregate_name")
        family = entry["run_name"].split("/")[0]
        if family not in MATRIX_BENCH_FAMILIES:
            continue

        size = size_from_run_name(entry["run_name"])
        if size is None:
            continue

        if entry.get("run_type") != "iteration" or entry.get("aggregate_name"):
            pass
        else:
            rss = counter_value_to_bytes(entry, "rss_B") or counter_value_to_bytes(entry, "rss")
            peak_buf = counter_value_to_bytes(entry, "peak_buf_B") or counter_value_to_bytes(entry, "peak_buf")
            slot = memory_mib.setdefault(family, {}).setdefault(size, {"rss": [], "peak_buf": []})
            if rss is not None and rss > 0:
                slot["rss"].append(rss)
            if peak_buf is not None and 0 < peak_buf < 16 * 1024 * 1024 * 1024:
                slot["peak_buf"].append(peak_buf)

        if aggregate not in WANTED_AGGREGATES:
            continue

        unit = entry.get("time_unit", unit)
        families.setdefault(family, {}).setdefault(size, {})[aggregate] = entry["real_time"]

    memory_mib_flat = OrderedDict()
    for family in families:
        memory_mib_flat[family] = {}
        raw_slots = memory_mib.get(family, {})
        for size in families[family]:
            slot = raw_slots.get(size, {})
            rss_list = slot.get("rss", [])
            peak_list = slot.get("peak_buf", [])
            model_mib = peak_buffer_bytes(family, size) / (1024.0 * 1024.0)
            if rss_list:
                memory_mib_flat[family][size] = max(rss_list) / (1024.0 * 1024.0)
            elif peak_list:
                peak_b = max(peak_list)
                ratio = peak_b / max(model_mib * 1024 * 1024, 1)
                memory_mib_flat[family][size] = (
                    model_mib if ratio > 4 or ratio < 0.25 else peak_b / (1024.0 * 1024.0)
                )
            else:
                memory_mib_flat[family][size] = model_mib

    return families, memory_mib_flat, unit, raw.get("context", {})


def human_bytes(value):
    for suffix in ("B", "KiB", "MiB"):
        if value < 1024 or suffix == "MiB":
            return f"{value:.0f} {suffix}"
        value /= 1024.0
    return f"{value:.0f} MiB"


def context_caption(context):
    bits = []

    if context.get("host_name"):
        bits.append(str(context["host_name"]))

    cpus = context.get("num_cpus")
    mhz = context.get("mhz_per_cpu")
    if cpus and mhz:
        bits.append(f"{cpus} x {float(mhz):.0f} MHz")

    caches = []
    for cache in context.get("caches", []):
        level = cache.get("level")
        kind = str(cache.get("type", ""))
        name = f"L{level}" + ("d" if kind == "Data" else "i" if kind == "Instruction" else "")
        caches.append(f"{name} {human_bytes(float(cache.get('size', 0)))}")
    if caches:
        bits.append(" / ".join(caches))

    if context.get("date"):
        bits.append(str(context["date"]))
    if context.get("cpu_scaling_enabled"):
        bits.append("CPU scaling ON - pomiary zaszumione")

    return "Google Benchmark  ·  " + "  ·  ".join(bits)


def short_name(family):
    if family in FAMILY_LABELS:
        return FAMILY_LABELS[family]
    return family[3:] if family.startswith("BM_") else family


def configure_matrix_xticks(axes, families):
    all_sizes = sorted({size for by_size in families.values() for size in by_size})
    if not all_sizes:
        return
    for axis in axes:
        axis.set_xscale("linear")
        axis.set_xticks(all_sizes)
        axis.set_xticklabels([str(s) for s in all_sizes])


def symmetric_stddev_bars(means, stddevs):
    """Wąsy góra/dół = ±stddev (dół obcięty, żeby na log nie zejść <= 0)."""
    lower = []
    upper = []
    for mean, std in zip(means, stddevs):
        floor = max(mean * 1e-9, 1e-12)
        lower.append(min(std, max(0.0, mean - floor)))
        upper.append(std)
    return lower, upper


def print_table(families, memory_mib, unit):
    names = list(families)
    sizes = sorted({size for by_size in families.values() for size in by_size})
    column = 26

    print(f"\nSredni czas jednej operacji [{unit}] - mean +/- stddev z powtorzen\n")
    print("N".ljust(6) + "".join(short_name(name).ljust(column) for name in names))
    print("(N = bok macierzy: init_sizes(N, N))\n")

    for size in sizes:
        row = str(size).ljust(6)
        for name in names:
            stats = families[name].get(size, {})
            cell = "-"
            if "mean" in stats:
                cell = f"{stats['mean']:.3f} +/- {stats.get('stddev', 0.0):.3f}"
            row += cell.ljust(column)
        print(row)

    print("\nSzac. pamiec [MiB] (RSS z benchmarku albo peak_buf)\n")
    print("N".ljust(6) + "".join(short_name(name).ljust(column) for name in names))
    for size in sizes:
        row = str(size).ljust(6)
        for name in names:
            mib = memory_mib.get(name, {}).get(size)
            cell = f"{mib:.2f}" if mib is not None else "-"
            row += cell.ljust(column)
        print(row)


def plot(families, memory_mib, unit, context, png_path):
    figure, (axis_time, axis_mem) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    for family, by_size in families.items():
        sizes = sorted(by_size)
        label = short_name(family)

        means = [by_size[size].get("mean", 0.0) for size in sizes]
        stddevs = [by_size[size].get("stddev", 0.0) for size in sizes]
        err_lo, err_hi = symmetric_stddev_bars(means, stddevs)

        axis_time.errorbar(
            sizes,
            means,
            yerr=[err_lo, err_hi],
            fmt="o-",
            linewidth=1.4,
            markersize=7,
            capsize=5,
            capthick=1.4,
            elinewidth=1.4,
            markeredgewidth=1.0,
            label=label,
        )

        mem_sizes = sorted(memory_mib.get(family, {}))
        mem_vals = [memory_mib[family][s] for s in mem_sizes]
        axis_mem.plot(mem_sizes, mem_vals, marker="s", linewidth=1.4, markersize=6, label=label)

    axis_time.set_title("Matrix — czas (wąsy: ±1 stddev z powtórzeń)")
    axis_time.set_xlabel("N — bok macierzy (WIDTH × HEIGHT = N × N)")
    axis_time.set_ylabel(f"Czas — środek wąsa = mean [{unit}]")
    axis_time.set_yscale("log")

    axis_mem.set_title("Pamięć — max RSS procesu (albo szac. buforów float)")
    axis_mem.set_xlabel("N — bok macierzy (WIDTH × HEIGHT = N × N)")
    axis_mem.set_ylabel("Pamiec [MiB]")
    axis_mem.set_yscale("log")

    configure_matrix_xticks((axis_time, axis_mem), families)

    for axis in (axis_time, axis_mem):
        axis.grid(True, which="both", linewidth=0.3, alpha=0.5)
        axis.legend(fontsize=8)

    figure.suptitle(context_caption(context), fontsize=9, y=0.02)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(png_path, dpi=140)


def main(argv):
    if len(argv) != 3:
        print("uzycie: bench_plot.py <bench.json> <wykres.png>", file=sys.stderr)
        return 2

    json_path, png_path = argv[1], argv[2]
    families, memory_mib, unit, context = load_measurements(json_path)

    if not families:
        print(
            "bench_plot.py - brak agregatow macierzowych (BM_matrix_*, BM_attention) "
            "z ->Range(N) i ->Repetitions(); zbuduj: ./docker/compile.sh -b, potem ./docker/run.sh -b",
            file=sys.stderr,
        )
        return 1

    print_table(families, memory_mib, unit)
    plot(families, memory_mib, unit, context, png_path)
    print(f"\nWykres: {png_path}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))