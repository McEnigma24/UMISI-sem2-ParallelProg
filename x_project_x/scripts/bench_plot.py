#!/usr/bin/env python3
"""Wykres latency + throughput (GFLOP/s) z JSON-a Google Benchmark.

    python3 scripts/bench_plot.py _bench/results/bench.json _bench/results/bench.png

Generuje:
  - jeden wspólny wykres (<wykres.png>) — wszystkie operacje i wersje;
  - osobny wykres per operacja (<stem>_<operacja>.png), np. bench_attention.png.

Wersje tej samej operacji: BM_<operacja>__<wersja> (np. BM_attention__cuda_tiled).
Brak ``__`` oznacza wersję domyślną.

Wymaga ->Repetitions(), ->Range(N) oraz SetItemsProcessed(flops) w benchmarkach.
"""

import json
import sys
from collections import OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

WANTED_AGGREGATES = ("mean", "median", "stddev", "cv")

OPERATION_LABELS = {
    "BM_matrix_square_multiply": "mnożenie (N×N)·(N×N)",
    "BM_matrix_multiply_row_by_column": "K(N×N)·Q(N×1)",
    "BM_attention": "attention",
}

VARIANT_MARKERS = ("o", "s", "^", "D", "v", "P", "*", "X")
VARIANT_LINESTYLES = ("-", "--", "-.", ":")

GFLOPS_SCALE = 1e9


def split_family(family):
    if "__" in family:
        operation, variant = family.split("__", 1)
        return operation, variant
    return family, ""


def operation_slug(operation):
    if operation.startswith("BM_"):
        return operation[3:]
    return operation


def series_key(operation, variant):
    return (operation, variant)


def short_name(operation):
    if operation in OPERATION_LABELS:
        return OPERATION_LABELS[operation]
    return operation_slug(operation)


def series_label(operation, variant):
    base = short_name(operation)
    if variant:
        return f"{base} [{variant}]"
    return base


def variant_display_name(variant):
    return variant if variant else "domyślna"


def size_from_run_name(run_name):
    for part in run_name.split("/")[1:]:
        if part.isdigit():
            return int(part)
        if ":" in part:
            suffix = part.split(":", 1)[1]
            if suffix.isdigit():
                return int(suffix)
    return None


def load_measurements(json_path):
    with open(json_path, encoding="utf-8") as handle:
        raw = json.load(handle)

    latency = OrderedDict()
    throughput_gflops = OrderedDict()
    unit = "ns"

    for entry in raw.get("benchmarks", []):
        aggregate = entry.get("aggregate_name")
        if aggregate not in WANTED_AGGREGATES:
            continue

        family = entry["run_name"].split("/")[0]
        if not family.startswith("BM_"):
            continue

        size = size_from_run_name(entry["run_name"])
        if size is None:
            continue

        operation, variant = split_family(family)
        key = series_key(operation, variant)

        unit = entry.get("time_unit", unit)
        latency.setdefault(key, {}).setdefault(size, {})[aggregate] = entry["real_time"]

        if "items_per_second" in entry:
            throughput_gflops.setdefault(key, {}).setdefault(size, {})[aggregate] = (
                float(entry["items_per_second"]) / GFLOPS_SCALE
            )

    return latency, throughput_gflops, unit, raw.get("context", {})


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


def configure_matrix_xticks(axes, series_dict):
    all_sizes = sorted({size for by_size in series_dict.values() for size in by_size})
    if not all_sizes:
        return
    for axis in axes:
        axis.set_xscale("linear")
        axis.set_xticks(all_sizes)
        axis.set_xticklabels([str(s) for s in all_sizes])


def symmetric_stddev_bars(means, stddevs):
    lower = []
    upper = []
    for mean, std in zip(means, stddevs):
        floor = max(mean * 1e-9, 1e-12)
        lower.append(min(std, max(0.0, mean - floor)))
        upper.append(std)
    return lower, upper


def plot_errorbar_series(axis, sizes, by_size, label, *, color=None, marker="o", linestyle="-"):
    means = [by_size[size].get("mean", 0.0) for size in sizes]
    stddevs = [by_size[size].get("stddev", 0.0) for size in sizes]
    err_lo, err_hi = symmetric_stddev_bars(means, stddevs)
    axis.errorbar(
        sizes,
        means,
        yerr=[err_lo, err_hi],
        fmt=marker + linestyle,
        color=color,
        linewidth=1.4,
        markersize=7,
        capsize=5,
        capthick=1.4,
        elinewidth=1.4,
        markeredgewidth=1.0,
        label=label,
    )


def unique_operations(latency):
    seen = []
    for operation, _ in latency:
        if operation not in seen:
            seen.append(operation)
    return seen


def unique_variants(latency):
    seen = []
    for _, variant in latency:
        if variant not in seen:
            seen.append(variant)
    return seen


def filter_series(latency, throughput_gflops, operation=None):
    if operation is None:
        return latency, throughput_gflops
    lat = OrderedDict((key, val) for key, val in latency.items() if key[0] == operation)
    thr = OrderedDict((key, val) for key, val in throughput_gflops.items() if key[0] == operation)
    return lat, thr


def per_operation_png_path(combined_png_path, operation):
    path = Path(combined_png_path)
    return str(path.with_name(f"{path.stem}_{operation_slug(operation)}{path.suffix}"))


def print_table_latency(latency, unit):
    keys = list(latency)
    sizes = sorted({size for by_size in latency.values() for size in by_size})
    column = 30

    print(f"\nLatency [{unit}] — mean +/- stddev\n")
    print("N".ljust(6) + "".join(series_label(op, var).ljust(column) for op, var in keys))
    print("(N = bok macierzy: init_sizes(N, N))\n")

    for size in sizes:
        row = str(size).ljust(6)
        for key in keys:
            stats = latency[key].get(size, {})
            cell = "-"
            if "mean" in stats:
                cell = f"{stats['mean']:.3f} +/- {stats.get('stddev', 0.0):.3f}"
            row += cell.ljust(column)
        print(row)


def print_table_throughput(throughput_gflops):
    if not throughput_gflops:
        print("\nThroughput [GFLOP/s]: brak items_per_second w JSON (zbuduj ponownie bench.bexe)\n")
        return

    keys = list(throughput_gflops)
    sizes = sorted({size for by_size in throughput_gflops.values() for size in by_size})
    column = 30

    print("\nThroughput [GFLOP/s] — mean +/- stddev (z items_per_second)\n")
    print("N".ljust(6) + "".join(series_label(op, var).ljust(column) for op, var in keys))

    for size in sizes:
        row = str(size).ljust(6)
        for key in keys:
            stats = throughput_gflops.get(key, {}).get(size, {})
            cell = "-"
            if "mean" in stats:
                cell = f"{stats['mean']:.4f} +/- {stats.get('stddev', 0.0):.4f}"
            row += cell.ljust(column)
        print(row)


def plot_figure(latency, throughput_gflops, unit, context, png_path, *, figure_title, combined_view):
    figure, (axis_lat, axis_thr) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    operations = unique_operations(latency)
    variants = unique_variants(latency)
    op_colors = {op: plt.cm.tab10(i % 10) for i, op in enumerate(operations)}
    variant_marker = {v: VARIANT_MARKERS[i % len(VARIANT_MARKERS)] for i, v in enumerate(variants)}
    variant_linestyle = {v: VARIANT_LINESTYLES[i % len(VARIANT_LINESTYLES)] for i, v in enumerate(variants)}

    for (operation, variant), by_size in latency.items():
        sizes = sorted(by_size)
        if combined_view:
            label = series_label(operation, variant)
            color = op_colors[operation]
            marker = variant_marker[variant]
            linestyle = variant_linestyle[variant]
        else:
            label = variant_display_name(variant)
            color = op_colors.get(operation, plt.cm.tab10(0))
            marker = variant_marker[variant]
            linestyle = variant_linestyle[variant]

        plot_errorbar_series(
            axis_lat,
            sizes,
            by_size,
            label,
            color=color,
            marker=marker,
            linestyle=linestyle,
        )

    has_throughput = bool(throughput_gflops)
    if has_throughput:
        for (operation, variant), by_size in throughput_gflops.items():
            sizes = sorted(by_size)
            if combined_view:
                label = series_label(operation, variant)
                color = op_colors[operation]
                marker = variant_marker[variant]
                linestyle = variant_linestyle[variant]
            else:
                label = variant_display_name(variant)
                color = op_colors.get(operation, plt.cm.tab10(0))
                marker = variant_marker[variant]
                linestyle = variant_linestyle[variant]

            plot_errorbar_series(
                axis_thr,
                sizes,
                by_size,
                label,
                color=color,
                marker=marker,
                linestyle=linestyle,
            )
    else:
        axis_thr.text(
            0.5,
            0.5,
            "Brak items_per_second w JSON.\nUruchom: ./docker/run.sh -b",
            ha="center",
            va="center",
            transform=axis_thr.transAxes,
            fontsize=11,
        )
        axis_thr.set_xticks([])
        axis_thr.set_yticks([])

    axis_lat.set_title("Latency (wąsy: ±1 stddev z powtórzeń)")
    axis_lat.set_xlabel("N — bok macierzy (WIDTH × HEIGHT = N × N)")
    axis_lat.set_ylabel(f"Czas — mean [{unit}]")
    axis_lat.set_yscale("log")

    axis_thr.set_title("Throughput (wąsy: ±1 stddev z powtórzeń)")
    axis_thr.set_xlabel("N — bok macierzy (WIDTH × HEIGHT = N × N)")
    if has_throughput:
        axis_thr.set_ylabel("GFLOP/s — mean (items_per_second / 1e9)")
        axis_thr.set_yscale("log")

    configure_matrix_xticks((axis_lat, axis_thr), latency)

    for axis in (axis_lat, axis_thr):
        axis.grid(True, which="both", linewidth=0.3, alpha=0.5)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=8)

    title_bits = [figure_title, context_caption(context)] if figure_title else [context_caption(context)]
    figure.suptitle("  ·  ".join(title_bits), fontsize=9, y=0.02)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(png_path, dpi=140)
    plt.close(figure)


def generate_plots(latency, throughput_gflops, unit, context, combined_png_path):
    written = []

    plot_figure(
        latency,
        throughput_gflops,
        unit,
        context,
        combined_png_path,
        figure_title="Wszystkie operacje",
        combined_view=True,
    )
    written.append(combined_png_path)

    for operation in unique_operations(latency):
        op_lat, op_thr = filter_series(latency, throughput_gflops, operation)
        out_path = per_operation_png_path(combined_png_path, operation)
        plot_figure(
            op_lat,
            op_thr,
            unit,
            context,
            out_path,
            figure_title=short_name(operation),
            combined_view=False,
        )
        written.append(out_path)

    return written


def main(argv):
    if len(argv) != 3:
        print("uzycie: bench_plot.py <bench.json> <wykres.png>", file=sys.stderr)
        return 2

    json_path, png_path = argv[1], argv[2]
    latency, throughput_gflops, unit, context = load_measurements(json_path)

    if not latency:
        print(
            "bench_plot.py - brak agregatow BM_* z ->Range(N) i ->Repetitions(); "
            "zbuduj: ./docker/compile.sh -b, potem ./docker/run.sh -b",
            file=sys.stderr,
        )
        return 1

    print_table_latency(latency, unit)
    print_table_throughput(throughput_gflops)
    paths = generate_plots(latency, throughput_gflops, unit, context, png_path)

    print("\nWykresy:")
    for path in paths:
        print(f"  {path}")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))