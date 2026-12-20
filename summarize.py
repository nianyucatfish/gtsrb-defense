"""Recompute the metrics shown in the GTSRB defense evaluation."""
import csv
from pathlib import Path
from statistics import mean, stdev

RESULTS = Path(__file__).resolve().parent / "reference"


def read_rows(path):
    with (RESULTS / path).open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def percentage(rows, numerator, denominator):
    return 100 * sum(int(row[numerator]) for row in rows) / sum(
        int(row[denominator]) for row in rows
    )


def describe(values):
    return f"{mean(values):.2f} ± {stdev(values):.2f}"


def main():
    jpeg = [read_rows(f"jpeg_multiseed/edge_seed{seed}.csv") for seed in range(3)]
    print("JPEG validation (%) | CA | ASR")
    for quality in ("none", "95", "75", "50"):
        groups = [[row for row in seed if row["quality"] == quality] for seed in jpeg]
        ca = [percentage(rows, "clean_correct", "n") for rows in groups]
        asr = [percentage(rows, "target_hits", "attack_n") for rows in groups]
        print(quality, describe(ca), describe(asr), sep=" | ")

    standard = [row for row in jpeg[0] if row["quality"] == "75"]
    adaptive = [
        row for row in read_rows("adaptive_jpeg_validation_seed0.csv")
        if row["jpeg_quality"] == "75"
    ]
    print("\nSeed 0, Q75 ASR (%) | standard | adaptive")
    print(
        f'{percentage(standard, "target_hits", "attack_n"):.2f} | '
        f'{percentage(adaptive, "attack_success", "attack_total"):.2f}'
    )

    pruning = read_rows("pruning_fixed_seeds12.csv")
    ca_change, asr_drop = [], []
    for seed in ("1", "2"):
        before, after = sorted(
            (row for row in pruning if row["model"] == "adaptive" and row["seed"] == seed),
            key=lambda row: int(row["pruned"]),
        )
        ca_change.append(percentage([after], "correct", "n") - percentage([before], "correct", "n"))
        asr_drop.append(
            percentage([before], "hits", "non_target") - percentage([after], "hits", "non_target")
        )
    print("\nPruning validation (percentage points) | ASR drop | CA change")
    print(describe(asr_drop), describe(ca_change), sep=" | ")

    nad = read_rows("nad_formal_adaptive.csv")
    print("\nNAD official test (%) | CA | ASR")
    for condition in ("before", "NAD"):
        rows = [row for row in nad if row["condition"] == condition]
        ca = [percentage([row], "correct", "total") for row in rows]
        asr = [percentage([row], "hits", "non_target") for row in rows]
        print(condition, describe(ca), describe(asr), sep=" | ")


if __name__ == "__main__":
    main()
