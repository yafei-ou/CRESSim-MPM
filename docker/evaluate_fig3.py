"""Compare measured per-step times with Fig. 3 of the paper (RTX 4090).

The paper values were read from the vector drawing of Fig. 3 (arXiv v3). The
criterion uses only quantities that do not need the same card: linear growth,
the order of the solvers and their ratios.
"""
import statistics
import sys
from collections import defaultdict

SIZES = [1000, 125000, 287496, 456533, 592704, 753571, 1000000]
PAPER = {
    "MLS": [2.09, 5.18, 8.98, 12.96, 17.12, 20.49, 28.45],
    "PB10": [2.25, 5.48, 9.74, 14.36, 17.81, 21.86, 28.50],
    "PB20": [2.45, 9.26, 17.50, 26.37, 33.91, 42.94, 55.88],
    "STD": [2.16, 7.05, 14.00, 20.51, 25.69, 31.59, 42.66],
}
RATIOS = [("PB20", "PB10"), ("PB10", "MLS"), ("STD", "MLS")]
TOLERANCE = 0.30
MIN_R2 = 0.98


def r_squared(xs, ys):
    mean_x, mean_y = statistics.mean(xs), statistics.mean(ys)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    sxx = sum((x - mean_x) ** 2 for x in xs)
    syy = sum((y - mean_y) ** 2 for y in ys)
    return sxy * sxy / (sxx * syy)


def load(path):
    data = defaultdict(list)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("FIG3,"):
                _, label, solver, count, _, wall, _ = line.strip().split(",")
                nearest = min(SIZES, key=lambda s: abs(s - int(count)))
                data[label, solver, nearest].append((int(count), float(wall)))
    return data


def judge(label, data):
    median = {}
    print(f"\n[fig3] {label}: ms per 0.02 s step, median (min-max) of the runs | paper, RTX 4090")
    for solver, paper in PAPER.items():
        for size, ref in zip(SIZES, paper):
            runs = [wall for _, wall in data[label, solver, size]]
            count = data[label, solver, size][0][0]
            median[solver, size] = statistics.median(runs)
            print(f"[fig3] {label:7s} {solver:5s} {count:8d} particles: {median[solver, size]:7.2f} "
                  f"({min(runs):.2f}-{max(runs):.2f}) | {ref:6.2f} | ours/paper {median[solver, size] / ref:.2f}")
    results = []
    for solver in PAPER:
        value = r_squared(SIZES, [median[solver, s] for s in SIZES])
        results.append((f"linear growth {solver}: R^2 {value:.4f} (limit {MIN_R2})", value >= MIN_R2))
    top = {s: median[s, SIZES[-1]] for s in PAPER}
    results.append(("order at 1e6 particles: PB20 > STD > PB10 and MLS",
                    top["PB20"] > top["STD"] > max(top["PB10"], top["MLS"])))
    for num, den in RATIOS:
        ours, ref = top[num] / top[den], PAPER[num][-1] / PAPER[den][-1]
        results.append((f"{num}/{den} at 1e6 particles: {ours:.2f}, paper {ref:.2f} (limit +-{TOLERANCE:.0%})",
                        abs(ours / ref - 1) <= TOLERANCE))
    for text, passed in results:
        print(f"[fig3] {label:7s} {'PASS' if passed else 'FAIL'} {text}")
    return all(passed for _, passed in results)


def main():
    data = load(sys.argv[1])
    labels = sorted({key[0] for key in data}, reverse=True)
    verdict = [judge(label, data) for label in labels]
    return 0 if verdict and all(verdict) else 1


if __name__ == "__main__":
    sys.exit(main())
