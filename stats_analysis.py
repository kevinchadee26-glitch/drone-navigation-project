
import csv
from math import comb

PROPOSED = "PD*-APF (proposed)"


def sign_test_p(b, c):
    """Two-sided exact binomial (McNemar) p-value for discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main():
    rows = list(csv.DictReader(open("results/results.csv")))
    baselines = sorted({r["planner"] for r in rows} - {PROPOSED})
    print(f"Paired success-rate comparison vs {PROPOSED}")
    print("(b = proposed wins, c = baseline wins, over all 45 paired trials)\n")
    for base in baselines:
        b = c = 0
        for d in ("low", "medium", "high"):
            for s in range(15):
                pair = {r["planner"]: int(r["success"]) for r in rows
                        if r["density"] == d and r["seed"] == str(s)}
                if pair[PROPOSED] > pair[base]:
                    b += 1
                elif pair[PROPOSED] < pair[base]:
                    c += 1
        print(f"  vs {base:10s}: b={b:2d}, c={c:2d}, "
              f"exact two-sided p = {sign_test_p(b, c):.4f}")


if __name__ == "__main__":
    main()
