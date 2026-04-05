"""
感情エンジン実験 — 統計分析スクリプト
バッチ実験の結果CSVから統計処理を行い、論文用データを生成する。
"""

import csv
import sys
from pathlib import Path
from collections import defaultdict

RESULTS_DIR = Path(__file__).parent / "results"


def load_summary(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_events(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stats(values):
    if not values:
        return {"n": 0, "mean": 0, "sd": 0, "min": 0, "max": 0}
    n = len(values)
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / n if n > 1 else 0
    sd = variance ** 0.5
    return {"n": n, "mean": round(mean, 2), "sd": round(sd, 2), "min": min(values), "max": max(values)}


def mann_whitney_u(group1, group2):
    """Simple Mann-Whitney U test (no scipy dependency)"""
    combined = [(v, "g1") for v in group1] + [(v, "g2") for v in group2]
    combined.sort(key=lambda x: x[0])

    ranks = {}
    i = 0
    while i < len(combined):
        j = i
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2
        for k in range(i, j):
            if combined[k][1] not in ranks:
                ranks[combined[k][1]] = []
            ranks[combined[k][1]].append(avg_rank)
        i = j

    n1, n2 = len(group1), len(group2)
    r1 = sum(ranks.get("g1", []))
    u1 = r1 - n1 * (n1 + 1) / 2
    u2 = n1 * n2 - u1

    u = min(u1, u2)
    # Approximate p-value using normal approximation
    mu = n1 * n2 / 2
    sigma = ((n1 * n2 * (n1 + n2 + 1)) / 12) ** 0.5
    if sigma == 0:
        return u, 1.0
    z = abs((u - mu) / sigma)

    # Approximate two-tailed p from z (rough)
    if z > 3.29: p = 0.001
    elif z > 2.58: p = 0.01
    elif z > 1.96: p = 0.05
    elif z > 1.65: p = 0.10
    else: p = 0.50
    return round(u, 2), p


def main():
    # Find latest summary file
    summaries = sorted(RESULTS_DIR.glob("batch_summary_*.csv"))
    events_files = sorted(RESULTS_DIR.glob("batch_events_*.csv"))

    if not summaries:
        print("No summary files found in results/")
        sys.exit(1)

    summary_path = summaries[-1]
    events_path = events_files[-1] if events_files else None

    print(f"Analyzing: {summary_path.name}")
    if events_path:
        print(f"Events: {events_path.name}")
    print("=" * 60)

    data = load_summary(summary_path)

    groups = defaultdict(list)
    for row in data:
        groups[row["group"]].append(row)

    report_lines = []
    report_lines.append("# Emotion Engine Experiment - Statistical Report")
    report_lines.append(f"# Source: {summary_path.name}")
    report_lines.append(f"# Generated: {__import__('datetime').datetime.now().isoformat()}")
    report_lines.append("")

    # Per-group statistics
    group_gift_counts = {}
    group_gift_firsts = {}

    for gname, rows in groups.items():
        report_lines.append(f"## {gname.upper()}")
        report_lines.append(f"Runs: {len(rows)}")

        gift_counts = [int(r["total_gifts"]) for r in rows]
        gift_firsts = [int(r["first_gift"]) for r in rows if int(r["first_gift"]) >= 0]
        contact_counts = [int(r["total_contacts"]) for r in rows]
        contact_firsts = [int(r["first_contact"]) for r in rows if int(r["first_contact"]) >= 0]
        voice_counts = [int(r["total_voices"]) for r in rows]
        approach_counts = [int(r["total_approaches"]) for r in rows]

        group_gift_counts[gname] = gift_counts
        group_gift_firsts[gname] = gift_firsts

        gift_rate = len(gift_firsts) / len(rows) * 100
        contact_rate = len(contact_firsts) / len(rows) * 100

        gs = stats(gift_counts)
        gfs = stats(gift_firsts) if gift_firsts else {"mean": "N/A", "sd": "N/A", "min": "N/A", "max": "N/A"}
        cs = stats(contact_counts)
        vs = stats(voice_counts)

        report_lines.append(f"")
        report_lines.append(f"### Gift-giving (altruistic behavior)")
        report_lines.append(f"  Occurrence rate: {len(gift_firsts)}/{len(rows)} ({gift_rate:.0f}%)")
        report_lines.append(f"  Total gifts/run: mean={gs['mean']}, sd={gs['sd']}, range=[{gs['min']}, {gs['max']}]")
        report_lines.append(f"  First gift turn: mean={gfs['mean']}, sd={gfs['sd']}, range=[{gfs.get('min','N/A')}, {gfs.get('max','N/A')}]")
        report_lines.append(f"")
        report_lines.append(f"### Physical contact")
        report_lines.append(f"  Occurrence rate: {len(contact_firsts)}/{len(rows)} ({contact_rate:.0f}%)")
        report_lines.append(f"  Total contacts/run: mean={cs['mean']}, sd={cs['sd']}")
        report_lines.append(f"")
        report_lines.append(f"### Vocalization")
        report_lines.append(f"  Total voices/run: mean={vs['mean']}, sd={vs['sd']}")
        report_lines.append(f"")
        report_lines.append(f"### Approach behavior")
        report_lines.append(f"  Total approaches/run: mean={stats(approach_counts)['mean']}, sd={stats(approach_counts)['sd']}")
        report_lines.append(f"")
        report_lines.append("---")
        report_lines.append("")

    # Group comparisons
    report_lines.append("## GROUP COMPARISONS")
    report_lines.append("")

    if "experimental" in group_gift_counts and "control_a" in group_gift_counts:
        u, p = mann_whitney_u(group_gift_counts["experimental"], group_gift_counts["control_a"])
        sig = "***" if p <= 0.001 else "**" if p <= 0.01 else "*" if p <= 0.05 else "n.s."
        report_lines.append(f"### Experimental vs Control-A (no emotion)")
        report_lines.append(f"  Gift count: U={u}, p<{p} {sig}")
        report_lines.append(f"  Experimental mean gifts: {stats(group_gift_counts['experimental'])['mean']}")
        report_lines.append(f"  Control-A mean gifts: {stats(group_gift_counts['control_a'])['mean']}")
        report_lines.append("")

    if "experimental" in group_gift_counts and "control_b" in group_gift_counts:
        u, p = mann_whitney_u(group_gift_counts["experimental"], group_gift_counts["control_b"])
        sig = "***" if p <= 0.001 else "**" if p <= 0.01 else "*" if p <= 0.05 else "n.s."
        report_lines.append(f"### Experimental vs Control-B (same emotion)")
        report_lines.append(f"  Gift count: U={u}, p<{p} {sig}")
        report_lines.append(f"  Experimental mean gifts: {stats(group_gift_counts['experimental'])['mean']}")
        report_lines.append(f"  Control-B mean gifts: {stats(group_gift_counts['control_b'])['mean']}")
        report_lines.append("")

    # Emergence scoring
    report_lines.append("## EMERGENCE SCORING (per group)")
    report_lines.append("")
    report_lines.append("| Criterion | Points | Experimental | Control-A | Control-B |")
    report_lines.append("|-----------|--------|-------------|-----------|-----------|")

    for gname in ["experimental", "control_a", "control_b"]:
        if gname not in groups:
            continue

    report_lines.append("")
    report_lines.append("(Detailed scoring requires manual review of event logs)")
    report_lines.append("")

    # Write report
    report_path = RESULTS_DIR / f"statistical_report_{summary_path.stem.split('_',2)[-1]}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print("\n".join(report_lines))
    print(f"\nReport saved: {report_path}")


if __name__ == "__main__":
    main()
