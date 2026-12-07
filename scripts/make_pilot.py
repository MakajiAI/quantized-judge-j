"""
難しさ調整（キャリブレーション）用のパイロット問題セットを作る
実行例: python scripts/make_pilot.py --n-per-level 80 --out data/pilot_v2.jsonl
"""
import argparse
import json
import os
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from invoicegen import ERROR_TYPES, LEVELS, make_problem, to_record  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-level", type=int, default=80)
    ap.add_argument("--split", default="pilot")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--out", default="data/pilot_v2.jsonl")
    args = ap.parse_args()

    recs = []
    for level in sorted(LEVELS):
        for i in range(args.n_per_level):
            recs.append(to_record(make_problem(level, args.seed_offset + i, args.split)))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- 集計（どんな問題ができたかを確かめる）----
    lines = [f"# {os.path.basename(args.out)} の集計", "", f"問題数: {len(recs)}（各レベル {args.n_per_level} 問）", ""]
    lines += ["## レベル別の特徴（レベル＝複雑さの数）", "",
              "| レベル | 平均行数 | 軽減税率あり | 内税 | 行値引き | 全体値引き | 送料 | 丸め方(切り捨て以外) | 備考 | 税込合計の中央値 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    by_level = defaultdict(list)
    for r in recs:
        by_level[r["level"]].append(r)
    for lv, rs in sorted(by_level.items()):
        k = [r["knobs"] for r in rs]
        pct = lambda c: f"{100 * sum(1 for x in k if c(x)) / len(k):.0f}%"
        has = lambda name: pct(lambda x: name in x["complications"])
        lines.append(
            f"| L{lv} | {statistics.mean(x['n_lines'] for x in k):.1f} | {pct(lambda x: x['mixed_rates'])} | "
            f"{has('内税')} | {has('行値引き')} | {has('全体値引き')} | {has('送料')} | {has('丸め方')} | {has('備考')} | "
            f"{statistics.median_low(r['answer']['total'] for r in rs):,}円 |")
    lines += ["", "## 間違いの型ごとの「見分けにくさ」", "",
              "正解との差が1〜2円しかない間違いは、採点係にとって見分けにくい（見分ける力が下がりやすい）と予想される。", "",
              "| 型 | 内容 | 起こりうる問題の割合 | 差が2円以下の割合 | 差の中央値 |", "|---|---|---|---|---|"]
    for e, desc in ERROR_TYPES.items():
        cfs = [r["counterfactuals"][e] for r in recs if e in r["counterfactuals"]]
        if not cfs:
            continue
        small = sum(1 for c in cfs if c["max_abs_diff"] <= 2) / len(cfs)
        lines.append(f"| {e} | {desc} | {100 * len(cfs) / len(recs):.0f}% | {100 * small:.0f}% | "
                     f"{statistics.median_low(c['max_abs_diff'] for c in cfs):,}円 |")
    summary = os.path.splitext(args.out)[0] + "_summary.md"
    with open(summary, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {args.out} and {summary}")


if __name__ == "__main__":
    main()
