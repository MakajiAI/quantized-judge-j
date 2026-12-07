"""
本番セット（学習用・評価用）の候補問題を作る

パイロット（data/pilot_v2.jsonl）の結果を受けて、作り方を2点だけ変えている（src/invoicegen/generate.py の PROFILES）
- 内税を除く（生徒AIの正解率がほぼ0で、学びの材料にならない）
- 軽減税率（8%）の品目を必ず混ぜる（混ぜない問題はほとんどが簡単すぎた）

学習用（train）と評価用（eval）は、作り方も選び方も同じで、品目だけが重ならない（カタログを偶数番目・奇数番目で分ける）。
候補の数は「各レベルで60問選べる数 × 余裕」。パイロットで、8回中2〜6回正解になった割合（L0〜L4 で 0.58/0.57/0.62/0.52/0.46）
の8割を見込んで決めた。余った問題は「予備」として残す。

実行例: python scripts/make_candidates.py --out data/main_candidates.jsonl
"""
import argparse
import json
import os
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from invoicegen import ERROR_TYPES, make_problem, to_record  # noqa: E402

DEFAULT_PER_LEVEL = "0:130,1:130,2:120,3:145,4:165"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-level", default=DEFAULT_PER_LEVEL, help="区分ごと・レベルごとの候補数（レベル:数,…）")
    ap.add_argument("--splits", default="train,eval")
    ap.add_argument("--seed-offset", type=int, default=0, help="追加で作るときは、前回と重ならない値にする")
    ap.add_argument("--out", default="data/main_candidates.jsonl")
    args = ap.parse_args()

    per_level = {int(k): int(v) for k, v in (x.split(":") for x in args.per_level.split(","))}
    splits = args.splits.split(",")
    groups = {}
    for sp in splits:
        for lv, n in per_level.items():
            groups[(sp, lv)] = [to_record(make_problem(lv, args.seed_offset + i, sp, profile="main")) for i in range(n)]
            for r in groups[(sp, lv)]:
                r["profile"] = "main"

    # 区分×レベルを1問ずつ順番に並べる。途中で止めても、そこまでの結果が各レベルに均等に散らばるようにするため
    recs, i = [], 0
    while any(i < len(g) for g in groups.values()):
        for key in sorted(groups):
            if i < len(groups[key]):
                recs.append(groups[key][i])
        i += 1
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- 集計 ----
    L = [f"# {os.path.basename(args.out)} の集計", "",
         f"候補 {len(recs)} 問（区分 {', '.join(splits)}、作り方 main：内税なし・軽減税率を必ず混ぜる）", "",
         "| 区分 | レベル | 問題数 | 平均行数 | 行値引き | 全体値引き | 送料 | 丸め方 | 備考 | 税込合計の中央値 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for (sp, lv), rs in sorted(groups.items()):
        k = [r["knobs"] for r in rs]
        has = lambda name: f"{100 * sum(name in x['complications'] for x in k) / len(k):.0f}%"
        L.append(f"| {sp} | L{lv} | {len(rs)} | {statistics.mean(x['n_lines'] for x in k):.1f} | {has('行値引き')} | "
                 f"{has('全体値引き')} | {has('送料')} | {has('丸め方')} | {has('備考')} | "
                 f"{statistics.median_low(r['answer']['total'] for r in rs):,}円 |")
    L += ["", "## 起こりうる間違いの型（その型の間違いが答えに表れる問題の割合）", "",
          "| 型 | 内容 | " + " | ".join(splits) + " |", "|---|---|" + "---|" * len(splits)]
    by_split = defaultdict(list)
    for r in recs:
        by_split[r["split"]].append(r)
    for e, desc in ERROR_TYPES.items():
        L.append(f"| {e} | {desc} | " + " | ".join(
            f"{100 * sum(e in r['counterfactuals'] for r in by_split[sp]) / len(by_split[sp]):.0f}%" for sp in splits) + " |")
    inner = sum(r["knobs"]["display"] == "内税" for r in recs)
    unmixed = sum(not r["knobs"]["mixed_rates"] for r in recs)
    L += ["", f"確認：内税の問題 {inner} 問、軽減税率を含まない問題 {unmixed} 問（どちらも0のはず）"]
    names = Counter()
    for sp in splits:
        names[sp] = {ln["name"] for r in by_split[sp] for ln in r["problem"]["lines"]}
    if len(splits) == 2:
        L.append(f"確認：学習用と評価用で共通する品目 {len(names[splits[0]] & names[splits[1]])} 個（0のはず）")
    summary = os.path.splitext(args.out)[0] + "_summary.md"
    with open(summary, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n書き出し: {args.out} と {summary}")


if __name__ == "__main__":
    main()
