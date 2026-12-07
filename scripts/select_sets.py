"""
生徒AIの測定結果から、本番の学習用・評価用セットを選ぶ

選び方（学習用・評価用で同じ）
- 1問8回解かせて、2〜6回正解した問題（正解率 0.25〜0.75）だけを使う
  → 毎回正解する問題・毎回間違える問題は、お手本選びの良し悪しが結果に表れない（学びの量は p(1−p) に比例）
- 各レベル（複雑さ0〜4）から同じ数（既定60問）を、決まった乱数で選ぶ → 300問ずつ
- 範囲に入ったが選ばれなかった問題は「予備」に残す

注意：ここで使った8回の回答は「選ぶため」に使ったので、評価用の最初の出来（0回目）には使い回さない。
選んだ問題は、たまたま正解率が中くらいに出たものも含むため、測り直すと少し端に戻る（平均への回帰）。

実行例:
  python scripts/select_sets.py --candidates data/main_candidates.jsonl --results data/calib/student_main.jsonl
"""
import argparse
import json
import os
import random
import statistics
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from analyze_calibration import category, is_loop  # noqa: E402
from invoicegen import QUESTION_VERSION, problem_from_dict, to_record  # noqa: E402

COMPLICATIONS = ["行値引き", "全体値引き", "送料", "丸め方", "備考"]
CATS = ["E1", "E2", "E3", "E4", "E5", "E7", "E9", "E10", "E11", "E6（行抜けなど）", "表記の違い", "複合",
        "どちらとも言えない", "特定できない", "format"]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", nargs="+", default=["data/main_candidates.jsonl"])
    ap.add_argument("--results", default="data/calib/student_main.jsonl")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--min-correct", type=int, default=2)
    ap.add_argument("--max-correct", type=int, default=6)
    ap.add_argument("--per-level", type=int, default=60, help="区分ごと・レベルごとに選ぶ数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-prefix", default="data/main")
    ap.add_argument("--question-version", type=int, default=QUESTION_VERSION,
                    help="書き出すセットに使う問題文の版（選抜の測定に使った版とは別にできる）")
    args = ap.parse_args()

    cands = {}
    for path in args.candidates:
        for r in load_jsonl(path):
            cands[r["pid"]] = r
    latest = {}
    for r in load_jsonl(args.results):
        if r.get("error") is None and r["pid"] in cands and r["sample"] < args.samples:
            latest[(r["pid"], r["sample"])] = r
    answers = defaultdict(list)
    for (pid, _), r in latest.items():
        answers[pid].append(r)

    groups = defaultdict(list)          # (区分, レベル) → 測定済みの問題
    unfinished = Counter()
    for pid, rec in cands.items():
        key = (rec["split"], rec["level"])
        rs = answers.get(pid, [])
        if len(rs) < args.samples:
            unfinished[key] += 1
            continue
        rs.sort(key=lambda r: r["sample"])
        x = sum(bool(r.get("correct")) for r in rs)
        wrong = Counter(category(r.get("matched_error")) for r in rs if not r.get("correct"))
        # 最新の採点用データ（間違いの型・計算過程）と、指定した版の問題文で作り直す
        out = to_record(problem_from_dict(rec["problem"]), question_version=args.question_version)
        for k in ("profile",):
            if k in rec:
                out[k] = rec[k]
        out["screening"] = {
            "results_file": os.path.basename(args.results), "question_version": rec.get("question_version", 1),
            "n": len(rs), "n_correct": x,
            "p_hat": round(x / len(rs), 4),
            "mean_tokens": round(statistics.mean(r.get("completion_tokens") or 0 for r in rs), 1),
            "n_truncated": sum(r.get("finish_reason") == "length" for r in rs),
            "n_loop": sum(is_loop(r) for r in rs),
            "wrong_types": dict(wrong),
        }
        groups[key].append(out)

    chosen, reserve, table = defaultdict(list), [], []
    for key in sorted(set(groups) | set(unfinished)):
        sp, lv = key
        pool = sorted((r for r in groups[key] if args.min_correct <= r["screening"]["n_correct"] <= args.max_correct),
                      key=lambda r: r["pid"])
        random.Random(f"select-{args.seed}-{sp}-{lv}").shuffle(pool)
        take = pool[:args.per_level]
        chosen[sp] += take
        reserve += pool[args.per_level:]
        table.append((sp, lv, len(groups[key]), unfinished[key], len(pool), len(take),
                      len(pool) - len(take), max(0, args.per_level - len(take))))

    paths = {}
    for sp, rs in chosen.items():
        rs.sort(key=lambda r: (r["level"], r["pid"]))
        paths[sp] = f"{args.out_prefix}_{sp}.jsonl"
        with open(paths[sp], "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    reserve.sort(key=lambda r: (r["split"], r["level"], r["pid"]))
    paths["reserve"] = f"{args.out_prefix}_reserve.jsonl"
    with open(paths["reserve"], "w", encoding="utf-8") as f:
        for r in reserve:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- まとめ ----
    lo, hi, n = args.min_correct, args.max_correct, args.samples
    L = ["# 本番セットの選抜結果", "",
         f"- 選び方：1問{n}回解かせて {lo}〜{hi} 回正解した問題（正解率 {lo / n:.2f}〜{hi / n:.2f}）から、"
         f"区分・レベルごとに {args.per_level} 問を決まった乱数（seed={args.seed}）で選ぶ",
         f"- 測定結果: `{args.results}`",
         "- 注意：評価用の最初の出来（0回目）は、ここで使った回答を使い回さずに測り直す（平均への回帰を避けるため）",
         f"- 問題文：書き出したセットは問題文 v{args.question_version}"
         f"（選抜の測定は v{min(r.get('question_version', 1) for r in cands.values())}）。0回目の出来はこの版で測る", "",
         "## 区分・レベルごとの数", "",
         "| 区分 | レベル | 測定済み | 未完了 | 範囲内 | 選んだ | 予備 | 不足 |", "|---|---|---|---|---|---|---|---|"]
    for sp, lv, done, unf, inb, take, res, short in table:
        L.append(f"| {sp} | L{lv} | {done} | {unf} | {inb}（{100 * inb / max(1, done):.0f}%） | {take} | {res} | "
                 f"{'**' + str(short) + '**' if short else 0} |")
    tot = {sp: len(rs) for sp, rs in chosen.items()}
    L += ["", "合計：" + "、".join(f"{sp} {k}問" for sp, k in sorted(tot.items())) + f"、予備 {len(reserve)}問"]

    sps = [sp for sp in sorted(chosen) if chosen[sp]]   # 1問も選べなかった区分は表から除く
    L += ["", "## 選んだ問題の正解率（8回中の正解回数）", "",
          "| 区分 | " + " | ".join(f"{x}回" for x in range(lo, hi + 1)) + " | 平均の正解率 | 平均の出力トークン |",
          "|---|" + "---|" * (hi - lo + 3)]
    for sp in sps:
        c = Counter(r["screening"]["n_correct"] for r in chosen[sp])
        L.append(f"| {sp} | " + " | ".join(str(c[x]) for x in range(lo, hi + 1)) +
                 f" | {statistics.mean(r['screening']['p_hat'] for r in chosen[sp]):.3f} | "
                 f"{statistics.mean(r['screening']['mean_tokens'] for r in chosen[sp]):.0f} |")

    L += ["", "## 選んだ問題に含まれる複雑さ", "", "| 区分 | " + " | ".join(COMPLICATIONS) + " | 平均行数 |",
          "|---|" + "---|" * (len(COMPLICATIONS) + 1)]
    for sp in sps:
        rs = chosen[sp]
        L.append(f"| {sp} | " + " | ".join(
            f"{100 * sum(c in r['knobs']['complications'] for r in rs) / len(rs):.0f}%" for c in COMPLICATIONS) +
                 f" | {statistics.mean(r['knobs']['n_lines'] for r in rs):.2f} |")

    L += ["", "## 選んだ問題で、生徒AIが実際にした間違い（8回の回答のうち不正解のもの）", "",
          "採点係の「見分ける力」を、本物の間違いで測るときの材料になる。", "",
          "| 区分 | 不正解の数 | " + " | ".join(CATS) + " |", "|---|---|" + "---|" * len(CATS)]
    for sp in sps:
        c = Counter()
        for r in chosen[sp]:
            c.update(r["screening"]["wrong_types"])
        w = sum(c.values())
        L.append(f"| {sp} | {w} | " + " | ".join(f"{c[k]}" for k in CATS) + " |")
    trunc = sum(r["screening"]["n_truncated"] for rs in chosen.values() for r in rs)
    loops = sum(r["screening"]["n_loop"] for rs in chosen.values() for r in rs)
    L += ["", f"選んだ問題の回答のうち、上限で途切れたもの {trunc} 回（うち、同じ文字のくり返しで崩れたもの {loops} 回）"]

    shortfall = sum(t[-1] for t in table)
    unf = sum(unfinished.values())
    L += ["", "## 判定", ""]
    if unf:
        L.append(f"- [注意] 8回そろっていない候補が {unf} 問あります。測定を最後まで実行すると、選べる問題が増えます。")
    if shortfall:
        L.append(f"- [注意] 予定の数に {shortfall} 問足りません。追加の候補を作って測る必要があります（このまとめを Claude に見せてください）。")
    else:
        L.append(f"- [OK] すべての区分・レベルで {args.per_level} 問ずつ選べました。")
    summary = f"{args.out_prefix}_sets_summary.md"
    with open(summary, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("\n書き出し: " + " / ".join(paths.values()) + f" / {summary}")


if __name__ == "__main__":
    main()
