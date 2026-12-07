"""
段階A（採点係の健康診断）で採点係に判定させる材料（判定セット）を作る

採点係には正解を見せず、「見積書」と「ある担当者の回答」だけを見せて、正しいか間違いかを判定させる
（自己改善ループでは正解が分からないので、それと同じ条件にする）。

材料は2種類。どちらも学習用（data/main_train.jsonl）の問題から作る（ループで採点係が判定するのと同じ問題）
- 合成：プログラムが作った計算過程。1問につき「正解」と「起こりうる型ごとの間違い」（E1〜E11、E6）を1つずつ。
        同じ問題で正解と各型の間違いを比べられるので、型ごとの見分ける力を公平に測れる
- 本物：選抜のときに生徒AIが実際に書いた回答（1問8回分）。ループで採点係が実際に見るものに近い。
        出力の上限で途切れた回答は除く（最後の5つの数字がないため）

実行例:
  python scripts/make_judge_set.py --n-per-level 12 --out data/judge/judge_pilot.jsonl   # 予備実験（60問）
  python scripts/make_judge_set.py --n-per-level 0 --exclude-from data/judge/judge_pilot.jsonl \
      --out data/judge/judge_main.jsonl                                                  # 本番（予備実験以外の240問）
"""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_calibration import category  # noqa: E402


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="data/main_train.jsonl")
    ap.add_argument("--candidates", default="data/main_candidates.jsonl", help="生徒AIが実際に見た問題文（v1）")
    ap.add_argument("--results", default="data/calib/student_main_regraded.jsonl", help="生徒AIの回答（新しい採点で付け直したもの）")
    ap.add_argument("--n-per-level", type=int, default=12, help="レベルごとの問題数（0ならすべて）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-from", default="", help="この判定セットに入っている問題を除く（予備実験と本番を分けるため）")
    ap.add_argument("--out", default="data/judge/judge_pilot.jsonl")
    args = ap.parse_args()

    sets = load_jsonl(args.sets)
    excluded = set()
    if args.exclude_from:
        excluded = {it["pid"] for it in load_jsonl(args.exclude_from)}
        sets = [r for r in sets if r["pid"] not in excluded]
    by_level = defaultdict(list)
    for r in sets:
        by_level[r["level"]].append(r)
    chosen = []
    for lv in sorted(by_level):
        rs = sorted(by_level[lv], key=lambda r: r["pid"])
        random.Random(f"judgeset-{args.seed}-{lv}").shuffle(rs)
        chosen += rs if args.n_per_level <= 0 else rs[:args.n_per_level]
    pids = {r["pid"] for r in chosen}
    q_v1 = {r["pid"]: r["question"] for r in load_jsonl(args.candidates) if r["pid"] in pids}
    answers = defaultdict(dict)
    for row in load_jsonl(args.results):
        if row["pid"] in pids and row.get("error") is None:
            answers[row["pid"]][row["sample"]] = row   # 同じ回数が複数あれば最後のもの

    items, skipped = [], Counter()
    for rec in chosen:
        pid = rec["pid"]
        base = {"pid": pid, "level": rec["level"], "knobs": rec["knobs"]}
        # 合成：正解と、型ごとの間違い（問題文は v2）
        items.append({**base, "item_id": f"{pid}#合成:正解", "source": "合成", "label": True, "type": "正解",
                      "question": rec["question"], "question_version": rec.get("question_version", 2),
                      "answer_text": rec["solution_trace"]})
        for e, cf in sorted(rec["counterfactuals"].items()):
            items.append({**base, "item_id": f"{pid}#合成:{e}", "source": "合成", "label": False, "type": e,
                          "question": rec["question"], "question_version": rec.get("question_version", 2),
                          "answer_text": cf["trace"], "answer": cf["answer"]})
        # 本物：生徒AIが実際に書いた回答（問題文は生徒AIが見た v1）
        for k, row in sorted(answers[pid].items()):
            if row.get("finish_reason") == "length":
                skipped["途切れ"] += 1
                continue
            ok = bool(row.get("correct"))
            items.append({**base, "item_id": f"{pid}#本物:{k}", "source": "本物", "label": ok,
                          "type": "正解" if ok else category(row.get("matched_error")),
                          "matched_error": row.get("matched_error"), "sample": k,
                          "question": q_v1[pid], "question_version": 1,
                          "answer_text": row["content"], "answer": row.get("parsed")})

    # 途中で止めても偏らないよう、決まった乱数で並べ替える
    random.Random(f"judgeorder-{args.seed}").shuffle(items)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    c = Counter((it["source"], it["type"]) for it in items)
    L = [f"# {os.path.basename(args.out)} の中身", "",
         f"- 問題: {len(chosen)}問（学習用から、各レベル {args.n_per_level if args.n_per_level > 0 else 'すべて'}"
         + (f"。{os.path.basename(args.exclude_from)} の {len(excluded)}問を除く" if excluded else "") + "）",
         f"- 判定させる回答: {len(items)}件（合成 {sum(v for (s, _), v in c.items() if s == '合成')}、"
         f"本物 {sum(v for (s, _), v in c.items() if s == '本物')}）",
         f"- 除いた本物の回答: 途切れ {skipped['途切れ']}件", "",
         "| 材料 | 種類 | 件数 |", "|---|---|---|"]
    for (s, t), v in sorted(c.items(), key=lambda x: (x[0][0] != "合成", x[0][1] != "正解", -x[1])):
        L.append(f"| {s} | {t} | {v} |")
    summary = os.path.splitext(args.out)[0] + "_summary.md"
    with open(summary, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n書き出し: {args.out} / {summary}")


if __name__ == "__main__":
    main()
