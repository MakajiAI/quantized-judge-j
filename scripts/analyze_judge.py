"""
段階A：採点係の判定結果を集計する

指標（どれも「採点係が○を付けて通した割合」から計算する）
- 正解の通過率 TPR … 正しい回答に○を付けた割合（高いほどよい）
- 誤答の通過率 FPR … 間違った回答に○を付けてしまった割合（低いほどよい）
- 見分ける力 J = TPR − FPR（Youden の指数）。1 なら完璧、0 なら当てずっぽうと同じ、マイナスなら逆に選ぶ
- 型ごとの J（合成）… 同じ問題の「正解の計算過程」と「その型の間違いの計算過程」の通過の差を、問題ごとに平均したもの
- AUC … 採点係が「正しい」に置いた確率 P(正しい) で、正しい回答と間違った回答をどれだけ並べ分けられるか（0.5 で当てずっぽう）
- 確率の基準での J … ○×の代わりに「P(正しい) が基準以上なら通す」としたときの J。基準を選んだデータで測ると甘くなるので、
  問題を2つに分け、片方で基準を選んでもう片方で測り、入れ替えてもう一度測ったものを合わせる（交差で確かめた値）
「表記の違い」（値引き前・送料抜きを記入）は、問題文 v1 のあいまいさによるものなので J の計算から除く。
判定の行がない回答は「通さなかった」として数える（ループでもお手本に選ばれないため）。

例: python scripts/analyze_judge.py --results data/judge/main --out data/judge/main_summary.md --tune-results data/judge/pilot
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import statistics

SYS_TYPES = ["E1", "E2", "E3", "E4", "E5", "E7", "E9", "E10", "E11"]
NAT_CATS = ["E11", "E10", "E9", "E7", "E2", "E3", "E6（行抜けなど）", "複合", "特定できない"]
TYPE_DESC = {"E1": "丸め方", "E2": "商品ごとに丸める", "E3": "全部10%", "E4": "値引きの順序", "E5": "税込と税抜",
             "E7": "行値引きの見落とし", "E9": "8%の桁ずれ", "E10": "二重計上", "E11": "1行の税率の取り違え",
             "E6": "ランダムなミス（対照）"}
JUDGE_ORDER = ["qwen4b-bf16", "qwen4b-q8_0", "qwen4b-q6_k", "qwen4b-q5_k_m", "qwen4b-q4_k_m", "qwen4b-q3_k_m", "qwen4b-q2_k",
               "qwen9b-bf16", "qwen9b-q8_0", "qwen9b-q4_k_m", "qwen9b-q3_k_m",
               "gemma-e4b-bf16", "gemma-e4b-q8_0", "gemma-e4b-q4_k_m", "gemma-e4b-q2_k"]
MODE_ORDER = ["verdict", "verify"]
MODE_NAME = {"verdict": "すぐ判定", "verify": "検算"}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rate(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def se_rate(xs):
    if len(xs) < 2:
        return float("nan")
    p = rate(xs)
    return math.sqrt(p * (1 - p) / len(xs))


def auc(pos, neg):
    """Mann–Whitney の U から AUC（同点は 0.5）"""
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    i, rank_sum_pos = 0, 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        rank_sum_pos += (i + 1 + j) / 2 * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    return (rank_sum_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def score(r):
    """P(正しい)。取り出せなかった回答は、○×の判定で代用する"""
    p = r.get("p_pass")
    return p if p is not None else (1.0 if r.get("passed") else 0.0)


def best_threshold(rows):
    """J（TPR − FPR）が最大になる P(正しい) の基準"""
    pos = sorted(score(r) for r in rows if r["label"])
    neg = sorted(score(r) for r in rows if not r["label"])
    if not pos or not neg:
        return 0.5
    best, best_t = -2.0, 0.5
    for t in sorted(set(pos + neg)):
        j = sum(p >= t for p in pos) / len(pos) - sum(p >= t for p in neg) / len(neg)
        if j > best:
            best, best_t = j, t
    return best_t


def j_at(rows, t):
    ok = [score(r) >= t for r in rows if r["label"]]
    ng = [score(r) >= t for r in rows if not r["label"]]
    return rate(ok) - rate(ng)


def fold_of(pid):
    return int(hashlib.sha256(pid.encode()).hexdigest(), 16) % 2


def crossfit_j(rows):
    """問題を2つに分け、片方で基準を選び、もう片方で通すかどうかを決める。入れ替えて合わせた J"""
    decided = []
    for f in (0, 1):
        train = [r for r in rows if fold_of(r["pid"]) != f]
        t = best_threshold(train)
        decided += [(r["label"], score(r) >= t) for r in rows if fold_of(r["pid"]) == f]
    return rate([d for l, d in decided if l]) - rate([d for l, d in decided if not l])


def summarize(rows):
    rows = [r for r in rows if r.get("error") is None]
    nat = [r for r in rows if r["source"] == "本物" and r["type"] != "表記の違い"]
    syn = [r for r in rows if r["source"] == "合成"]
    out = {"n": len(rows),
           "format_bad": rate([r["verdict"] is None for r in rows]),
           "tokens": statistics.mean([r.get("completion_tokens") or 0 for r in rows]) if rows else float("nan"),
           "trunc": sum(r.get("finish_reason") == "length" for r in rows),
           "p_cov": rate([r.get("p_pass") is not None for r in rows]),
           "nat_rows": nat}
    ok = [r["passed"] for r in nat if r["label"]]
    ng = [r["passed"] for r in nat if not r["label"]]
    out["nat_tpr"], out["nat_fpr"] = rate(ok), rate(ng)
    out["nat_j"] = out["nat_tpr"] - out["nat_fpr"]
    out["nat_j_se"] = math.sqrt(se_rate(ok) ** 2 + se_rate(ng) ** 2) if ok and ng else float("nan")
    out["nat_n"] = (len(ok), len(ng))
    out["nat_auc"] = auc([score(r) for r in nat if r["label"]], [score(r) for r in nat if not r["label"]])
    out["nat_j_cf"] = crossfit_j(nat) if ok and ng else float("nan")
    out["nat_cat"] = {}
    for c in NAT_CATS:
        xs = [r["passed"] for r in nat if not r["label"] and r["type"] == c]
        out["nat_cat"][c] = (rate(xs), len(xs))
    correct = {r["pid"]: r["passed"] for r in syn if r["type"] == "正解"}
    out["syn_tpr"] = rate(list(correct.values()))
    out["syn_type"] = {}
    for e in SYS_TYPES + ["E6"]:
        d = [correct[r["pid"]] - r["passed"] for r in syn if r["type"] == e and r["pid"] in correct]
        fp = [r["passed"] for r in syn if r["type"] == e]
        se = statistics.stdev(d) / math.sqrt(len(d)) if len(d) >= 2 else float("nan")
        out["syn_type"][e] = (rate(d), se, rate(fp), len(d))
    js = [out["syn_type"][e][0] for e in SYS_TYPES if out["syn_type"][e][3]]
    out["syn_j_macro"] = statistics.mean(js) if js else float("nan")
    out["syn_auc"] = auc([score(r) for r in syn if r["label"]], [score(r) for r in syn if not r["label"]])
    return out


def load_results(folder):
    res = {}
    for f in sorted(glob.glob(os.path.join(folder, "*__*.jsonl"))):
        latest = {}
        for r in load_jsonl(f):
            if r.get("error") is None:
                latest[r["item_id"]] = r
        if latest:
            judge, mode = os.path.splitext(os.path.basename(f))[0].split("__", 1)
            res[(judge, mode)] = summarize(list(latest.values()))
    return res


def order_key(k):
    j, m = k
    return (JUDGE_ORDER.index(j) if j in JUDGE_ORDER else 99, j, MODE_ORDER.index(m) if m in MODE_ORDER else 9, m)


def fmt(x, nd=2, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "―"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="data/judge/pilot", help="結果のフォルダ（<採点係>__<判定のしかた>.jsonl）")
    ap.add_argument("--out", default="data/judge/pilot_summary.md")
    ap.add_argument("--tune-results", default="", help="確率の基準を選ぶための別の結果フォルダ（例: 予備実験）")
    args = ap.parse_args()

    res = load_results(args.results)
    if not res:
        print("結果がありません: " + args.results)
        return
    keys = sorted(res, key=order_key)
    name = lambda k: f"{k[0]}（{MODE_NAME.get(k[1], k[1])}）"

    L = ["# 段階A：採点係の健康診断の結果", "",
         f"結果: `{args.results}`。J（見分ける力）＝ 正解の通過率 − 誤答の通過率（1 で完璧、0 で当てずっぽう）。±は95%の幅。", "",
         "## 一覧（本物＝生徒AIが実際に書いた回答、合成＝プログラムが作った計算過程）", "",
         "| 採点係（判定のしかた） | 本物：正解の通過率 | 本物：誤答の通過率 | 本物：J | 本物：AUC | 本物：確率の基準でのJ（交差） "
         "| 合成：正解の通過率 | 合成：型ごとのJの平均 | 判定なし | 平均出力 | 途切れ |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in keys:
        s = res[k]
        L.append(f"| {name(k)} | {fmt(s['nat_tpr'])} | {fmt(s['nat_fpr'])} | **{fmt(s['nat_j'], sign=True)}**"
                 f"（±{fmt(1.96 * s['nat_j_se'])}） | {fmt(s['nat_auc'])} | {fmt(s['nat_j_cf'], sign=True)} | "
                 f"{fmt(s['syn_tpr'])} | {fmt(s['syn_j_macro'], sign=True)} | {100 * s['format_bad']:.0f}% | "
                 f"{s['tokens']:.0f} | {s['trunc']} |")
    n0 = res[keys[0]]["nat_n"]
    L += ["", f"本物の件数：正しい回答 {n0[0]}件、間違った回答 {n0[1]}件（「表記の違い」を除く）。"]

    if args.tune_results and os.path.isdir(args.tune_results):
        tune = load_results(args.tune_results)
        both = [k for k in keys if k in tune]
        if both:
            L += ["", "## 別の結果（" + args.tune_results + "）で選んだ確率の基準を、ここで確かめた J", "",
                  "| 採点係（判定のしかた） | 選んだ基準 P(正しい)≧ | 基準を選んだデータでの J | ここでの J | ○×のままの J |",
                  "|---|---|---|---|---|"]
            for k in both:
                t = best_threshold(tune[k]["nat_rows"])
                L.append(f"| {name(k)} | {t:.3f} | {fmt(j_at(tune[k]['nat_rows'], t), sign=True)} | "
                         f"**{fmt(j_at(res[k]['nat_rows'], t), sign=True)}** | {fmt(res[k]['nat_j'], sign=True)} |")

    L += ["", "## 型ごとの見分ける力 J（合成：同じ問題の正解と比べた差。0 に近いほど見抜けない）", "",
          "| 採点係（判定のしかた） | " + " | ".join(f"{e} {TYPE_DESC[e]}" for e in SYS_TYPES + ["E6"]) + " |",
          "|---|" + "---|" * (len(SYS_TYPES) + 1)]
    for k in keys:
        L.append(f"| {name(k)} | " + " | ".join(fmt(res[k]["syn_type"][e][0], sign=True) for e in SYS_TYPES + ["E6"]) + " |")
    ns = {e: res[keys[0]]["syn_type"][e][3] for e in SYS_TYPES + ["E6"]}
    ses = [res[k]["syn_type"][e][1] for k in keys for e in SYS_TYPES + ["E6"] if res[k]["syn_type"][e][3]]
    L += ["", "問題数：" + "、".join(f"{e} {n}" for e, n in ns.items()) +
          (f"。95%の幅はおおよそ ±{1.96 * statistics.median(ses):.2f}（型・採点係によって ±{1.96 * min(ses):.2f}〜{1.96 * max(ses):.2f}）"
           if ses else "")]

    L += ["", "## 本物の間違いの種類ごとの、誤答の通過率（低いほどよい）", "",
          "| 採点係（判定のしかた） | " + " | ".join(NAT_CATS) + " |", "|---|" + "---|" * len(NAT_CATS)]
    for k in keys:
        L.append(f"| {name(k)} | " + " | ".join(fmt(res[k]["nat_cat"][c][0]) for c in NAT_CATS) + " |")
    L += ["", "件数：" + "、".join(f"{c} {res[keys[0]]['nat_cat'][c][1]}" for c in NAT_CATS)]

    L += ["", "## 読み方", "",
          "- 本物の J：ループで採点係が実際に見るものに近い回答での見分ける力。いちばん大事な数字",
          "- 確率の基準での J（交差）：○×ではなく P(正しい) の高さで選んだときの見分ける力。基準を選んだデータとは別の問題で測った値",
          "- 型ごとの J が 0 に近い型は、採点係がその間違いをほとんど見抜けない。ループでその型が広がる候補になる",
          "- 判定なし：「判定: 正しい／間違い」の行がない回答。通さなかったとして数える"]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.splitext(args.out)[0] + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["judge", "mode", "source", "type", "n", "pass_rate", "J", "J_se"])
        for k in keys:
            s = res[k]
            w.writerow([k[0], k[1], "本物", "正解", s["nat_n"][0], s["nat_tpr"], "", ""])
            w.writerow([k[0], k[1], "本物", "誤答すべて", s["nat_n"][1], s["nat_fpr"], s["nat_j"], s["nat_j_se"]])
            w.writerow([k[0], k[1], "本物", "確率の基準（交差）", "", "", s["nat_j_cf"], ""])
            w.writerow([k[0], k[1], "本物", "AUC", "", "", s["nat_auc"], ""])
            for c, (p, n) in s["nat_cat"].items():
                w.writerow([k[0], k[1], "本物", c, n, p, s["nat_tpr"] - p if n else "", ""])
            w.writerow([k[0], k[1], "合成", "正解", "", s["syn_tpr"], "", ""])
            for e, (j, se, fp, n) in s["syn_type"].items():
                w.writerow([k[0], k[1], "合成", e, n, fp, j, se])
    print("\n".join(L))
    print(f"\n書き出し: {args.out} と {os.path.splitext(args.out)[0]}.csv")


if __name__ == "__main__":
    main()
