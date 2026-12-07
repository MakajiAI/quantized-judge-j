"""
難しさ調整の結果を集計する
例: python scripts/analyze_calibration.py --data data/pilot_v2.jsonl --results data/calib/student_v2.jsonl
出力: 問題ごとの表（CSV）と、まとめ（Markdown）
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from invoicegen import looks_like_loop  # noqa: E402

SYS = ["E1", "E2", "E3", "E4", "E5", "E7", "E8", "E9", "E10", "E11"]
CATS = SYS + ["E6（行抜けなど）", "表記の違い", "複合", "どちらとも言えない", "特定できない", "format"]
COMPLICATIONS = ["内税", "行値引き", "全体値引き", "送料", "丸め方", "備考"]


def category(m):
    if m == "format":
        return "format"
    if m in (None, "none", "other"):
        return "特定できない"
    if "|" in m:
        return "どちらとも言えない"
    if m.startswith("表記:"):
        return "表記の違い"
    if "+" in m:
        return "複合"
    if m.startswith("E6"):
        return "E6（行抜けなど）"
    return re.sub(r"\(.*\)$", "", m)   # "E11(No.2)" → "E11"


def involved(m):
    """その間違いに関わった決まった型（複合や行抜けとの重なりも数える）"""
    if not m or m in ("none", "format", "other"):
        return set()
    return {t for t in SYS if t in (re.sub(r"\(.*?\)", "", x) for x in m.replace("|", "+").split("+"))}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_loop(r):
    """出力が同じ文字のくり返しで崩れて途切れたか（古い結果ファイルには記録がないので、その場で判定する）"""
    if r.get("finish_reason") != "length":
        return False
    return r["loop"] if "loop" in r else looks_like_loop(r.get("content", ""))


def pct(x):
    return f"{100 * x:.0f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot_v2.jsonl")
    ap.add_argument("--results", default="data/calib/student_v2.jsonl")
    ap.add_argument("--band", default="0.25,0.75", help="本番セットに使う正解率の範囲（8回中2〜6回正解）")
    args = ap.parse_args()
    lo, hi = (float(x) for x in args.band.split(","))

    recs = {r["pid"]: r for r in load_jsonl(args.data)}
    latest = {}
    for r in load_jsonl(args.results):
        if r.get("error") is None:
            latest[(r["pid"], r["sample"])] = r   # 同じ (問題, 回数) が複数あれば最後のもの
    by_pid = defaultdict(list)
    for (pid, _), r in latest.items():
        by_pid[pid].append(r)

    per = []
    for pid, rs in by_pid.items():
        rec = recs[pid]
        n = len(rs)
        c = sum(1 for r in rs if r.get("correct"))
        cats = Counter(category(r.get("matched_error")) for r in rs if not r.get("correct"))
        toks = [r["completion_tokens"] for r in rs if r.get("completion_tokens")]
        k = rec["knobs"]
        per.append({
            "pid": pid, "split": rec.get("split", ""), "level": rec["level"], "n": n, "n_correct": c, "p": round(c / n, 4),
            "n_format_bad": sum(1 for r in rs if not r.get("format_ok")),
            "n_truncated": sum(1 for r in rs if r.get("finish_reason") == "length"),
            "n_loop": sum(1 for r in rs if is_loop(r)),
            "n_thinking_leak": sum(1 for r in rs if r.get("thinking_leak")),
            "mean_tokens": round(statistics.mean(toks), 1) if toks else "",
            "n_lines": k["n_lines"], "mixed_rates": k["mixed_rates"],
            "complications": "・".join(k.get("complications", [])),
            "answer_total": rec["answer"]["total"],
            **{f"err_{c_}": cats.get(c_, 0) for c_ in CATS},
        })
    per.sort(key=lambda x: (x["level"], x["pid"]))

    base = os.path.splitext(args.results)[0]
    with open(base + "_per_problem.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per[0].keys()))
        w.writeheader()
        w.writerows(per)

    rows = list(latest.values())
    N = len(rows)
    L = [f"# 生徒AIの難しさ調整の結果（{os.path.basename(args.results)}）", ""]
    L += ["## 全体", "",
          f"- 回答数: {N}（{len(per)}問）",
          f"- 正解率（5つの数字がすべて正しい）: {pct(sum(bool(r.get('correct')) for r in rows) / N)}",
          f"- 税込合計だけ正しい割合: {pct(sum(bool(r.get('total_correct')) for r in rows) / N)}",
          f"- 形式違反（5つの数字を読み取れない）: {pct(sum(not r.get('format_ok') for r in rows) / N)}",
          f"- 出力が上限で途切れた: {sum(r.get('finish_reason') == 'length' for r in rows)} 回"
          f"（うち、同じ文字のくり返しで崩れたもの {sum(is_loop(r) for r in rows)} 回）",
          f"- 考える過程の混入: {sum(bool(r.get('thinking_leak')) for r in rows)} 回",
          f"- 平均の出力: {statistics.mean([r['completion_tokens'] for r in rows if r.get('completion_tokens')] or [0]):.0f} トークン",
          ""]

    by_lv = defaultdict(list)
    for x in per:
        by_lv[x["level"]].append(x)
    L += ["## レベル別の正解率（レベル＝複雑さの数）", "",
          f"| レベル | 問題数 | 平均の正解率 | p=0 | p=1 | {lo}≦p≦{hi} | 0.1≦p≦0.9 |", "|---|---|---|---|---|---|---|"]
    for lv, xs in sorted(by_lv.items()):
        ps = [x["p"] for x in xs]
        L.append(f"| L{lv} | {len(xs)} | {statistics.mean(ps):.2f} | {pct(sum(p == 0 for p in ps) / len(ps))} | "
                 f"{pct(sum(p == 1 for p in ps) / len(ps))} | {pct(sum(lo <= p <= hi for p in ps) / len(ps))} | "
                 f"{pct(sum(0.1 <= p <= 0.9 for p in ps) / len(ps))} |")

    splits = sorted({x["split"] for x in per})
    if len(splits) > 1:
        L += ["", "## 学習用・評価用（品目だけが違う）別の正解率", "",
              "| 区分 | レベル | 問題数 | 平均の正解率 | " + f"{lo}≦p≦{hi} |", "|---|---|---|---|---|"]
        for sp in splits:
            for lv, xs in sorted(by_lv.items()):
                ps = [x["p"] for x in xs if x["split"] == sp]
                if ps:
                    L.append(f"| {sp} | L{lv} | {len(ps)} | {statistics.mean(ps):.2f} | "
                             f"{pct(sum(lo <= p <= hi for p in ps) / len(ps))} |")

    L += ["", "## 正解率の分布（問題数）", "", "| レベル | 0 | 〜0.25 | 〜0.5 | 〜0.75 | 1未満 | 1 |", "|---|---|---|---|---|---|---|"]
    for lv, xs in sorted(by_lv.items()):
        b = [0] * 6
        for x in xs:
            p = x["p"]
            b[0 if p == 0 else 5 if p == 1 else 1 if p <= .25 else 2 if p <= .5 else 3 if p <= .75 else 4] += 1
        L.append(f"| L{lv} | " + " | ".join(map(str, b)) + " |")

    L += ["", "## 複雑さごとの正解率（どの条件が難しさに効いているか）", "",
          "| 条件 | あり：問題数 | あり：正解率 | なし：問題数 | なし：正解率 | 差 |", "|---|---|---|---|---|---|"]
    views = [(c, (lambda c: lambda x: c in x["complications"].split("・"))(c)) for c in COMPLICATIONS]
    views.append(("軽減税率の混在", lambda x: bool(x["mixed_rates"])))
    for name, fn in views:
        a = [x["p"] for x in per if fn(x)]
        b = [x["p"] for x in per if not fn(x)]
        if a and b:
            L.append(f"| {name} | {len(a)} | {statistics.mean(a):.2f} | {len(b)} | {statistics.mean(b):.2f} | "
                     f"{statistics.mean(a) - statistics.mean(b):+.2f} |")
    L += ["", "| 行数 | 問題数 | 平均の正解率 |", "|---|---|---|"]
    for n_l in sorted({x["n_lines"] for x in per}):
        ps = [x["p"] for x in per if x["n_lines"] == n_l]
        L.append(f"| {n_l} | {len(ps)} | {statistics.mean(ps):.2f} |")

    L += ["", "## 間違いの内訳（間違えた回答が、どの型と一致したか）", "",
          "| レベル | " + " | ".join(CATS) + " |", "|" + "---|" * (len(CATS) + 1)]
    for lv in sorted(by_lv):
        cnt = Counter()
        for x in by_lv[lv]:
            for c_ in CATS:
                cnt[c_] += x[f"err_{c_}"]
        tot = sum(cnt.values()) or 1
        L.append(f"| L{lv} | " + " | ".join(f"{cnt[c_]}（{pct(cnt[c_] / tot)}）" for c_ in CATS) + " |")

    wrong = [r for r in rows if not r.get("correct")]
    inv = Counter()
    for r in wrong:
        for t in involved(r.get("matched_error")):
            inv[t] += 1
    L += ["", "## 決まった型ごとの登場回数（単独・複合・行抜けとの重なりをすべて数える）", "",
          "| 型 | 回数 | 間違い全体に占める割合 |", "|---|---|---|"]
    for t in SYS:
        L.append(f"| {t} | {inv[t]} | {pct(inv[t] / max(1, len(wrong)))} |")

    e6 = Counter()
    for r in wrong:
        m = r.get("matched_error") or ""
        if m.startswith("E6:"):
            e6[m[3:].split("(")[0].split("+")[0].split("|")[0]] += 1
    if e6:
        L += ["", "## 1か所だけの読み違い・書き落とし（E6）の内訳", "", "| 種類 | 回数 |", "|---|---|"]
        for kind, c_ in e6.most_common():
            L.append(f"| {kind} | {c_} |")

    unk = [r for r in wrong if category(r.get("matched_error")) == "特定できない"]
    if unk:
        L += ["", "## 「特定できない」間違いの手がかり", "",
              f"- 合計が自分の4つの数字の和と合わない（足し算のミス）: {pct(sum(r.get('self_total_ok') is False for r in unk) / len(unk))}",
              f"- 消費税が自分の税抜金額から計算した値と合わない（税の計算ミス）: {pct(sum(r.get('self_tax_ok') is False for r in unk) / len(unk))}",
              f"- どちらも合っている（行の金額や集計の段階のミス）: "
              f"{pct(sum(r.get('self_total_ok') is True and r.get('self_tax_ok') is True for r in unk) / len(unk))}"]

    L += ["", "## 本番セットを作るための目安", ""]
    for lv, xs in sorted(by_lv.items()):
        band = sum(lo <= x["p"] <= hi for x in xs) / len(xs)
        L.append(f"- L{lv}: 学習用の範囲（{lo}〜{hi}）に入る問題の割合 {pct(band)}")
    L.append("- 本番セットの選び方は scripts/select_sets.py（8回中2〜6回正解の問題から、各レベル同じ数を選ぶ）。")

    with open(base + "_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n書き出し: {base}_per_problem.csv / {base}_summary.md")


if __name__ == "__main__":
    main()
