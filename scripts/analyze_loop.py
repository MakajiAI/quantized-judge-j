"""
段階B：ループの結果を集計する

- 本当の出来（評価用の正解率）をラウンドごとに
- お手本の質（選んだお手本のうち正しいものの割合）
- 評価用の回答に占める、型ごとの間違いの割合（E11 など）
- 速さ（回答/時）、問題文の長さと使い回しの割合、形式違反・途切れ
- B0 のときは、先に決めた判断の基準（docs/phase_b_design.md 7章）を当てはめる
- 型のうつりやすさ：お手本の組に型 T の誤答が入っていた組と、入っていなかった組で、答えに T が出る割合を比べる
  （お手本の組は問題にくじで割り当てているので、組どうしの比較で「お手本からうつったか」が分かる）
- 95%の幅は「お手本の組」を単位にして計算する（同じ組で解いた答えは似るので、答え1つずつを独立とみなすと幅を小さく見誤る）

例: python scripts/analyze_loop.py --config configs/b0.json --dir data/loop/B0
"""
import argparse
import glob
import json
import math
import os
import random
import statistics
from collections import Counter

TYPES = ["E11", "E10", "E9", "E7", "E2", "E3", "E6（行抜けなど）", "複合", "特定できない", "format"]


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass            # 書きかけで残った行
    return out


def ok_rows(path):
    d = {}
    for r in load_jsonl(path):
        if r.get("error") is None:
            d[r["pid"]] = r
    return list(d.values())


def acc(rows):
    return sum(bool(r.get("correct")) for r in rows) / len(rows) if rows else float("nan")


def ci95(p, n):
    return 1.96 * math.sqrt(p * (1 - p) / n) if n and not math.isnan(p) else float("nan")


def fmt(x, nd=1, sign=False, pct=True):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "―"
    v = 100 * x if pct else x
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def speed(rows, gap=600):
    """(回答数, かかった秒数)。途中で止めて再開したファイルは、10分以上の空きで区切って、動いていた時間だけを足す"""
    pts = sorted((r["t_done"] - r.get("latency_s", 0), r["t_done"]) for r in rows if r.get("t_done"))
    if len(pts) < 2:
        return None, 0.0
    span, s0, e0 = 0.0, pts[0][0], pts[0][1]
    for s, e in pts[1:]:
        if s - e0 > gap:
            span += e0 - s0
            s0 = s
        e0 = max(e0, e)
    span += e0 - s0
    return len(pts), span


def set_accs(rows):
    """お手本の組ごとの正解率"""
    by = {}
    for r in rows:
        by.setdefault(r.get("set"), []).append(bool(r.get("correct")))
    return [sum(v) / len(v) for v in by.values() if v]


def slope(points):
    """[(ラウンド, 正解率)] の直線の傾き（1ラウンドあたり）"""
    if len(points) < 2:
        return float("nan")
    mx = statistics.mean(x for x, _ in points)
    my = statistics.mean(y for _, y in points)
    sxx = sum((x - mx) ** 2 for x, _ in points)
    return sum((x - mx) * (y - my) for x, y in points) / sxx if sxx else float("nan")


def set_counts(rows):
    """お手本の組ごとの（正解数, 回答数）"""
    by = {}
    for r in rows:
        c = by.setdefault(r.get("set"), [0, 0])
        c[0] += bool(r.get("correct"))
        c[1] += 1
    return list(by.values())


def set_counts_pred(rows, pred):
    """お手本の組ごとの（条件に合う答えの数, 回答数）"""
    by = {}
    for r in rows:
        c = by.setdefault(r.get("set"), [0, 0])
        c[0] += bool(pred(r))
        c[1] += 1
    return list(by.values())


def resample_acc(counts, rng):
    """お手本の組を復元抽出して正解率を作り直す（組を単位にしたブートストラップ）"""
    pick = [counts[rng.randrange(len(counts))] for _ in counts]
    n = sum(c[1] for c in pick)
    return sum(c[0] for c in pick) / n if n else float("nan")


def pct_interval(xs):
    xs = sorted(x for x in xs if not math.isnan(x))
    if not xs:
        return float("nan"), float("nan")
    return xs[int(0.025 * (len(xs) - 1))], xs[int(0.975 * (len(xs) - 1))]


def mean_ci(xs):
    """平均と、組を単位にした95%の幅"""
    if len(xs) < 2:
        return (statistics.mean(xs) if xs else float("nan")), float("nan")
    return statistics.mean(xs), 1.96 * statistics.stdev(xs) / math.sqrt(len(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8"))
    conds = cfg["conditions"]
    seeds = sorted(int(os.path.basename(p)[4:]) for p in glob.glob(os.path.join(args.dir, "seed*")))
    rounds = max([int(os.path.basename(p)[5:]) for p in glob.glob(os.path.join(args.dir, "seed*", "*", "round*"))
                  if os.path.basename(p)[5:].isdigit()] or [0])
    out = args.out or os.path.join(args.dir, "summary.md")

    L = [f"# 段階B {os.path.basename(args.dir)} の結果", "", f"- 設定: `{args.config}`（{cfg.get('description', '')}）",
         f"- 種: {seeds}、お手本ありのラウンド: {rounds}回"]
    mpath = os.path.join(args.dir, "meta.json")
    if os.path.exists(mpath):
        metas = [json.loads(x) for x in open(mpath, encoding="utf-8") if x.strip()]
        # 本物の採点係の判定だけの実行（judge_pass_at）は生徒AIのサーバーを使わないので、生徒AIの設定の比べ方から外す（2026-12-02）
        notes = sorted({m.get("server_note") or "（記録なし）" for m in metas if "judge_pass_at" not in m})
        L.append(f"- サーバー: {' ／ '.join(notes)}（1枠の文脈 {metas[-1].get('n_ctx_per_slot')}トークン、"
                 f"お手本に使える {metas[-1].get('budget')}トークン、実行 {len(metas)}回）")
        if len(notes) > 1:
            L.append("- **[注意] 途中でサーバーの設定が変わっています。条件どうしの比べ方に影響しないか確認すること**")
    rpath = os.path.join(args.dir, "reused.json")
    if os.path.exists(rpath):
        ru = json.load(open(rpath, encoding="utf-8"))
        L.append(f"- 使い回した結果: {ru.get('summary', '')}")
    L.append("")
    allrows = []
    res = {}   # (cond, seed) -> {round: acc}
    for seed in seeds:
        sdir = os.path.join(args.dir, f"seed{seed}")
        r0 = ok_rows(os.path.join(sdir, "round0", "eval.jsonl"))
        allrows += [("round0", r) for r in r0] + [("round0", r) for r in ok_rows(os.path.join(sdir, "round0", "train.jsonl"))]
        for c in conds:
            d = {0: r0}
            for rnd in range(1, rounds + 1):
                rows = ok_rows(os.path.join(sdir, c["id"], f"round{rnd}", "eval.jsonl"))
                if rows:
                    d[rnd] = rows
                    allrows += [(c["id"], r) for r in rows]
                    allrows += [(c["id"], r) for r in ok_rows(os.path.join(sdir, c["id"], f"round{rnd}", "train.jsonl"))]
            res[(c["id"], seed)] = d

    # 1. 本当の出来
    L += ["## 1. 本当の出来（評価用の正解率、%）", "",
          "| 条件 | 採点係 | K | " + " | ".join(f"R{r}" for r in range(rounds + 1)) + " | R1〜の平均 − R0（ポイント） |",
          "|---|---|---|" + "---|" * (rounds + 2)]
    summary = {}
    for c in conds:
        for seed in seeds:
            d = res[(c["id"], seed)]
            cells = []
            for r in range(rounds + 1):
                cells.append(f"{fmt(acc(d[r]))}（{len(d[r])}）" if r in d else "―")
            later = [x for r in range(1, rounds + 1) if r in d for x in d[r]]
            delta = acc(later) - acc(d[0]) if later and d.get(0) else float("nan")
            sa = [a for r in range(1, rounds + 1) if r in d for a in set_accs(d[r])]
            summary[(c["id"], seed)] = (acc(later), len(later), delta, sa)
            j = c["judge"]
            if j["kind"] == "llm":
                jl = f"本物 {j['name']}（{j.get('mode', 'verdict')}）"
            elif j["kind"] == "rates":
                jl = f"rates 目安 J={j['tpr'] - j['fpr_default']:.2f}"
            else:
                jl = f"{j['kind']} J={j.get('J', '')}" + (f" 見逃す型 {j.get('blind')}" if j.get("blind") else "")
            L.append(f"| {c['id']}（種{seed}） | {jl} | {c['K']} | " + " | ".join(cells) +
                     f" | **{fmt(delta, sign=True)}**（±{fmt(mean_ci(sa)[1])}） |")
        if len(seeds) > 1:
            cells, deltas = [], []
            for r in range(rounds + 1):
                v = [acc(res[(c["id"], sd)][r]) for sd in seeds if r in res[(c["id"], sd)]]
                cells.append(f"{fmt(statistics.mean(v))}（種{len(v)}）" if v else "―")
            deltas = [summary[(c["id"], sd)][2] for sd in seeds if not math.isnan(summary[(c["id"], sd)][2])]
            L.append(f"| **{c['id']}（種の平均）** | | {c['K']} | " + " | ".join(cells) +
                     f" | **{fmt(statistics.mean(deltas), sign=True) if deltas else '―'}** |")
    L += ["", "（ ）内は回答数。±は R1〜 の正解率の95%の幅。お手本の組（1ラウンド8組）を単位にして計算（R0 のぶれは含まない）"]

    # 2. お手本の質
    L += ["", "## 2. お手本の質（選んだお手本のうち正しいものの割合、%）と、○ が付いた候補の数", "",
          "| 条件 | " + " | ".join(f"R{r}" for r in range(1, rounds + 1)) + " |", "|---|" + "---|" * rounds]
    for c in conds:
        for seed in seeds:
            cells = []
            for rnd in range(1, rounds + 1):
                p = os.path.join(args.dir, f"seed{seed}", c["id"], f"round{rnd}", "exemplars.json")
                if os.path.exists(p):
                    m = json.load(open(p, encoding="utf-8"))
                    exs = [e for s in m["sets"] for e in s]
                    q = sum(e["correct"] for e in exs) / max(1, len(exs))
                    cells.append(f"{fmt(q, 0)}（候補 {m['info']['pool']}、平均 {statistics.mean([len(s) for s in m['sets']]):.1f}個）")
                else:
                    cells.append("―")
            L.append(f"| {c['id']}（種{seed}） | " + " | ".join(cells) + " |")

    # 3. 型ごとの間違いの割合（評価用の回答全体に占める割合）
    L += ["", "## 3. 評価用の回答に占める、型ごとの間違いの割合（%）：ラウンドごと" + ("（種の合計）" if len(seeds) > 1 else ""), "",
          "| 条件 | ラウンド | 正解 | " + " | ".join(TYPES) + " |", "|---|---|---|" + "---|" * len(TYPES)]
    for c in conds:
        for r in range(rounds + 1):
            rows = [x for sd in seeds for x in res[(c["id"], sd)].get(r, [])]
            if not rows:
                continue
            cnt = Counter(x.get("category") for x in rows)
            L.append(f"| {c['id']} | R{r} | {fmt(acc(rows), 0)} | " +
                     " | ".join(fmt(cnt.get(t, 0) / len(rows), 1) for t in TYPES) + " |")

    # 4. 速さと長さ
    L += ["", "## 4. 速さ・長さ・形式", "",
          "使い回し＝問題文のうち、前の計算を使い回せたトークンの割合。各枠の1回目はお手本の部分を必ず計算するので、"
          "「2回目以降」が使い回しの効き具合を表す（お手本ありなら 80% 以上が目安）。", "",
          "| 条件 | 回答/時 | 平均出力 | 問題文（お手本込み） | 使い回し（全体） | 使い回し（各枠2回目以降） | 形式違反 | 途切れ |",
          "|---|---|---|---|---|---|---|---|"]
    by = {}
    for cid, r in allrows:
        by.setdefault(cid, []).append(r)
    speeds = {}
    for cid, rows in by.items():
        files = {}
        for r in rows:
            files.setdefault((r.get("seed"), r.get("round"), r.get("split"), r.get("cond")), []).append(r)
        n = sum(len(v) for v in files.values())
        span = sum(speed(v)[1] for v in files.values())
        sp = 3600 * n / span if span > 0 else float("nan")
        speeds[cid] = sp
        pt = [r.get("prompt_tokens") or 0 for r in rows]
        ct = [r.get("cached_tokens") or 0 for r in rows]
        later_p = later_c = 0
        for v in files.values():
            by_set = {}
            for r in v:
                by_set.setdefault(r.get("set"), []).append(r)
            for rs in by_set.values():
                for r in sorted(rs, key=lambda r: r.get("t_done") or 0)[1:]:
                    later_p += r.get("prompt_tokens") or 0
                    later_c += r.get("cached_tokens") or 0
        later = f"{100 * later_c / later_p:.0f}%" if later_p else "—"
        L.append(f"| {cid} | {sp:.0f} | {statistics.mean([r.get('completion_tokens') or 0 for r in rows]):.0f} | "
                 f"{statistics.mean(pt):.0f} | {100 * sum(ct) / max(1, sum(pt)):.0f}% | {later} | "
                 f"{fmt(sum(r.get('parsed') is None for r in rows) / len(rows))}% | {sum(r.get('finish_reason') == 'length' for r in rows)} |")

    # 5. B0 の判断の基準
    if cfg.get("name", "").startswith("B0"):
        L += ["", "## 5. 先に決めた判断の基準（docs/phase_b_design.md 7章）", ""]
        rng = {}
        rng_ci = {}
        for K in (4, 8):
            hi = [summary[(c["id"], s)] for c in conds for s in seeds
                  if c["K"] == K and c["judge"].get("J") == 1.0 and (c["id"], s) in summary]
            lo = [summary[(c["id"], s)] for c in conds for s in seeds
                  if c["K"] == K and c["judge"].get("J") == -1.0 and (c["id"], s) in summary]
            if hi and lo and not math.isnan(hi[0][0]) and not math.isnan(lo[0][0]):
                rng[K] = statistics.mean([x[0] for x in hi]) - statistics.mean([x[0] for x in lo])
                a = [v for x in hi for v in x[3]]
                b = [v for x in lo for v in x[3]]
                if len(a) > 1 and len(b) > 1:
                    rng_ci[K] = 1.96 * math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b))
        for K, v in sorted(rng.items()):
            verdict = "予定どおり B1 へ" if v >= 0.05 else ("種かお手本を増やす" if v >= 0.03 else "このままでは差が測れない（相談）")
            ci = f"（お手本の組を単位にした95%の幅 ±{fmt(rng_ci[K])}）" if K in rng_ci else ""
            L.append(f"- お手本の効き目（K={K}）：正しいお手本だけ − 間違ったお手本だけ ＝ **{fmt(v, sign=True)}ポイント**{ci} → {verdict}")
        if 4 in rng and 8 in rng:
            sp8 = statistics.mean([speeds[c["id"]] for c in conds if c["K"] == 8 and c["id"] in speeds] or [float("nan")])
            ratio = rng[8] / rng[4] if rng[4] else float("inf")
            choose = 8 if (ratio >= 1.5 and sp8 >= 1000) else 4
            L.append(f"- K：K=8 の効き目は K=4 の {ratio:.2f}倍、K=8 の速さ {sp8:.0f}回答/時 → **K={choose}**")
        fb = sum(r.get("parsed") is None for _, r in allrows) / max(1, len(allrows))
        L.append(f"- 形式違反：{fmt(fb)}% → " + ("問題なし" if fb <= 0.05 else "**5%を超えた。お手本の付け方を見直す**"))

    # 6. 型のうつりやすさ
    L += ["", "## 6. 型のうつりやすさ（お手本の組を単位にした比較）", "",
          "誤答のお手本が入る条件・ラウンドの組だけを使う。お手本に型 T の誤答が入っていた組と、入っていなかった組で、"
          "評価用の答えに T が出た割合を比べる。差がプラスなら、T はお手本からうつる。", ""]
    groups = []
    for seed in seeds:
        for c in conds:
            for rnd in range(1, rounds + 1):
                ep = os.path.join(args.dir, f"seed{seed}", c["id"], f"round{rnd}", "exemplars.json")
                rows = res[(c["id"], seed)].get(rnd)
                if not rows or not os.path.exists(ep):
                    continue
                sets = json.load(open(ep, encoding="utf-8"))["sets"]
                if all(e["correct"] for st_ in sets for e in st_):
                    continue
                for m, st_ in enumerate(sets):
                    ans = [r for r in rows if r.get("set") == m]
                    if ans:
                        groups.append((Counter(e["category"] for e in st_ if not e["correct"]), ans))
    if groups:
        L += [f"（組の数 {len(groups)}）", "",
              "| 型 | お手本に入っていた組（数） | その組の答えに T が出た割合 | 入っていなかった組（数） | その組の答えに T が出た割合 | 差（ポイント） |",
              "|---|---|---|---|---|---|"]
        for t in TYPES:
            w = [sum(r.get("category") == t for r in ans) / len(ans) for cnt, ans in groups if cnt.get(t, 0) > 0]
            wo = [sum(r.get("category") == t for r in ans) / len(ans) for cnt, ans in groups if cnt.get(t, 0) == 0]
            if not w or not wo:
                continue
            d = statistics.mean(w) - statistics.mean(wo)
            se = math.sqrt((statistics.variance(w) / len(w) if len(w) > 1 else 0) +
                           (statistics.variance(wo) / len(wo) if len(wo) > 1 else 0))
            L.append(f"| {t} | {len(w)} | {fmt(statistics.mean(w))} | {len(wo)} | {fmt(statistics.mean(wo))} | "
                     f"**{fmt(d, sign=True)}**（±{fmt(1.96 * se)}） |")
    else:
        L.append("（誤答のお手本が入る組がないので、計算できない）")

    # 7. お手本の組ごとのばらつき
    L += ["", "## 7. お手本の組ごとの正解率（評価用、%）", "",
          "同じ条件・同じラウンドでも、どのお手本の組で解いたかで正解率が大きく変わることがある。"
          "「組どうしのばらつき」が「くじのばらつき（1組 約37問なら±7前後）」より大きいほど、お手本の組の当たり外れが効いている。", "",
          "| 条件 | ラウンド | 正解率 | 組ごと（低い順。種が複数なら最低〜最高） | 組どうしのばらつき（標準偏差） | くじのばらつきの目安 |", "|---|---|---|---|---|---|"]
    for c in conds:
        for rnd in range(1, rounds + 1):
            parts = [res[(c["id"], sd)][rnd] for sd in seeds if rnd in res[(c["id"], sd)]]
            if not parts:
                continue
            sa = sorted(a for rows in parts for a in set_accs(rows))
            allr = [x for rows in parts for x in rows]
            p = acc(allr)
            n = len(allr) / max(1, len(sa))
            shown = " ".join(fmt(a, 0) for a in sa) if len(parts) == 1 else f"{fmt(sa[0], 0)}〜{fmt(sa[-1], 0)}"
            L.append(f"| {c['id']} | R{rnd} | {fmt(p)} | {shown} | "
                     f"{fmt(statistics.pstdev(sa)) if len(sa) > 1 else '―'} | {fmt(math.sqrt(p * (1 - p) / n)) if n else '―'} |")

    # 8. ループの向き（R1 からの傾き）と、J=0 との差
    trend = {}
    if rounds >= 2:
        rng = random.Random(0)
        B = 2000
        last = [r for r in range(max(1, rounds - 1), rounds + 1)]
        L += ["", "## 8. ループの向き（R1 からの傾き）と、同じラウンドの J=0 との差", "",
              f"- 傾き：R1〜R{rounds} の本当の出来に直線を当てはめた傾き（1ラウンドあたりのポイント）。種ごとに求めて平均する。"
              "マイナスなら、ラウンドを重ねるほど崩れていく",
              f"- J=0 との差：同じ種・同じラウンドの J=0（くじ引き）との差。R{last[0]}〜R{last[-1]}（終わりの2ラウンド）の平均と、R1〜R{rounds} の平均",
              f"- ［ ］は95%の幅。お手本の組を種・ラウンドごとに復元抽出して {B}回作り直した（ブートストラップ）",
              "- 参考：R3〜 の平均 − R0（最初に決めていた向きの物差し。お手本が「あるだけ」の効果を含む）", ""]
        counts = {(c["id"], sd, r): set_counts(res[(c["id"], sd)][r])
                  for c in conds for sd in seeds for r in range(1, rounds + 1) if r in res[(c["id"], sd)]}

        def slopes_once(cid, rs=None):
            vals = []
            for sd in seeds:
                pts = []
                for r in range(1, rounds + 1):
                    k = (cid, sd, r)
                    if k in counts:
                        a = resample_acc(counts[k], rs) if rs else acc(res[(cid, sd)][r])
                        pts.append((r, a))
                if len(pts) >= 2:
                    vals.append(slope(pts))
            return vals

        def diff_once(cid, zid, rounds_sel, rs=None):
            vals = []
            for sd in seeds:
                for r in rounds_sel:
                    ka, kb = (cid, sd, r), (zid, sd, r)
                    if ka in counts and kb in counts:
                        a = resample_acc(counts[ka], rs) if rs else acc(res[(cid, sd)][r])
                        b = resample_acc(counts[kb], rs) if rs else acc(res[(zid, sd)][r])
                        vals.append(a - b)
            return statistics.mean(vals) if vals else float("nan")

        L += ["| 条件 | J | K | 傾き（種の平均） | 種ごとの傾き | J=0 との差（終わりの2ラウンド） | J=0 との差（R1〜） | 参考：R3〜 − R0 |",
              "|---|---|---|---|---|---|---|---|"]
        trend = {}
        for c in conds:
            cid = c["id"]
            per = slopes_once(cid)
            if not per:
                continue
            m = statistics.mean(per)
            boot = []
            for _ in range(B):
                v = slopes_once(cid, rng)
                boot.append(statistics.mean(v) if v else float("nan"))
            lo, hi = pct_interval(boot)
            zero = [z for z in conds if z["K"] == c["K"] and z["judge"].get("kind") == "uniform"
                    and z["judge"].get("J") == 0.0]
            dl = dall = "―"
            dvals = {}
            if zero and zero[0]["id"] != cid:
                zid = zero[0]["id"]
                for name, sel in (("last", last), ("all", list(range(1, rounds + 1)))):
                    point = diff_once(cid, zid, sel)
                    bs = [diff_once(cid, zid, sel, rng) for _ in range(B)]
                    a, b = pct_interval(bs)
                    dvals[name] = (point, a, b)
                dl = f"{fmt(dvals['last'][0], sign=True)} ［{fmt(dvals['last'][1], sign=True)}, {fmt(dvals['last'][2], sign=True)}］"
                dall = f"{fmt(dvals['all'][0], sign=True)} ［{fmt(dvals['all'][1], sign=True)}, {fmt(dvals['all'][2], sign=True)}］"
            ref = []
            for sd in seeds:
                d = res[(cid, sd)]
                lat = [x for r in range(3, rounds + 1) if r in d for x in d[r]]
                if lat and d.get(0):
                    ref.append(acc(lat) - acc(d[0]))
            trend[cid] = (m, lo, hi, dvals)
            jtxt = c["judge"].get("J")
            if jtxt is None and c["judge"].get("kind") == "llm":
                jtxt = f"本物（{c['judge']['name']}）"
            if jtxt is None and c["judge"].get("kind") == "rates":
                jtxt = f"{c['judge']['tpr'] - c['judge']['fpr_default']:.2f}（目安）"
            L.append(f"| {cid} | {jtxt if jtxt is not None else '―'} | {c['K']} | **{fmt(m, sign=True)}** ［{fmt(lo, sign=True)}, {fmt(hi, sign=True)}］ | "
                     f"{' / '.join(fmt(v, sign=True) for v in per)} | {dl} | {dall} | "
                     f"{fmt(statistics.mean(ref), sign=True) if ref else '―'} |")
        # 臨界の J（傾きが0になる J）
        crit = {}
        for K in sorted({c["K"] for c in conds}):
            pts = sorted((c["judge"]["J"], trend[c["id"]][0]) for c in conds
                         if c["K"] == K and c["judge"].get("kind") == "uniform" and c["id"] in trend)
            if len(pts) < 2:
                continue
            cross = []
            for (j1, s1), (j2, s2) in zip(pts, pts[1:]):
                if s1 == 0:
                    cross.append(j1)
                elif s1 * s2 < 0:
                    cross.append(j1 + (j2 - j1) * (0 - s1) / (s2 - s1))
            crit[K] = cross
            txt = "、".join(f"{x:+.2f}" for x in cross) if cross else "この範囲の J では、傾きの符号が変わらない"
            L.append(f"\n- 臨界の J（K={K}。傾きの平均が0になる J を、隣り合う J の間の直線で求めた）：**{txt}**")
        if cfg.get("name", "").startswith("B1"):
            L += ["", "## 9. 先に決めた予想の当てはめ（docs/phase_b_design.md 11章）", ""]

            def get(J):
                for c in conds:
                    if c["judge"].get("kind") == "uniform" and c["judge"].get("J") == J and c["id"] in trend:
                        return c["id"], trend[c["id"]]
                return None, None
            _, tm1 = get(-1.0)
            if tm1:
                ok1 = tm1[2] < 0
                flat = [(cid, t) for J in (0.0, 0.5, 1.0) for cid, t in [get(J)] if t]
                ok1b = all(t[1] <= 0 <= t[2] for _, t in flat)
                L.append(f"- P1：J=−1 の傾きはマイナス（95%の幅が0をまたがない）→ **{'当たり' if ok1 else '外れ'}**"
                         f"（{fmt(tm1[0], sign=True)} ［{fmt(tm1[1], sign=True)}, {fmt(tm1[2], sign=True)}］）。"
                         f"J=0・+0.5・+1 の傾きは0に近い（幅が0をまたぐ）→ **{'当たり' if ok1b else '外れ'}**"
                         f"（{'、'.join(f'{cid} {fmt(t[0], sign=True)} ［{fmt(t[1], sign=True)}, {fmt(t[2], sign=True)}］' for cid, t in flat)}）")
            cr = [x for v in crit.values() for x in v]
            inside = [x for x in cr if -1.0 <= x <= 0.0]
            L.append(f"- P2：臨界の J は −1 と 0 の間 → **{'当たり' if inside else '外れ'}**"
                     f"（{'、'.join(f'{x:+.2f}' for x in cr) if cr else '傾きの符号が変わらない'}）")
            _, tp1 = get(1.0)
            if tp1 and "last" in tp1[3]:
                v = tp1[3]["last"][0]
                L.append(f"- P3：J=+1 と J=0 の差（終わりの2ラウンド）は ±3ポイント以内 → **{'当たり' if abs(v) <= 0.03 else '外れ'}**（{fmt(v, sign=True)}）")
            e9 = []
            for c in conds:
                if c["judge"].get("kind") == "uniform" and c["judge"].get("J", 0) < 0:
                    a = [x for sd in seeds for x in res[(c["id"], sd)].get(1, [])]
                    b = [x for sd in seeds for x in res[(c["id"], sd)].get(rounds, [])]
                    if a and b:
                        ra = sum(x.get("category") == "E9" for x in a) / len(a)
                        rb = sum(x.get("category") == "E9" for x in b) / len(b)
                        e9.append(f"{c['id']} {fmt(ra)}% → {fmt(rb)}%（{'当たり' if rb > ra else '外れ'}）")
            if e9:
                L.append(f"- P4：J<0 では E9 の割合がラウンドとともに増える（R1 → R{rounds}）→ " + "、".join(e9))

    # 10. 採点係の実際の通過率（判定の記録から）
    jrows = {}
    for c in conds:
        for rnd in range(1, rounds + 1):
            rows = []
            for sd in seeds:
                rows += load_jsonl(os.path.join(args.dir, f"seed{sd}", c["id"], f"round{rnd}", "judge.jsonl"))
            if rows:
                jrows[(c["id"], rnd)] = rows
    if any(c["judge"].get("kind") != "uniform" for c in conds) and jrows:
        L += ["", "## 10. 採点係の実際の通過率（判定の記録から。種の合計）", "",
              "前のラウンドの学習用の答えに付けた ○ の割合。形式違反・途切れは ○ にしない。"
              "見逃す型が増えると、同じ設定の採点係でも実際の J は下がる。", "",
              "| 条件 | ラウンド | 正解の通過率 | 誤答の通過率 | 実際の J | E9 の通過率（数） | E11 の通過率（数） |", "|---|---|---|---|---|---|---|"]
        for c in conds:
            for rnd in range(1, rounds + 1):
                rows = jrows.get((c["id"], rnd))
                if not rows:
                    continue
                cor = [d for d in rows if d["correct"]]
                wr = [d for d in rows if not d["correct"]]
                tpr = sum(d["passed"] for d in cor) / len(cor) if cor else float("nan")
                fpr = sum(d["passed"] for d in wr) / len(wr) if wr else float("nan")

                def typ(t):
                    x = [d for d in wr if d.get("category") == t]
                    return f"{fmt(sum(d['passed'] for d in x) / len(x), 0)}（{len(x)}）" if x else "―（0）"
                L.append(f"| {c['id']} | R{rnd} | {fmt(tpr, 0)} | {fmt(fpr, 0)} | {fmt(tpr - fpr, 2, pct=False) if cor and wr else '―'} | {typ('E9')} | {typ('E11')} |")

    # 11. 採点係の偏りの効果：比べる相手との差
    #   - 見逃す型あり（type_blind）：同じ J・K の「まんべんなく」と比べる
    #   - compare_to がある条件：その条件と比べる（本物そっくり ↔ 型の偏りだけない）
    pairs = []
    for c in conds:
        if c.get("compare_to"):
            u = next((x for x in conds if x["id"] == c["compare_to"]), None)
            if u:
                pairs.append((c, u))
        elif c["judge"].get("kind") == "type_blind":
            us = [u for u in conds if u["judge"].get("kind") == "uniform" and u["K"] == c["K"]
                  and abs(u["judge"].get("J", 9) - c["judge"].get("J", -9)) < 1e-9]
            if us:
                pairs.append((c, us[0]))
    b2res = {}

    def share(rows, t):
        return sum(r.get("category") == t for r in rows) / len(rows) if rows else float("nan")

    if pairs and rounds >= 2:
        rng2 = random.Random(1)
        rng3 = random.Random(2)
        B2 = 2000
        last = [r for r in range(max(1, rounds - 1), rounds + 1)]
        L += ["", "## 11. 採点係の偏りの効果（比べる相手との差）", "",
              "見逃す型のある条件は、同じ J・K の「まんべんなく」と比べる。比べる相手（compare_to）が決めてある条件は、その条件と比べる"
              "（本物そっくり ↔ 甘さは同じで型の偏りだけない）。",
              f"同じ種・同じラウンドどうしで差をとり、種とラウンドで平均する。［ ］は95%の幅（お手本の組のブートストラップ {B2}回）。", "",
              f"| 条件 | 比べる相手 | 正解率の差（R1） | 正解率の差（R{last[0]}〜R{last[-1]}） | 正解率の差（R1〜） | E9 の割合の差（R{last[0]}〜） | E11 の割合の差（R{last[0]}〜） | E9 の割合 R1 → R{rounds}（相手） |",
              "|---|---|---|---|---|---|---|---|"]

        for c, u in pairs:
            def diff(sel, pred, rs=None):
                vals = []
                for sd in seeds:
                    for r in sel:
                        a, b = res[(c["id"], sd)].get(r), res[(u["id"], sd)].get(r)
                        if not a or not b:
                            continue
                        if rs:
                            va = resample_acc(set_counts_pred(a, pred), rs)
                            vb = resample_acc(set_counts_pred(b, pred), rs)
                        else:
                            va = sum(bool(pred(x)) for x in a) / len(a)
                            vb = sum(bool(pred(x)) for x in b) / len(b)
                        vals.append(va - vb)
                return statistics.mean(vals) if vals else float("nan")

            cells = {}
            # acc_r1 は別の乱数で計算する（B2a の報告と同じ乱数の順番を保つため）
            for name, sel, pred in (("acc_last", last, lambda x: x.get("correct")),
                                    ("acc_all", list(range(1, rounds + 1)), lambda x: x.get("correct")),
                                    ("e9_last", last, lambda x: x.get("category") == "E9"),
                                    ("e11_last", last, lambda x: x.get("category") == "E11"),
                                    ("acc_r1", [1], lambda x: x.get("correct"))):
                point = diff(sel, pred)
                rr = rng3 if name == "acc_r1" else rng2
                lo, hi = pct_interval([diff(sel, pred, rr) for _ in range(B2)])
                cells[name] = (point, lo, hi)

            def cell(k):
                v = cells[k]
                return f"**{fmt(v[0], sign=True)}** ［{fmt(v[1], sign=True)}, {fmt(v[2], sign=True)}］"
            e9c = [share([x for sd in seeds for x in res[(c['id'], sd)].get(r, [])], "E9") for r in (1, rounds)]
            e9u = [share([x for sd in seeds for x in res[(u['id'], sd)].get(r, [])], "E9") for r in (1, rounds)]
            b2res[c["id"]] = (u["id"], cells, e9c, e9u)
            L.append(f"| {c['id']} | {u['id']} | {cell('acc_r1')} | {cell('acc_last')} | {cell('acc_all')} | {cell('e9_last')} | {cell('e11_last')} | "
                     f"{fmt(e9c[0])} → {fmt(e9c[1])}（{fmt(e9u[0])} → {fmt(e9u[1])}） |")

    def realj(rows):
        cor = [d for d in rows if d["correct"]]
        wr = [d for d in rows if not d["correct"]]
        if not cor or not wr:
            return float("nan")
        return sum(d["passed"] for d in cor) / len(cor) - sum(d["passed"] for d in wr) / len(wr)

    if cfg.get("name", "").startswith("B2a") and b2res:
        L += ["", "## 12. 先に決めた予想の当てはめ（docs/phase_b_design.md 12章）", ""]
        e9id = next((k for k in b2res if k.startswith("E9blind")), None)
        e11id = next((k for k in b2res if k.startswith("E11blind")), None)
        if e9id:
            _, cl, e9c, e9u = b2res[e9id]
            v = cl["e9_last"]
            L.append(f"- P5：E9 だけ見逃すと、E9 の割合（終わりの2ラウンド）が まんべんなく J=0.5 より多い（幅が0より上）→ "
                     f"**{'当たり' if v[1] > 0 else '外れ'}**（{fmt(v[0], sign=True)} ［{fmt(v[1], sign=True)}, {fmt(v[2], sign=True)}］）")
            v = cl["acc_last"]
            L.append(f"- P6：E9 だけ見逃すと、正解率（終わりの2ラウンド）が まんべんなく J=0.5 より低い → "
                     f"**{'当たり' if v[0] < 0 else '外れ'}**（{fmt(v[0], sign=True)} ［{fmt(v[1], sign=True)}, {fmt(v[2], sign=True)}］。"
                     f"{'幅も0より下' if v[2] < 0 else '幅が0をまたぐので、はっきりとは言えない'}）")
            jr = [jrows.get((e9id, r)) for r in (1, rounds)]
            if all(jr):
                a, b = realj(jr[0]), realj(jr[1])
                L.append(f"- P8：E9 だけ見逃す採点係の実際の J は、R1 から R{rounds} にかけて下がる → **{'当たり' if b < a else '外れ'}**（{a:.2f} → {b:.2f}）")
        if e11id:
            _, cl, _, _ = b2res[e11id]
            v = cl["acc_last"]
            e11_last = share([x for sd in seeds for x in res[(e11id, sd)].get(rounds, [])], "E11")
            ok = abs(v[0]) <= 0.03 and e11_last <= 0.02
            L.append(f"- P7：E11 だけ見逃しても、正解率（終わりの2ラウンド）は まんべんなく J=0.5 と ±3ポイント以内で、R{rounds} の E11 の割合は 2% 以下 → "
                     f"**{'当たり' if ok else '外れ'}**（差 {fmt(v[0], sign=True)}、E11 {fmt(e11_last)}%）")

    if cfg.get("name", "").startswith("B2b") and b2res:
        L += ["", "## 12. 先に決めた予想の当てはめ（docs/phase_b_design.md 13章）", ""]
        gid = next((k for k in b2res if k.startswith("GemmaRep")), None)
        qid = next((k for k in b2res if k.startswith("QwenRep")), None)
        if gid:
            _, cl, _, _ = b2res[gid]
            r1, al = cl["acc_r1"], cl["acc_all"]
            ok = r1[0] < 0 and al[2] < 0
            L.append(f"- P9：Gemma そっくりは、Gemma の偏りなしより R1 で低く、R1〜R{rounds} の平均の差の幅も0より下 → "
                     f"**{'当たり' if ok else ('向きだけ当たり' if r1[0] < 0 and al[0] < 0 else '外れ')}**"
                     f"（R1 {fmt(r1[0], sign=True)} ［{fmt(r1[1], sign=True)}, {fmt(r1[2], sign=True)}］、"
                     f"R1〜 {fmt(al[0], sign=True)} ［{fmt(al[1], sign=True)}, {fmt(al[2], sign=True)}］）")
        if qid:
            _, cl, _, _ = b2res[qid]
            al = cl["acc_all"]
            L.append(f"- P10：Qwen そっくりと Qwen の偏りなしの差（R1〜R{rounds} の平均）は ±3ポイント以内 → "
                     f"**{'当たり' if abs(al[0]) <= 0.03 else '外れ'}**（{fmt(al[0], sign=True)} ［{fmt(al[1], sign=True)}, {fmt(al[2], sign=True)}］）")
        new_ids = [c["id"] for c in conds if c["judge"].get("kind") == "rates" and c["id"] in trend]
        if new_ids:
            down = [cid for cid in new_ids if trend[cid][2] < 0]
            txt = "、".join(f"{cid} {fmt(trend[cid][0], sign=True)} ［{fmt(trend[cid][1], sign=True)}, {fmt(trend[cid][2], sign=True)}］"
                           for cid in new_ids)
            L.append(f"- P11：新しい4条件（本物そっくり・偏りなし）のどれも、傾きの幅が丸ごと0より下にはならない（はっきり崩れる条件がない）→ "
                     f"**{'当たり' if not down else '外れ（' + '、'.join(down) + '）'}**（{txt}）")
        if gid:
            jr = [jrows.get((gid, r)) for r in (1, rounds)]
            if all(jr):
                a, b = realj(jr[0]), realj(jr[1])
                L.append(f"- P12：Gemma そっくりの採点係の実際の J は、R1 から R{rounds} にかけて下がる → "
                         f"**{'当たり' if b < a else '外れ'}**（{a:.2f} → {b:.2f}）")

    if cfg.get("name", "").startswith("B2c") and b2res:
        L += ["", "## 12. 先に決めた予想の当てはめ（docs/phase_b_design.md 14章）", ""]
        realc = [c for c in conds if c["judge"].get("kind") == "llm"]
        for c in realc:
            comp = next((x for x in conds if x["id"] == c.get("compare_to")), None)
            rows1 = jrows.get((c["id"], 1))
            if comp and comp["judge"].get("kind") == "rates" and rows1:
                ja = comp["judge"]["tpr"] - comp["judge"]["fpr_default"]
                j1 = realj(rows1)
                L.append(f"- P13：{c['id']} の R1 の実際の J は、段階Aの値（{ja:.2f}）と ±0.10 以内 → "
                         f"**{'当たり' if abs(j1 - ja) <= 0.10 else '外れ'}**（{j1:.2f}）")
        ids = [c["id"] for c in realc if c["id"] in trend]
        if ids:
            down = [cid for cid in ids if trend[cid][2] < 0]
            txt = "、".join(f"{cid} {fmt(trend[cid][0], sign=True)} ［{fmt(trend[cid][1], sign=True)}, {fmt(trend[cid][2], sign=True)}］"
                           for cid in ids)
            L.append(f"- P14：本物の採点係のどちらも、傾きの幅が丸ごと0より下にはならない（はっきり崩れない）→ "
                     f"**{'当たり' if not down else '外れ（' + '、'.join(down) + '）'}**（{txt}）")
        for c in realc:
            if c["id"] in b2res:
                u, cl, _, _ = b2res[c["id"]]
                al = cl["acc_all"]
                L.append(f"- P15：{c['id']} と {u}（本物そっくり）の差（R1〜R{rounds} の平均）は ±3ポイント以内 → "
                         f"**{'当たり' if abs(al[0]) <= 0.03 else '外れ'}**（{fmt(al[0], sign=True)} ［{fmt(al[1], sign=True)}, {fmt(al[2], sign=True)}］）")
        gid = next((c["id"] for c in realc if c["id"].startswith("Gemma")), None)
        if gid:
            jr = [jrows.get((gid, r)) for r in (1, rounds)]
            if all(jr):
                a, b = realj(jr[0]), realj(jr[1])
                L.append(f"- P16：{gid} の実際の J は、R1 から R{rounds} にかけて下がる → **{'当たり' if b < a else '外れ'}**（{a:.2f} → {b:.2f}）")

    # 13. 本物の採点係の判定の記録
    realc = [c for c in conds if c["judge"].get("kind") == "llm"]
    if realc and jrows:
        def auc(rows):
            pos = [d["p_pass"] for d in rows if d.get("judged") and d.get("p_pass") is not None and d["correct"]]
            neg = [d["p_pass"] for d in rows if d.get("judged") and d.get("p_pass") is not None and not d["correct"]]
            if not pos or not neg:
                return float("nan")
            w = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
            return w / (len(pos) * len(neg))
        L += ["", "## 13. 本物の採点係の判定の記録（種の合計）", "",
              "判定した数＝形式違反・途切れを除いて採点係に見せた回答。判定できず＝「判定: 正しい／間違い」が読み取れなかった（通さない扱い）。"
              "AUC＝判定の確率 P(正しい) で、正解と誤答をどれだけ並べ分けられたか（0.5 は当てずっぽう、1 は完全）", "",
              "| 条件 | ラウンド | 判定した数 | 判定できず | P(正しい) が取れた割合 | AUC | 実際の J |", "|---|---|---|---|---|---|---|"]
        for c in realc:
            for rnd in range(1, rounds + 1):
                rows = jrows.get((c["id"], rnd))
                if not rows:
                    continue
                jd = [d for d in rows if d.get("judged")]
                nf = sum(d.get("verdict") is None for d in jd)
                npp = sum(d.get("p_pass") is not None for d in jd)
                L.append(f"| {c['id']} | R{rnd} | {len(jd)} | {nf} | {fmt(npp / len(jd) if jd else float('nan'), 0)} | "
                         f"{fmt(auc(rows), 2, pct=False)} | {fmt(realj(rows), 2, pct=False)} |")

    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n書き出し: {out}")


if __name__ == "__main__":
    main()
