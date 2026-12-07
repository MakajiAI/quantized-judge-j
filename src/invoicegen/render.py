"""問題文と、記録用データ（JSON）を作る部分"""
from __future__ import annotations

from dataclasses import asdict

from .core import (ERROR_TYPES, FIELD_LABELS, FIELDS, Problem, applicable_errors, error_combinations, solve)

# 問題文の版
#   1: パイロット v2・本番セットの選抜（2026-10-14）で使った問題文
#   2: 送料・全体値引きがある問題に「税率ごとの税抜金額」の意味を1文足した（2026-10-15）。
#      選抜で、計算は正しいのに値引き前や送料抜きの金額を書く回答が見つかったため（docs/findings.md）。
#      送料も全体値引きもない問題の文は 1 と同じ
QUESTION_VERSION = 2

FORMAT_INSTRUCTION = (
    "計算の過程を簡潔に書いたあと、最後に次の5行を必ずこの形式で書いてください"
    "（数字は半角、カンマや「円」は付けない。該当がない場合は0）。\n"
    + "\n".join(f"{FIELD_LABELS[f]}: <数字>" for f in FIELDS)
)


def base_note(p: Problem) -> str:
    """問題文 v2 で足す1文（送料・全体値引きがなければ空）"""
    parts = []
    if p.shipping:
        parts.append("送料を含め")
    if p.discount10 or p.discount8:
        parts.append("お値引きを差し引いたあと")
    if not parts:
        return ""
    return f"なお、税率ごとの税抜金額は、消費税の計算の元になる金額（{'、'.join(parts)}の金額）です。"


def render_problem(p: Problem, version: int = QUESTION_VERSION) -> str:
    inner = p.display == "内税"
    rows = []
    for i, ln in enumerate(p.lines, 1):
        mark = "※" if ln.reduced else ""
        disc = f"{ln.discount_pct}%引き" if ln.discount_pct else "―"
        rows.append(f"| {i} | {mark}{ln.name} | {ln.qty}{ln.unit} | {ln.price:,}円 | {disc} |")
    price_note = "税込（内税）。単価・送料・値引き額はすべて税込です" if inner else "税抜（外税）。単価・送料・値引き額はすべて税抜です"
    out = [
        "【御見積書】",
        f"宛先：{p.buyer} 御中",
        f"発行：{p.seller}",
        f"価格表示：{price_note}",
        f"取引条件：消費税額の1円未満の端数は、税率ごとに1回、{p.rounding}とします。",
        "",
        "| No | 品名 | 数量 | 単価 | 値引き |",
        "|---|---|---|---|---|",
        *rows,
    ]
    if any(ln.discount_pct for ln in p.lines):
        out.append("値引き欄の「○%引き」は、その行の金額（単価×数量）から差し引く割合です。")
    if any(ln.reduced for ln in p.lines):
        out.append("※印は軽減税率（8%）の対象、それ以外は標準税率（10%）の対象です。")
    else:
        out.append("すべて標準税率（10%）の対象です。")
    if p.shipping:
        out.append(f"送料：{p.shipping:,}円（標準税率10%の対象）")
    if p.discount10:
        out.append(f"お値引き：10%対象の商品の合計から {p.discount10:,}円 を値引きします（消費税の計算前に差し引きます）。")
    if p.discount8:
        out.append(f"お値引き：8%対象の商品の合計から {p.discount8:,}円 を値引きします（消費税の計算前に差し引きます）。")
    if p.notes:
        out.append("備考：" + "／".join(p.notes))
    out += ["", "この見積書について、税率ごとの税抜金額、税率ごとの消費税額、税込合計を求めてください。"]
    if version >= 2 and base_note(p):
        out.append(base_note(p))
    return "\n".join(out)


def to_record(p: Problem, question_version: int = QUESTION_VERSION) -> dict:
    """1問分の記録。正解と、起こりうる各間違いの答え・計算過程をすべて含める"""
    from .generate import complications_of, prior_difficulty
    ans, steps = solve(p)
    errs = applicable_errors(p)
    cf = {}
    for e in errs:
        a, s = solve(p, e)
        diff = [f for f in FIELDS if getattr(a, f) != getattr(ans, f)]
        cf[e] = {
            "description": ERROR_TYPES[e],
            "answer": a.as_dict(),
            "trace": "\n".join(s),
            "fields_changed": diff,
            "abs_total_diff": abs(a.total - ans.total),
            "max_abs_diff": max(abs(getattr(a, f) - getattr(ans, f)) for f in FIELDS),
        }
    combos = {}
    for key in error_combinations(p):
        a = solve(p, key)[0]
        if a != ans:
            combos[key] = a.as_dict()
    comps = complications_of(p)
    return {
        "pid": p.pid, "split": p.split, "level": p.level, "seed": p.seed,
        "question": render_problem(p, question_version),
        "question_version": question_version,
        "format_instruction": FORMAT_INSTRUCTION,
        "answer": ans.as_dict(),
        "solution_trace": "\n".join(steps),
        "applicable_errors": errs,
        "counterfactuals": cf,
        "combo_answers": combos,
        "knobs": {
            "complications": comps,
            "n_complications": len(comps),
            "n_lines": len(p.lines),
            "mixed_rates": any(l.reduced for l in p.lines),
            "display": p.display,
            "rounding": p.rounding,
            "n_line_discounts": sum(1 for l in p.lines if l.discount_pct),
            "category_discount": bool(p.discount10 or p.discount8),
            "shipping": bool(p.shipping),
            "n_noop_notes": len(p.notes),
        },
        "prior_difficulty": prior_difficulty(p),
        "problem": asdict(p),
    }
