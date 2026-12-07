"""AIの回答から5つの数字を読み取り、正解・どの型の間違いかを判定する部分"""
from __future__ import annotations

import re
import unicodedata
from fractions import Fraction

import copy

from .core import FIELD_LABELS, FIELDS, RATES, SYSTEMATIC_ERRORS, applicable_errors, problem_from_dict, round_yen, solve

import math


def parse_answer(text: str):
    """回答文から5つの数字を取り出す。1つでも見つからなければ None（形式違反）"""
    t = unicodedata.normalize("NFKC", text or "")
    # 「10% 対象の税抜金額」のように、ラベルの途中に空白を入れる書き方も読めるよう、空白をすべて取り除く
    t = re.sub(r"[ \t\u3000]+", "", t)
    out = {}
    for f in FIELDS:
        label = re.escape(FIELD_LABELS[f])
        hits = re.findall(label + r"\**[:：]\**(-?[0-9][0-9,]*)", t)
        if not hits:
            return None
        out[f] = int(hits[-1].replace(",", ""))   # 最後に書かれた値を採用
    return out


def _same(parsed, ans) -> bool:
    return all(parsed[f] == ans[f] for f in FIELDS)


def _consistency(record: dict, parsed: dict) -> dict:
    """答えの中の数字どうしが、取引条件に照らして食い違っていないか（計算ミスの場所の手がかり）"""
    k = record["knobs"]
    total_ok = parsed["total"] == parsed["base10"] + parsed["base8"] + parsed["tax10"] + parsed["tax8"]
    tax_ok = True
    for rk, bf, tf in (("10", "base10", "tax10"), ("8", "base8", "tax8")):
        r = RATES[rk]
        b, t = parsed[bf], parsed[tf]
        if b < 0 or t < 0:
            tax_ok = False
            continue
        if k["display"] == "外税":
            expect = round_yen(b * r, k["rounding"])
        else:
            expect = round_yen((b + t) * r / (1 + r), k["rounding"])
        tax_ok &= (t == expect)
    return {"self_total_ok": total_ok, "self_tax_ok": tax_ok}


def _line_slips(record: dict, parsed: dict):
    """型に当てはまらない間違いのうち、1か所だけの読み違い・書き落としを特定する。
    動作確認で実際に見つかったもの：1行の読み落とし、1行だけの値引きの見落とし、数量の掛け忘れ、
    1行だけの税率の取り違え、全体値引きの見落とし、送料の見落とし。
    そこに決まった型の間違いが1つ重なった場合も調べる。見つからなければ None"""
    try:
        p = problem_from_dict(record["problem"])
    except (KeyError, TypeError):
        return None
    mixed = len({l.reduced for l in p.lines}) == 2
    n_disc = sum(1 for l in p.lines if l.discount_pct)
    variants = []

    def add(label, fn):
        q = copy.deepcopy(p)
        fn(q)
        variants.append((label, q))

    for i, ln in enumerate(p.lines):
        add(f"E6:行抜け(No.{i + 1})", lambda q, i=i: q.lines.pop(i))
        if ln.discount_pct and n_disc > 1:
            add(f"E6:行値引きの見落とし(No.{i + 1})", lambda q, i=i: setattr(q.lines[i], "discount_pct", 0))
        if ln.qty > 1:
            add(f"E6:数量の掛け忘れ(No.{i + 1})", lambda q, i=i: setattr(q.lines[i], "qty", 1))
        if mixed:
            # 1行だけの税率の取り違えは、v3 から決まった型 E11 として数える（どの行かは問わない）
            add(f"E11(No.{i + 1})", lambda q, i=i: setattr(q.lines[i], "reduced", not q.lines[i].reduced))
    if p.discount10 or p.discount8:
        add("E6:全体値引きの見落とし", lambda q: (setattr(q, "discount10", 0), setattr(q, "discount8", 0)))
    if p.shipping:
        add("E6:送料の見落とし", lambda q: setattr(q, "shipping", 0))

    singles = [e for e in applicable_errors(p) if e in SYSTEMATIC_ERRORS and e != "E11"]
    for extra in [None] + singles:
        found = []
        for label, q in variants:
            try:
                a = solve(q, extra)[0].as_dict()
            except (ValueError, IndexError, KeyError):
                continue
            if _same(parsed, a):
                found.append(label + (f"+{extra}" if extra else ""))
        if found:
            return "|".join(found)
    return None


def _reporting(record: dict, parsed: dict):
    """計算は正しいのに、税抜金額の欄に「値引き前」や「送料抜き」の金額を書いた回答（消費税と合計は正しい）。
    問題文 v1 では、税抜金額に値引き・送料を入れるかが読み取りにくかった（問題文 v2 で1文足した）"""
    try:
        p = problem_from_dict(record["problem"])
    except (KeyError, TypeError):
        return None
    a = record["answer"]
    wrong = {f for f in FIELDS if parsed[f] != a[f]}
    if not wrong or not wrong <= {"base10", "base8"}:
        return None
    opt10 = {}
    if p.discount10:
        opt10[p.discount10] = "値引き前"
    if p.shipping:
        opt10[-p.shipping] = "送料抜き"
    if p.discount10 and p.shipping:
        opt10[p.discount10 - p.shipping] = "値引き前・送料抜き"
    d10, d8 = parsed["base10"] - a["base10"], parsed["base8"] - a["base8"]
    if d10 and d10 not in opt10:
        return None
    if d8 and not (p.discount8 and d8 == p.discount8):
        return None
    kinds = []
    if d10:
        kinds.append(opt10[d10])
    if d8 and "値引き前" not in kinds:
        kinds.append("値引き前")
    return "表記:" + "・".join(kinds) + "の税抜金額"


_NUM = r"\d[\d,]*(?:\.\d+)?%?"
_OP = r"\s*[+\-−×*]\s*"
_EXPR = re.compile(r"(?<![\d.,+\-−×*/÷%])(" + _NUM + r"(?:" + _OP + _NUM + r")+)\s*=\s*(\d[\d,]*(?:\.\d+)?)")


def _num(s: str) -> Fraction:
    s = s.replace(",", "")
    return Fraction(s[:-1]) / 100 if s.endswith("%") else Fraction(s)


def _eval(expr: str) -> Fraction:
    """足し算・引き算・掛け算だけの式を計算する（掛け算を先に）"""
    toks = re.findall(r"[+\-−×*]|" + _NUM, expr)
    terms, ops, cur, i = [], [], _num(toks[0]), 1
    while i < len(toks):
        op, x = toks[i], _num(toks[i + 1])
        if op in "×*":
            cur *= x
        else:
            terms.append(cur)
            ops.append(op)
            cur = x
        i += 2
    terms.append(cur)
    v = terms[0]
    for op, x in zip(ops, terms[1:]):
        v = v + x if op == "+" else v - x
    return v


def arithmetic_slips(text: str) -> list:
    """回答文の中の「a + b = c」「a × b = c」などの式で、計算が合っていないものを返す（E6 の手がかり）"""
    t = unicodedata.normalize("NFKC", text or "")
    for a, b in (("\\times", "×"), ("\\cdot", "×"), ("\\%", "%"), ("$", ""), ("**", ""), ("円", ""), ("\\,", ",")):
        t = t.replace(a, b)
    t = re.sub(r"\\text\{[^}]*\}", "", t)
    bad = []
    for m in _EXPR.finditer(t):
        try:
            v, c = _eval(m.group(1)), _num(m.group(2))
        except (ValueError, ZeroDivisionError, IndexError):
            continue
        if re.search("[×*]", m.group(1)):
            ok = abs(v - c) * 10000 <= max(1, abs(v)) or c in (math.floor(v), math.ceil(v))
        else:
            ok = abs(v - c) <= Fraction(1, 2)
        if not ok:
            bad.append(m.group(0))
    return bad


def grade(record: dict, parsed, text: str = None) -> dict:
    """本当の出来（5つすべて正しいか）と、どの間違いの型に一致したかを返す
    matched_error:
      None        … 正解
      "E3"        … 1つの型と一致
      "E5+E7"     … 2つ以上の型が同時に起きた答えと一致（最も少ない組み合わせを採用）
      "E1|E2"     … 同じ数の組み合わせが複数一致（どちらとも言えない）
      "E6:行抜け(No.2)" … 1か所だけの読み違い・書き落とし（行抜け、数量の掛け忘れ など。
                          決まった型が重なれば "+E5" などが付く）
      "E11(No.3)" … 1行だけの税率の取り違え（どの行でも E11 として数える）
      "表記:値引き前の税抜金額" … 計算は正しいが、税抜金額の欄に値引き前・送料抜きの金額を書いた
      "E6:計算の書き間違い" … 回答文の中の式（a + b = c など）の計算が合っていない（text を渡したときだけ）
      "E6:合計の計算ミス" … 税込合計だけが違う
      "none"      … どれとも一致しない（計算ミスなど、場所を特定できない間違い）
      "format"    … 5つの数字を読み取れない
    """
    if parsed is None:
        return {"correct": False, "format_ok": False, "wrong_fields": list(FIELDS), "matched_error": "format",
                "total_correct": False}
    wrong = [f for f in FIELDS if parsed[f] != record["answer"][f]]
    out = {"correct": not wrong, "format_ok": True, "wrong_fields": wrong, "matched_error": None,
           "total_correct": parsed["total"] == record["answer"]["total"]}
    if not wrong:
        return out
    hits = [e for e, cf in record["counterfactuals"].items() if _same(parsed, cf["answer"])]
    if not hits:
        combos = [key for key, a in record.get("combo_answers", {}).items() if _same(parsed, a)]
        if combos:
            m = min(len(c.split("+")) for c in combos)
            hits = sorted(c for c in combos if len(c.split("+")) == m)
    if not hits:
        rep = _reporting(record, parsed)
        if rep:
            hits = [rep]
    if not hits:
        slip = _line_slips(record, parsed)
        if slip:
            hits = [slip]
    if not hits and text and arithmetic_slips(text):
        hits = ["E6:計算の書き間違い"]
    if not hits and wrong == ["total"]:
        hits = ["E6:合計の計算ミス"]
    out["matched_error"] = "|".join(sorted(hits)) if hits else "none"
    out.update(_consistency(record, parsed))
    return out


def looks_like_loop(text: str, min_span: int = 200, max_unit: int = 80) -> bool:
    """回答の終わりが、同じ文字列のくり返しで埋まっているか（出力の崩れ）。
    例：「※※※※…」や、同じ1行を何十回もくり返す出力。上限をいくら増やしても終わらない種類の途切れを見分ける。
    くり返しの単位が max_unit 文字以下で、くり返し部分が min_span 文字以上、4回以上続くときに True"""
    t = (text or "").rstrip()
    n = len(t)
    for u in range(1, max_unit + 1):
        if 4 * u > n:
            break
        unit = t[n - u:]
        r = 1
        while (r + 1) * u <= n and t[n - (r + 1) * u:n - r * u] == unit:
            r += 1
        if r >= 4 and r * u >= min_span:
            return True
    return False
