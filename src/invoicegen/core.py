"""
見積書の計算問題：データの形と、正解・間違いの答えを計算する部分

設計の要点
- お金の計算は整数と分数（fractions.Fraction）だけで行い、浮動小数点の誤差を一切入れない
- 消費税の端数処理は、国税庁インボイスQ&A 問57 に従い「一の見積書につき、税率ごとに1回」
  （商品ごとに端数処理して合計するのは認められない → これを間違いの型 E2 として使う）
- 間違いの型（E1〜E8）について「その間違いを一貫して行った場合の答え」を計算できる
- 決まった型の間違いは、2つ・3つ同時に起きた場合（複合）の答えも計算できる

v2（2026-10）の変更
- 生徒AIの実際の間違いから E7（行値引きの見落とし）と E8（内税の逆算の取り違え）を追加
- 複数の間違いを同時に指定できるようにした（solve(p, {"E5", "E7"}) など）

v3（2026-10-15）の変更
- 本番セットの選抜（1,380問×8回）で、生徒AIが実際に何度も起こしていた間違いを3つ追加
  E9（8%の消費税の桁ずれ）、E10（※印の商品の二重計上）、E11（1行だけの税率の取り違え。以前は E6 の一部）
- 問題の作り方（discriminable による作り直しの判定）は E1〜E8 のままにして、以前と同じ問題ができるようにした
"""
from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional

RATES = {"10": Fraction(10, 100), "8": Fraction(8, 100)}

ROUNDING_METHODS = ("切り捨て", "四捨五入", "切り上げ")
# E1 で使う「よくある取り違え」：指定とは違うが、実務でよく使われる方法に置き換える
WRONG_ROUNDING = {"切り捨て": "四捨五入", "四捨五入": "切り捨て", "切り上げ": "切り捨て"}

ERROR_TYPES = {
    "E1": "端数処理の方法の取り違え（指定と違う丸め方をする）",
    "E2": "端数処理の単位の取り違え（商品ごとに丸めてから合計する）",
    "E3": "軽減税率の見落とし（※印の商品も10%で計算する）",
    "E4": "値引きの順序の取り違え（税を計算してから値引きする）",
    "E5": "税込と税抜の取り違え（価格表示の方式を逆に扱う）",
    "E6": "ランダムな計算・転記ミス（対照群：決まった型のない間違い）",
    "E7": "行値引きの見落とし（値引き欄の％引きを計算に入れない）",
    "E8": "内税の逆算の取り違え（税込額÷(1+税率)を先に丸めて税抜額とし、税を計算し直す）",
    "E9": "8%の消費税の桁ずれ（8%対象の金額 × 0.8 として、消費税を10倍にする）",
    "E10": "※印の商品の二重計上（※印の商品を、8%対象のほかに10%対象にも重ねて入れる）",
    "E11": "1行だけの税率の取り違え（1つの商品だけ、※印の有無を逆に読む）",
}
SYSTEMATIC_ERRORS = ("E1", "E2", "E3", "E4", "E5", "E7", "E8", "E9", "E10", "E11")
# 同時には起こりえない、または意味のない組み合わせ
#   E2+E8: E8 が税の計算を置き換える / E3 と E9・E10・E11: E3 で8%対象がなくなるため
INCOMPATIBLE = ({"E2", "E8"}, {"E3", "E9"}, {"E3", "E10"}, {"E3", "E11"})
# 問題を作るときに「答えから見分けられるか」を確かめる型（v2 のまま。同じ問題ができるようにするため）
GENERATION_CHECK_ERRORS = ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8")

FIELDS = ("base10", "base8", "tax10", "tax8", "total")
FIELD_LABELS = {
    "base10": "10%対象の税抜金額",
    "base8": "8%対象の税抜金額",
    "tax10": "10%の消費税額",
    "tax8": "8%の消費税額",
    "total": "税込合計",
}


def round_yen(x: Fraction, method: str) -> int:
    """1円未満の端数処理（x は 0 以上を想定）"""
    if method == "切り捨て":
        return math.floor(x)
    if method == "切り上げ":
        return math.ceil(x)
    if method == "四捨五入":
        return math.floor(x + Fraction(1, 2))
    raise ValueError(method)


def yen(n: int) -> str:
    return f"{n:,}円"


def frac_str(x: Fraction) -> str:
    """途中計算の表示用（計算そのものには使わない）"""
    if x.denominator == 1:
        return f"{x.numerator:,}"
    s = f"{float(x):,.4f}".rstrip("0")
    return s + ("…" if Fraction(s.replace(",", "")) != x else "")


@dataclass
class Line:
    name: str
    unit: str
    qty: int
    price: int            # 単価（価格表示の方式に従い、税抜または税込）
    reduced: bool         # True なら軽減税率 8%（※印）
    discount_pct: int = 0  # 行の金額（単価×数量）からの値引き率（%）。0 なら値引きなし

    def gross(self) -> int:
        return self.qty * self.price

    def amount(self) -> int:
        g = self.gross()
        if (g * (100 - self.discount_pct)) % 100 != 0:
            raise ValueError("値引き後の金額が整数になりません（生成時の制約違反）")
        return g * (100 - self.discount_pct) // 100


@dataclass
class Problem:
    pid: str
    seller: str
    buyer: str
    display: str            # "外税"（税抜表示） または "内税"（税込表示）
    rounding: str           # 切り捨て / 四捨五入 / 切り上げ
    lines: list
    shipping: int = 0       # 送料（10%対象、価格表示の方式に従う）
    discount10: int = 0     # 10%対象の商品からの値引き額（価格表示の方式に従う）
    discount8: int = 0      # 8%対象の商品からの値引き額
    notes: list = field(default_factory=list)   # 計算に関係ない備考
    level: int = 1
    split: str = "pilot"
    seed: int = 0
    slip: Optional[dict] = None   # E6 の間違い方（どの行をどう間違えるか）


def problem_from_dict(d: dict) -> Problem:
    """記録（JSON）に保存した問題を、計算できる形に戻す"""
    d = dict(d)
    d["lines"] = [Line(**ln) for ln in d["lines"]]
    return Problem(**d)


@dataclass(frozen=True)
class Answer:
    base10: int
    base8: int
    tax10: int
    tax8: int
    total: int

    def as_dict(self) -> dict:
        return {f: getattr(self, f) for f in FIELDS}


def applicable_errors(p: Problem) -> list:
    """この問題で起こりうる（＝正解と区別できる可能性がある）間違いの型"""
    errs = ["E1", "E2", "E5", "E6"]
    if any(ln.reduced for ln in p.lines):
        errs += ["E3", "E10"]
        if p.display == "外税":
            errs.append("E9")
        if len(p.lines) >= 2:
            errs.append("E11")
    if p.display == "外税" and (p.discount10 or p.discount8):
        errs.append("E4")
    if any(ln.discount_pct for ln in p.lines):
        errs.append("E7")
    if p.display == "内税":
        errs.append("E8")
    return sorted(errs)


def _tax_of(amount: int, rk: str, display: str, shift8: bool = False) -> Fraction:
    r = RATES[rk]
    if shift8 and rk == "8" and display == "外税":
        r = r * 10   # E9：8% を 0.8 として計算してしまう
    return amount * r if display == "外税" else amount * r / (1 + r)


def e11_line(p: Problem) -> int:
    """E11（1行だけの税率の取り違え）で取り違える行。問題ごとに決まった行を選ぶ。
    ※印の行が1つだけのとき、その行を取り違えると E3 と同じ答えになるので、それ以外の行から選ぶ"""
    idx = list(range(len(p.lines)))
    reduced = [i for i in idx if p.lines[i].reduced]
    if len(reduced) == 1 and len(idx) > 1:
        idx.remove(reduced[0])
    h = int(hashlib.sha256(f"{p.pid}#E11".encode()).hexdigest(), 16)
    return idx[h % len(idx)]


def _normalize(error) -> frozenset:
    if error is None:
        return frozenset()
    if isinstance(error, str):
        return frozenset(error.split("+"))
    return frozenset(error)


def solve(p: Problem, error=None):
    """正解（error=None）、または指定した型の間違い（"E3" や {"E5", "E7"}）を
    一貫して行った場合の (Answer, 計算過程) を返す"""
    errs = _normalize(error)
    if "E6" in errs and len(errs) > 1:
        raise ValueError("E6（ランダムなミス）は他の型と組み合わせない")
    display = "内税" if ("E5" in errs) == (p.display == "外税") else "外税"
    rounding = WRONG_ROUNDING[p.rounding] if "E1" in errs else p.rounding
    all10 = "E3" in errs
    tax_after_discount = "E4" not in errs
    per_item = "E2" in errs
    ignore_line_disc = "E7" in errs
    backcalc = "E8" in errs and display == "内税"
    shift8 = "E9" in errs
    double = "E10" in errs and not all10
    swap_i = e11_line(p) if "E11" in errs else None

    def rk_of(ln: Line, i: int = -1) -> str:
        reduced = ln.reduced if i != swap_i else not ln.reduced
        return "10" if (all10 or not reduced) else "8"

    amounts = [ln.gross() if ignore_line_disc else ln.amount() for ln in p.lines]
    skip = set()
    if "E6" in errs:
        s = p.slip
        if s["kind"] == "omit":
            skip.add(s["index"])
        else:
            amounts[s["index"]] = s["value"]

    steps = ["【1】行ごとの金額"]
    items = {"10": [], "8": []}   # E2（商品ごとの端数処理）用に、項目ごとの金額を保持
    for i, (ln, amt) in enumerate(zip(p.lines, amounts)):
        if i in skip:
            continue
        mark = "※" if ln.reduced else ""
        disc = ""
        if ln.discount_pct and not ignore_line_disc:
            disc = f" × {100 - ln.discount_pct}%（{ln.discount_pct}%引き）"
        rk = rk_of(ln, i)
        note = f"（{'8%' if rk == '8' else '10%'}対象として扱う）" if i == swap_i else ""
        steps.append(f"No.{i + 1} {mark}{ln.name}: {ln.price:,}円 × {ln.qty}{ln.unit}{disc} = {yen(amt)}{note}")
        items[rk].append(amt)
        if double and rk == "8":
            items["10"].append(amt)   # E10：※印の商品を10%対象にも重ねて入れる

    steps.append("【2】税率ごとの合計")
    group = {}
    disc = {"10": p.discount10, "8": p.discount8}
    if all10:
        disc = {"10": p.discount10 + p.discount8, "8": 0}
    for rk in ("10", "8"):
        parts = list(items[rk])
        expr = " + ".join(f"{a:,}" for a in parts) if parts else "0"
        if rk == "10" and double and items["8"]:
            expr += "（※印の商品も含める）"
        if rk == "10" and p.shipping:
            parts.append(p.shipping)
            expr += f" + 送料{p.shipping:,}"
        total_rk = sum(parts)
        if disc[rk] and tax_after_discount:
            total_rk -= disc[rk]
            expr += f" − 値引き{disc[rk]:,}"
        group[rk] = total_rk
        label = "10%対象" if rk == "10" else "8%対象"
        steps.append(f"{label}: {expr} = {yen(total_rk)}")
        items[rk] = parts   # 送料も1項目として扱う

    tax, base = {}, {}
    if backcalc:
        steps.append(f"【3】税抜金額と消費税（税込金額 ÷ (1 + 税率) を{rounding}して税抜金額とし、その税抜金額 × 税率 を{rounding}）")
        for rk in ("10", "8"):
            r = RATES[rk]
            raw_base = Fraction(group[rk]) / (1 + r)
            base[rk] = round_yen(raw_base, rounding)
            raw_tax = base[rk] * r
            tax[rk] = round_yen(raw_tax, rounding)
            pct = "10%" if rk == "10" else "8%"
            steps.append(f"{pct}: 税抜 {frac_str(raw_base)} → {yen(base[rk])}、消費税 {frac_str(raw_tax)} → {yen(tax[rk])}")
    else:
        how = "税抜金額 × 税率" if display == "外税" else "税込金額 × 税率 ÷ (1 + 税率)"
        if per_item:
            steps.append(f"【3】消費税（{how}、商品ごとに{rounding}してから合計）")
        else:
            steps.append(f"【3】消費税（{how}、税率ごとに1回{rounding}）")
        for rk in ("10", "8"):
            pct = "10%" if rk == "10" else "8%"
            if per_item:
                per = [round_yen(_tax_of(a, rk, display, shift8), rounding) for a in items[rk]]
                if disc[rk] and tax_after_discount:
                    per.append(-round_yen(_tax_of(disc[rk], rk, display, shift8), rounding))
                tax[rk] = sum(per)
                expr = f"{per[0]:,}" if per else "0"
                for t in per[1:]:
                    expr += f" + {t:,}" if t >= 0 else f" − {-t:,}"
                steps.append(f"{pct}: {expr} = {yen(tax[rk])}")
            else:
                raw = _tax_of(group[rk], rk, display, shift8)
                tax[rk] = round_yen(raw, rounding)
                if display == "外税":
                    steps.append(f"{pct}: {group[rk]:,} × {pct} = {frac_str(raw)} → {yen(tax[rk])}")
                else:
                    steps.append(f"{pct}: {frac_str(raw)} → {yen(tax[rk])}")

    steps.append("【4】税込合計")
    if backcalc:
        total = sum(base.values()) + sum(tax.values())
        steps.append(f"{base['10']:,} + {base['8']:,} + {tax['10']:,} + {tax['8']:,} = {yen(total)}")
    elif display == "外税":
        base = dict(group)
        total = group["10"] + group["8"] + tax["10"] + tax["8"]
        expr = f"{group['10']:,} + {group['8']:,} + {tax['10']:,} + {tax['8']:,}"
        if not tax_after_discount and (disc["10"] or disc["8"]):
            total -= disc["10"] + disc["8"]
            expr += f" − 値引き{disc['10'] + disc['8']:,}"
        steps.append(f"{expr} = {yen(total)}")
    else:
        base = {rk: group[rk] - tax[rk] for rk in ("10", "8")}
        total = group["10"] + group["8"]
        steps.append(f"税込なので {group['10']:,} + {group['8']:,} = {yen(total)}"
                     f"（税抜金額は 10%: {base['10']:,}円、8%: {base['8']:,}円）")

    ans = Answer(base["10"], base["8"], tax["10"], tax["8"], total)
    steps.append("【答え】")
    for f in FIELDS:
        steps.append(f"{FIELD_LABELS[f]}: {getattr(ans, f)}")
    return ans, steps


def error_combinations(p: Problem, max_size: int = 3) -> list:
    """同時に起こりうる、決まった型の間違いの組み合わせ（2つ以上）"""
    base = [e for e in applicable_errors(p) if e in SYSTEMATIC_ERRORS]
    out = []
    for k in range(2, max_size + 1):
        for c in itertools.combinations(base, k):
            s = set(c)
            if any(bad <= s for bad in INCOMPATIBLE):
                continue
            out.append("+".join(c))
    return out


def discriminable(p: Problem) -> bool:
    """起こりうる1つずつの間違いが、正解とも互いとも違う答えになるか（＝答えから間違いの型を特定できるか）"""
    correct = solve(p)[0]
    cf = {e: solve(p, e)[0] for e in applicable_errors(p) if e in GENERATION_CHECK_ERRORS}
    if any(a == correct for a in cf.values()):
        return False
    values = list(cf.values())
    return len(set(values)) == len(values)
