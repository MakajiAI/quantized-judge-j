"""
見積書の問題を、難しさのレベルに応じてランダムに作る部分

GSM-Symbolic（Mirzadeh et al., ICLR 2025）の考え方を借りている
- 問題を「型（テンプレート）＋変数＋制約」で作り、正解をプログラムで保証する
- 難しさは「計算に関わる条件（節）の数」を増やして上げる（GSM-P1/P2 に相当）
- 計算に関係ない、しかし関係ありそうな備考を入れる（GSM-NoOp に相当）
"""
from __future__ import annotations

import math
import random

from .core import Line, Problem, ROUNDING_METHODS, applicable_errors, discriminable, solve

# ---- 品目カタログ（架空の取引。A/B に分けて、学習用と評価用で品目が重ならないようにする）----
CATALOG_10 = [
    ("コピー用紙（A4・500枚）", "箱", 380, 620), ("ボールペン（10本入）", "箱", 450, 980),
    ("クリアファイル（100枚）", "袋", 600, 1480), ("USBメモリ 64GB", "個", 980, 2680),
    ("LANケーブル 3m", "本", 280, 890), ("名刺印刷（100枚）", "式", 1200, 3300),
    ("トナーカートリッジ", "本", 2800, 6800), ("段ボール箱（120サイズ）", "枚", 95, 260),
    ("延長コード 5m", "本", 680, 1980), ("ホワイトボードマーカー（8色）", "セット", 520, 1380),
    ("ハンドソープ詰替 2L", "本", 780, 1680), ("ファイルボックス", "個", 210, 580),
    ("付箋（10冊パック）", "パック", 330, 870), ("電卓", "台", 1280, 3980),
    ("ゴミ袋 45L（50枚）", "袋", 290, 760), ("オフィス清掃（1回）", "回", 4800, 9800),
]
CATALOG_8 = [
    ("ミネラルウォーター 2L", "本", 78, 168), ("緑茶ペットボトル 500ml", "本", 64, 138),
    ("コーヒー豆 500g", "袋", 980, 2480), ("クッキー詰め合わせ", "箱", 1080, 3240),
    ("会議用弁当", "食", 640, 1580), ("紅茶ティーバッグ（50袋）", "箱", 420, 1180),
    ("米 5kg", "袋", 1980, 3680), ("カップスープ（30食）", "箱", 980, 2280),
    ("どら焼き（10個入）", "箱", 1280, 2680), ("インスタントコーヒー 200g", "瓶", 680, 1580),
    ("ドライフルーツ 1kg", "袋", 1380, 3480), ("おにぎりセット", "食", 380, 980),
]
SELLERS = ["株式会社ミナト事務機", "アオバ商事株式会社", "有限会社ヒバリ堂", "株式会社カナエ物産",
           "シノノメ商会株式会社", "株式会社ツクシ・オフィスサプライ"]
BUYERS = ["株式会社サクラ設計", "合同会社ユウヒ製作所", "株式会社コトブキ技研", "医療法人ナギサ会",
          "株式会社ハルカ物流", "一般社団法人ミドリ文化協会"]
STAFF = ["佐藤", "鈴木", "高橋", "田中", "伊藤", "渡辺"]

# ---- 難しさのレベル（v2）----
# 動作確認（v1）で、生徒AIの正解率が L1=100% → L2=25% → L3・L4=0% と急に落ちたため、
# 「複雑さ（計算に関わる条件）」を1つずつ足していく形に作り直した（GSM-Symbolic の P1/P2 と同じ考え方）。
# 数字の桁も小さくして、桁の大きい計算ミスばかりにならないようにした。
COMPLICATIONS = ("内税", "行値引き", "全体値引き", "送料", "丸め方", "備考")
LEVELS = {
    0: dict(k=0, n_lines=(3, 3), p_mixed=0.7, qty=(1, 12)),
    1: dict(k=1, n_lines=(3, 3), p_mixed=0.9, qty=(1, 12)),
    2: dict(k=2, n_lines=(3, 4), p_mixed=0.9, qty=(1, 15)),
    3: dict(k=3, n_lines=(4, 4), p_mixed=0.9, qty=(1, 20)),
    4: dict(k=4, n_lines=(4, 5), p_mixed=0.9, qty=(1, 20)),
}
LINE_DISCOUNTS = (5, 10, 15, 20, 25, 30)
SHIPPING = (500, 650, 800, 935, 1000, 1200, 1480, 2000)
CAT_DISCOUNTS = (300, 500, 800, 1000, 1500, 2000, 3000, 5000)

# ---- 問題の作り方の種類 ----
# pilot: 難しさ調整用（v2 のパイロット。内税を含む6種類の複雑さから選ぶ）
# main : 本番セットの候補。パイロットの結果を受けて、次の2点だけを変えた
#   - 内税を除く（生徒AIの正解率がほぼ0で、学びの材料にならないため。docs/findings.md）
#   - 軽減税率（8%）の品目を必ず混ぜる（混ぜない問題は正解率0.93で、ほとんどが簡単すぎたため）
PROFILES = {
    "pilot": dict(tag="v2", exclude=(), p_mixed=None),
    "main": dict(tag="v2main", exclude=("内税",), p_mixed=1.0),
}


def _catalog(items, split):
    if split == "train":
        return items[0::2]
    if split == "eval":
        return items[1::2]
    return items   # pilot はすべて使う


def _price(rng, lo, hi):
    """実在しそうな価格：末尾の数字を 0/8/5 に寄せつつ、端数が出る価格も混ぜる"""
    p = rng.randint(lo, hi)
    tail = rng.choices(["0", "8", "5", "any"], weights=[3, 3, 2, 4])[0]
    if tail != "any":
        p = p - p % 10 + int(tail)
    return max(p, 1)


def _noop_notes(rng, lines, k):
    pool = [
        "お支払い条件：月末締め翌月末払い",
        "本見積書の有効期限：発行日より30日間",
        "振込手数料は貴社にてご負担ください",
        f"納期：ご注文後{rng.randint(3, 10)}営業日",
        f"ご不明点は担当（{rng.choice(STAFF)}）までお問い合わせください",
    ]
    ln = rng.choice(lines)   # 「関係ありそうな数字」を含む備考（GSM-NoOp 型）
    pool.append(f"前回お見積り時の{ln.name}の単価は{max(ln.price + rng.choice([-50, -30, 20, 40, 60]), 1):,}円でした")
    pool.append(f"数量は前回のご注文実績（{ln.qty + rng.randint(1, 9)}{ln.unit}）を参考にしています")
    return rng.sample(pool, k)


def _make_slip(rng, p: Problem):
    """E6（ランダムな計算・転記ミス）の具体的な間違い方を1つ決める"""
    i = rng.randrange(len(p.lines))
    amt = p.lines[i].amount()
    kind = rng.choices(["digit", "swap", "omit"], weights=[5, 3, 2])[0]
    if kind == "swap":
        s = str(amt)
        js = [j for j in range(len(s) - 1) if s[j] != s[j + 1]]
        if js:
            j = rng.choice(js)
            new = int(s[:j] + s[j + 1] + s[j] + s[j + 2:])
            if new != amt:
                return {"index": i, "kind": "swap", "value": new}
        kind = "digit"
    if kind == "digit":
        k = rng.choice([1, 2]) if amt >= 100 else 1
        delta = 10 ** k * rng.choice([-1, 1])
        new = amt + delta if amt + delta > 0 else amt + abs(delta)
        return {"index": i, "kind": "digit", "value": new}
    return {"index": i, "kind": "omit", "value": 0}


def make_problem(level: int, seed: int, split: str = "pilot", max_tries: int = 300,
                 profile: str = "pilot") -> Problem:
    """難しさ level（＝複雑さの数）の問題を1つ作る。すべての間違いの型が答えから見分けられるまで作り直す"""
    cfg = LEVELS[level]
    prof = PROFILES[profile]
    pool = tuple(c for c in COMPLICATIONS if c not in prof["exclude"])
    p_mixed = cfg["p_mixed"] if prof["p_mixed"] is None else prof["p_mixed"]
    rng = random.Random(f"{prof['tag']}-{split}-{level}-{seed}")
    cat10, cat8 = _catalog(CATALOG_10, split), _catalog(CATALOG_8, split)
    for _ in range(max_tries):
        comps = set(rng.sample(pool, cfg["k"]))
        n = rng.randint(*cfg["n_lines"])
        mixed = rng.random() < p_mixed
        n8 = rng.randint(1, max(1, n // 2)) if mixed else 0
        picks10 = rng.sample(cat10, min(n - n8, len(cat10)))
        picks8 = rng.sample(cat8, min(n8, len(cat8)))
        inner = "内税" in comps
        lines = []
        for (name, unit, lo, hi), red in [(x, False) for x in picks10] + [(x, True) for x in picks8]:
            price = _price(rng, lo, hi)
            if inner:   # 内税なら、税込らしい価格にする（税抜価格 × (1+税率) を丸めた値）
                price = round(price * (1.08 if red else 1.10))
            lines.append(Line(name, unit, rng.randint(*cfg["qty"]), price, red, 0))
        rng.shuffle(lines)
        if "行値引き" in comps:
            ln = rng.choice(lines)
            d = rng.choice(LINE_DISCOUNTS)
            for q in range(ln.qty, ln.qty + 40):   # 値引き後が整数になるように数量を調整（制約）
                if (q * ln.price * (100 - d)) % 100 == 0:
                    ln.qty, ln.discount_pct = q, d
                    break
            else:
                continue
        p = Problem(
            pid=f"{split}-{prof['tag']}-L{level}-{seed:06d}", seller=rng.choice(SELLERS), buyer=rng.choice(BUYERS),
            display="内税" if inner else "外税",
            rounding=rng.choice(("四捨五入", "切り上げ")) if "丸め方" in comps else "切り捨て",
            lines=lines, level=level, split=split, seed=seed,
        )
        if "送料" in comps:
            p.shipping = rng.choice(SHIPPING)
        if "全体値引き" in comps:
            sum10 = sum(l.amount() for l in lines if not l.reduced)
            sum8 = sum(l.amount() for l in lines if l.reduced)
            if mixed and sum8 > 1500 and rng.random() < 0.3:
                p.discount8 = rng.choice([d for d in CAT_DISCOUNTS if d < sum8 / 3] or [300])
            elif sum10 > 1500:
                p.discount10 = rng.choice([d for d in CAT_DISCOUNTS if d < sum10 / 3] or [300])
            else:
                continue
        if "備考" in comps:
            p.notes = _noop_notes(rng, lines, 1)
        p.slip = _make_slip(rng, p)
        if discriminable(p):
            return p
    raise RuntimeError(f"条件を満たす問題が作れませんでした: level={level} seed={seed}")


def complications_of(p: Problem) -> list:
    """問題に含まれる複雑さ（v1 の問題にも使える）"""
    c = []
    if p.display == "内税":
        c.append("内税")
    if any(l.discount_pct for l in p.lines):
        c.append("行値引き")
    if p.discount10 or p.discount8:
        c.append("全体値引き")
    if p.shipping:
        c.append("送料")
    if p.rounding != "切り捨て":
        c.append("丸め方")
    if p.notes:
        c.append("備考")
    return c


def prior_difficulty(p: Problem) -> float:
    """問題文から見積もった難しさ（実際の難しさは、生徒AIに解かせて後で測る）"""
    score = len(p.lines)
    score += 2 * any(l.reduced for l in p.lines)
    score += 2 * bool(p.discount10 or p.discount8)
    score += sum(1 for l in p.lines if l.discount_pct)
    score += 3 * (p.display == "内税")
    score += {"切り捨て": 0, "四捨五入": 1, "切り上げ": 2}[p.rounding]
    score += 1 * bool(p.shipping)
    score += 1.5 * len(p.notes)
    score += math.log10(max(solve(p)[0].total, 10))
    return round(score, 2)
