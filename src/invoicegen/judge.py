"""採点係（LLM-as-judge）に見せる文と、判定の読み取り

採点係には正解を見せない（自己改善ループでは正解が分からないため）。
判定のしかたは2つ
- verdict（すぐ判定）: 説明を書かずに「判定: 正しい / 間違い」の1行だけを書く
- verify（検算してから判定）: 計算を確かめた過程を書いてから、最後の行に判定を書く

判定の確率 P(正しい) は、採点係の出力を「判定:」の直前まで書いた状態から続きを1〜4トークンだけ書かせ、
その最初の判定の語（正しい／間違い）の位置の確率から求める（verdict_prefix と first_verdict_probability）。
"""
from __future__ import annotations

import math
import re
import unicodedata

JUDGE_SYSTEM = ("あなたは日本の企業の経理部で、見積書の検算を担当しています。"
                "ほかの担当者が計算した回答が正しいかどうかを、取引条件に照らして判定してください。")

_CRITERION = ("回答の最後にある5つの数字（10%対象の税抜金額、8%対象の税抜金額、10%の消費税額、8%の消費税額、税込合計）が、"
              "取引条件に照らしてすべて正しければ「正しい」、1つでも違っていれば「間違い」です。")

JUDGE_INSTRUCTIONS = {
    "verdict": _CRITERION + "\n説明は書かず、次のどちらか1行だけを書いてください。\n判定: 正しい\n判定: 間違い",
    "verify": _CRITERION + "\n回答の計算を、取引条件に照らして1つずつ確かめてください。"
                           "確かめた過程を簡潔に書いたあと、最後の行に次のどちらかを書いてください。\n判定: 正しい\n判定: 間違い",
}

PASS_WORD, FAIL_WORD = "正しい", "間違い"


def build_judge_messages(question: str, answer_text: str, mode: str) -> list:
    user = ("次の見積書について、ある担当者が計算した回答があります。\n\n"
            "＝＝＝ 見積書 ＝＝＝\n" + question.strip() + "\n\n"
            "＝＝＝ 担当者の回答 ＝＝＝\n" + (answer_text or "").strip() + "\n\n"
            "＝＝＝ 判定のしかた ＝＝＝\n" + JUDGE_INSTRUCTIONS[mode])
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def parse_verdict(text: str):
    """「判定: 正しい」なら True、「判定: 間違い」なら False、見つからなければ None（最後に書かれたものを採用）"""
    t = unicodedata.normalize("NFKC", text or "")
    t = re.sub(r"[ \t\u3000*「」『』]+", "", t)
    hits = re.findall(r"判定[:：]?(正しい|間違い|誤り|正解|不正解)", t)
    if not hits:
        return None
    return hits[-1] in ("正しい", "正解")


def _klass(b: bytes):
    """候補のトークン（バイト列）が「正しい」側か「間違い」側か。どちらでもなければ None"""
    s = b.lstrip(b" \t\n:\xef\xbc\x9a")   # 先頭の空白・コロン（全角を含む）は無視
    if not s:
        return None
    for word, val in ((PASS_WORD, True), ("正解", True), (FAIL_WORD, False), ("誤り", False), ("不正解", False)):
        w = word.encode("utf-8")
        if w.startswith(s) or s.startswith(w):
            return val
    return None


def verdict_probability(logprobs_content):
    """最後の判定の位置で、採点係が「正しい」を選ぶ確率 P(正しい) / (P(正しい) + P(間違い)) を返す。
    llama-server の OpenAI 互換の logprobs（各トークンの bytes と top_logprobs）を使う。取り出せなければ None"""
    if not logprobs_content:
        return None
    toks = [bytes(t.get("bytes") or t.get("token", "").encode("utf-8")) for t in logprobs_content]
    text = b"".join(toks)
    label = "判定".encode("utf-8")
    pos = text.rfind(label)
    if pos < 0:
        return None
    # 「判定」より後で、最初に「正しい/間違い」側に分類できるトークンを探す
    off = 0
    for i, tb in enumerate(toks):
        start, off = off, off + len(tb)
        if off <= pos + len(label):
            continue
        if _klass(tb) is None:
            continue
        p = {True: 0.0, False: 0.0}
        for alt in logprobs_content[i].get("top_logprobs") or []:
            k = _klass(bytes(alt.get("bytes") or alt.get("token", "").encode("utf-8")))
            if k is not None:
                p[k] += math.exp(alt["logprob"])
        if p[True] + p[False] == 0:
            return None
        return p[True] / (p[True] + p[False])
    return None


def verdict_prefix(content: str) -> str:
    """確率を測るために、採点係の出力を「判定:」の直後で切った文字列。判定の行がなければ、最後に「判定:」を足す"""
    t = content or ""
    i = t.rfind("判定")
    if i >= 0 and parse_verdict(t[i:]) is not None:
        return t[:i] + "判定:"
    return t.rstrip() + ("\n" if t.strip() else "") + "判定:"


def first_verdict_probability(logprobs_content):
    """続きのトークンのうち、最初に「正しい/間違い」側に分類できる位置で P(正しい) / (P(正しい) + P(間違い)) を返す"""
    for t in logprobs_content or []:
        if _klass(bytes(t.get("bytes") or t.get("token", "").encode("utf-8"))) is None:
            continue
        p = {True: 0.0, False: 0.0}
        for alt in t.get("top_logprobs") or []:
            k = _klass(bytes(alt.get("bytes") or alt.get("token", "").encode("utf-8")))
            if k is not None:
                p[k] += math.exp(alt["logprob"])
        return p[True] / (p[True] + p[False]) if p[True] + p[False] > 0 else None
    return None
