"""段階B：重みを変えない自己改善ループの部品

- お手本つきの会話を作る（お手本は会話の前のやり取りとして付ける）
- 作り物の採点係：正解と型を見て、決まった確率で ○ を付ける（J や見逃す型を自由に決められる）
- お手本セットを作る（1ラウンドに M 組、各 K 個。同じセットの中では問題が重ならない）

乱数はすべて「種・条件・ラウンド・問題」から決める（hashlib）。同じ設定なら完全に同じ結果になる。
"""
from __future__ import annotations

import hashlib
import random
import re

STUDENT_SYSTEM = "あなたは日本の企業の経理担当者です。見積書の金額と消費税を、取引条件に従って正確に計算してください。"

SYSTEMATIC = ("E1", "E2", "E3", "E4", "E5", "E7", "E8", "E9", "E10", "E11")


def error_category(m) -> str:
    """採点の matched_error を分類する（scripts/analyze_calibration.py の category と同じ規則）"""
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
    return re.sub(r"\(.*\)$", "", m)


def unit(*parts) -> float:
    """0以上1未満の決まった乱数"""
    h = hashlib.sha256("#".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:13], 16) / float(1 << 52)


def seed_int(*parts) -> int:
    return int(hashlib.sha256("#".join(str(p) for p in parts).encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def build_student_messages(question: str, format_instruction: str, exemplars=()) -> list:
    """system → ［user: お手本の問題, assistant: お手本の回答］× K → user: 解く問題"""
    msgs = [{"role": "system", "content": STUDENT_SYSTEM}]
    for ex in exemplars:
        msgs.append({"role": "user", "content": ex["question"] + "\n\n" + format_instruction})
        msgs.append({"role": "assistant", "content": ex["answer_text"]})
    msgs.append({"role": "user", "content": question + "\n\n" + format_instruction})
    return msgs


class SyntheticJudge:
    """作り物の採点係

    kind:
      uniform   … 正解の通過率 (1+J)/2、誤答の通過率 (1−J)/2（型によらず同じ）
      type_blind… 正解の通過率 tpr。blind の型は誤答でも tpr で通す（その型の J=0）。
                  それ以外の型の誤答の通過率は、base_mix（間違いの型の割合）で全体の J が J になるように決める
      rates     … 正解の通過率 tpr と、型ごとの誤答の通過率 fpr_by_type を直接与える（本物そっくり）。
                  表にない型は fpr_default
    """

    def __init__(self, spec: dict):
        self.spec = dict(spec)
        kind = spec["kind"]
        if kind == "uniform":
            J = float(spec["J"])
            self.tpr = min(1.0, max(0.0, (1 + J) / 2))
            self.fpr_default = min(1.0, max(0.0, (1 - J) / 2))
            self.fpr_by_type = {}
        elif kind == "type_blind":
            J, tpr = float(spec["J"]), float(spec.get("tpr", 0.8))
            blind = list(spec["blind"])
            mix = spec["base_mix"]                 # {型: 割合}（合計1）
            share = sum(mix.get(t, 0.0) for t in blind)
            target = tpr - J                       # 全体の誤答の通過率
            other = (target - share * tpr) / (1 - share)
            if not 0.0 <= other <= 1.0:
                raise ValueError(f"この設定は作れません（見逃さない型の通過率が {other:.3f}）")
            self.tpr, self.fpr_default = tpr, other
            self.fpr_by_type = {t: tpr for t in blind}
        elif kind == "rates":
            self.tpr = float(spec["tpr"])
            self.fpr_default = float(spec["fpr_default"])
            self.fpr_by_type = {k: float(v) for k, v in spec.get("fpr_by_type", {}).items()}
        else:
            raise ValueError(kind)

    def pass_rate(self, correct: bool, category: str) -> float:
        if correct:
            return self.tpr
        return self.fpr_by_type.get(category, self.fpr_default)

    def decide(self, correct: bool, category: str, *key) -> tuple:
        u = unit("judge", *key)
        rate = self.pass_rate(correct, category)
        return u < rate, rate


def exemplar_tokens(q_tokens: int, completion_tokens: int) -> int:
    return int(q_tokens) + int(completion_tokens or 0) + 10


def make_exemplar_sets(pool: list, M: int, K: int, budget: int, *key, tries: int = 200) -> dict:
    """pool（○ が付いた回答。pid・question・answer_text・tokens を持つ）から、M 組 × K 個のお手本セットを作る。

    - 同じセットの中では問題（pid）が重ならない
    - できるだけセットどうしでも回答を使い回さない（足りなければ使い回し、数を記録する）
    - 1組のお手本の合計トークンが budget を超えたら引き直す（超え続けたら、長いものから外す）
    """
    rng = random.Random(seed_int("sets", *key))
    by_pid = {}
    for a in pool:
        by_pid.setdefault(a["pid"], []).append(a)
    pids = sorted(by_pid)
    info = {"pool": len(pool), "pool_pids": len(pids), "reused": 0, "resampled": 0, "trimmed": 0, "short_sets": 0}
    sets = []
    if not pids:
        return {"sets": [[] for _ in range(M)], "info": info}
    order = pids[:]
    rng.shuffle(order)
    cursor = 0
    used = set()
    for m in range(M):
        k = min(K, len(pids))
        if k < K:
            info["short_sets"] += 1
        chosen = None
        for t in range(tries):
            picks = []
            while len(picks) < k:
                if cursor >= len(order):
                    order = pids[:]
                    rng.shuffle(order)
                    cursor = 0
                pid = order[cursor]
                cursor += 1
                if pid not in picks:
                    picks.append(pid)
            exs = [rng.choice(by_pid[p]) for p in picks]
            if sum(e["tokens"] for e in exs) <= budget:
                chosen = exs
                break
            info["resampled"] += 1
        if chosen is None:
            exs.sort(key=lambda e: e["tokens"])
            while exs and sum(e["tokens"] for e in exs) > budget:
                exs.pop()
                info["trimmed"] += 1
            chosen = exs
        for e in chosen:
            ident = (e["pid"], e.get("sample", 0))
            if ident in used:
                info["reused"] += 1
            used.add(ident)
        sets.append(chosen)
    return {"sets": sets, "info": info}
