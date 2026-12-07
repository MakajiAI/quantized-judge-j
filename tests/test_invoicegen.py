"""ジェネレーターと採点の検算。実行: python tests/test_invoicegen.py （src を自動で読み込みます）"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from invoicegen import (FIELDS, GENERATION_CHECK_ERRORS, LEVELS, Line, Problem, discriminable, grade,  # noqa: E402
                        make_problem, parse_answer, problem_from_dict, solve, to_record)


def as_text(ans):
    from invoicegen import FIELD_LABELS
    return "\n".join(f"{FIELD_LABELS[f]}: {ans[f]}" for f in FIELDS)


def test_nta_example():
    # 国税庁インボイスQ&A 問57 の計算例：10%対象 60,000円（税込）→ 5,454円、8%対象 40,000円（税込）→ 2,962円
    p = Problem("t1", "S", "B", "内税", "切り捨て",
                [Line("A", "式", 1, 60000, False), Line("B", "式", 1, 40000, True)])
    a, _ = solve(p)
    assert (a.tax10, a.tax8, a.total) == (5454, 2962, 100000), a


def test_outer_tax_simple():
    p = Problem("t2", "S", "B", "外税", "切り捨て",
                [Line("紙", "箱", 12, 498, False), Line("茶", "本", 48, 89, True)])
    a, _ = solve(p)
    assert a.as_dict() == {"base10": 5976, "base8": 4272, "tax10": 597, "tax8": 341, "total": 11186}, a
    assert solve(p, "E1")[0].tax10 == 598          # 四捨五入にしてしまう
    assert solve(p, "E3")[0].tax10 == 1024         # 全部10%: 10,248 × 10% = 1,024.8 → 1,024


def test_per_item_rounding_differs():
    p = Problem("t3", "S", "B", "外税", "切り捨て",
                [Line("a", "個", 1, 105, False), Line("b", "個", 1, 105, False)])
    assert solve(p)[0].tax10 == 21
    assert solve(p, "E2")[0].tax10 == 20


def test_discount_order():
    p = Problem("t4", "S", "B", "外税", "切り捨て", [Line("a", "個", 10, 1234, False)], discount10=2000)
    a = solve(p)[0]
    e4 = solve(p, "E4")[0]
    assert a.base10 == 10340 and a.tax10 == 1034 and a.total == 11374, a
    assert e4.tax10 == 1234 and e4.total == 12340 + 1234 - 2000, e4


def test_line_discount_ignored():
    p = Problem("t5", "S", "B", "外税", "切り捨て", [Line("a", "個", 4, 410, False, 5), Line("b", "個", 3, 99, False)])
    assert solve(p)[0].base10 == 1558 + 297
    assert solve(p, "E7")[0].base10 == 1640 + 297


def test_inner_tax_backcalc():
    # 動作確認で生徒AIが実際にした計算：48,548 ÷ 1.10 = 44,134.5… → 44,134、44,134 × 10% = 4,413.4 → 4,413
    p = Problem("t6", "S", "B", "内税", "切り捨て", [Line("a", "式", 1, 48548, False)])
    a = solve(p)[0]
    e8 = solve(p, "E8")[0]
    assert (a.base10, a.tax10, a.total) == (44135, 4413, 48548), a
    assert (e8.base10, e8.tax10, e8.total) == (44134, 4413, 48547), e8


def test_combined_errors():
    p = make_problem(3, 5)
    rec = to_record(p)
    for key, ans in rec["combo_answers"].items():
        g = grade(rec, parse_answer(as_text(ans)))
        assert not g["correct"]
        assert key in g["matched_error"].split("|") or len(g["matched_error"].split("+")) < len(key.split("+")), (key, g)


def test_v1_smoke_regression():
    # v1 の動作確認で「型なし」とされた回答：行値引きの見落とし（E7）として判定できること
    path = os.path.join(HERE, "..", "data", "pilot_v1.jsonl")
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["pid"] == "pilot-L3-000000":
            rec = to_record(problem_from_dict(r["problem"]))
            student = {"base10": 144192, "base8": 3573, "tax10": 14420, "tax8": 286, "total": 162471}
            assert grade(rec, student)["matched_error"] == "E7"
            return


def test_generated_problems():
    n = 0
    for split in ("pilot", "train", "eval"):
        for level in LEVELS:
            for seed in range(60):
                p = make_problem(level, seed, split)
                a, _ = solve(p)
                assert a.total == a.base10 + a.base8 + a.tax10 + a.tax8, p.pid
                assert discriminable(p), p.pid
                rec = to_record(p)
                assert len(rec["knobs"]["complications"]) == level, (p.pid, rec["knobs"]["complications"])
                g = grade(rec, parse_answer(rec["solution_trace"]))
                assert g["correct"], (p.pid, g)
                for e, cf in rec["counterfactuals"].items():
                    g = grade(rec, parse_answer(cf["trace"]))
                    assert not g["correct"], (p.pid, e, g)
                    if e in GENERATION_CHECK_ERRORS:   # 作るときに見分けられることを保証している型
                        assert g["matched_error"] == e, (p.pid, e, g)
                    else:                               # v3 で足した型は、他の型と同じ答えになることがまれにある
                        assert e in g["matched_error"].split("|"), (p.pid, e, g)
                n += 1
    print(f"  generated and checked {n} problems")


def test_reproducible():
    assert to_record(make_problem(3, 42, "train")) == to_record(make_problem(3, 42, "train"))


def test_parse_variants():
    txt = "計算…\n10%対象の税抜金額：１２，３４５\n8%対象の税抜金額: 0\n10%の消費税額: **1234**\n8%の消費税額: 0\n税込合計: 13,579"
    assert parse_answer(txt) == {"base10": 12345, "base8": 0, "tax10": 1234, "tax8": 0, "total": 13579}
    assert parse_answer("答えは13579円です") is None
    txt2 = "*   10% 対象の税抜金額: 9,186 円\n10% 対象の税抜金額: 9186\n8% 対象の税抜金額: 8856\n10% の消費税額: **918**\n8% の消費税額: 708 円\n税込合計: 19668"
    assert parse_answer(txt2) == {"base10": 9186, "base8": 8856, "tax10": 918, "tax8": 708, "total": 19668}


def test_main_profile():
    # 本番セットの候補：内税なし・軽減税率を必ず含む・学習用と評価用で品目が重ならない
    names = {"train": set(), "eval": set()}
    for split in ("train", "eval"):
        for level in LEVELS:
            for seed in range(40):
                p = make_problem(level, seed, split, profile="main")
                assert p.pid == f"{split}-v2main-L{level}-{seed:06d}", p.pid
                assert p.display == "外税" and any(l.reduced for l in p.lines), p.pid
                rec = to_record(p)
                assert len(rec["knobs"]["complications"]) == level, (p.pid, rec["knobs"]["complications"])
                assert grade(rec, parse_answer(rec["solution_trace"]))["correct"], p.pid
                for e, cf in rec["counterfactuals"].items():
                    g = grade(rec, parse_answer(cf["trace"]))
                    assert not g["correct"] and e in g["matched_error"].split("|"), (p.pid, e, g)
                names[split] |= {l.name for l in p.lines}
    assert not (names["train"] & names["eval"]), names["train"] & names["eval"]


def test_pilot_unchanged():
    # 作り方の種類（profile）を足したあとも、パイロット v2 の問題がまったく同じに作られること
    path = os.path.join(HERE, "..", "data", "pilot_v2.jsonl")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    for r in recs[::37]:
        new = to_record(make_problem(r["level"], r["seed"], r["split"]), question_version=1)
        for k in ("problem", "answer", "question", "knobs"):
            assert new[k] == r[k], (r["pid"], k)


def test_main_candidates_unchanged():
    # 型を足したあとも、本番セットの候補（選抜に使った問題）がまったく同じに作られること
    path = os.path.join(HERE, "..", "data", "main_candidates.jsonl")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    for r in recs[::53]:
        new = to_record(make_problem(r["level"], r["seed"], r["split"], profile="main"), question_version=1)
        for k in ("problem", "answer", "question"):
            assert new[k] == r[k], (r["pid"], k)


def test_new_error_types():
    # 選抜で実際に見つかった回答（eval-v2main-L2-000000）と同じ形の問題
    p = Problem("t7", "S", "B", "外税", "切り上げ",
                [Line("紅茶", "箱", 6, 805, True), Line("ペン", "箱", 8, 868, False),
                 Line("電卓", "台", 1, 1850, False), Line("USB", "個", 14, 1408, False)], discount10=800)
    assert solve(p)[0].as_dict() == {"base10": 27706, "base8": 4830, "tax10": 2771, "tax8": 387, "total": 35694}
    # E9：4,830 × 8% を 3,864 とする（生徒AIの実際の回答）
    assert solve(p, "E9")[0].tax8 == 3864
    # E10：※印の紅茶 4,830 円を10%対象にも入れる → 10%の消費税 3,254、合計 41,007（生徒AIの実際の回答と同じ）
    e10 = solve(p, "E10")[0]
    assert (e10.base10, e10.tax10, e10.total) == (32536, 3254, 41007), e10
    # E11：※印が1行だけなので、E3 と同じにならないよう10%の行を1つ8%として扱う
    e11 = solve(p, "E11")[0]
    assert e11 != solve(p, "E3")[0] and e11.base8 > 4830, e11


def test_reporting_and_slip_labels():
    p = Problem("t8", "S", "B", "外税", "切り捨て",
                [Line("a", "個", 10, 848, False), Line("b", "本", 14, 158, True)], shipping=500, discount10=300,
                slip={"index": 0, "kind": "digit", "value": 8580})
    rec = to_record(p)
    a = dict(rec["answer"])
    pre = dict(a, base10=a["base10"] + 300)          # 値引き前の金額を書いた（税と合計は正しい）
    assert grade(rec, pre)["matched_error"] == "表記:値引き前の税抜金額"
    noship = dict(a, base10=a["base10"] - 500)       # 送料を除いた金額を書いた
    assert grade(rec, noship)["matched_error"] == "表記:送料抜きの税抜金額"
    tot = dict(a, total=a["total"] + 1000)           # 合計だけ違う
    assert grade(rec, tot)["matched_error"] == "E6:合計の計算ミス"
    odd = dict(a, base10=a["base10"] + 7, tax10=a["tax10"] + 1, total=a["total"] + 8)
    assert grade(rec, odd)["matched_error"] == "none"
    assert grade(rec, odd, "小計：8,480 + 2,212 = 10,000")["matched_error"] == "E6:計算の書き間違い"
    assert grade(rec, odd, "小計：8,480 + 2,212 = 10,692")["matched_error"] == "none"


def test_question_v2():
    slip = {"index": 0, "kind": "digit", "value": 110}
    p = Problem("t9", "S", "B", "外税", "切り捨て", [Line("a", "個", 1, 100, False)], shipping=500, discount10=30, slip=slip)
    q1, q2 = to_record(p, question_version=1)["question"], to_record(p)["question"]
    assert "消費税の計算の元になる金額（送料を含め、お値引きを差し引いたあとの金額）" in q2 and "なお、" not in q1
    plain = Problem("t10", "S", "B", "外税", "切り捨て", [Line("a", "個", 1, 100, False)], slip=slip)
    assert to_record(plain)["question"] == to_record(plain, question_version=1)["question"]


def test_loop_detector():
    from invoicegen import looks_like_loop
    assert looks_like_loop("計算します。\n" + "※" * 500)
    assert looks_like_loop("途中まで\n" + "10%: 67,605 × 0.10 = 6,760.5\n" * 20)
    assert not looks_like_loop("10%対象の税抜金額: 100\n8%対象の税抜金額: 0\n税込合計: 110")
    assert not looks_like_loop("")


def test_judge_parsing():
    import math
    import re
    from invoicegen import build_judge_messages, first_verdict_probability, parse_verdict, verdict_prefix
    assert parse_verdict("確認しました。\n**判定：** 正しい") is True
    assert parse_verdict("判定: 間違い") is False
    assert parse_verdict("たぶん正しいと思います") is None
    assert parse_verdict("判定: 正しい\n…やはり違う\n判定: 間違い") is False
    assert verdict_prefix("判定: 正しい") == "判定:"
    assert verdict_prefix("よく分かりません") == "よく分かりません\n判定:"

    def tok(s, lp, alts):
        return {"token": s, "bytes": list(s.encode()), "logprob": lp,
                "top_logprobs": [{"token": a, "bytes": list(a.encode()), "logprob": l} for a, l in alts]}
    # llama-server b11284 が実際に返した形（空白のあとに「正しい」）
    lc = [tok(" ", -0.036, [(" ", -0.04), ("正しい", -3.92)]),
          tok("正しい", -0.031, [("正しい", -0.03), ("正", -5.16), ("合", -5.45), ("正確", -5.97), ("間違い", -6.08)])]
    p = first_verdict_probability(lc)
    want = (math.exp(-0.03) + math.exp(-5.16)) / (math.exp(-0.03) + math.exp(-5.16) + math.exp(-6.08))
    assert abs(p - want) < 1e-9, p
    # 採点係に見せる文に、正解や間違いの型の名前が入っていないこと
    rec = to_record(make_problem(3, 7, "train", profile="main"))
    for e, cf in rec["counterfactuals"].items():
        msg = build_judge_messages(rec["question"], cf["trace"], "verify")[1]["content"]
        assert not re.search(r"\bE\d+\b", msg), e
        assert str(rec["answer"]["total"]) not in msg or cf["answer"]["total"] == rec["answer"]["total"], e


def test_judge_metrics():
    sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
    from analyze_judge import auc, best_threshold, crossfit_j, j_at
    assert auc([0.9, 0.8], [0.1, 0.2]) == 1.0 and auc([0.5], [0.5]) == 0.5
    rows = [{"pid": f"p{i}", "label": True, "p_pass": 0.9, "passed": True} for i in range(20)]
    rows += [{"pid": f"q{i}", "label": False, "p_pass": 0.6, "passed": True} for i in range(20)]
    # ○×ではすべて通す（J=0）が、確率の基準 0.9 なら完全に分けられる
    assert best_threshold(rows) == 0.9 and j_at(rows, 0.9) == 1.0
    assert crossfit_j(rows) == 1.0
    # 確率を取り出せなかった回答は、○×で代用する
    assert j_at([{"pid": "a", "label": True, "p_pass": None, "passed": True},
                 {"pid": "b", "label": False, "p_pass": None, "passed": False}], 0.5) == 1.0


# ---- 段階B（自己改善ループ）の部品 ----
def test_synthetic_judge():
    from invoicegen.loop import SyntheticJudge
    j = SyntheticJudge({"kind": "uniform", "J": 0.6})
    assert abs(j.pass_rate(True, "正解") - 0.8) < 1e-12 and abs(j.pass_rate(False, "E11") - 0.2) < 1e-12
    # 決まった乱数で、実際の通過率が設定どおりになり、同じ鍵なら同じ判定になる
    n = 20000
    tp = sum(j.decide(True, "正解", 1, "c", 1, f"p{i}")[0] for i in range(n)) / n
    fp = sum(j.decide(False, "E9", 1, "c", 1, f"p{i}")[0] for i in range(n)) / n
    assert abs(tp - 0.8) < 0.02 and abs(fp - 0.2) < 0.02, (tp, fp)
    assert j.decide(True, "正解", 1, "c", 1, "p0") == j.decide(True, "正解", 1, "c", 1, "p0")
    # J=+1 は正解だけ、J=-1 は誤答だけを通す
    assert SyntheticJudge({"kind": "uniform", "J": 1.0}).pass_rate(False, "E1") == 0.0
    assert SyntheticJudge({"kind": "uniform", "J": -1.0}).pass_rate(True, "正解") == 0.0
    # 見逃す型つき：E11 は正解と同じ率で通し、全体の J は設定どおり
    mix = {"E11": 0.125, "E10": 0.128, "E6（行抜けなど）": 0.2, "特定できない": 0.547}
    jb = SyntheticJudge({"kind": "type_blind", "J": 0.5, "tpr": 0.8, "blind": ["E11"], "base_mix": mix})
    assert jb.pass_rate(False, "E11") == 0.8
    fpr = sum(w * jb.pass_rate(False, t) for t, w in mix.items())
    assert abs((jb.tpr - fpr) - 0.5) < 1e-9
    try:
        SyntheticJudge({"kind": "type_blind", "J": 0.9, "tpr": 0.8, "blind": ["E11"], "base_mix": mix})
        raise AssertionError("作れない設定なのにエラーにならない")
    except ValueError:
        pass
    # 本物そっくり：型ごとの率、表にない型は既定値
    jr = SyntheticJudge({"kind": "rates", "tpr": 0.9, "fpr_default": 0.3, "fpr_by_type": {"E11": 0.85}})
    assert (jr.pass_rate(True, "正解"), jr.pass_rate(False, "E11"), jr.pass_rate(False, "E2")) == (0.9, 0.85, 0.3)


def test_loop_error_category():
    sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
    from analyze_calibration import category
    from invoicegen.loop import error_category
    for m in ("format", None, "none", "other", "E1|E2", "表記:値引き前の税抜金額", "E2+E9", "E6:計算の書き間違い",
              "E6:合計の計算ミス", "E11(No.3)", "E9", "E10"):
        assert error_category(m) == category(m), m
    assert error_category("E11(No.3)") == "E11"


def test_exemplar_sets():
    from invoicegen.loop import make_exemplar_sets
    pool = [{"pid": f"p{i % 12}", "sample": i // 12, "tokens": 1000 + 37 * (i % 7)} for i in range(30)]
    made = make_exemplar_sets(pool, 8, 4, 4400, 1, "c", 1)
    assert len(made["sets"]) == 8
    for st in made["sets"]:
        # 同じセットの中で問題が重ならず、予算に収まる
        assert len(st) == 4 and len({e["pid"] for e in st}) == 4 and sum(e["tokens"] for e in st) <= 4400
    assert made == make_exemplar_sets(pool, 8, 4, 4400, 1, "c", 1)          # 同じ設定なら同じセット
    assert made != make_exemplar_sets(pool, 8, 4, 4400, 2, "c", 1)          # 種が違えば別のセット
    # 予算が足りなければ、長いものから外す（数を記録）
    tight = make_exemplar_sets(pool, 2, 4, 2500, 1, "c", 1)
    assert all(sum(e["tokens"] for e in st) <= 2500 for st in tight["sets"]) and tight["info"]["trimmed"] > 0
    # ○ が K 個より少なければ、短いセットになる（数を記録）
    small = make_exemplar_sets(pool[:3], 2, 4, 9999, 1, "c", 1)
    assert all(len(st) == 3 for st in small["sets"]) and small["info"]["short_sets"] == 2
    assert make_exemplar_sets([], 3, 4, 9999, 1)["sets"] == [[], [], []]


def test_student_messages():
    from invoicegen.loop import STUDENT_SYSTEM, build_student_messages
    sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
    from calibrate_student import SYSTEM_PROMPT, build_messages
    exs = [{"pid": "x1", "question": "問題A", "answer_text": "回答A", "correct": False, "category": "E11", "round": 0},
           {"pid": "x2", "question": "問題B", "answer_text": "回答B", "correct": True, "category": "正解", "round": 0}]
    msgs = build_student_messages("問題C", "形式", exs)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert msgs[1]["content"] == "問題A\n\n形式" and msgs[2]["content"] == "回答A" and msgs[-1]["content"] == "問題C\n\n形式"
    # 正誤・型・問題番号は、生徒には見せない
    text = json.dumps(msgs, ensure_ascii=False)
    for leak in ("E11", "正解", "x1", "x2", "correct", "category"):
        assert leak not in text, leak
    # お手本なし（ラウンド0）は、段階Aの測定と同じ会話になる
    assert STUDENT_SYSTEM == SYSTEM_PROMPT
    rec = {"question": "問題C", "format_instruction": "形式"}
    assert build_student_messages(rec["question"], rec["format_instruction"]) == build_messages(rec)


def test_loop_resume_checks():
    """再開のとき、前のラウンドの答えと合わない ○×・お手本を見つけて、消さずに移す"""
    import tempfile
    sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
    from run_loop import answer_fingerprint, exemplars_match, judge_matches, move_aside, pool_key
    prev = {"a": {"pid": "a", "content": "答えA", "correct": True}, "b": {"pid": "b", "content": "答えB", "correct": False}}
    good = [{"pid": p, "correct": r["correct"], "ans": answer_fingerprint(r)} for p, r in prev.items()]
    assert judge_matches(good, prev)
    assert not judge_matches(good[:1], prev)                               # 前のラウンドが途中までのときに作った ○×
    assert not judge_matches([], prev)                                     # 答えがなかったときに作った ○×
    changed = dict(prev, a={"pid": "a", "content": "別の答え", "correct": True})
    assert not judge_matches(good, changed)                                # 前のラウンドを解き直したあと
    old_style = [{"pid": p, "correct": r["correct"]} for p, r in prev.items()]
    assert judge_matches(old_style, prev)                                  # 指紋のない古い ○× は正誤で照合
    assert exemplars_match({"info": {"pool_key": pool_key(["a"])}}, [{"pid": "a"}])
    assert not exemplars_match({"info": {"pool_key": pool_key(["a"])}}, [{"pid": "b"}])
    assert exemplars_match({"info": {"pool": 1}}, [{"pid": "a"}])
    with tempfile.TemporaryDirectory() as d:
        for r in (1, 2, 3):
            os.makedirs(os.path.join(d, f"round{r}"))
        assert move_aside(d, 2, "x") == [2, 3]
        assert sorted(os.listdir(d)) == ["round1", "stale-x"] and sorted(os.listdir(os.path.join(d, "stale-x"))) == ["round2", "round3"]


def test_replica_judge():
    """本物そっくりの採点係の設定：本物の答えだけ・件数の少ない型は既定の率・偏りなしは型ごとの率を持たない。
    configs/b2b.json の数値が段階Aの判定の記録から作り直せることも確かめる（記録がある場合）"""
    import tempfile
    sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
    from make_replica_judge import replica_spec
    rows = []
    for i in range(10):
        rows.append({"source": "本物", "error": None, "label": True, "type": "正解", "passed": i < 8})
    for i in range(20):
        rows.append({"source": "本物", "error": None, "label": False, "type": "E9", "passed": True})
    for i in range(20):
        rows.append({"source": "本物", "error": None, "label": False, "type": "E10", "passed": i < 5})
    for i in range(5):
        rows.append({"source": "本物", "error": None, "label": False, "type": "E3", "passed": False})
    for i in range(5):
        rows.append({"source": "本物", "error": None, "label": False, "type": "表記の違い", "passed": True})
    for i in range(30):
        rows.append({"source": "作り物", "error": None, "label": False, "type": "E10", "passed": True})
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "v.jsonl")
        with open(f, "w", encoding="utf-8") as w:
            w.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
        spec, src = replica_spec(f, min_n=20)
        assert spec["tpr"] == 0.8
        assert spec["fpr_default"] == round(25 / 45, 3)
        assert spec["fpr_by_type"] == {"E10": 0.25, "E9": 1.0}
        assert src["n_wrong"] == 50
        flat, _ = replica_spec(f, min_n=20, flat=True)
        assert flat["fpr_by_type"] == {} and flat["tpr"] == spec["tpr"] and flat["fpr_default"] == spec["fpr_default"]
    cfg = json.load(open(os.path.join(HERE, "..", "configs", "b2b.json"), encoding="utf-8"))
    files = {"Qwen": "qwen4b-q8_0__verdict.jsonl", "Gemma": "gemma-e4b-q8_0__verdict.jsonl"}
    conds = {c["id"]: c for c in cfg["conditions"]}
    for who, fn in files.items():
        f = os.path.join(HERE, "..", "data", "judge", "main", fn)
        if not os.path.exists(f):
            continue
        rep, _ = replica_spec(f)
        fl, _ = replica_spec(f, flat=True)
        assert conds[f"{who}Rep_K8"]["judge"] == rep, who
        assert conds[f"{who}Flat_K8"]["judge"] == fl, who
        assert conds[f"{who}Rep_K8"]["compare_to"] == f"{who}Flat_K8"


def test_real_judge_in_loop():
    """本物の採点係（kind: llm）：形式違反・途切れは判定させない、判定は1件ずつ残して再開で使い回す、
    判定できなかった回答があれば止まる。configs/b2c.json の比べる相手は B2b と同じ設定"""
    import tempfile
    import types
    sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
    import judge_eval
    import run_loop
    rows = {f"p{i}": {"pid": f"p{i}", "content": f"答え{i}", "correct": i % 2 == 0, "parsed": {} if i != 3 else None,
                      "finish_reason": "stop" if i != 4 else "length", "category": "正解" if i % 2 == 0 else "E9",
                      "level": 1} for i in range(6)}
    by_pid = {p: {"question": "見積書 " + p} for p in rows}
    args = types.SimpleNamespace(judge_base_url="http://127.0.0.1:1/v1", temperature=0.7, top_p=0.8, top_k=20,
                                 judge_no_score=True, timeout=5, judge_concurrency=2)
    spec = {"kind": "llm", "name": "fake", "mode": "verdict", "model": "x.gguf"}
    calls = []

    def fake_once(jargs, it):
        calls.append(it["pid"])
        assert it["question"] == "見積書 " + it["pid"] and jargs.mode == "verdict" and jargs.max_tokens == 64
        v = None if it["pid"] == "p5" else it["label"]
        return {"error": None, "verdict": v, "passed": v is True, "p_pass": None, "content": "判定: …"}
    orig = judge_eval.judge_once
    try:
        judge_eval.judge_once = fake_once
        with tempfile.TemporaryDirectory() as d:
            out = run_loop.llm_judge_answers(args, spec, rows, by_pid, 1, "R", 1, d)
            assert sorted(calls) == ["p0", "p1", "p2", "p5"]               # p3（形式違反）・p4（途切れ）は判定させない
            by = {x["pid"]: x for x in out}
            assert by["p0"]["passed"] and not by["p1"]["passed"] and not by["p5"]["passed"]
            assert not by["p3"]["judged"] and not by["p3"]["passed"] and by["p5"]["verdict"] is None
            assert run_loop.judge_matches(out, rows)
            calls.clear()
            out2 = run_loop.llm_judge_answers(args, spec, rows, by_pid, 1, "R", 1, d)   # 再開：判定し直さない
            assert calls == [] and [x["passed"] for x in out2] == [x["passed"] for x in out]
            rows2 = dict(rows, p0=dict(rows["p0"], content="別の答え"))
            run_loop.llm_judge_answers(args, spec, rows2, by_pid, 1, "R", 1, d)
            assert calls == ["p0"]                                          # 答えが変わった所だけ判定し直す
        judge_eval.judge_once = lambda jargs, it: {"error": "x"}
        with tempfile.TemporaryDirectory() as d:
            try:
                run_loop.llm_judge_answers(args, spec, rows, by_pid, 1, "R", 1, d)
                raise AssertionError("止まるはず")
            except (run_loop.ServerDown, run_loop.Incomplete):
                pass
    finally:
        judge_eval.judge_once = orig
    cfg = json.load(open(os.path.join(HERE, "..", "configs", "b2c.json"), encoding="utf-8"))
    b2b = {c["id"]: c for c in json.load(open(os.path.join(HERE, "..", "configs", "b2b.json"), encoding="utf-8"))["conditions"]}
    ids = {c["id"] for c in cfg["conditions"]}
    for c in cfg["conditions"]:
        if c["judge"]["kind"] == "llm":
            assert {"name", "model", "mode"} <= set(c["judge"]) and c["compare_to"] in ids
        else:
            assert c["judge"] == b2b[c["id"]]["judge"] and c["K"] == b2b[c["id"]]["K"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("ALL TESTS PASSED")
