"""
段階B：重みを変えない自己改善ループを回す

1ラウンド：生徒AIがお手本つきで学習用・評価用を各1回解く → 採点係が学習用に ○× → ○ の回答から次のお手本 → 評価用で本当の出来
- 種ごとのラウンド0（お手本なし）は、全条件で共通
- お手本は1ラウンドに M 組。組 m の問題はサーバーの枠 m に固定（id_slot）して、お手本の部分の計算を使い回す
- 途中で止めても、同じコマンドをもう一度実行すれば続きから再開する（ファイルごと・問題ごと）
- サーバーが止まったら、すぐに終了する（終了コード 3）。前のラウンドの学習用が揃っていなければ、次のお手本は作らない（終了コード 4）
- 再開のとき、残っている ○×・お手本が「前のラウンドの答え」と合わなければ、そのラウンド以降を stale-<日時> に移して作り直す
- 本物の採点係（kind: llm）の条件は、生徒AIのサーバーでは判定できないので飛ばし、最後に終了コード 5 で終わる
  （判定が要る採点係を need_judge.json に書く）。run_loop.ps1 が採点係のサーバーに入れ替えて --judge-only で判定させ、
  生徒AIのサーバーに戻して続きを解かせる（2026-11-18、B2③）
- 標準ライブラリだけで動く

例: python scripts/run_loop.py --config configs/b0.json
    python scripts/run_loop.py --config configs/b0.json --check   （何も解かずに、残りの量と作り直す所を表示）
    python scripts/run_loop.py --config configs/b2c.json --judge-only qwen4b-q8_0 --judge-base-url http://127.0.0.1:8092/v1
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)              # judge_eval（段階Aの採点）を読むため。持ち運び版の Python はスクリプトの場所を自動では足さない
from invoicegen import grade, looks_like_loop, parse_answer  # noqa: E402
from invoicegen.loop import (SyntheticJudge, build_student_messages, error_category, exemplar_tokens,  # noqa: E402
                             make_exemplar_sets, seed_int, unit)

EXIT_SERVER_DOWN = 3
EXIT_INCOMPLETE = 4
EXIT_NEED_JUDGE = 5       # 本物の採点係の判定が要る（need_judge.json）
EXIT_JUDGE_NOTHING = 6    # --judge-only で、判定できるものが1つもなかった


class ServerDown(Exception):
    """サーバーが応答しない"""


class Incomplete(Exception):
    """前のラウンドの答えが揃っていない"""


def http_json(url, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def server_alive(base_url, timeout=10):
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    try:
        with urllib.request.urlopen(root + "/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def load_jsonl(path):
    """1行ずつ読む。ウィンドウを閉じたときなどに書きかけで残った行は読み飛ばす"""
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def write_atomic(path, text):
    """書きかけのファイルが残らないように、別名で書いてから置き換える"""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def ok_rows(path):
    """エラーのない行（同じ問題が複数あれば最後のもの）"""
    d = {}
    for r in load_jsonl(path):
        if r.get("error") is None:
            d[r["pid"]] = r
    return d


def pick_limit(recs, limit):
    """動作確認用：レベルごとに均等に選ぶ"""
    if not limit:
        return recs
    by = {}
    for r in sorted(recs, key=lambda r: r["pid"]):
        by.setdefault(r["level"], []).append(r)
    out, i = [], 0
    while len(out) < limit and any(i < len(v) for v in by.values()):
        for lv in sorted(by):
            if i < len(by[lv]) and len(out) < limit:
                out.append(by[lv][i])
        i += 1
    return out


def answer_fingerprint(row):
    return hashlib.sha256((row.get("content") or "").encode("utf-8")).hexdigest()[:12]


def pool_key(pids):
    return hashlib.sha256("\n".join(sorted(pids)).encode("utf-8")).hexdigest()[:16]


class Generator:
    def __init__(self, args):
        self.args = args
        self.url = args.base_url.rstrip("/") + "/chat/completions"
        self.lock = threading.Lock()
        self.stats = {"n": 0, "t0": time.time()}
        self.abort = threading.Event()
        self.down_reason = ""
        self.checked = {}

    def one(self, rec, exemplars, slot, seed, rnd, split, extra):
        a = self.args
        body = {
            "model": "student",
            "messages": build_student_messages(rec["question"], rec["format_instruction"], exemplars),
            "temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k, "min_p": 0.0, "presence_penalty": 0.0,
            "max_tokens": a.max_tokens, "seed": seed_int("gen", seed, split, rec["pid"], rnd),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if slot is not None:
            body["id_slot"] = slot
        last = None
        for attempt in range(4):
            if self.abort.is_set():
                raise ServerDown(self.down_reason or "中止")
            t0 = time.time()
            try:
                resp = http_json(self.url, body, timeout=a.timeout)
                ch = resp["choices"][0]
                content = (ch.get("message") or {}).get("content") or ""
                usage = resp.get("usage") or {}
                parsed = parse_answer(content)
                g = grade(rec, parsed, content)
                return {**extra, "pid": rec["pid"], "level": rec["level"], "error": None, "content": content,
                        "finish_reason": ch.get("finish_reason"),
                        "loop": ch.get("finish_reason") == "length" and looks_like_loop(content),
                        "completion_tokens": usage.get("completion_tokens"), "prompt_tokens": usage.get("prompt_tokens"),
                        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                        "latency_s": round(time.time() - t0, 2), "t_done": round(time.time(), 1),
                        "parsed": parsed, "category": "正解" if g["correct"] else error_category(g["matched_error"]), **g}
            except (OSError, KeyError, ValueError, IndexError, TypeError) as e:
                last = repr(e)
                if not server_alive(a.base_url):
                    raise ServerDown(last)
                time.sleep(2 * (attempt + 1))
        return {**extra, "pid": rec["pid"], "level": rec["level"], "error": last}

    def run(self, items, out_path, seed, rnd, split, cond_id, sets, label):
        """items を M 組に分けて解かせる。組 m は枠 m（id_slot）で、お手本セット m を使う"""
        a = self.args
        done = ok_rows(out_path)
        M = a.slots
        order = sorted(items, key=lambda r: unit("assign", seed, rnd, split, r["pid"]))
        queues = [[] for _ in range(M)]
        for i, rec in enumerate(order):
            if rec["pid"] not in done:
                queues[i % M].append(rec)
        todo = sum(len(q) for q in queues)
        if not todo:
            return
        print(f"  {label}: {len(items)}問（済み {len(done)}、残り {todo}）", flush=True)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        st = {"n": 0, "ok": 0, "correct": 0, "tok": 0, "cached": 0, "prompt": 0}
        t0 = time.time()
        last_print = [0.0]

        def worker(m):
            exs = sets[m] if sets else []
            ex_ids = [f"{e['pid']}@r{e.get('round', '?')}" for e in exs]
            for rec in queues[m]:
                if self.abort.is_set():
                    return
                extra = {"seed": seed, "round": rnd, "split": split, "cond": cond_id, "set": m,
                         "n_ex": len(exs), "ex_ids": ex_ids}
                try:
                    row = self.one(rec, exs, m if a.pin_slots else None, seed, rnd, split, extra)
                except ServerDown as e:
                    with self.lock:
                        if not self.down_reason:
                            self.down_reason = str(e)
                    self.abort.set()
                    return
                with self.lock:
                    with open(out_path, "a", encoding="utf-8") as f:
                        if not self.checked.get(out_path):
                            self.checked[out_path] = True
                            if f.tell() > 0:
                                with open(out_path, "rb") as g:
                                    g.seek(-1, os.SEEK_END)
                                    if g.read(1) != b"\n":
                                        f.write("\n")
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    st["n"] += 1
                    self.stats["n"] += 1
                    if row.get("error") is None:
                        st["ok"] += 1
                        st["correct"] += bool(row.get("correct"))
                        st["tok"] += row.get("completion_tokens") or 0
                        st["cached"] += row.get("cached_tokens") or 0
                        st["prompt"] += row.get("prompt_tokens") or 0
                    if time.time() - last_print[0] > 30 or st["n"] == todo:
                        last_print[0] = time.time()
                        el = time.time() - t0
                        ok = max(1, st["ok"])
                        fail = st["n"] - st["ok"]
                        print(f"    [{st['n']}/{todo}] {el / 60:.1f}分 | 正解率 {st['correct'] / ok:.1%} | "
                              f"平均出力 {st['tok'] / ok:.0f} | 問題文 {st['prompt'] / ok:.0f}トークン"
                              f"（使い回し {st['cached'] / max(1, st['prompt']):.0%}） | "
                              f"{3600 * st['n'] / max(el, 1e-9):.0f}回答/時" + (f" | 失敗 {fail}" if fail else ""),
                              flush=True)

        ths = [threading.Thread(target=worker, args=(m,)) for m in range(M) if queues[m]]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        if self.abort.is_set():
            raise ServerDown(self.down_reason)


def judge_answers(judge, rows, seed, cond_id, rnd):
    """前のラウンドの学習用の回答に ○× を付ける。形式違反・途切れはお手本の候補にしない"""
    out = []
    for r in sorted(rows.values(), key=lambda r: r["pid"]):
        cat = "正解" if r.get("correct") else (r.get("category") or error_category(r.get("matched_error")))
        eligible = r.get("parsed") is not None and r.get("finish_reason") != "length"
        passed, rate = judge.decide(bool(r.get("correct")), cat, seed, cond_id, rnd, r["pid"])
        out.append({"pid": r["pid"], "correct": bool(r.get("correct")), "category": cat, "eligible": eligible,
                    "passed": bool(passed and eligible), "rate": rate, "ans": answer_fingerprint(r)})
    return out


def judge_matches(decisions, prev):
    """残っている ○× が、いまの「前のラウンドの答え」に付けたものか"""
    if not decisions or {d["pid"] for d in decisions} != set(prev):
        return False
    for d in decisions:
        r = prev[d["pid"]]
        if "ans" in d:
            if d["ans"] != answer_fingerprint(r):
                return False
        elif d["correct"] != bool(r.get("correct")):
            return False
    return True


def exemplars_match(made, pool):
    info = made.get("info") or {}
    if "pool_key" in info:
        return info["pool_key"] == pool_key([a["pid"] for a in pool])
    return info.get("pool") == len(pool)


def move_aside(cond_dir, from_round, stamp):
    """cond_dir/round{r}（r ≧ from_round）を cond_dir/stale-<stamp>/ に移す（消さない）"""
    moved = []
    for p in sorted(glob.glob(os.path.join(cond_dir, "round*"))):
        tail = os.path.basename(p)[5:]
        if tail.isdigit() and int(tail) >= from_round:
            dst = os.path.join(cond_dir, f"stale-{stamp}", os.path.basename(p))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.replace(p, dst)
            moved.append(int(tail))
    return sorted(moved)


def is_llm(cond):
    return cond["judge"].get("kind") == "llm"


def prepare_round(cond_dir, rnd, prev, stamp, cid):
    """残っている ○×・お手本が、いまの前のラウンドの答えから作ったものか確かめ、合わなければそのラウンド以降を移す"""
    cdir = os.path.join(cond_dir, f"round{rnd}")
    jpath = os.path.join(cdir, "judge.jsonl")
    epath = os.path.join(cdir, "exemplars.json")
    stale = False
    if os.path.exists(jpath):
        stale = not judge_matches(load_jsonl(jpath), prev)
    elif any(os.path.exists(os.path.join(cdir, f)) for f in ("exemplars.json", "eval.jsonl", "train.jsonl")):
        stale = True
    if not stale and os.path.exists(epath):
        passed0 = {d["pid"] for d in load_jsonl(jpath) if d["passed"]}
        stale = not exemplars_match(json.load(open(epath, encoding="utf-8")), [{"pid": p} for p in passed0])
    if stale:
        moved = move_aside(cond_dir, rnd, stamp)
        print(f"  [{cid}] ラウンド{rnd} 以降の ○×・お手本が前のラウンドの答えと合わないため、作り直します"
              f"（ラウンド {moved} を {cid}/stale-{stamp} に移しました）", flush=True)
    return cdir, jpath, epath


def answer_category(r):
    return "正解" if r.get("correct") else (r.get("category") or error_category(r.get("matched_error")))


def llm_judge_answers(args, spec, rows, by_pid, seed, cond_id, rnd, cdir):
    """本物の採点係（LLM）に、前のラウンドの学習用の回答を判定させる（段階Aと同じ文・同じ設定。正解は見せない）
    - 形式違反・途切れの回答はお手本の候補にしないので、判定させない（passed=False、judged=False）
    - 判定は1件ずつ judge.partial.jsonl に書き、再開のときに使い回す（答えが同じものだけ）"""
    from types import SimpleNamespace
    from judge_eval import judge_once
    mode = spec.get("mode", "verdict")
    jargs = SimpleNamespace(mode=mode, model="judge", base_url=args.judge_base_url, temperature=args.temperature,
                            top_p=args.top_p, top_k=args.top_k, max_tokens=int(spec.get("max_tokens", 64)),
                            score=not args.judge_no_score, top_logprobs=10, timeout=args.timeout, judge=spec["name"])
    ppath = os.path.join(cdir, "judge.partial.jsonl")
    done = {}
    for d in load_jsonl(ppath):
        r = rows.get(d.get("pid"))
        if r is not None and d.get("ans") == answer_fingerprint(r):
            done[d["pid"]] = d
    base, todo = {}, []
    for r in sorted(rows.values(), key=lambda r: r["pid"]):
        pid = r["pid"]
        eligible = r.get("parsed") is not None and r.get("finish_reason") != "length"
        base[pid] = {"pid": pid, "correct": bool(r.get("correct")), "category": answer_category(r), "eligible": eligible,
                     "rate": None, "ans": answer_fingerprint(r), "judge": spec["name"], "mode": mode}
        if pid in done:
            continue
        if not eligible:
            done[pid] = {**base[pid], "passed": False, "verdict": None, "p_pass": None, "judged": False}
        else:
            todo.append(pid)
    if todo:
        print(f"  [{cond_id}] 採点係 {spec['name']}（{mode}）：{len(base)}件（済み {len(base) - len(todo)}、残り {len(todo)}）",
              flush=True)
    os.makedirs(cdir, exist_ok=True)
    if os.path.exists(ppath) and os.path.getsize(ppath) > 0:
        with open(ppath, "rb") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                with open(ppath, "a", encoding="utf-8") as g:
                    g.write("\n")
    lock = threading.Lock()
    abort = threading.Event()
    st = {"n": 0, "fmt": 0, "t0": time.time(), "last": 0.0}

    def work(pid):
        if abort.is_set():
            return None
        r = rows[pid]
        it = {"item_id": f"loop#{seed}#{cond_id}#r{rnd}#{pid}", "pid": pid, "level": r.get("level"), "source": "loop",
              "label": bool(r.get("correct")), "type": base[pid]["category"], "question": by_pid[pid]["question"],
              "answer_text": r.get("content") or ""}
        out = judge_once(jargs, it)
        if out.get("error") is not None:
            if not server_alive(args.judge_base_url):
                abort.set()
            return None
        d = {**base[pid], "passed": bool(out["passed"]), "verdict": out["verdict"], "p_pass": out.get("p_pass"),
             "judged": True, "judge_content": out.get("content"), "judge_tokens": out.get("completion_tokens"),
             "finish_reason_judge": out.get("finish_reason"), "latency_s": out.get("latency_s")}
        with lock:
            with open(ppath, "a", encoding="utf-8") as f:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
            st["n"] += 1
            st["fmt"] += out["verdict"] is None
            now = time.time()
            if now - st["last"] > 30 or st["n"] == len(todo):
                st["last"] = now
                el = now - st["t0"]
                print(f"    [{st['n']}/{len(todo)}] {el / 60:.1f}分 | 判定できず {st['fmt']} | {3600 * st['n'] / max(el, 1e-9):.0f}件/時",
                      flush=True)
        return d

    with ThreadPoolExecutor(max_workers=args.judge_concurrency) as ex:
        for d in ex.map(work, todo):
            if d is not None:
                done[d["pid"]] = d
    if abort.is_set():
        raise ServerDown("採点係のサーバーが応答しません")
    missing = [p for p in base if p not in done]
    if missing:
        raise Incomplete(f"[{cond_id}] ラウンド{rnd} で、採点係が判定できなかった回答が {len(missing)} 件あります")
    return [done[p] for p in sorted(base)]


def summarize_decisions(decisions):
    cor = [d for d in decisions if d["correct"]]
    wr = [d for d in decisions if not d["correct"]]
    tpr = sum(d["passed"] for d in cor) / len(cor) if cor else float("nan")
    fpr = sum(d["passed"] for d in wr) / len(wr) if wr else float("nan")
    return tpr, fpr


def base_mix(rows):
    from collections import Counter
    c = Counter(r.get("category") or error_category(r.get("matched_error")) for r in rows if not r.get("correct"))
    n = sum(c.values()) or 1
    return {k: v / n for k, v in c.items()}


def check_plan(out, cfg, rounds, train, evals):
    """何も解かずに、ファイルの状態・作り直す所・残りの回答数を表示する"""
    n_tr, n_ev = len(train), len(evals)
    tr_ids = {r["pid"] for r in train}
    ev_ids = {r["pid"] for r in evals}
    remaining = 0
    lines = []
    jleft = {}

    def left(path, ids):
        return len(ids - set(ok_rows(path)))

    short = {"有効": "有効", "まだ": "まだ"}
    for seed in cfg["seeds"]:
        sdir = os.path.join(out, f"seed{seed}")
        r0 = os.path.join(sdir, "round0")
        a, b = left(os.path.join(r0, "train.jsonl"), tr_ids), left(os.path.join(r0, "eval.jsonl"), ev_ids)
        remaining += a + b
        lines.append(f"種{seed} ラウンド0：残り {a + b}")
        for cond in cfg["conditions"]:
            cid = cond["id"]
            cond_dir = os.path.join(sdir, cid)
            stale_from = None
            parts, cond_left = [], 0
            for rnd in range(1, rounds + 1):
                cdir = os.path.join(cond_dir, f"round{rnd}")
                prev_path = os.path.join(r0, "train.jsonl") if rnd == 1 else \
                    os.path.join(cond_dir, f"round{rnd - 1}", "train.jsonl")
                prev = ok_rows(prev_path)
                prev_complete = tr_ids <= set(prev) and stale_from is None
                jpath = os.path.join(cdir, "judge.jsonl")
                if stale_from is not None:
                    state = "作り直す" if os.path.exists(cdir) else "まだ"
                elif not os.path.exists(cdir):
                    state = "まだ"
                elif not prev_complete:
                    state = "作り直す" if os.path.exists(jpath) else "まだ"
                    if os.path.exists(jpath):
                        stale_from = rnd
                elif os.path.exists(jpath) and not judge_matches(load_jsonl(jpath), prev):
                    state = "作り直す"
                    stale_from = rnd
                else:
                    state = "途中" if os.path.exists(cdir) else "まだ"
                if is_llm(cond) and (stale_from is not None or not os.path.exists(jpath)):
                    jleft[cond["judge"]["name"]] = jleft.get(cond["judge"]["name"], 0) + n_tr
                    if state in ("まだ", "途中") and stale_from is None and os.path.exists(os.path.join(cdir, "judge.partial.jsonl")):
                        state = "採点の途中"
                if stale_from is not None or state in ("まだ", "採点の途中"):
                    a, b = n_ev, (n_tr if rnd < rounds else 0)
                else:
                    a = left(os.path.join(cdir, "eval.jsonl"), ev_ids)
                    b = left(os.path.join(cdir, "train.jsonl"), tr_ids) if rnd < rounds else 0
                    if a + b == 0:
                        state = "済み"
                remaining += a + b
                cond_left += a + b
                parts.append(f"R{rnd} {state}")
            lines.append(f"種{seed} {cid}：{' / '.join(parts)}｜残り {cond_left}")
    print("\n".join(lines))
    print(f"残りの回答：{remaining}（1,450回答/時として 約{remaining / 1450:.1f}時間）", flush=True)
    if jleft:
        txt = "、".join(f"{k} 約{v}件" for k, v in jleft.items())
        print(f"本物の採点係の残りの判定：{txt}（段階Aの速さ 約8,000件/時として 約{sum(jleft.values()) / 8000:.1f}時間。"
              f"ほかにサーバーの入れ替え 1回 約1〜2分）", flush=True)
    return remaining


def judge_pass(args, cfg, out, rounds, by_pid, tr_ids):
    """本物の採点係 args.judge_only の判定だけをする（前のラウンドの学習用が揃っていて、まだ判定していない所すべて）"""
    name = args.judge_only
    conds = [c for c in cfg["conditions"] if is_llm(c) and c["judge"]["name"] == name]
    if not conds:
        print(f"[停止] 設定に採点係 {name} の条件がありません", flush=True)
        sys.exit(2)
    try:
        sm = http_json(args.judge_base_url.rstrip("/") + "/models", timeout=30)
    except Exception as e:
        print(f"[停止] 採点係のサーバーの情報を読めません: {args.judge_base_url} ({e!r})", flush=True)
        sys.exit(EXIT_SERVER_DOWN)
    with open(os.path.join(out, "meta.json"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"judge_pass_at": time.strftime("%Y-%m-%d %H:%M:%S"), "judge": name, "args": vars(args),
                            "judge_server_models": sm, "python": platform.python_version()}, ensure_ascii=False) + "\n")
    print(f"=== 本物の採点係 {name} の判定（条件 {', '.join(c['id'] for c in conds)}） ===", flush=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    judged, t0 = 0, time.time()
    try:
        for seed in cfg["seeds"]:
            sdir = os.path.join(out, f"seed{seed}")
            r0 = os.path.join(sdir, "round0")
            for cond in conds:
                cid = cond["id"]
                cond_dir = os.path.join(sdir, cid)
                for rnd in range(1, rounds + 1):
                    prev_path = os.path.join(r0, "train.jsonl") if rnd == 1 else \
                        os.path.join(cond_dir, f"round{rnd - 1}", "train.jsonl")
                    prev = ok_rows(prev_path)
                    if tr_ids - set(prev):
                        break                       # 前のラウンドの答えがまだない（生徒AIの番）
                    cdir, jpath, epath = prepare_round(cond_dir, rnd, prev, stamp, cid)
                    if os.path.exists(jpath):
                        continue
                    decisions = llm_judge_answers(args, cond["judge"], prev, by_pid, seed, cid, rnd, cdir)
                    write_atomic(jpath, "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in decisions))
                    judged += 1
                    tpr, fpr = summarize_decisions(decisions)
                    n_fmt = sum(1 for d in decisions if d.get("judged") and d.get("verdict") is None)
                    print(f"  種{seed} [{cid}] ラウンド{rnd} の判定：正解の通過率 {tpr:.0%}、誤答の通過率 {fpr:.0%}、"
                          f"実際の J {tpr - fpr:+.2f}、判定できず {n_fmt}件", flush=True)
                    break                           # このラウンドの答えはまだないので、次の条件へ
    except ServerDown as e:
        print(f"\n[停止] 採点係のサーバーが応答しなくなりました（{e}）。判定は1件ずつ保存済みです", flush=True)
        sys.exit(EXIT_SERVER_DOWN)
    except Incomplete as e:
        print(f"\n[停止] {e}。もう一度実行すると、足りない分から判定し直します", flush=True)
        sys.exit(EXIT_INCOMPLETE)
    if not judged:
        print(f"[停止] 採点係 {name} が判定できる所がありませんでした（前のラウンドの答えが揃っていないか、すべて判定済み）", flush=True)
        sys.exit(EXIT_JUDGE_NOTHING)
    print(f"採点係 {name}：{judged}か所を判定（{(time.time() - t0) / 60:.1f}分）", flush=True)
    path = os.path.join(out, "need_judge.json")
    if os.path.exists(path):
        try:
            rest = [v for v in json.load(open(path, encoding="utf-8")) if v["name"] != name]
            write_atomic(path, json.dumps(rest, ensure_ascii=False, indent=1))
        except (OSError, ValueError):
            pass


def main():
    ap = argparse.ArgumentParser(description="段階B：自己改善ループ")
    ap.add_argument("--config", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8091/v1")
    ap.add_argument("--out-root", default=os.path.join(ROOT, "data", "loop"))
    ap.add_argument("--train", default=os.path.join(ROOT, "data", "main_train.jsonl"))
    ap.add_argument("--eval", default=os.path.join(ROOT, "data", "main_eval.jsonl"))
    ap.add_argument("--limit", type=int, default=0, help="動作確認用：学習用・評価用をそれぞれ何問にするか")
    ap.add_argument("--rounds", type=int, default=0, help="動作確認用：ラウンド数を上書き")
    ap.add_argument("--slots", type=int, default=8, help="サーバーの枠の数（-np）＝ お手本セットの組数 M")
    ap.add_argument("--no-pin-slots", dest="pin_slots", action="store_false")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--server-note", default="", help="記録用：サーバーの設定（KVキャッシュの型など）")
    ap.add_argument("--check", action="store_true", help="何も解かずに、残りの量と作り直す所を表示する")
    ap.add_argument("--judge-only", default="", help="本物の採点係（この名前）の判定だけをする。生徒AIは使わない")
    ap.add_argument("--judge-base-url", default="http://127.0.0.1:8092/v1")
    ap.add_argument("--judge-concurrency", type=int, default=8)
    ap.add_argument("--judge-no-score", action="store_true", help="判定の確率 P(正しい) を測らない")
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding="utf-8"))
    rounds = args.rounds or cfg["rounds"]
    name = cfg["name"] + ("-smoke" if args.limit else "")
    out = os.path.join(args.out_root, name)
    train = pick_limit(load_jsonl(args.train), args.limit)
    evals = pick_limit(load_jsonl(args.eval), args.limit)
    by_pid = {r["pid"]: r for r in train + evals}
    tr_ids = {r["pid"] for r in train}

    if args.check:
        check_plan(out, cfg, rounds, train, evals)
        return
    os.makedirs(out, exist_ok=True)
    if args.judge_only:
        judge_pass(args, cfg, out, rounds, by_pid, tr_ids)
        return

    try:
        sm = http_json(args.base_url.rstrip("/") + "/models", timeout=30)
        n_ctx = int(sm["data"][0]["meta"]["n_ctx"])
    except Exception as e:
        print(f"[停止] サーバーの情報を読めません: {args.base_url} ({e!r})", flush=True)
        sys.exit(EXIT_SERVER_DOWN)
    budget = n_ctx - args.max_tokens - 700 - 200      # お手本に使えるトークン（解く問題 約700、余裕200）
    Kmax = max(c["K"] for c in cfg["conditions"])
    print(f"=== 段階B {name}：種 {cfg['seeds']}、お手本ありのラウンド {rounds}回、条件 {len(cfg['conditions'])}個、"
          f"学習用 {len(train)}問・評価用 {len(evals)}問 ===", flush=True)
    if args.server_note:
        print(f"サーバー: {args.server_note}", flush=True)
    print(f"サーバーの1枠の文脈 {n_ctx}トークン → お手本に使える {budget}トークン（K={Kmax} なら1個あたり {budget // Kmax}）", flush=True)
    if budget < 1100 * Kmax:
        print(f"[注意] お手本に使えるトークンが少なめです。長いお手本は引き直し・削られます（記録します）", flush=True)
    with open(os.path.join(out, "meta.json"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "config": cfg, "args": vars(args),
                            "n_ctx_per_slot": n_ctx, "budget": budget, "server_note": args.server_note,
                            "server_models": sm, "python": platform.python_version()}, ensure_ascii=False) + "\n")

    gen = Generator(args)
    t_all = time.time()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    need, blocked = {}, set()
    try:
        for seed in cfg["seeds"]:
            sdir = os.path.join(out, f"seed{seed}")
            r0 = os.path.join(sdir, "round0")
            print(f"\n--- 種{seed} ラウンド0（お手本なし、全条件で共通） ---", flush=True)
            gen.run(train, os.path.join(r0, "train.jsonl"), seed, 0, "train", "shared", None, "学習用")
            gen.run(evals, os.path.join(r0, "eval.jsonl"), seed, 0, "eval", "shared", None, "評価用")
            r0_train, r0_eval = ok_rows(os.path.join(r0, "train.jsonl")), ok_rows(os.path.join(r0, "eval.jsonl"))
            acc0 = sum(r["correct"] for r in r0_eval.values()) / max(1, len(r0_eval))
            print(f"  ラウンド0 の本当の出来：{acc0:.1%}", flush=True)
            qtok = {}
            for r in list(r0_train.values()) + list(r0_eval.values()):
                if r.get("prompt_tokens"):
                    qtok[r["pid"]] = max(50, r["prompt_tokens"] - 40)
            mix = base_mix(list(r0_train.values()) + list(r0_eval.values()))

            for rnd in range(1, rounds + 1):
                print(f"\n--- 種{seed} ラウンド{rnd} ---", flush=True)
                for cond in cfg["conditions"]:
                    cid = cond["id"]
                    cond_dir = os.path.join(sdir, cid)
                    cdir = os.path.join(cond_dir, f"round{rnd}")
                    if (seed, cid) in blocked:
                        continue
                    spec = dict(cond["judge"])
                    if spec.get("base_mix") == "auto":
                        spec["base_mix"] = mix
                    judge = None if is_llm(cond) else SyntheticJudge(spec)
                    prev_path = os.path.join(r0, "train.jsonl") if rnd == 1 else \
                        os.path.join(cond_dir, f"round{rnd - 1}", "train.jsonl")
                    prev = ok_rows(prev_path)
                    missing = tr_ids - set(prev)
                    if missing:
                        raise Incomplete(f"{os.path.relpath(prev_path, ROOT)} に答えのない問題が {len(missing)} 問あります")
                    cdir, jpath, epath = prepare_round(cond_dir, rnd, prev, stamp, cid)
                    if not os.path.exists(jpath) and judge is None:
                        name = spec["name"]
                        need.setdefault(name, {"name": name, "model": spec["model"], "mode": spec.get("mode", "verdict"),
                                               "pending": 0})
                        need[name]["pending"] += 1
                        blocked.add((seed, cid))
                        print(f"  [{cid}] 本物の採点係 {name} の判定を待つため、ここは飛ばします（あとで採点係のサーバーに入れ替えます）",
                              flush=True)
                        continue
                    os.makedirs(cdir, exist_ok=True)

                    if not os.path.exists(jpath):
                        decisions = judge_answers(judge, prev, seed, cid, rnd)
                        write_atomic(jpath, "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in decisions))
                    decisions = load_jsonl(jpath)
                    passed = {d["pid"] for d in decisions if d["passed"]}
                    pool = []
                    for pid in sorted(passed):
                        r = prev[pid]
                        pool.append({"pid": pid, "round": rnd - 1, "question": by_pid[pid]["question"],
                                     "answer_text": r["content"], "correct": bool(r.get("correct")),
                                     "category": r.get("category"),
                                     "tokens": exemplar_tokens(qtok.get(pid, 450), r.get("completion_tokens"))})
                    if not os.path.exists(epath):
                        made = make_exemplar_sets(pool, args.slots, cond["K"], budget, seed, cid, rnd)
                        made["info"]["pool_key"] = pool_key(passed)
                        write_atomic(epath, json.dumps(made, ensure_ascii=False))
                    made = json.load(open(epath, encoding="utf-8"))
                    sets = made["sets"]
                    exs = [e for s in sets for e in s]
                    prec = sum(e["correct"] for e in exs) / max(1, len(exs))
                    info = {k: v for k, v in made["info"].items() if k != "pool_key"}
                    print(f"  [{cid}] ○ {len(pool)}件 → お手本 {len(exs)}個（正しいもの {prec:.0%}）{info}", flush=True)
                    gen.run(evals, os.path.join(cdir, "eval.jsonl"), seed, rnd, "eval", cid, sets, f"[{cid}] 評価用")
                    if rnd < rounds:
                        gen.run(train, os.path.join(cdir, "train.jsonl"), seed, rnd, "train", cid, sets, f"[{cid}] 学習用")
                    ev = ok_rows(os.path.join(cdir, "eval.jsonl"))
                    acc = sum(r["correct"] for r in ev.values()) / max(1, len(ev))
                    print(f"  [{cid}] ラウンド{rnd} の本当の出来：{acc:.1%}（ラウンド0 {acc0:.1%}、差 {100 * (acc - acc0):+.1f}ポイント）",
                          flush=True)
        if need:
            el = time.time() - t_all
            if gen.stats["n"]:
                print(f"\n今回 {gen.stats['n']}回答、{el / 3600:.2f}時間（{3600 * gen.stats['n'] / el:.0f}回答/時）", flush=True)
            write_atomic(os.path.join(out, "need_judge.json"), json.dumps(list(need.values()), ensure_ascii=False, indent=1))
            print("\n[採点係の出番] 本物の採点係の判定が要ります：" +
                  "、".join(f"{v['name']}（{v['pending']}か所）" for v in need.values()) +
                  "。採点係のサーバーに入れ替えて --judge-only で判定してから、もう一度実行してください", flush=True)
            sys.exit(EXIT_NEED_JUDGE)
    except ServerDown as e:
        print(f"\n[停止] サーバーが応答しなくなりました（{e}）。ここまでの答えは保存済みです。"
              f"サーバーを起動し直して同じコマンドを実行すれば、続きから再開します", flush=True)
        sys.exit(EXIT_SERVER_DOWN)
    except Incomplete as e:
        print(f"\n[停止] {e}。もう一度実行すると、足りない問題から解き直します", flush=True)
        sys.exit(EXIT_INCOMPLETE)

    el = time.time() - t_all
    if gen.stats["n"]:
        print(f"\n完了。今回 {gen.stats['n']}回答、{el / 3600:.2f}時間（{3600 * gen.stats['n'] / el:.0f}回答/時）", flush=True)


if __name__ == "__main__":
    main()
