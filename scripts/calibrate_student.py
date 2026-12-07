"""
生徒AIの難しさ調整（キャリブレーション）

パイロット問題を生徒AIに1問あたり複数回解かせ、問題ごとの正解率 p を測る。
- OpenAI 互換のサーバーならどれでも使える（llama-server / LM Studio）
- 途中で止めても、同じコマンドをもう一度実行すれば続きから再開する
- 標準ライブラリだけで動く（追加のインストールは不要）

例:
  python scripts/calibrate_student.py --base-url http://127.0.0.1:8091/v1 --samples 8 \
      --out data/calib/student_v2.jsonl
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from invoicegen import grade, looks_like_loop, parse_answer  # noqa: E402

SYSTEM_PROMPT = "あなたは日本の企業の経理担当者です。見積書の金額と消費税を、取引条件に従って正確に計算してください。"


def build_messages(rec):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": rec["question"] + "\n\n" + rec["format_instruction"]},
    ]


def seed_for(pid, k):
    """問題と回数ごとに決まった乱数の種（同じ設定なら同じ答えが再現されやすい）"""
    return int(hashlib.sha256(f"{pid}#{k}".encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def http_json(url, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def solve_once(args, rec, k):
    body = {
        "model": args.model,
        "messages": build_messages(rec),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": 0.0,
        "presence_penalty": args.presence_penalty,
        "max_tokens": args.max_tokens,
        "seed": seed_for(rec["pid"], k),
        "chat_template_kwargs": {"enable_thinking": False},   # 考える過程を出さない
    }
    url = args.base_url.rstrip("/") + "/chat/completions"
    last = None
    for attempt in range(4):
        t0 = time.time()
        try:
            resp = http_json(url, body, timeout=args.timeout)
            ch = resp["choices"][0]
            msg = ch.get("message") or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            usage = resp.get("usage") or {}
            parsed = parse_answer(content)
            g = grade(rec, parsed, content)
            return {
                "pid": rec["pid"], "sample": k, "level": rec["level"], "error": None,
                "content": content, "reasoning_chars": len(reasoning),
                "thinking_leak": bool(reasoning.strip()) or "<think>" in content,
                "finish_reason": ch.get("finish_reason"),
                "loop": ch.get("finish_reason") == "length" and looks_like_loop(content),
                "completion_tokens": usage.get("completion_tokens"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "latency_s": round(time.time() - t0, 2),
                "parsed": parsed, **g,
            }
        except (OSError, KeyError, ValueError, IndexError) as e:   # 通信エラー・応答の形の異常
            last = repr(e)
            time.sleep(2 * (attempt + 1))
    return {"pid": rec["pid"], "sample": k, "level": rec["level"], "error": last}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pick_subset(recs, limit):
    """動作確認用に、各レベルから均等に limit 問を選ぶ"""
    if not limit:
        return recs
    levels = sorted({r["level"] for r in recs})
    per = max(1, -(-limit // len(levels)))
    out = []
    for lv in levels:
        out += [r for r in recs if r["level"] == lv][:per]
    return out[:limit]


def main():
    ap = argparse.ArgumentParser(description="生徒AIの難しさ調整")
    ap.add_argument("--data", default="data/pilot_v2.jsonl")
    ap.add_argument("--out", default="data/calib/student_v2.jsonl")
    ap.add_argument("--base-url", default="http://127.0.0.1:8091/v1")
    ap.add_argument("--model", default="student")
    ap.add_argument("--samples", type=int, default=8, help="1問あたり何回解かせるか")
    ap.add_argument("--limit", type=int, default=0, help="動作確認用：使う問題数（0 なら全部）")
    ap.add_argument("--concurrency", type=int, default=8, help="同時に送るリクエスト数（サーバーの -np と揃える）")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--presence-penalty", type=float, default=0.0,
                    help="計算では同じ数字を何度も書くので 0（Qwen 推奨の 1.5 は使わない）")
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="出力の上限。正しい回答の最長は約2,000トークン（パイロット）なので、その2倍")
    ap.add_argument("--timeout", type=float, default=600)
    args = ap.parse_args()

    all_recs = load_jsonl(args.data)
    recs = pick_subset(all_recs, args.limit)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    done = set()
    if os.path.exists(args.out):
        for row in load_jsonl(args.out):
            if row.get("error") is None:
                done.add((row["pid"], row["sample"]))
    tasks = [(r, k) for r in recs for k in range(args.samples) if (r["pid"], k) not in done]
    total_all = len(recs) * args.samples
    print(f"問題 {len(recs)} 問 × {args.samples} 回 = {total_all} 回答（済み {len(done)}、残り {len(tasks)}）", flush=True)

    try:
        server_models = http_json(args.base_url.rstrip("/") + "/models", timeout=30)
    except Exception as e:
        print(f"[エラー] サーバーに接続できません: {args.base_url}  ({e!r})", flush=True)
        sys.exit(2)
    # 1枠あたりの文脈の長さが「問題文＋出力の上限」より短いと、回答が途中で切られてしまう
    try:
        n_ctx = int(server_models["data"][0]["meta"]["n_ctx"])
    except (KeyError, IndexError, TypeError, ValueError):
        n_ctx = None   # LM Studio などは報告しない
    need = args.max_tokens + 1024
    if n_ctx and n_ctx < need:
        print(f"[エラー] サーバーの1枠あたりの文脈が {n_ctx} トークンしかありません（必要: 約 {need}）。"
              f"サーバーの -c を「同時に処理する数 × {need}」以上にしてください。", flush=True)
        sys.exit(2)
    meta = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args), "system_prompt": SYSTEM_PROMPT,
        "server_models": server_models, "n_ctx_per_slot": n_ctx, "python": platform.python_version(),
        "n_problems": len(recs),
    }
    with open(os.path.splitext(args.out)[0] + "_meta.json", "a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")

    lock = threading.Lock()
    stats = {"n": 0, "correct": 0, "fmt_bad": 0, "leak": 0, "err": 0, "tokens": 0, "trunc": 0, "loop": 0}
    t_start = time.time()
    last_print = [0.0]

    def report(final=False):
        el = time.time() - t_start
        n = stats["n"]
        rate = n / el if el > 0 else 0
        eta = (len(tasks) - n) / rate if rate > 0 else 0
        ok = max(1, n - stats["err"])
        print(f"[{n}/{len(tasks)}] 経過 {el / 60:.1f}分 / 残り約 {eta / 60:.1f}分 | 正解率 {stats['correct'] / ok:.1%} | "
              f"形式違反 {stats['fmt_bad'] / ok:.1%} | 途切れ {stats['trunc']} | 思考の混入 {stats['leak']} | "
              f"通信エラー {stats['err']} | "
              f"平均出力 {stats['tokens'] / ok:.0f}トークン | {stats['tokens'] / max(el, 1e-9):.0f}トークン/秒",
              flush=True)

    with open(args.out, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(solve_once, args, r, k) for r, k in tasks]
        for fu in as_completed(futs):
            row = fu.result()
            with lock:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                stats["n"] += 1
                if row.get("error"):
                    stats["err"] += 1
                else:
                    stats["correct"] += bool(row.get("correct"))
                    stats["fmt_bad"] += not row.get("format_ok")
                    stats["leak"] += bool(row.get("thinking_leak"))
                    stats["tokens"] += row.get("completion_tokens") or 0
                    stats["trunc"] += row.get("finish_reason") == "length"
                    stats["loop"] += bool(row.get("loop"))
                if time.time() - last_print[0] > 20 or stats["n"] == len(tasks):
                    last_print[0] = time.time()
                    report()

    el = time.time() - t_start
    if stats["n"]:
        per_answer = el / stats["n"]
        print(f"\n完了。1回答あたり平均 {per_answer:.2f} 秒（同時実行込み）。", flush=True)
        n_full = len(all_recs) * 8
        print(f"このデータ全体（{len(all_recs)}問×8回={n_full}回答）なら約 {n_full * per_answer / 3600:.1f} 時間の見込み。",
              flush=True)
    ok = max(1, stats["n"] - stats["err"])
    print("\n--- 判定 ---", flush=True)
    if stats["err"]:
        print(f"[注意] 通信エラー {stats['err']} 回。同じコマンドをもう一度実行すると、その分だけやり直します。", flush=True)
    if stats["leak"]:
        print(f"[注意] 考える過程が {stats['leak']} 回混ざりました。思考オフの設定が効いていない可能性があります。", flush=True)
    if stats["trunc"]:
        print(f"[注意] 出力が上限（{args.max_tokens}トークン）で途切れた回答が {stats['trunc']} 回"
              f"（うち、同じ文字のくり返しで崩れたもの {stats['loop']} 回）。", flush=True)
    if stats["fmt_bad"] / ok > 0.2:
        print("[注意] 形式違反が20%を超えています。回答の形式の指示を見直す必要があります。", flush=True)
    if not stats["err"] and not stats["leak"] and stats["fmt_bad"] / ok <= 0.2:
        print("[OK] 問題なく動作しました。", flush=True)


if __name__ == "__main__":
    main()
