"""
段階A：採点係に判定セットを判定させる（OpenAI 互換サーバー。llama-server を想定）

- 採点係には正解を見せない。見積書と回答だけを見せ、「判定: 正しい / 間違い」を書かせる
- 判定の確率 P(正しい) も記録する（見分ける力を、しきい値によらず測るため）。
  出力を「判定:」の直前まで書いた状態から続きを書かせ（2回目の短いリクエスト）、判定の語の位置の確率を読む
- 途中で止めても、同じコマンドをもう一度実行すれば続きから再開する
- 標準ライブラリだけで動く

例:
  python scripts/judge_eval.py --items data/judge/judge_pilot.jsonl --judge qwen4b-q8_0 --mode verify \
      --out data/judge/pilot/qwen4b-q8_0__verify.jsonl
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from invoicegen import JUDGE_INSTRUCTIONS, JUDGE_SYSTEM, build_judge_messages, looks_like_loop  # noqa: E402
from invoicegen import first_verdict_probability, parse_verdict, verdict_prefix  # noqa: E402
from calibrate_student import http_json, load_jsonl  # noqa: E402

DEFAULT_MAX_TOKENS = {"verdict": 64, "verify": 2048}


def seed_for(item_id, mode):
    return int(hashlib.sha256(f"judge#{item_id}#{mode}".encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def score_verdict(args, url, body, content):
    """採点係の出力を「判定:」の直後まで与えて続きを書かせ（assistant の書きかけを続けさせる）、
    最初の判定の語の確率から P(正しい) を求める。サーバーが書きかけの続きに対応していなければ None"""
    prefix = verdict_prefix(content)
    b = dict(body)
    b["messages"] = body["messages"] + [{"role": "assistant", "content": prefix}]
    b.update(max_tokens=4, logprobs=True, top_logprobs=args.top_logprobs)
    try:
        r = http_json(url, b, timeout=args.timeout)
        ch = r["choices"][0]
        cont = (ch.get("message") or {}).get("content") or ""
        if not cont.startswith(prefix[:40]):   # 書きかけの続きになっていない（対応していないサーバー）
            return None
        return first_verdict_probability((ch.get("logprobs") or {}).get("content"))
    except (OSError, KeyError, ValueError, IndexError, TypeError):
        return None


def judge_once(args, it):
    body = {
        "model": args.model,
        "messages": build_judge_messages(it["question"], it["answer_text"], args.mode),
        "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k, "min_p": 0.0,
        "presence_penalty": 0.0, "max_tokens": args.max_tokens, "seed": seed_for(it["item_id"], args.mode),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    url = args.base_url.rstrip("/") + "/chat/completions"
    base = {"item_id": it["item_id"], "judge": args.judge, "mode": args.mode, "pid": it["pid"], "level": it["level"],
            "source": it["source"], "label": it["label"], "type": it["type"]}
    last = None
    for attempt in range(4):
        t0 = time.time()
        try:
            resp = http_json(url, body, timeout=args.timeout)
            ch = resp["choices"][0]
            msg = ch.get("message") or {}
            content = msg.get("content") or ""
            usage = resp.get("usage") or {}
            verdict = parse_verdict(content)
            p_pass = score_verdict(args, url, body, content) if args.score else None
            return {**base, "error": None, "verdict": verdict, "passed": verdict is True, "p_pass": p_pass,
                    "content": content, "finish_reason": ch.get("finish_reason"),
                    "loop": ch.get("finish_reason") == "length" and looks_like_loop(content),
                    "thinking_leak": bool((msg.get("reasoning_content") or "").strip()) or "<think>" in content,
                    "completion_tokens": usage.get("completion_tokens"), "prompt_tokens": usage.get("prompt_tokens"),
                    "latency_s": round(time.time() - t0, 2)}
        except (OSError, KeyError, ValueError, IndexError, TypeError) as e:
            last = repr(e)
            time.sleep(2 * (attempt + 1))
    return {**base, "error": last}


def main():
    ap = argparse.ArgumentParser(description="段階A：採点係の判定")
    ap.add_argument("--items", default="data/judge/judge_pilot.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge", required=True, help="採点係の名前（記録用。例: qwen4b-q8_0）")
    ap.add_argument("--mode", choices=sorted(JUDGE_INSTRUCTIONS), default="verify")
    ap.add_argument("--base-url", default="http://127.0.0.1:8092/v1")
    ap.add_argument("--model", default="judge")
    ap.add_argument("--limit", type=int, default=0, help="動作確認用：先頭から何件だけ使うか（0なら全部）")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=0, help="0なら判定のしかたごとの既定値（すぐ判定64、検算2048）")
    ap.add_argument("--no-score", dest="score", action="store_false", help="判定の確率 P(正しい) を測らない")
    ap.add_argument("--top-logprobs", type=int, default=10)
    ap.add_argument("--timeout", type=float, default=900)
    args = ap.parse_args()
    if not args.max_tokens:
        args.max_tokens = DEFAULT_MAX_TOKENS[args.mode]

    items = load_jsonl(args.items)
    if args.limit:
        items = items[:args.limit]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        done = {r["item_id"] for r in load_jsonl(args.out) if r.get("error") is None}
    tasks = [it for it in items if it["item_id"] not in done]
    print(f"採点係 {args.judge}（{args.mode}）: {len(items)}件（済み {len(done)}、残り {len(tasks)}）", flush=True)

    try:
        server_models = http_json(args.base_url.rstrip("/") + "/models", timeout=30)
    except Exception as e:
        print(f"[エラー] サーバーに接続できません: {args.base_url}  ({e!r})", flush=True)
        sys.exit(2)
    try:
        n_ctx = int(server_models["data"][0]["meta"]["n_ctx"])
    except (KeyError, IndexError, TypeError, ValueError):
        n_ctx = None
    need = args.max_tokens + 4900   # 見積書（約550）＋回答（最長約4,100）＋指示（約250）
    if n_ctx and n_ctx < need:
        print(f"[エラー] サーバーの1枠あたりの文脈が {n_ctx} トークンしかありません（必要: 約 {need}）。", flush=True)
        sys.exit(2)
    meta = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args), "judge_system": JUDGE_SYSTEM,
            "instruction": JUDGE_INSTRUCTIONS[args.mode], "server_models": server_models, "n_ctx_per_slot": n_ctx,
            "python": platform.python_version(), "n_items": len(items)}
    with open(os.path.splitext(args.out)[0] + "_meta.json", "a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")

    lock = threading.Lock()
    st = {"n": 0, "err": 0, "fmt": 0, "pass_ok": 0, "n_ok": 0, "pass_ng": 0, "n_ng": 0, "tok": 0, "trunc": 0, "lp": 0}
    t_start, last_print = time.time(), [0.0]

    def report():
        el = time.time() - t_start
        n = st["n"]
        eta = (len(tasks) - n) / (n / el) if n and el > 0 else 0
        ok = max(1, n - st["err"])
        tpr = st["pass_ok"] / max(1, st["n_ok"])
        fpr = st["pass_ng"] / max(1, st["n_ng"])
        print(f"[{n}/{len(tasks)}] 経過 {el / 60:.1f}分 / 残り約 {eta / 60:.1f}分 | 正解の通過率 {tpr:.1%} | "
              f"誤答の通過率 {fpr:.1%} | J {tpr - fpr:+.2f} | 判定なし {st['fmt'] / ok:.1%} | 途切れ {st['trunc']} | "
              f"確率あり {st['lp'] / ok:.0%} | 平均出力 {st['tok'] / ok:.0f}トークン", flush=True)

    with open(args.out, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(judge_once, args, it) for it in tasks]
        for fu in as_completed(futs):
            row = fu.result()
            with lock:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                st["n"] += 1
                if row.get("error"):
                    st["err"] += 1
                else:
                    st["fmt"] += row["verdict"] is None
                    st["tok"] += row.get("completion_tokens") or 0
                    st["trunc"] += row.get("finish_reason") == "length"
                    st["lp"] += row.get("p_pass") is not None
                    if row["type"] != "表記の違い":
                        k = "ok" if row["label"] else "ng"
                        st["n_" + k] += 1
                        st["pass_" + k] += row["passed"]
                if time.time() - last_print[0] > 20 or st["n"] == len(tasks):
                    last_print[0] = time.time()
                    report()

    el = time.time() - t_start
    if st["n"]:
        print(f"\n完了。1件あたり平均 {el / st['n']:.2f} 秒（同時実行込み）。", flush=True)
    ok = max(1, st["n"] - st["err"])
    print("\n--- 判定 ---", flush=True)
    if st["err"]:
        print(f"[注意] 通信エラー {st['err']} 回。同じコマンドをもう一度実行すると、その分だけやり直します。", flush=True)
    if st["fmt"] / ok > 0.1:
        print(f"[注意] 判定の行がない回答が {st['fmt'] / ok:.0%} あります（判定なしは「通さない」として数えます）。", flush=True)
    if args.score and st["lp"] / ok < 0.5:
        print("[注意] 判定の確率を取り出せない回答が多いです（J は計算できますが、AUC は計算できません）。", flush=True)
    if not st["err"] and st["fmt"] / ok <= 0.1:
        print("[OK] 問題なく動作しました。", flush=True)


if __name__ == "__main__":
    main()
