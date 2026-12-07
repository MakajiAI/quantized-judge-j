"""動作確認用の偽の採点係サーバー。判定セットの正解ラベルを見て、8割の確率で正しく判定し、logprobs も返す
使い方: python tests/mock_judge_server.py <判定セット> <ポート>"""
import json
import math
import random
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

items = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
PORT = int(sys.argv[2])
rng = random.Random(0)


def tok(s, p, alts):
    return {"token": s, "bytes": list(s.encode()), "logprob": math.log(p),
            "top_logprobs": [{"token": a, "bytes": list(a.encode()), "logprob": math.log(q)} for a, q in alts]}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"data": [{"id": "mock-judge", "meta": {"n_ctx": 6144}}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["messages"][-1]["role"] == "assistant":   # 書きかけの続き（判定の確率を測るリクエスト）
            prefix = body["messages"][-1]["content"]
            user = body["messages"][-2]["content"]
            it = next((x for x in items if x["answer_text"].strip() and x["answer_text"].strip()[:300] in user), None)
            p = rng.uniform(0.3, 0.95) if (it and it["label"]) else rng.uniform(0.05, 0.7)
            lp = [tok(" ", 0.97, [(" ", 0.97), ("正しい", 0.02)]),
                  tok("正しい" if p >= 0.5 else "間違い", max(p, 1 - p), [("正しい", p), ("間違い", 1 - p)])]
            ch = {"message": {"role": "assistant", "content": prefix + " " + ("正しい" if p >= 0.5 else "間違い")},
                  "finish_reason": "length", "logprobs": {"content": lp}}
            self._send({"choices": [ch], "usage": {"prompt_tokens": 1500, "completion_tokens": 2}})
            return
        user = body["messages"][-1]["content"]
        it = next((x for x in items if x["answer_text"].strip() and x["answer_text"].strip()[:300] in user), None)
        label = it["label"] if it else True
        say = label if rng.random() < 0.8 else not label
        p = rng.uniform(0.55, 0.95)
        word, other = ("正しい", "間違い") if say else ("間違い", "正しい")
        x = rng.random()
        if x < 0.05:
            content, lp = "よく分かりません。", None
        else:
            prefix = "" if body.get("max_tokens", 0) <= 64 else "各項目を確認しました。\n"
            content = prefix + "判定: " + word
            lp = [tok(prefix, 0.9, [(prefix, 0.9)])] if prefix else []
            lp += [tok("判定", 0.99, [("判定", 0.99)]), tok(":", 0.99, [(":", 0.99)]),
                   tok(" " + word, p, [(" " + word, p), (" " + other, 1 - p)])]
        ch = {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
        if body.get("logprobs") and lp is not None:
            ch["logprobs"] = {"content": lp}
        self._send({"choices": [ch], "usage": {"prompt_tokens": 1200, "completion_tokens": 8 if not body.get("max_tokens", 0) > 64 else 300}})


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
