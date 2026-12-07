"""動作確認用の偽サーバー。問題の正解・各型の誤答・壊れた回答・くり返しで崩れた回答をランダムに返す
使い方: python tests/mock_openai_server.py <問題ファイル> <ポート> [1枠あたりの文脈の長さ]"""
import json
import os
import time
import random
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DATA = sys.argv[1]
PORT = int(sys.argv[2])
by_q = {}
with open(DATA, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        by_q[r["question"]] = r
rng = random.Random(0)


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
        self._send({"data": [{"id": "mock-student", "meta": {"n_ctx": int(sys.argv[3]) if len(sys.argv) > 3 else 6144}}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        time.sleep(float(os.environ.get("MOCK_DELAY", "0")))   # 動作確認用：1回答あたりの待ち時間（秒）
        msgs = body["messages"]
        if msgs and msgs[0]["role"] == "system" and "検算を担当" in msgs[0]["content"]:
            return self._judge(msgs)
        user = msgs[-1]["content"]
        rec = next(r for q, r in by_q.items() if user.startswith(q))
        x = rng.random()
        reasoning = ""
        finish = "stop"
        if x < 0.55:
            text = rec["solution_trace"]
        elif x < 0.9:
            e = rng.choice(list(rec["counterfactuals"]))
            text = rec["counterfactuals"][e]["trace"]
        elif x < 0.93:
            text = "すみません、計算できませんでした。"
        elif x < 0.95:
            text, finish = "計算します。\n" + "※" * 400, "length"   # 出力の崩れ
        else:
            text, reasoning = rec["solution_trace"], "考え中…"
        self._send({"choices": [{"message": {"role": "assistant", "content": text, "reasoning_content": reasoning},
                                 "finish_reason": finish}],
                    "usage": {"prompt_tokens": 800, "completion_tokens": 350}})


    def _judge(self, msgs):
        """採点係のふり：正しい答え（解答の過程そのまま）なら 8割、ほかは 3割で「正しい」。5% は判定を書かない"""
        if msgs[-1]["role"] == "assistant":          # 判定の確率を測るための続きの依頼（確率は返さない）
            text = msgs[-1]["content"] + "正しい"
        else:
            user = msgs[-1]["content"]
            q = user.split("＝＝＝ 見積書 ＝＝＝\n", 1)[-1].split("\n\n＝＝＝ 担当者の回答", 1)[0]
            ans = user.split("＝＝＝ 担当者の回答 ＝＝＝\n", 1)[-1].split("\n\n＝＝＝ 判定のしかた", 1)[0]
            rec = by_q.get(q.strip()) or next((r for k, r in by_q.items() if k.strip() == q.strip()), None)
            good = rec is not None and ans.strip() == rec["solution_trace"].strip()
            x = rng.random()
            if x < 0.05:
                text = "よく分かりません。"
            else:
                text = "判定: 正しい" if rng.random() < (0.8 if good else 0.3) else "判定: 間違い"
        self._send({"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 900, "completion_tokens": 5}})


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
