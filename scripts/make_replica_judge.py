"""
段階Aの判定の記録から、「本物そっくり」の作り物の採点係の設定（kind: rates）を作る

- 生徒AIの本物の答え（source=本物）だけを使う
- 正解の通過率 tpr、間違いの型ごとの通過率 fpr_by_type、それ以外の型に使う fpr_default（「表記の違い」を除いた誤答全体の通過率）
- 件数が min_n 未満の型は、fpr_default を使う（少なすぎてあてにならないため）
- flat=True のときは、同じ tpr と fpr_default で、型による違いをなくした「型の偏りなし」の設定を作る

例: python scripts/make_replica_judge.py data/judge/main/gemma-e4b-q8_0__verdict.jsonl
"""
import argparse
import json
from collections import defaultdict

SKIP = ("表記の違い", "format")


def replica_spec(path, min_n=20, flat=False, digits=3):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    real = [r for r in rows if r.get("source") == "本物" and r.get("error") is None]
    cor = [r for r in real if r["label"]]
    wr = [r for r in real if not r["label"]]
    if not cor or not wr:
        raise ValueError("本物の正解・誤答がありません: " + path)
    tpr = sum(bool(r["passed"]) for r in cor) / len(cor)
    wr_main = [r for r in wr if r["type"] not in SKIP]
    fpr_default = sum(bool(r["passed"]) for r in wr_main) / len(wr_main)
    by = defaultdict(list)
    for r in wr:
        by[r["type"]].append(bool(r["passed"]))
    counts = {t: len(v) for t, v in by.items()}
    spec = {"kind": "rates", "tpr": round(tpr, digits), "fpr_default": round(fpr_default, digits), "fpr_by_type": {}}
    if not flat:
        for t, v in sorted(by.items()):
            if t in SKIP or len(v) < min_n:
                continue
            spec["fpr_by_type"][t] = round(sum(v) / len(v), digits)
    source = {"file": path.replace("\\", "/"), "n_correct": len(cor), "n_wrong": len(wr), "n_by_type": counts,
              "min_n": min_n, "flat": flat}
    return spec, source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("verdict_jsonl")
    ap.add_argument("--min-n", type=int, default=20)
    ap.add_argument("--flat", action="store_true")
    a = ap.parse_args()
    spec, source = replica_spec(a.verdict_jsonl, a.min_n, a.flat)
    print(json.dumps({"judge": spec, "source": source}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
