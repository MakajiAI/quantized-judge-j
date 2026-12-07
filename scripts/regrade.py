"""
採点のしかたを改良したときに、過去の回答を最新の採点で付け直す
例: python scripts/regrade.py --data data/pilot_v1.jsonl --results data/calib/student_v1-smoke.jsonl
出力: <results>_regraded.jsonl と、それに合わせた問題ファイル <data>_regraded.jsonl
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from invoicegen import grade, parse_answer, problem_from_dict, to_record  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", required=True)
    args = ap.parse_args()

    recs = {}
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            new = to_record(problem_from_dict(r["problem"]))   # 最新の採点用データを作り直す
            new["question"] = r["question"]                     # 問題文は、生徒AIが実際に見たものを残す
            new["question_version"] = r.get("question_version", 1)
            for k in ("profile", "screening"):
                if k in r:
                    new[k] = r[k]
            recs[r["pid"]] = new
    data_out = os.path.splitext(args.data)[0] + "_regraded.jsonl"
    with open(data_out, "w", encoding="utf-8") as f:
        for r in recs.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    out = os.path.splitext(args.results)[0] + "_regraded.jsonl"
    n = 0
    with open(args.results, encoding="utf-8") as fin, open(out, "w", encoding="utf-8") as fout:
        for line in fin:
            row = json.loads(line)
            if row.get("error") is None:
                parsed = parse_answer(row.get("content", ""))
                row["parsed"] = parsed
                row.update(grade(recs[row["pid"]], parsed, row.get("content", "")))
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} 件を付け直しました → {out}（問題: {data_out}）")


if __name__ == "__main__":
    main()
