# quantized-judge-j

**小さく量子化したローカルLLMを「採点係」にして、AIが自分で賢くなるループを回すと、良くなるのか、崩れるのか。**
自宅のPC（GPU 12GB）1台で、2026年10月〜12月に確かめた個人の研究です（研究1）。

土台の論文は Rate or Fate? RLVεR: Reinforcement Learning with Verifiable Noisy Rewards（[arXiv:2601.04411](https://arxiv.org/abs/2601.04411)）です。重みを変える強化学習では、採点係の見分ける力 J が 0 を境に、学習が良くなるか崩れるかが分かれる、という論文です。
この研究では、それを **重みを変えない「お手本」のループ** と **本物の小さな量子化モデルの採点係** で確かめました。新しい手法の提案ではなく、自分でテーマを決めて、自分のPCで研究を最後までやってみた記録です。

![研究1の全体の結果](docs/note/img/c_fig1_overview.png)

## 研究の問い

- **J**（Youden の指数）＝ 正しい答えを「正しい」と通す割合 − 間違った答えを「正しい」と通す割合
- 問1（段階A）：量子化した採点係（LLM-as-judge）の J を、生徒AIの本物の答えで、間違いの型ごとに測る。量子化・大きさ・系統で J はどう変わるか
- 問2（段階B）：採点係が「正しい」とした答えをお手本にする自己改善ループ（重みは変えない）は、良くなるのか崩れるのか。それを決めるのは J か、見逃す型の偏りか

題材は、日本の見積書の消費税計算です。正解と、11種類の間違いの型（E1〜E11）の答えを、プログラムで厳密に作れます。

## 結論

1. **採点係の J が 0 より上なら、このお手本のループは崩れなかった。** 臨界の J は 0 ではなく約 −0.34（暫定）。お手本は「あるだけ」で効き（正解率 52.8% → 約81〜86%）、生徒が強くなるとお手本の質が自然に保たれる
2. **本物の小さな量子化採点係（J 0.1〜0.45）は、崩れの境目から遠い。** 自分で自分を採点する Qwen（J≈0.1）でも、5ラウンドでは崩れなかった
3. **崩れを運ぶのは「うつる間違い」。** うつる型（E9：8%の桁ずれ）を見逃すと崩れが進む。うつらない型（E11：1行だけの税率の取り違え）は見逃しても害がない
4. **段階Aの健康診断（型ごとの通過率）だけで、5ラウンドの行き先はおおむね予測できた**
5. **ただし、ループの中で採点係は悪くなっていく。** 本物の採点係では、見分ける力そのもの（AUC）まで下がった（Gemma 0.81 → 0.66〜0.72）
6. 量子化は Q4_K_M まで見分ける力を変えない。Q3 で甘さがずれ、Q2_K（imatrix なし）は採点係として使えない。量子化の段階より、系統（モデルの作り）の違いのほうが大きい

13の採点係の表、予想 P1〜P16 と仮説 H1〜H4 の当たり外れ、研究の限界は [docs/phase_c_summary.md](docs/phase_c_summary.md) にあります。日付ごとの記録は [docs/findings.md](docs/findings.md) です。

## 確かめていないこと（限界）

- 題材は見積書の計算1つ、生徒AIは Qwen3.5-4B Q8_0 の1つ
- ラウンドは5回まで、種は3つ。生徒AIはお手本ありで約80%と強く、弱い生徒は確かめていない
- 重みを変える強化学習（段階D）は、計算資源を考えてやめた
- 本物の採点係でループを回したのは、Q8_0・すぐ判定の2つだけ

## 使ったもの

| 役割 | モデル | 量子化 |
|---|---|---|
| 生徒AI | Qwen3.5-4B | Q8_0 |
| 同じ系統の採点係 | Qwen3.5-4B | BF16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M, Q2_K |
| 大きい採点係 | Qwen3.5-9B | Q8_0, Q4_K_M, Q3_K_M |
| 別の系統の採点係 | Gemma 4 E4B it | Q8_0, Q4_K_M, Q2_K |

- 量子化は自分で作った：llama.cpp b11284 の `llama-quantize`、標準ルール、imatrix なし。ビット数以外の条件をそろえるため、配布済みの量子化モデルは使っていない。ファイルの大きさと SHA256 は [models/MANIFEST.md](models/MANIFEST.md)
- 推論は llama.cpp のサーバー（OpenAI 互換）。PC は GPU 12GB・RAM 64GB・Windows 11
- コードは Python 3.11 の標準ライブラリだけで動く（追加のパッケージは要らない）

## 動かし方

問題のジェネレーターの検算（数分。モデルは要らない）：

```
python tests/test_invoicegen.py
```

実験を回すには、llama.cpp と上のモデルが必要です。手順は段階ごとの設計書にあります。

- 準備（問題と難しさの調整）：[docs/problem_design.md](docs/problem_design.md)、[docs/calibration_guide.md](docs/calibration_guide.md)
- 段階A（採点係の健康診断）：[docs/phase_a_design.md](docs/phase_a_design.md)
- 段階B（自己改善ループ）：[docs/phase_b_design.md](docs/phase_b_design.md)。本体は `scripts/run_loop.ps1`（サーバーの起動・停止・再開つき）と `scripts/run_loop.py`、設定は `configs/*.json`
- 段階C（まとめ）：[docs/phase_c_design.md](docs/phase_c_design.md)

スクリプトの中のモデルの置き場所は、Windows の `%USERPROFILE%\.lmstudio\models\` を前提にしています。`data/` の記録には、実験したときのPCのパスがそのまま残っています。

## フォルダの中身

- `src/invoicegen/` … 見積書の問題ジェネレーター（`generate.py`・`core.py`）、採点（`grade.py`）、採点係に見せる文と判定の読み取り（`judge.py`）、ループの部品（`loop.py`）
- `scripts/` … 実験を回す・集計するスクリプト
  - 準備：`make_pilot.py`、`calibrate_student.py`・`analyze_calibration.py`、`regrade.py`、`make_candidates.py`、`select_sets.py`
  - 段階A：`make_judge_set.py`、`judge_eval.py`、`analyze_judge.py`
  - 段階B：`run_loop.py`・`run_loop.ps1`、`analyze_loop.py`、`make_replica_judge.py`
  - `setup_models.ps1` … モデルのダウンロードと量子化
  - 起動用の .bat は、最後の実験 B2③ の3つ（`loop_9`〜`loop_11`）だけ残してある
- `configs/` … 段階Bの実験ごとの設定（B0・B1・B2a・B2b・B2c）
- `tests/` … ジェネレーターの検算と、動作確認用の偽のサーバー
- `data/` … 問題、生徒AIの答え、採点係の判定、ループの結果（JSON Lines）
  - `main_train.jsonl`・`main_eval.jsonl` … 本番の学習用・評価用（各300問）
  - `calib/` … 難しさの調整、`judge/` … 段階Aの判定、`loop/<実験の名前>/` … 段階Bの結果（回答・○×・お手本・`summary.md`）
  - `archive/` … 作り直す前のファイル
- `docs/` … 設計書、記録（`findings.md`）、まとめ（`phase_c_summary.md`）
  - `note/` … note の連載（第6回〜最終回）の原稿と図。図は `img/make_*.html` をブラウザで描いて作った
  - `report/` … 中間報告の PDF（2026-11-06）

## 記事（note の連載）

- [序章：AIが自分で賢くなるループは「採点係」しだいで崩れるのか](https://note.com/makaji_ai/n/nd21d637798b0)
- [第1回：「ときどき解ける」問題を600問そろえる](https://note.com/makaji_ai/n/n34e676fec3aa)
- [第2回：AIの本物の間違いは、用意した型とずれていた](https://note.com/makaji_ai/n/nc9dffa8153dc)
- [第3回：AIの採点係は、間違いの6〜8割を「正しい」と通した](https://note.com/makaji_ai/n/n4622470dc99d)
- [第4回：量子化で変わったのは「見分ける力」ではなく「甘さ」だった](https://note.com/makaji_ai/n/n5f62faa34107)
- [第5回：どの採点係も見抜けない間違いがあった](https://note.com/makaji_ai/n/nc6f5e8be0dd7)
- [第6回：間違ったお手本だけでも、AIは一度は賢くなった](https://note.com/makaji_ai/n/n665575d1691c)
- [第7回：うつる間違いだけを見逃す採点係は、最初の回を約10ポイント削った](https://note.com/makaji_ai/n/naa16e000bb4d)
- [第8回：本物そっくりの採点係でも、ループは崩れなかった](https://note.com/makaji_ai/n/n7cf53d73caaa)
- [第9回：本物の採点係でも、ループは崩れなかった。でも、見分ける力は落ちていった](https://note.com/makaji_ai/n/n285b30dfe0bb)
- [最終回：研究1のまとめ](https://note.com/makaji_ai/n/n7243fec9e5be)

## ライセンス

- コード（`src/`・`scripts/`・`tests/`・`configs/`）：[MIT License](LICENSE)
- 文章・図・データ（`docs/`・`data/`）：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ja)
- `data/` の答えと判定には、Qwen3.5 と Gemma 4 の出力が入っています。使うときは、それぞれのモデルの利用条件にも従ってください

## English summary

A personal study (Oct–Dec 2026, one PC with a 12 GB GPU) testing whether small quantized LLM judges can sustain a weight-frozen, in-context self-improvement loop, following the J (Youden's index) framing of *Rate or Fate? RLVεR* (arXiv:2601.04411). Task: Japanese invoice consumption-tax arithmetic with 11 programmatically generated error types. Main findings: the loop did not collapse for any judge with J > 0 (critical J ≈ −0.34); collapse is carried by error types that transfer through exemplars; real judges' discrimination (AUC) degrades inside the loop. All documents are in Japanese.
