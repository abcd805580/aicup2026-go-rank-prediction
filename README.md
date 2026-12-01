# AI CUP 2026 圍棋棋力預測（競賽二）— TEAM_10975

AI CUP 2026 秋季賽「圍棋棋力與風格預測競賽—競賽二：從圍棋棋譜預測玩家棋力等級」的完整程式碼：資料處理、模型訓練、特徵、合併與預測。

| 項目 | 結果 |
| --- | --- |
| Private Leaderboard | 0.7412578（第 20／175 名） |
| Public Leaderboard | 0.7412578（第 44／175 名） |
| 本機合併 5 折交叉驗證 | 0.7388 |
| 最終答案的 md5 | `212da51aad663656b888c2b3cd6bcf23` |

## 方法摘要

三層：**每一手 → 每一盤 → 每一題**。

1. **每一手**：以 KataGo 公開的人類棋風網路 b18c384nbt-humanv0 為主幹，加上「10 個等級各一張落點機率圖」的頭（等級修正從 0 開始）與看盤面的等級分類頭，用官方訓練棋譜微調。共四個主幹 k02、k03、k04、k06。
2. **每一盤**：目標玩家與對手的每一手都算 lp（等級分類的 log 機率）、likc（各等級落子圖對實際那一手的 log 機率，減掉 10 級平均）、top1、ent；likc 用學出來的每一手權重平均（`src/move_weight.py`），其餘取全盤平均，再以題目層級學的通道權重合成每盤的目標證據 T 與對手證據 O，四個主幹平均。
3. **每一題**：對局配對階層模型（`src/meta_matchmaking.py`）——對手的等級是隱變數、由配對核連到目標玩家（線上對弈配對棋力相近的人，對手是一把「尺」）；目標玩家自己的落子帶整個人共用的偏移；對手證據有 ε 的機率沒有資訊（重尾）。最後加等級平移，用期望得分最高的等級作答（猜中 1 分、差一級 1/e 分）。

合併層的所有參數只用訓練時保留、主幹沒看過的玩家（保留＋驗證共 985 位）來學。

## 檔案結構

```
src/                 所有程式（python -m src.<模組> 執行）
tests/               各模組的測試（python3 tests/test_<名稱>.py）
notebooks/           Colab notebook（AICUP2026_Go_Rank_Colab.ipynb）與產生它的 build_colab_notebook.py
docs/DEVLOG.md       開發紀錄：每一版改了什麼、每個實驗的結果
docs/research_archive.zip  研究腳本與紀錄（KataGo 主幹核對、合併層實驗 labNN.py／.out 等），解壓後是 docs/ 底下的各個資料夾
docs/report/         報告用的數字、圖與報告產生程式（report_numbers.py、make_figs.py、make_fig1.py、build_report.py、figs/；
                     聯絡資料不放在 repo，build_report.py 從本機的 contact.json 讀）
THIRD_PARTY_NOTICES.md  外部程式與模型的授權
```

## 環境與安裝

* Python 3.10 以上（實際執行：Google Colab 的 Python 3.12；本機核對：Linux、只有 CPU）。
* GPU：主幹訓練與每一手特徵用 NVIDIA A100（40 GB 或 80 GB）；合併層與預測只用 CPU。
* 套件：`pip install -r requirements.txt`（numpy ≥ 1.24、numba ≥ 0.58、torch ≥ 2.1、scikit-learn ≥ 1.2）。
* KataGo：`python -m src.kata_setup --cache <下載資料夾> --dir <放 KataGo 程式的資料夾>` 會下載 KataGo v1.15.3 的 python 模型定義與 b18c384nbt-humanv0.ckpt（核對大小 323,752,318 bytes 與 SHA-256 `84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27`）。之後設環境變數 `KATAGO_PY=<KataGo>/python`。

## 資料

官方訓練集 `aicup2026_go_training_v1.1.tar.xz`（[AILAB-NDHU/aicup2026-go-dataset](https://github.com/AILAB-NDHU/aicup2026-go-dataset)，SHA-256 `e0880a3e8723f776e931ecce7fbc09eace9a0dd42b18a1d8ebac4a1628d2395e`）與官方兩份測試題 `rank_prediction_test_public.csv`、`rank_prediction_test_private.csv`。資料不放在這個 repo。

```
python -m src.sgf_to_packed --input <解壓後的 training 資料夾> --out data/train --require-handicap-info
python -m src.sgf_to_packed --input rank_prediction_test_public.csv  --out data/test_public
python -m src.sgf_to_packed --input rank_prediction_test_private.csv --out data/test_private
```

## 訓練好的權重（不必重新訓練）

[Release v1.0](https://github.com/abcd805580/aicup2026-go-rank-prediction/releases/tag/v1.0) 附四個主幹的權重：最終答案用的就是這四個 `last.pt` 的模型參數與訓練設定（float32，和訓練存檔逐位元相同；拿掉了最佳化器狀態與 Colab 上的路徑）。

| 檔名 | 主幹 | 訓練步數 | 大小（bytes） | SHA-256 |
| --- | --- | --- | --- | --- |
| `k02.pt` | k02_kata_b18_ft_ho80 | 60,000 | 118,009,119 | `8a58d89b5fe94c641b184063d75f0932c5d748bdcb10ef784fc5647678ab9169` |
| `k03.pt` | k03_kata_b18_ft2_ho80 | 80,000 | 118,009,119 | `9f04d08bd17d4b2e09486baf0bb738985819f0bd69fde04244c210ddb268f4f8` |
| `k04.pt` | k04_kata_b18_ft_s2_ho80 | 80,000 | 118,009,119 | `ee0329f49f5c6f75aef1476936170cb97e7614591f96c94dcec1171794304a1e` |
| `k06.pt` | k06_kata_b18_both_ho80 | 26,700 | 118,009,119 | `e9b96d99b7a7c1873b89a11dbe7c30d9923be6d1e764fd3cd8bfefda73bb39b9` |

下載後放成 `ckpt/k02/last.pt`、`ckpt/k03/last.pt`、`ckpt/k04/last.pt`、`ckpt/k06/last.pt`，就可以跳過下面的「1. 主幹」，直接從「2. 每一手特徵」開始。
載入時仍需要 KataGo 的 python 模型定義（`python -m src.kata_setup` 後設 `KATAGO_PY`）；主幹的網路結構已存在檔裡，不需要 b18c384nbt-humanv0.ckpt。
這些權重由 KataGo 網路 b18c384nbt-humanv0 微調而來，依 KataGo Neural Network License 散布，授權聲明見 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 重現最終答案

最簡單的方式是在 Colab 開 `notebooks/AICUP2026_Go_Rank_Colab.ipynb`，依序執行第 0、1、3、4、8（打包測試題）、22.1～22.4、22.8～22.10、23.3、24.1、27.1、27.2 節（notebook 會從 Google Drive 安裝程式碼 zip；從 GitHub 執行時把 `src/` 所在的資料夾當成程式碼目錄即可）。對應的命令列如下（`$K` 是 KataGo 的 .ckpt，`$M` 是特徵輸出資料夾）：

**1. 主幹（GPU）**：驗證玩家由 `--seed 0`（預設）決定，保留玩家由 `--holdout-seed 1001`（預設）決定，四個主幹相同。

```
# k01：主幹凍結，只練新的頭
python -m src.train_rank --data data/train --ckpt ckpt/k01 --model kata --kata-ckpt $K --kata-unfreeze 0 \
  --steps 3000 --warmup 300 --batch-games 96 --k 8 --lr 1e-3 --soft-alpha 0.3 --loss-level game --augment d4 \
  --holdout-per-rank 80 --holdout-games-per-player 25
# k02：整個主幹一起練（80 GB A100）
python -m src.train_rank --data data/train --ckpt ckpt/k02 --init-from ckpt/k01/last.pt --model kata \
  --kata-unfreeze -1 --kata-lr-mult 0.2 --steps 60000 --warmup 2000 --batch-games 64 --k 8 --lr 5e-4 \
  --soft-alpha 0.3 --loss-level game --augment d4 --holdout-per-rank 80 --holdout-games-per-player 25
# k03：接著 k02 再練一輪
python -m src.train_rank ... --ckpt ckpt/k03 --init-from ckpt/k02/last.pt --steps 80000 --warmup 700 \
  --batch-games 48 --lr 2.5e-4 --init-seed 1   # 其餘同 k02
# k04：從 k01 重練、換資料順序
python -m src.train_rank ... --ckpt ckpt/k04 --init-from ckpt/k01/last.pt --steps 80000 --warmup 2700 \
  --batch-games 48 --lr 5e-4 --init-seed 2      # 其餘同 k02
# k06：接著 k02，雙方的手都練
python -m src.train_rank ... --ckpt ckpt/k06 --init-from ckpt/k02/last.pt --train-side both --steps 26700 \
  --warmup 700 --batch-games 48 --lr 2e-4 --init-seed 6   # 其餘同 k02
```

**2. 每一手特徵（GPU，每個主幹各一次）**

```
python -m src.move_features --data data/train --ckpt ckpt/k02/last.pt --out $M/k02 --split holdout --syms 4
python -m src.move_features --data data/train --ckpt ckpt/k02/last.pt --out $M/k02 --split val --syms 4
python -m src.move_features --data data/test_public  --ckpt ckpt/k02/last.pt --out $M/k02 --split all --tag test_public  --syms 4
python -m src.move_features --data data/test_private --ckpt ckpt/k02/last.pt --out $M/k02 --split all --tag test_private --syms 4
```

**3. 合併層與答案（只用 CPU）**

```
python -m src.meta_tied --fit $M/k02/feats_holdout__<模型>.npz --eval $M/k02/feats_val__<模型>.npz --out $M/k02   # 四個主幹各一次
EV="--evidence <holdout 特徵> <meta_tied_choice.json> <val 特徵> <public 特徵> <private 特徵>"   # k02、k03、k04、k06 各一組
python -m src.move_weight $EV --question-seeds 1 11 21
python -m src.meta_pool $EV --likc-learned --question-seeds 1 11 21 --baseline-mm <前一版的 mm_choice.json> \
  --min-gain 0 --out $M/pool_k4_learned --submission submission.csv
python -m src.check_submission_rank --submission submission.csv --tests rank_prediction_test_public.csv \
  rank_prediction_test_private.csv --upload-copy submission_rank.csv
```

合併層（從每一手特徵開始）是確定性的：float64、L-BFGS、CPU，同樣的特徵檔會產生逐位元組相同的答案。主幹訓練有 GPU 的隨機性，重練的主幹不會逐位元組相同。

## 主要模組的輸入與輸出

| 模組 | 輸入 | 輸出 |
| --- | --- | --- |
| `sgf_to_packed` | 官方 CSV（每列一盤 SGF） | `moves.npy`（每一手一個 int16）、`offsets.npy`、`labels.npy`、`target_color.npy`、`set_id.npy`、`hd.npy`、`game_ids.json`、`meta.json` |
| `kata_board` | 一盤的落子 | KataGo 的輸入特徵（22 個盤面平面 + 19 個全域數值），和官方 Python 逐格相同 |
| `kata_model` | 局面特徵 | 每一手 10 個等級的落點機率圖、等級 logits |
| `train_rank` | 打包資料 | `last.pt`、`best.pt`、`log.csv`、`experiments.json` |
| `move_features` | 打包資料 + 主幹 | `moves_<tag>_<side>__<模型>.npz`（每一手原始值）、`feats_<tag>__<模型>.npz`（每盤特徵） |
| `meta_tied` | 保留／驗證玩家的每盤特徵 | `meta_tied_choice.json`（通道與權重） |
| `move_weight` | 四個主幹的每一手原始值 | `likw__<模型>.npz`（學的每一手權重下的 likc） |
| `meta_matchmaking`、`meta_pool` | 四個主幹的證據 | `pool_choice.json`（參數、5 折結果）、submission CSV |
| `rank_metric` | 機率 | 期望得分最高的等級（`bayes_decision`） |
| `check_submission_rank` | submission CSV + 官方測試檔 | 逐條格式檢查，通過才寫出上傳用的檔 |

## 測試

```
for t in tests/test_*.py; do python3 $t; done
```

需要 KataGo 的部分要先設 `KATAGO_PY`，沒有設定時會略過。v2026-11-23d 的全套測試 24 組都通過。

## 外部資源

* KataGo 程式（MIT）：<https://github.com/lightvector/KataGo>。`src/kata_board.py` 以 Numba 改寫其 `python/features.py`、`board.py` 的輸入特徵段落。
* 網路權重 b18c384nbt-humanv0（KataGo v1.15.0 釋出，KataGo Neural Network License）：<https://github.com/lightvector/KataGo/releases/tag/v1.15.0>、<https://katagotraining.org/network_license/>。

授權全文見 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。沒有使用官方資料以外的棋譜或標籤。

## 生成式 AI 使用揭露

開發過程使用 Anthropic 的 Claude 作為程式與研究助理：撰寫與測試程式、在 Colab 上操作執行、分析實驗結果、整理文件與起草報告。研究方向、是否換版、何時上傳由隊員決定；所有分數都來自程式的實際輸出，每次發版前都跑過全套測試。
