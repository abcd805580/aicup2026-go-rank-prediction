# 既有研究調查：從棋譜估計棋力 / 辨識玩家

調查日期 2026-09-18。所有數字都標明出處；無法從公開來源核實的地方都明確標為「未核實」。

---

## 0. 三句話總結

1. **競賽二（棋力）有現成的 SOTA 路線圖**：「多個棋力等級的模仿模型對實際落子的機率」是目前最強的特徵族，20 局可達 91.7%（11 類）。
2. **競賽一（玩家辨識）在圍棋上是研究空缺**，但西洋棋的對應問題已被解到很高水準，方法可以直接移植：metric learning + 每位玩家 centroid。
3. **KataGo 的「每手失點」被過度高估**。最新的 ablation 顯示，在有了 policy likelihood 之後，失點特徵的邊際貢獻是零甚至負的。

---

## 1. 官方基準線（我們要打敗的目標）

官方今年釋出了完整的 baseline，這是最重要的參考點：

| 子題 | 官方 baseline public 分數 | 架構 |
|---|---|---|
| 競賽二 棋力 | **0.4631** | 輸入 (500, 19, 19)，20 個 residual block × 256ch，10 類分類 |
| 競賽一 玩家 | **0.2845** | 輸入 (17, 19, 19)，16 個 residual block × 128ch，Triplet Loss + embedding 比對 |

來源：[AILAB-NDHU/AICup-2026-Tutorial](https://github.com/AILAB-NDHU/AICup-2026-Tutorial)

**棋力 baseline 的設計有明顯弱點**：`history_length=500`，也就是把一局最後 250 個盤面的黑白兩色全部堆進 channel 維度，一局只產生**一個**特徵張量。這代表：

* 特徵約 1.7GB，訓練需要 ≥9GB VRAM，卻只有 100 萬個樣本（一局一個）。
* 500 個 channel 的第一層 conv 參數量巨大，但大部分 channel 高度冗餘（相鄰盤面只差一顆子）。
* **沒有用到 `color` 欄位做玩家視角區分**（官方自己註明 rank 模型是顏色對稱的），等於把對手的棋力當噪音一起餵進去。

我們的做法（逐手取樣 + 「這一手」平面 + 只取目標玩家的手）在樣本數上多兩個數量級，且用到了 `color`。這是第一個結構性優勢。

---

## 2. 競賽二：棋力估計的文獻演進

### 2.1 手工特徵時代（別走這條路）

**Moudřík, Baudiš, Neruda — Evaluating Go Game Records for Prediction of Player Attributes**（IEEE CIG 2015, arXiv:1512.08969）。GoStyle 專案的基礎論文。

特徵約 1633 維：local pattern counts（1000 維，Pachi 抽的棋形頻率直方圖）、sente/gote 序列、邊距直方圖、提子統計、勝負統計。資料：KGS >100,000 局、26 個段位、3,120 個玩家樣本。方法 bagged NN。

結果（RMSE，單位是段位級距）：mean baseline 7.503 → 只用 pattern 特徵 2.788 → 全部特徵 **2.659**。

**最重要的結論：pattern counts 幾乎貢獻了全部預測力**（2.788 → 2.659，其餘五族特徵合計只再改善 5%）。換句話說，花時間手工設計「提子數」「先手後手」這類特徵，投報率極低。

後續 **Moudřík & Neruda（TPNC 2016）** 改用 deep CNN，188,700 局、3 類分類：單盤面 **71.5%**、聚合一局 **77.9%**。這是這條線的最佳成績。

**但 2025 年的重現結果很殘酷**：Chen et al. 在 11 類 Fox 圍棋任務上重現這個方法，**看 100 局仍只有 49%**（注意是不同資料集與類別定義，不可與 77.9% 直接比較）。

### 2.2 Bradley-Terry 序數損失（有公開程式碼，可直接用）

**Chen, Shih, Wu — Strength Estimation and Human-Like Strength Adjustment in Games**（**ICLR 2025**, arXiv:2502.17109）。中研院資訊所。

架構：AlphaZero 式網路，20 residual blocks × 256 channels，三頭輸出 policy / value / **strength score β**，強度 `λ = e^β`。

損失是 **generalized Bradley-Terry 的 listwise 展開**（Plackett-Luce 形式），對 n 個段位強制嚴格序關係：

```
L = −log ∏_{i=1}^{n−1}  e^{β̄_i} / Σ_{j=i}^{n} e^{β̄_j}
```

跨手數聚合用**幾何平均**（等於對 β 取算術平均）。另有一個技巧：加入人造的「最弱段位」`r_∞`（用隨機擾動人類盤面產生），讓網路對超出分布的爛手也能給合理低分。

資料：**FoxWeiqi（騰訊野狐）495,000 局、11 個段位**——和我們的競賽資料來源與規模都非常接近。

結果（圍棋）：**15 局 >80%、100 局 97.5%**。

✅ 公開程式碼與預訓練權重：[kjljixx/strength-estimator](https://github.com/kjljixx/strength-estimator)、[專案頁](https://rlg.iis.sinica.edu.tw/papers/strength-estimator/)

**對我們的意義**：這個 listwise BT 損失比我們現在用的「softmax + ±1 軟標籤」更貼合序數結構，是明確的升級路徑。而且有預訓練權重可以當 backbone 初始化。

### 2.3 目前的 SOTA：多棋力 policy 的 likelihood

**Kuboki, Ogawa, Hsueh, Yen, Ikeda — Policies of Multiple Skill Levels for Better Strength Estimation in Games**（**AIIDE 2025**, arXiv:2505.00279）。JAIST + 東華大學（東華就是辦這個競賽的 AILAB-NDHU）。

做法不是單一 rank-conditioned 網路，而是訓練 **10 個各棋力的模仿模型**，然後把「觀測到的那一手在各棋力模型下的機率」當特徵，餵給 **LightGBM** meta-model。三類特徵：(a) strength score（用 Chen et al. 的輸出）、(b) **各棋力 policy 對實際落子的機率**、(c) KataGo scoreLead 導出的 loss。

資料：Fox 圍棋 55,000 局、11 個段位群組。

結果（段位分類準確率）：

| 觀測局數 | 本方法 | Chen et al. |
|---|---|---|
| 1 | **37.5%** | 33.7% |
| 5 | **64.8%** | 56.3% |
| 10 | **79.6%** | 71.4% |
| 15 | **87.5%** | 78.2% |
| 20 | **91.7%** | 83.8% |

**Ablation（這是整份調查裡最有價值的一張表）**：

| 局數 | 全部特徵 | −Strength | −**Priors** | −**Loss** |
|---|---|---|---|---|
| 1 | 37.5% | 34.4% | **32.3%** | **37.9%** |
| 10 | 79.6% | 73.5% | **73.0%** | **79.8%** |
| 20 | 91.7% | 87.7% | **86.4%** | **91.9%** |

兩個結論，都很反直覺：

* **多棋力 policy priors 是最重要的特徵族**，移除掉 20 局時掉 5.3 個百分點。
* **KataGo point loss 的貢獻是零甚至負的**（移除後 91.7% → 91.9%）。

作者解釋失點沒用的原因：**失點沿對局呈「山形」分布**——開局穩定、中盤變異極大、收官又穩定，對整盤取平均會低估打到收官的棋局。他們必須引入截斷閾值才能勉強讓它有用。

❌ 未見公開程式碼，但它依賴的 Maia、KataGo、Chen et al. 的 estimator 都是公開的。

**我們的競賽每題正好是 5~20 局**，這篇的數字幾乎是為這個競賽量身訂做的參考尺標。

### 2.4 現成可用的多棋力模型：KataGo HumanSL

**KataGo v1.15.0（2024）** 釋出了 `b18c384nbt-humanv0.bin.gz`，透過 `humanSLProfile` 指定要模仿的段位：`rank_20k` … `rank_9d`（現代定石風格）、`preaz_20k` … `preaz_9d`（AlphaGo 前風格）、`proyear_1800`…`proyear_2023`，還支援非對稱對局 `rank_{BR}_{WR}`。

**這是 §2.3 那條 SOTA 路線最關鍵的零件，而且我們不需要自己訓練 10 個模仿模型。** 直接對每一手查詢 10~20 個段位 profile 的 policy 機率，就得到最強的特徵族。

⚠️ 但官方 release notes 沒有公布訓練資料、局數、rank 編碼方式，也沒有任何 per-rank move-prediction accuracy 數字，更沒有內建的「反推段位」功能。
✅ [KataGo v1.15.0 release](https://github.com/lightvector/KataGo/releases/tag/v1.15.0)

### 2.5 失點特徵的正反證據

**支持**：Egri-Nagy & Törmänen（CANDAR 2020, arXiv:2009.01606）用 KataGo score mean 差算每手失點，發現真人對局約 **−0.65 至 −1.0 目/手**，疑似開引擎作弊的對局約 **−0.16 至 −0.25 目/手**。但這篇**沒有**做段位回歸，也沒給 rank 與失點的相關係數。

**支持**：Neubauer（TU Wien 碩論 2024）是唯一把 KataGo 衍生特徵做成完整棋力估計系統的公開長篇。OGS 約 25,000 局、20k 到 9d。觀察「dan 級玩家約 25% 的手失點 < 1 目」。指標是勝負預測的 mean log-likelihood：full model −0.58（與 Glicko-2 相當），但在**每人只有 ≤4 局的冷啟動情境**下 full model −0.55 明顯優於 Glicko-2 的 −0.64。

**反對**：§2.3 的 ablation（見上）。

**綜合判讀**：失點在「只有極少對局、且沒有更好的特徵」時有價值；一旦有了多棋力 policy likelihood，它就是冗餘的。**在我們的競賽裡，算 KataGo 失點的算力應該花在 policy likelihood 上。**

---

## 3. 競賽一：玩家辨識的文獻

### 3.1 圍棋沒有先例

四種語言（英、繁中、簡中、日）檢索 + 掃過核心論文的 34 篇引用文獻後的結論：**目前沒有任何論文做「圍棋個人棋手身分辨識」**。最接近的是東華大學顏士淨實驗室的**棋風三分類**（鬥爭型 / 均衡型 / 實地型）：

* **Shirsat & Yen — Identifying fighting, balanced, and territorial go player styles with deep learning**（*Entertainment Computing* 2026）：70,000 局增強到 483,712 樣本，CNN + residual + attention，測試 **82.6%**。
* **Huang, Lee, Tu, Yen — Player Models of Go Historical Master Figures**（TAAI 2024）：transfer learning 模仿名家，棋風辨識 **83.2%**，特徵用 3×3 到 7×7 的局部區域。

這兩篇都是**分類棋風類別**，不是辨識個人。

### 3.2 西洋棋的對應問題已被解決（方法直接可移植）

**McIlroy-Young, Wang, Sen, Kleinberg, Anderson — Detecting Individual Decision-Making Style: Exploring Behavioral Stylometry in Chess**（**NeurIPS 2021**）。這是競賽一最貼近的參考。

任務設定幾乎一模一樣：候選集每人 100 局 reference，query set 是目標玩家的另外 100 局，把 query 壓成向量後與所有候選人的 centroid 比相似度。

架構（兩層式）：

```
盤面 (34ch 8x8) → ResNet move encoder (6 residual blocks, 64ch, 含 SE) → 320-d
   ↓ 一局的 move vector 序列
改造的 ViT (12 blocks, 8 heads) → average → MLP → 512-d game embedding
   ↓ mean（centroid）
player embedding
```

損失是語者辨識的 **GE2E（Generalized End-to-End）**，屬 prototypical / InfoNCE 家族，**不是** triplet、**不是**普通分類頭。Batch 結構是 **40 位玩家 × 每人 20 局** 的 episodic batch。

結果（P@1）：

| 設定 | 模型 | 「只看開局」的 baseline |
|---|---|---|
| 2,844 人候選、跳過前 15 步 | **86.0%** | 24.4% |
| 2,844 人候選、看整局 | 98.2% | **92.9%** |
| 400 人候選、跳過前 15 步 | **95.3%** | 55.2% |
| 41,184 人候選、跳過前 15 步 | 54% | 8.5% |

**我們的競賽是 400 位候選、Top-5 指數衰減**，比上表的 P@1 設定寬容得多。這是個好消息：400 人池 95.3% 的 P@1 是在西洋棋、跳過開局的條件下拿到的。

隨 query 局數的 scaling：論文說效能「在約 50 局開始飽和」，「即使只給 10 局仍相當不錯」。⚠️ 具體點位數值論文只給圖不給表，未核實。

✅ 部分公開：[CSSLab/behavioral-stylometry](https://github.com/CSSLab/behavioral-stylometry)（因倫理考量，完整權重需向作者索取）

### 3.3 「訓 N 個個人化模型」是條死路

**Maia-Individual（KDD 2022）** 對每位玩家 fine-tune 一個模型，然後用「哪個模型預測最準」來辨識。同樣 400 人池、同樣跳過前 15 步：**55.2%**，而 §3.2 的 embedding 方法是 **95.3%**。

而且個人化模型需要 **每人 ≥5,000 局**才有效，1,000 局完全無效；計算量隨候選人數線性爆炸（作者明言這是它只能做 400 人池的原因）。

**結論：直接學 embedding + metric learning，不要走個人化模型路線。**

### 3.4 資料效率的最新突破

**Maia4All（TMLR 2025, arXiv:2507.21488）**：兩階段（先在高產量玩家上 enrich，再用 Prototype Matching Network 對未見玩家做 prototype-informed 初始化）。資料效率提升約 250×：**只需 20 局**即可達到前作需 5,000 局的效果。Stylometry：**800 個盤面（約 20 局）可從 1,100 位候選人中以 89% 準確率辨識**。⚠️ 未見公開程式碼。

**這對我們很關鍵**：我們每題只有 5~20 局。Maia4All 證明這個量級是可行的，但需要 prototype-based 的做法，不能照抄「每人 100 局」的協定。所幸我們的**候選庫每人有 100 局**，prototype 可以建得很穩——不確定性全在 query 側。

### 3.5 Metric learning 該用哪個損失

**Chung et al. — In defence of metric learning for speaker recognition**（Interspeech 2020, arXiv:2003.11982）在固定架構下掃了所有損失，是最乾淨的單一對照：

| Loss | EER（越低越好） |
|---|---|
| Softmax（純分類） | 5.82% |
| AM-Softmax (CosFace) | 2.40% |
| AAM-Softmax (ArcFace) | 2.36% |
| Triplet（含 hard negative mining） | 2.53% |
| GE2E | 2.52% |
| Prototypical | 2.34% |
| **Angular Prototypical** | **2.21%** |

結論：

1. **純分類 softmax 明顯最差**，而且無法處理未見過的候選人。
2. **ArcFace / AM-Softmax 與 metric learning 幾乎打平**——「分類法必然更強」是錯的。
3. **Angular Prototypical 最佳**，它幾乎就是 GE2E 的簡化版，也正是 §3.2 採用的東西。
4. 對「辨識一組行為」這類任務，prototypical / GE2E 家族最自然，因為**訓練時的 episode 結構（P 玩家 × K 局，centroid 當 prototype）與推論協定完全一致**。ArcFace 沒有這個對齊性質。

**官方 baseline 用的是 triplet loss（0.2845）。換成 angular prototypical 是有文獻支持的第一步改進。**

### 3.6 「一組棋局」該怎麼聚合成一個向量

文獻在這裡有分歧，而且**沒有人針對這個任務做過乾淨的 ablation**——這是我們可以自己補的實驗：

| 工作 | 局內聚合 | 跨局（set 層級）聚合 |
|---|---|---|
| Chess Stylometry (NeurIPS 2021) | Transformer over moves | **mean centroid** |
| LUAR (EMNLP 2021) | attention-weighted average | **self-attention + max-pool** |
| 語者驗證主流 | Attentive Statistics Pooling | mean over utterances |
| CS2 same-player verification | Transformer over windows | **LLR 式證據累加** |

可搬用的兩個 trick：

* **Attentive Statistics Pooling**（Interspeech 2018, arXiv:1803.10963）：pooling 時同時輸出**加權平均與加權標準差**。相對 EER 改善 7.5~8.1%。一組棋局的「變異性」本身就是風格資訊（穩定型 vs 波動型）。
* **LLR 式證據累加**（CS2 那篇）：把每局的相似度當獨立證據做對數似然比累加，比 embedding 平均更有原則。該論文的多場聚合效益：K=1 AUC 0.923 → K=10 **0.982**。

### 3.7 必須處理的混淆因子

| 混淆因子 | 證據與處理 |
|---|---|
| **開局記憶（最嚴重）** | NeurIPS 2021 的「只看前 5 步」baseline 在看整局的設定下就有 **P@1 = 92.9%**！也就是 98.2% 幾乎全可由開局解釋。Maia-Individual 的數字更直接：100 局看全部走法 98% → ply≥10 降到 95% → **ply≥30 崩到 55%**。圍棋的定石/布局完全等價。<br>**我們的處境剛好相反**：競賽允許用開局訊號，所以這其實是**免費分數**——但務必同時跑一個「只用前 30 手」的 baseline，否則你無法知道模型到底學到了什麼。 |
| **棋力是身分的混淆因子** | NeurIPS 2021 把候選池限制在 rating 1900±100 → P@1 仍有 **92.6%**，證明模型不只是在辨識棋力。<br>反向警告：Carlson（2026 preprint, arXiv:2606.25176）把棋力訊號徹底解耦後（linear probe R²=0.06），500 人池的辨識率崩到 **1.4%**。**棋力雖是混淆因子，但也承載真實個人資訊，過度解耦會傷害主任務。**⚠️ 單作者未審稿 preprint，數字視為 preliminary。 |
| **時限 / 年代漂移** | 處理最薄弱的一塊。Maia 明確排除 Bullet；CS2 那篇顯示**時間間隔越大效能越差**（行為漂移）。我們的資料已匿名化且沒有時間戳，這一項大致不用管。 |

---

## 4. 2023 年同系列競賽的實戰經驗

2023 的題目不同（棋力**模仿**下一手 + 棋風三分類），但資料來源與工程細節可借：

| Repo | 分數 | 做法 |
|---|---|---|
| [wen1900/AICUP-2023-Fall-Go](https://github.com/wen1900/AICUP-2023-Fall-Go) | **Public 0.6467 / Private 0.6446** | 19×19×7 輸入（黑/白/空/最後 4 手），雙路起始 conv + **6 個 residual block 256ch**，batch 1024，**只訓 3 epochs**，無資料增強 |
| [Ennis0620/2023_AICUP_GO_code](https://github.com/Ennis0620/2023_AICUP_GO_code) | 未公布 | Inception-v4 變體；棋風子題的創意是**多種 crop size（5~19）**；唯一做了 **ensemble + TTA + k-fold** |
| [richard880502/AICUP2023-GO](https://github.com/richard880502/AICUP2023-GO) | Public 0.4861（30/88） | 唯一有**氣數特徵**（4/3/2/1 氣各一個 plane）的公開 repo |

值得注意的事實：

* **2023 沒有任何公開 repo 使用 KataGo / Leela 的衍生特徵。** 今年的官方 baseline 也沒有。
* **8 種盤面對稱的資料增強幾乎沒人用**（wen1900 明確「無增強」）。⚠️ 但對競賽一要小心：對稱會破壞「玩家偏好某個角起手」這類辨識訊號，先做消融再決定。
* 官方 2023 baseline 的棋風子題 **train 88% / val 43%**，嚴重過擬合——盤面類小樣本任務極易過擬合。

---

## 5. 對我們兩個子題的具體建議

### 競賽二（現在全力做）

1. **先把現有 baseline 衝過官方的 0.4631。** 我們的結構性優勢是逐手取樣（樣本數多兩個數量級）+「這一手」平面 +用到 `color` 只取目標玩家的手。
2. **接著換損失函數**：把 softmax + ±1 軟標籤換成 Chen et al. 的 listwise Bradley-Terry + 幾何平均聚合。有公開程式碼與預訓練權重。
3. **最大的單一升級是 KataGo HumanSL 的多段位 policy likelihood**（§2.4）。對每一手查 10~20 個段位 profile 的機率，當特徵餵給模型。文獻證明這是最強特徵族（移除掉掉 5.3pp）。算力成本高，但只需對取樣的手做，不必全盤。
4. **不要算 KataGo 失點**（§2.5）。同樣的算力花在 policy likelihood 上回報高得多。
5. **不要做手工特徵**（提子數、先手後手、邊距直方圖）。§2.1 證明 pattern counts 之外的特徵只值 5%。
6. **期望值校準**：11 類、Fox 資料的文獻數字是 5 局 ≈ 65%、10 局 ≈ 80%、20 局 ≈ 92%。我們是 10 類、5~20 局，且有 ±1 級的 0.368 部分分，所以分數應該比這些準確率更高。**官方 baseline 0.4631 是很低的標準。**

### 競賽一（10 月中再開始）

1. **架構照抄 NeurIPS 2021 的兩層式**：盤面 ResNet（可用競賽二訓好的 trunk 初始化）→ transformer over moves → game embedding → set 聚合。
2. **損失用 Angular Prototypical**（§3.5），episodic batch P×K。不要用官方 baseline 的 triplet，也不要用分類頭。
3. **利用候選庫每人 100 局建穩定 prototype**；不確定性全在 query 側（5~20 局）。
4. **set 聚合**：mean centroid 當 baseline，另外試 attentive statistics pooling（mean+std）與 LLR 式證據累加。**這是文獻空白，也是最可能拿到差異化分數的地方。**
5. **用競賽二的棋力預測器當候選過濾器**：先估 query 的段位，把候選庫砍到相鄰 2~3 個等級，400 人池瞬間變 40~120 人池。§3.2 的表顯示候選池大小對 P@1 影響巨大（400 人 95.3% vs 2,844 人 86.0%）。
6. **一定要跑「只用前 30 手」的對照組**，否則無法知道模型是在辨識風格還是在背開局（§3.7）。

---

## 主要來源

* [AILAB-NDHU/AICup-2026-Tutorial](https://github.com/AILAB-NDHU/AICup-2026-Tutorial) — 官方 2026 baseline
* [AILAB-NDHU/aicup2026-go-dataset](https://github.com/AILAB-NDHU/aicup2026-go-dataset) — 官方訓練資料集與欄位說明
* [Chen, Shih, Wu — Strength Estimation and Human-Like Strength Adjustment in Games (ICLR 2025)](https://arxiv.org/abs/2502.17109) ｜ [程式碼](https://github.com/kjljixx/strength-estimator)
* [Kuboki et al. — Policies of Multiple Skill Levels for Better Strength Estimation (AIIDE 2025)](https://arxiv.org/abs/2505.00279)
* [McIlroy-Young et al. — Behavioral Stylometry in Chess (NeurIPS 2021)](https://proceedings.neurips.cc/paper/2021/hash/ccf8111910291ba472b385e9c5f59099-Abstract.html) ｜ [程式碼](https://github.com/CSSLab/behavioral-stylometry)
* [McIlroy-Young et al. — Learning Models of Individual Behavior in Chess (KDD 2022)](https://dl.acm.org/doi/10.1145/3534678.3539367)
* [Tang et al. — Maia4All: Learning to Imitate with Less (TMLR 2025)](https://arxiv.org/html/2507.21488v1)
* [Moudřík et al. — Evaluating Go Game Records for Prediction of Player Attributes (CIG 2015)](https://arxiv.org/abs/1512.08969)
* [Moudřík & Neruda — Determining Player Skill in the Game of Go with Deep Neural Networks (TPNC 2016)](https://link.springer.com/chapter/10.1007/978-3-319-49001-4_15)
* [Chung et al. — In defence of metric learning for speaker recognition (Interspeech 2020)](https://arxiv.org/pdf/2003.11982)
* [Okabe et al. — Attentive Statistics Pooling (Interspeech 2018)](https://arxiv.org/abs/1803.10963)
* [Egri-Nagy & Törmänen — Derived metrics for the game of Go (CANDAR 2020)](https://arxiv.org/abs/2009.01606)
* [Neubauer — Strength Estimation in the Game of Go (TU Wien, 2024)](https://www.ac.tuwien.ac.at/files/pub/neubauer_24.pdf)
* [KataGo v1.15.0 — HumanSL 人類風格模型](https://github.com/lightvector/KataGo/releases/tag/v1.15.0)
* [wen1900/AICUP-2023-Fall-Go](https://github.com/wen1900/AICUP-2023-Fall-Go) ｜ [Ennis0620/2023_AICUP_GO_code](https://github.com/Ennis0620/2023_AICUP_GO_code) ｜ [richard880502/AICUP2023-GO](https://github.com/richard880502/AICUP2023-GO)
