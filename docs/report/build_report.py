"""產生 AI CUP 報告 Word 檔（照主辦單位的報告說明：A4、標楷體＋Times New Roman、邊界上下 2.54 左 3.17 右 3.0 cm、
題目 20 粗體、內文 12、單行間距；大綱八節不可改）。
  python3 docs/report/build_report.py OUT.docx [GITHUB_URL]"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
FIG = HERE / "figs"
OUT = Path(sys.argv[1])
GITHUB = sys.argv[2] if len(sys.argv) > 2 else "（待填：GitHub 連結）"
WEIGHTS = GITHUB.rstrip("/") + "/releases/tag/v1.0" if GITHUB.startswith("http") else "（待填：權重連結）"
# 個資（姓名、學校系所、電話、Email）不放在程式碼裡：從同資料夾的 contact.json 讀（.gitignore 已排除），沒有就留空白欄位。
import json  # noqa: E402
_CF = Path(__file__).with_name("contact.json")
CONTACT = json.loads(_CF.read_text(encoding="utf-8")) if _CF.exists() else {}
C = lambda k: CONTACT.get(k, "（未填）")  # noqa: E731
CJK, LATIN = "標楷體", "Times New Roman"

# ---------------------------------------------------------------- 內容
# ("p", 文字) 段落；("b", 文字) 項目符號；("n", 文字) 編號；("sub", 文字) 段內小標（粗體段落，不是自訂標題）
# ("fig", 檔名, 圖說, 寬 cm)；("table", [列…], [欄寬 cm…])；("eq", 文字) 置中公式
SECTIONS = []

SECTIONS.append(("壹、環境", 200, 600, [
    ("p", "本隊程式全部以 Python 撰寫。需要 GPU 的部分（主幹微調、每一手特徵）在 Google Colab Pro+ 執行；合併層、交叉驗證與產生答案只用 CPU，"
          "在 Colab 與本機各跑一次，兩邊的答案逐位元組相同。"),
    ("b", "作業系統：Linux（Google Colab 與本機）。"),
    ("b", "硬體：NVIDIA A100-SXM4 GPU（80 GB 與 40 GB 兩種），合併層只用 CPU。"),
    ("b", "語言：Python 3.12。"),
    ("b", "套件：PyTorch 2.x（GPU 訓練，bfloat16 混合精度）、NumPy、Numba（棋盤重播與 KataGo 輸入特徵）、scikit-learn；"
          "以及 KataGo 的 Python 模型定義 v1.15.3（commit cd0ed6c0），只用來載入網路權重。"),
    ("b", "預訓練模型：KataGo（Wu, 2019, 2024）的人類棋風網路 b18c384nbt-humanv0（KataGo v1.15.0 釋出；18 個殘差區塊、384 通道、約 2,690 萬參數），"
          "授權為 KataGo Neural Network License；KataGo 程式本身為 MIT 授權。下載網址見「捌」，檔案大小與 SHA-256 核對值見程式碼的 README。"),
    ("b", "額外資料集：無。只使用主辦單位提供的訓練集 v1.1 與兩份測試題，沒有使用任何外部棋譜或標籤。"),
    ("b", "生成式 AI：開發與撰寫報告過程使用 Anthropic 的 Claude，用途與做法見「捌」。"),
]))

SECTIONS.append(("貳、演算方法與模型架構", 400, 1200, [
    ("p", "方法分成「每一手 → 每一盤 → 每一題」三層（圖 1）。神經網路只負責第一層；後兩層是參數很少的統計模型，"
          "只用訓練時保留、主幹沒看過的玩家來學。"),
    ("fig", "fig1_pipeline.png", "圖 1　系統流程：目標玩家自己的落子與每盤不同的對手兩條證據，在每一題合成等級分布", 14.5),
    ("sub", "一、每一手：KataGo 主幹＋依等級模仿落子"),
    ("b", "主幹：KataGo b18c384nbt-humanv0 的 18 個殘差區塊，輸入為 22 個盤面平面與 19 個全域數值。"),
    ("b", "落子頭：等級 r 的落點分數 = KataGo 原本的人類落子分數 + 等級各自的 1×1 卷積修正（10 個輸出、初始為 0），"
          "只在空點上做 softmax，得到 10 張落點機率圖。"),
    ("b", "等級頭：等級 logits = 看盤面的分類頭（卷積、全域平均池化與落子點特徵，接全連接層）+ 可學係數 ×（各等級落子圖對實際那一手的 log 機率，減掉 10 級平均）。"),
    ("b", "每一手輸出四種量（10 個等級各一個值）：lp（等級頭的 log softmax）、likc（各等級對實際那一手的 log 機率減平均）、"
          "top1（是否為該等級的第一選擇）、ent（該等級落子圖的熵）。"),
    ("sub", "二、每一盤：證據"),
    ("b", "目標玩家與對手的每一手都計算（4 向對稱平均）。每一方、每種量取全盤平均，除以保留玩家上的標準差，得到每盤的證據通道。"),
    ("b", "likc 改用學出來的每一手權重平均：a(x) = c + Σ g_j(x_j)。x 是這一手的 6 個描述值（難度、各等級看法分歧、第一選擇比例、"
          "第幾手、lik 平均、熵的標準差），每個 g_j 是 8 個節點的折線；目標與對手、各主幹分開學。"),
    ("b", "通道權重 w 在題目層級學（題目分數 = n^0.25 × 題內各盤平均 × w）。四個主幹的目標證據 T_g(r) 與對手證據 O_g(r) 取平均。"),
    ("sub", "三、每一題：對局配對階層模型"),
    ("p", "一題（同一位玩家的 n 盤 g）對等級 r 的 log 分數為："),
    ("eq", "log P(r) = Σ_g log[ (1−ε) Σ_o K(o−r; δ_g) · softmax(τ_o·O_g)(o) · 10 + ε ] + log Σ_b p(b) · exp( τ_t Σ_g T_g(r+b) ) + c_r"),
    ("b", "對手的等級 o 是隱變數；K 是寬 σ_m 的高斯配對核，讓先的棋中心挪 δ（級位、段位各一個；目標執黑表示他是較弱的一方）。"),
    ("b", "ε 是「這盤對手的證據沒有資訊」的機率；b ∈ {−3,…,3} 是目標玩家自己落子的共用偏移，先驗寬 σ_b；c_r 為截距。"),
    ("b", "以 985 位保留＋驗證玩家學得：τ_t 0.357、τ_o 0.360、σ_b 1.27 級、σ_m 0.55 級、δ 級位 0.39／段位 0.79、ε 0.30。"),
    ("b", "等級平移：加上 (F·θ)(r − 4.5)，F 為 7 個模型純量（雙方第一選擇命中率、雙方平均 log 機率、雙方熵、雙方估計等級差）的題內平均。"),
    ("b", "決策：取期望得分最高的等級 argmax_k Σ_r P(r)·S(r,k)，S 為猜中 1、差一級 1/e、其餘 0，而不是取機率最大的等級。"),
]))

SECTIONS.append(("參、創新性", 300, 1200, [
    ("sub", "一、修改外部資源（KataGo）的部分"),
    ("b", "只沿用 KataGo 人類棋風網路的主幹與人類落子頭；不使用其價值頭、搜尋或引擎。"),
    ("b", "KataGo 原本用來指定棋力的「對局資訊」輸入（段位、平台、計時）固定為一組中性設定（雙方 2 級、KGS、讀秒；在官方測試題上與實際落子最吻合），"
          "並改成可微調的向量；不使用 KataGo 自己的段位刻度。"),
    ("b", "新增 10 個等級各自的落子修正（初始為 0，一開始 10 張圖都等於 KataGo 原本的人類落子，訓練從「已經會下棋」出發）與看盤面的等級分類頭。"),
    ("b", "以 Numba 重寫 KataGo 的輸入特徵（含征子搜尋），在 66,455 個真實局面上和官方 Python 逐格相同，每局面 0.15 毫秒（官方 6.7 毫秒以上），"
          "訓練時可以即時重播棋譜，不必在磁碟上存特徵。"),
    ("p", "效果：單盤期望得分從「從頭訓練」最好的 0.4113 提高到 0.4416；保留玩家的題目分數 0.7077 → 0.7365（+0.0288 ± 0.0050）。"),
    ("sub", "二、對手是尺：對局配對階層模型"),
    ("p", "相關研究（McIlroy-Young et al., 2020；Kuboki et al., 2025；Chen et al., 2025）以目標玩家自己的落子判斷棋力。但本題每一題是同一位玩家的多盤棋，"
          "個人棋風造成「整個人共用」的偏差，盤數再多也平均不掉。我們發現線上對弈會配對棋力相近的對手，對手的落子反而更能判斷等級："
          "只看對手 0.704、只看自己 0.601（k02、保留玩家），而且每盤對手不同、誤差互相抵消。據此設計對局配對階層模型：對手等級為隱變數、"
          "配對核含讓先方向、對手證據可能失效（ε）、自己的落子帶共用偏移（b）。驗證玩家上比線性合併 +0.0134 ± 0.0057。"),
    ("sub", "三、學出每一手該算多少"),
    ("p", "把「每一手權重」寫成描述值的折線，學法是凸問題、可逐位元組重現。學到的權重有清楚的解讀：對手的難手權重大，目標玩家開局的手權重很低（四個主幹一致）。"),
    ("sub", "四、避免對 Public 過度擬合的驗證流程"),
    ("p", "保留 794 位玩家完全不訓練；合併層整條流程在折內學；換版門檻事先決定；上傳後不依 Public 分數換版本。"
          "本機估計 0.7388，Public 與 Private 皆為 0.7413，兩者一致。"),
]))

SECTIONS.append(("肆、資料處理", 300, 1500, [
    ("sub", "一、資料與打包"),
    ("p", "官方訓練集 v1.1 共 1,000,000 盤、8,007 位玩家，每位玩家只屬於一個等級，每級 100,000 盤；每盤 100～445 手（中位數 228）；"
          "讓子分布為互先 79.3%、讓先 17.1%、讓 2～9 子 3.6%。兩份測試題各 400 題，5／10／15／20 盤各 100 題，沒有讓 2 子以上的棋。"),
    ("p", "每一手打包成一個 16 位元整數（顏色與座標），全部棋譜接成一個陣列，另存每盤起點、等級、玩家、目標玩家顏色與讓子數，共約 450 MB。"
          "磁碟上不存任何特徵平面；訓練時以 Numba 重播到取樣的手數，當場計算 KataGo 的輸入特徵（日本規則，互先貼目 6.5、讓先與讓子 0）。"),
    ("sub", "二、讓子棋"),
    ("p", "官方 Q&A 說明讓 2 子以上的棋沒有記錄讓子石、黑白標記相反。我們用資料確認 color 欄位是實際顏色（強的一方執白的比例隨等級上升）。"
          "這 3.6% 的棋在四個主幹訓練時沒有另外還原；因為測試題沒有這種棋，驗證與合併層都把它們拿掉。讓先的棋保留，由配對模型處理「弱的一方執黑」。"),
    ("sub", "三、資料擴增與取樣"),
    ("b", "訓練時每盤隨機取目標玩家 8 手（第 10 手以後），每個局面隨機轉成 8 種對稱（旋轉、翻轉）之一。"),
    ("b", "計算每一手特徵時，每個局面取 4 種對稱的平均。"),
    ("sub", "四、玩家切分（按玩家切，同一位玩家的棋只在一邊）"),
    ("table", [["集合", "內容", "用途"],
               ["訓練", "其餘玩家，870,499 盤", "微調主幹"],
               ["保留玩家", "每級 80 位（可用 794 位），其全部 101,800 盤都不訓練；每人最多 25 盤算特徵（17,282 盤）", "學合併層"],
               ["驗證玩家", "每級 20 位、每人最多 30 盤（200 位／5,187 盤；拿掉讓子棋後 198 位／4,879 盤）", "訓練中的驗證、合併層"]],
     [2.4, 9.0, 3.3]),
    ("sub", "五、出題"),
    ("p", "合併層與驗證都照官方測試題的盤數分布出題（5／10／15／20 盤各 1/4）。學的時候每位玩家 40 題 × 3 個抽題種子，"
          "交叉驗證計分時每位玩家 80 題。盤數足夠出題的玩家共 985 位（保留 788 位、驗證 197 位），共 78,800 題。"),
    ("p", "除了讓子棋的處理以外，沒有刪除或更正任何棋譜與標籤。我們也檢查過訓練集、驗證玩家與兩份測試題之間的棋譜重疊，結果是 0 盤。"),
]))

SECTIONS.append(("伍、訓練方式", 400, 1000, [
    ("sub", "一、主幹微調"),
    ("p", "共同設定：損失 = 等級損失 + 1.0 × 落子損失。等級損失把同一盤 8 手的等級 logits 先平均，再和軟標籤（α = 0.3，±1 鄰居也納入目標，貼合評分方式）算交叉熵；"
          "落子損失是真實等級那張落點圖對實際那一手的負 log 機率。最佳化用 AdamW（weight decay 1e-4）、暖機後餘弦衰減到 0、梯度裁剪 2.0、bfloat16；"
          "主幹的學習率是頭的 0.2 倍。四個主幹的驗證與保留玩家相同。"),
    ("table", [["主幹", "起點", "取哪一方的手", "每步盤數 × 步數", "頭的學習率", "單盤猜中率／期望得分"],
               ["k01", "KataGo 原始權重（主幹凍結）", "目標", "96 × 3,000", "1e-3", "0.248／0.369"],
               ["k02", "k01", "目標", "64 × 60,000", "5e-4", "0.296／0.442"],
               ["k03", "k02（再練一輪）", "目標", "48 × 80,000", "2.5e-4", "0.305／0.447"],
               ["k04", "k01（換資料順序）", "目標", "48 × 80,000", "5e-4", "0.298／0.439"],
               ["k06", "k02", "雙方（標籤仍為目標）", "48 × 26,700", "2e-4", "0.294／0.437"]],
     [1.1, 3.6, 2.6, 2.6, 1.9, 2.9]),
    ("p", "單盤指標在 200 位驗證玩家、5,187 盤上量。k02 在 A100 80 GB 上訓練 9.2 小時；40 GB 放不下每步 64 盤時改為 48 盤並把步數等比例拉長。"
          "從頭訓練的卷積網路（最多試到 12 層、256 通道、24 萬步）最好只到單盤期望得分 0.411。"),
    ("sub", "二、合併層"),
    ("p", "依序學：各主幹的通道權重（題目層級交叉熵，L2 0.001）→ 每一手權重（L2 0.001 加折線二次差分 0.01）→ 配對模型的 8 類參數"
          "（float64、L-BFGS 300 次、截距 L2 0.001）→ 等級平移（7 個係數，L2 0.01）。只用 CPU，全部約 35 分鐘。"),
    ("sub", "三、驗證與換版"),
    ("p", "保留＋驗證玩家共 985 位，按玩家分 5 折，整條合併流程都只用每一折的訓練玩家來學，新舊方法在同一批題目上配對比較、標準誤按玩家計算。"
          "原則上進步 0.005 以上才換版；最後兩次換版未達這個門檻：四主幹＋重尾（保留 +0.0046、驗證 +0.0044，換抽題種子後綜合約 +0.003）與學的每一手權重（+0.0019），是看過保留與驗證兩批玩家都一致進步後決定的。"
          "最終答案用全部 985 位玩家再學一次後套用到測試題。"),
]))

SECTIONS.append(("陸、分析與結論", 400, 2500, [
    ("sub", "一、整體成效"),
    ("p", "本機合併 5 折 0.7388；Public 0.7413（第 44 名）、Private 0.7413（第 20 名，共 175 隊）。完全猜中 61.1%、差一級 34.8%、差兩級以上 4.1%。"
          "猜高 20.3%、猜低 18.7%，沒有系統性偏向。"),
    ("table", [["成分", "比較", "進步"],
               ["KataGo 主幹微調", "k02 對從頭訓練的最佳模型，保留玩家 794 位", "0.7077 → 0.7365（+0.0288 ± 0.0050）"],
               ["對局配對模型", "對線性合併（k02），驗證玩家", "+0.0134 ± 0.0057"],
               ["四主幹＋對手證據重尾", "對單一 k02 的配對模型", "保留 +0.0046、驗證 +0.0044"],
               ["學的每一手權重", "對等權平均，合併 5 折", "0.7369 → 0.7388（+0.0019 ± 0.0009）"]],
     [3.6, 5.6, 5.5]),
    ("sub", "二、對手的落子比自己的落子更有用（圖 2）"),
    ("fig", "fig2_by_n.png", "圖 2　每題盤數與得分（合併 5 折，985 位玩家）", 13.0),
    ("p", "只看目標玩家自己的落子，10 盤以後就停在 0.59 左右——這位玩家整體的棋風偏差，多盤也平均不掉。只看對手的落子會隨盤數一路上升到 0.770。"
          "完整方法在 5 盤時比只看對手多 0.033：題目盤數少時，自己的落子仍提供了資訊。"),
    ("sub", "三、各等級表現（圖 3）"),
    ("fig", "fig3_levels.png", "圖 3　(a) 混淆矩陣；(b) 各等級的平均得分", 14.5),
    ("p", "兩端的 D 與 6D 最好（0.89），中段最難（2D 0.62、3D 0.64、A 0.66）。猜錯的題目約九成只差一級（34.8% / 38.9%），仍拿到 1/e 分；錯兩級以上的題目集中在少數玩家：其中 45% 來自 20 位玩家（全部 985 位的 2%），例 (b) 的玩家即屬此類。"),
    ("sub", "四、成功與失敗的例子（圖 4）"),
    ("fig", "fig4_examples.png", "圖 4　兩題的 10 個等級機率：只看自己、只看對手與完整方法", 14.5),
    ("p", "(a) 成功：一位 D 級玩家的 5 盤題。只看他自己的落子，機率最高的是 B（0.27，高兩級）；但這 5 盤對手的落子最像 D（0.58），完整方法答 D。"
          "這位玩家的 80 題裡，只看自己平均高估 2.0 級，完整方法答對 97.5%。這正是「對手是尺」要解決的情形。"),
    ("p", "(b) 失敗：一位標籤為 2D 的玩家的 10 盤題。只看自己的落子集中在 D、C（0.44、0.37），只看對手的落子集中在 D（0.88），完整方法以 0.96 的機率答 D，差了 5 級；"
          "這位玩家的 80 題全部答 D。兩種證據都指向最低的兩級，表示這個帳號的棋局看起來和標籤不符，在「每題獨立判斷」的前提下無法修正。"),
    ("sub", "五、試過但沒有採用的方法"),
    ("table", [["方法", "對當時交的版本"],
               ["從頭訓練的卷積網路加大、練更久、換種子", "單盤期望得分停在 0.41 左右，被 KataGo 主幹取代"],
               ["再練一個 KataGo 主幹（接著練、換種子、用保留玩家也訓練）", "題目層級 +0.001～0.002；主幹之間相關 0.999"],
               ["等級從 KataGo 對局資訊入口輸入、整盤池化的等級頭", "沒有進步；+0.0036 ± 0.0045"],
               ["練更久（k08）、更大的等級頭（k09）", "+0.0012 ± 0.0010、+0.0006"],
               ["8 向對稱取代 4 向", "+0.0002 ± 0.0005"],
               ["這盤誰贏（最後一手、KataGo 價值頭）", "+0.0016～+0.0022 ± 0.0016"],
               ["每一手損失幾目（KataGo 價值頭；標準網路）", "−0.0002 ± 0.0018；+0.0013 ± 0.0019"],
               ["讓子方向、直接最佳化比賽計分、LightGBM", "0～+0.0005，或變差"]],
     [8.3, 6.4]),
    ("p", "這些方法都沒有達到換版門檻（+0.005），進步多在兩個標準誤以內。「下得準不準」「誰贏」這類客觀訊號，已經包含在落子似然裡；同一個 KataGo 起點練出的主幹彼此幾乎一樣，多練幾個沒有互補。"),
    ("sub", "六、結論與未來方向"),
    ("p", "把公開的 KataGo 人類棋風網路微調成本題的 10 個等級，再把每盤的對手當成量等級的尺，是這次最有效的兩件事。"
          "剩下的誤差主要是玩家層級的固定偏差：以「期望等級 − 真實等級」為殘差，各玩家平均殘差的標準差為 0.61 級，同一位玩家各題之間的標準差只有 0.31 級。"
          "未來可能的方向：(1) 使用不同來源的人類棋譜預訓練，取得和 KataGo 不同的資訊；(2) 直接對「玩家整體偏差」建模，例如用更多對手資訊估計配對系統中的實際對戰水準；"
          "(3) 研究標籤和棋局表現不一致的帳號（如例 (b)），在訓練時降低其權重。"),
]))

SECTIONS.append(("柒、程式碼", 0, 10 ** 6, [
    ("github", ""),
    ("p", "內容包含資料處理（src/sgf_to_packed.py）、主幹訓練（src/train_rank.py）、每一手特徵（src/move_features.py）、合併層與預測（src/meta_pool.py 等）、"
          "格式檢查、單元測試與 Colab notebook。README.md 說明安裝與環境、各模組的輸入與輸出、從官方資料重現最終答案的完整指令。"
          "最終答案的 md5 為 212da51aad663656b888c2b3cd6bcf23（Colab 與本機各產生一次，逐位元組相同）。"),
    ("p", "訓練好的四個主幹權重（k02、k03、k04、k06，各約 118 MB，附 SHA-256 核對值）：" + WEIGHTS + "。"
          "下載後放成 ckpt/<主幹>/last.pt，即可從「每一手特徵」那一步重現，不必重新訓練。"),
]))

SECTIONS.append(("捌、使用的外部資源與參考文獻", 0, 10 ** 6, [
    ("sub", "外部資源"),
    ("n", "KataGo 程式（v1.15.3，MIT 授權）：https://github.com/lightvector/KataGo。src/kata_board.py 以 Numba 改寫其 python/features.py 與 board.py 的輸入特徵段落。"),
    ("n", "KataGo 網路 b18c384nbt-humanv0（v1.15.0 釋出，KataGo Neural Network License）：https://github.com/lightvector/KataGo/releases/tag/v1.15.0；"
          "授權條款：https://katagotraining.org/network_license/。"),
    ("n", "主辦單位資料：訓練集 v1.1（AILAB-NDHU, 2026；https://github.com/AILAB-NDHU/aicup2026-go-dataset）與兩份測試題。"),
    ("sub", "生成式 AI 使用說明"),
    ("p", "本隊在競賽與撰寫報告過程中使用 Anthropic 的 Claude（Anthropic, 2026；2026 年 10～11 月，透過 Claude 桌面應用程式的代理模式）。用途包括："
          "(1) 撰寫與修改程式，並撰寫單元測試、執行全套測試；(2) 透過瀏覽器操作 Google Colab 執行訓練與特徵計算，從 Google Drive 取回結果；"
          "(3) 分析實驗結果、計算配對交叉驗證；(4) 整理開發紀錄，起草本報告與圖表。研究方向的取捨、是否換版與每一次上傳都由隊員決定並確認；"
          "報告中的數字都來自程式的實際輸出，報告由隊員審閱後定稿。"),
    ("sub", "參考文獻"),
    ("ref", "AILAB-NDHU. (2026). *aicup2026-go-dataset* (Version 1.1) [Data set]. GitHub. https://github.com/AILAB-NDHU/aicup2026-go-dataset"),
    ("ref", "Anthropic. (2026). *Claude* [Large language model]. https://claude.ai"),
    ("ref", "Chen, C.-J., Shih, C.-C., & Wu, T.-R. (2025). Strength estimation and human-like strength adjustment in games. "
            "In *The Thirteenth International Conference on Learning Representations (ICLR 2025)*. https://arxiv.org/abs/2502.17109"),
    ("ref", "Kuboki, K., Ogawa, T., Hsueh, C.-H., Yen, S.-J., & Ikeda, K. (2025). *Policies of multiple skill levels for better strength estimation in games* "
            "(arXiv:2505.00279). arXiv. https://arxiv.org/abs/2505.00279"),
    ("ref", "McIlroy-Young, R., Sen, S., Kleinberg, J., & Anderson, A. (2020). Aligning superhuman AI with human behavior: Chess as a model system. "
            "In *Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*. https://doi.org/10.1145/3394486.3403219"),
    ("ref", "Wu, D. J. (2019). *Accelerating self-play learning in Go* (arXiv:1902.10565). arXiv. https://arxiv.org/abs/1902.10565"),
    ("ref", "Wu, D. J. (2024). *KataGo* (Version 1.15.3) [Computer software]. GitHub. https://github.com/lightvector/KataGo"),
]))


# ---------------------------------------------------------------- 格式工具
def set_font(run, size=12, bold=False, color=None):
    run.font.name = LATIN
    run.font.size = Pt(size)
    run.font.bold = bold
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.insert(0, rf)
    for k in ("w:ascii", "w:hAnsi", "w:cs"):
        rf.set(qn(k), LATIN)
    rf.set(qn("w:eastAsia"), CJK)
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def para(doc_or_cell, text="", size=12, bold=False, align=None, before=0, after=4, indent=None, hanging=None, keep=False):
    p = doc_or_cell.add_paragraph()
    pf = p.paragraph_format
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    pf.line_spacing = 1.0
    if align:
        p.alignment = align
    if indent is not None:
        pf.left_indent = Cm(indent)
    if hanging is not None:
        pf.first_line_indent = Cm(-hanging)
    if keep:
        pf.keep_with_next = True
    if text:
        set_font(p.add_run(text), size, bold)
    return p


def shade(cell, hexcolor):
    tcpr = cell._element.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hexcolor)
    tcpr.append(sh)


def table(doc, rows, widths, size=12, header=True):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for col, w in zip(t.columns, widths):
        col.width = Cm(w)
    for i, r in enumerate(rows):
        for j, txt in enumerate(r):
            c = t.cell(i, j)
            c.width = Cm(widths[j])
            c.paragraphs[0].text = ""
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            set_font(p.add_run(txt), size, bold=(header and i == 0))
            if header and i == 0:
                shade(c, "E7E6E6")
    para(doc, after=2)
    return t


def word_count(blocks):
    """Word 的字數算法：中日韓字元各算 1，英文／數字連續的一串算 1，標點不算。"""
    n = 0
    for b in blocks:
        texts = [b[1]] if b[0] in ("p", "b", "n", "sub", "eq", "ref") else ([c for r in b[1] for c in r] if b[0] == "table" else ([b[2]] if b[0] == "fig" else []))
        for t in texts:
            n += len(re.findall(r"[\u4e00-\u9fff]", t)) + len(re.findall(r"[A-Za-z0-9][A-Za-z0-9._\-/+]*", t))
    return n


def count_chars(blocks):
    n = 0
    for b in blocks:
        if b[0] in ("p", "b", "n", "sub", "eq", "ref"):
            n += len(re.sub(r"[\s*]", "", b[1]))
        elif b[0] == "table":
            n += sum(len(re.sub(r"\s", "", c)) for r in b[1] for c in r)
        elif b[0] == "fig":
            n += len(re.sub(r"\s", "", b[2]))
    return n


# ---------------------------------------------------------------- 產生
doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = LATIN, Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), CJK)
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.top_margin = sec.bottom_margin = Cm(2.54)
sec.left_margin, sec.right_margin = Cm(3.17), Cm(3.0)

para(doc, "AI CUP 2026 秋季賽", 20, True, WD_ALIGN_PARAGRAPH.CENTER, after=0)
para(doc, "圍棋棋力與風格預測競賽—競賽二：從圍棋棋譜預測玩家棋力等級報告", 20, True, WD_ALIGN_PARAGRAPH.CENTER, after=10)
for k, v in (("隊伍：", "TEAM_10975"), ("隊員：", C("name_zh") + "（隊長）"), ("指導教授：", "無"), ("Private leaderboard：", "0.7412578 / Rank 20")):
    p = para(doc, after=0)
    set_font(p.add_run(k), 12)
    set_font(p.add_run(v), 12)
para(doc, after=6)

counts = {}
for title, lo, hi, blocks in SECTIONS:
    para(doc, title, 14, True, before=10, after=6, keep=True)
    counts[title] = (count_chars(blocks), word_count(blocks), lo, hi)
    for b in blocks:
        kind = b[0]
        if kind == "p":
            para(doc, b[1])
        elif kind == "sub":
            para(doc, b[1], 12, True, before=4, after=2, keep=True)
        elif kind == "b":
            para(doc, "• " + b[1], indent=0.6, hanging=0.4, after=2)
        elif kind == "n":
            num = sum(1 for x in blocks[:blocks.index(b) + 1] if x[0] == "n")
            para(doc, f"{num}. " + b[1], indent=0.6, hanging=0.5, after=2)
        elif kind == "ref":
            p = para(doc, indent=1.0, hanging=1.0, after=4)
            for k, seg in enumerate(b[1].split("*")):
                if seg:
                    r = p.add_run(seg)
                    set_font(r, 12)
                    r.font.italic = (k % 2 == 1)
        elif kind == "eq":
            para(doc, b[1], 12, align=WD_ALIGN_PARAGRAPH.CENTER, before=2, after=6)
        elif kind == "fig":
            p = para(doc, align=WD_ALIGN_PARAGRAPH.CENTER, before=4, after=0, keep=True)
            p.add_run().add_picture(str(FIG / b[1]), width=Cm(b[3]))
            para(doc, b[2], 12, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
        elif kind == "table":
            table(doc, b[1], b[2])
        elif kind == "github":
            p = para(doc, after=4)
            set_font(p.add_run("Github 連結："), 12, True)
            r = p.add_run(GITHUB)
            set_font(r, 12)
            if GITHUB.startswith("（"):
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW

# 作者聯絡資料表
doc.add_page_break()
para(doc, "作者聯絡資料表", 16, True, WD_ALIGN_PARAGRAPH.CENTER, after=8)
W = [2.2, 2.9, 2.7, 3.4, 2.6, 3.2]   # 和官方表格一樣比本文略寬（官方 19.3 cm）
t = doc.add_table(rows=7, cols=6)
t.style = "Table Grid"
t.alignment = WD_TABLE_ALIGNMENT.CENTER
t.autofit = False
for col, w in zip(t.columns, W):
    col.width = Cm(w)
cells = [
    ["隊伍名稱", "TEAM_10975", "Private Leaderboard 成績", "0.7412578", "Private Leaderboard 名次", "20"],
    ["身分\n（隊長/隊員）", "姓名\n（中英皆需填寫）", "學校＋系所中文全稱", "學校＋系所英文全稱", "電話", "E-mail"],
    ["隊長", C("name_zh") + "\n" + C("name_en"), C("dept_zh"), C("dept_en"), C("phone"), C("email")],
    ["隊員1", "", "", "", "", ""], ["隊員2", "", "", "", "", ""], ["隊員3", "", "", "", "", ""], ["隊員4", "", "", "", "", ""]]
for i, r in enumerate(cells):
    for j, txt in enumerate(r):
        c = t.cell(i, j)
        c.width = Cm(W[j])
        c.paragraphs[0].text = ""
        for k, line in enumerate(txt.split("\n")):
            p = c.paragraphs[0] if k == 0 else c.add_paragraph()
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(line)
            set_font(run, 11, bold=(i == 1) or (i == 0 and j % 2 == 0))
            if line.startswith("【"):
                run.font.highlight_color = WD_COLOR_INDEX.YELLOW
        if i == 1 or (i == 0 and j % 2 == 0):
            shade(c, "E7E6E6")
para(doc, after=4)
for note in ("★註1：請確認上述資料與 AI CUP 報名系統中填寫之內容相同。自 2023 年起，獎狀製作將依據報名系統中填寫內容為準，"
             "有特殊狀況需修正者，請主動於報告繳交期限內來信 moe.ai.ncu@gmail.com。報告繳交截止時間後將不予修改。",
             "★註2：報告 word 檔名請統一格式為：「TEAM_10975_圍棋棋力與風格預測競賽—競賽二：從圍棋棋譜預測玩家棋力等級」"):
    para(doc, note, 12, after=2)

doc.save(OUT)
for k, (n, w, lo, hi) in counts.items():
    flag = "OK" if lo <= w and n <= hi else "超出範圍！"
    print(f"{k}：所有字元 {n}、Word 字數 {w}（規定 {lo}～{hi if hi < 10 ** 6 else '不限'}） {flag}")
