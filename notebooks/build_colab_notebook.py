"""產生 notebooks/AICUP2026_Go_Rank_Colab.ipynb。改流程時改這個檔，比直接編輯 ipynb 安全。

    python notebooks/build_colab_notebook.py

所有 shell 指令裡的路徑都加了雙引號：Drive 路徑含中文（比賽），
日後資料夾名稱若有空白也不會壞。
"""

import json
from pathlib import Path

DRIVE_ROOT = "/content/drive/MyDrive/比賽"
# 版本只寫在 src/__init__.py 一個地方：notebook 標題、第 0 節的版本檢查、發佈檔名都從這裡來
VERSION = next(line.split("=")[1].strip().strip('"')
               for line in (Path(__file__).resolve().parents[1] / "src" / "__init__.py").read_text(encoding="utf-8").splitlines()
               if line.startswith("CODE_VERSION"))

CHECK_SRC = ("T = f'{PROJ}/raw_official/tests'\n"
             "if not all(rank_test_file(s) for s in ['public', 'private']):\n"
             "    print('（測試題還沒放進來，這格跳過）')\n"
             "elif 'out' not in globals():\n"
             "    print('先跑 8-A 或 8-B 產生 submission，再跑這格')\n"
             "else:\n"
             "    !rm -f /content/submission_rank.csv\n"
             "    TP, TV = rank_test_file('public'), rank_test_file('private')   # public 在前：官方要求的題目順序\n"
             "    !python -m src.check_submission_rank --submission \"{out}\" \\\n"
             "        --tests \"{TP}\" \"{TV}\" \\\n"
             "        --upload-copy /content/submission_rank.csv\n"
             "    if os.path.exists('/content/submission_rank.csv'):\n"
             "        from google.colab import files\n"
             "        files.download('/content/submission_rank.csv')\n"
             "        print('已下載 submission_rank.csv；到 AIdea 上傳這個檔案')\n"
             "        print('（如果瀏覽器存成 submission_rank (1).csv，上傳前先把檔名改回來）')\n"
             "    else:\n"
             "        print('檢查沒過，沒有產生上傳檔。照上面的 ✗ 訊息修正後再跑一次')")

# 第 18 節兩格共用（18.4 可能在新的執行階段跑，所以各自定義一次）
EXTRA_DEF = ("R06, R09, R10 = ('r06_policy_ch192_b10_k8_sym8_180k', 'r09_policy_ch192_b10_k8_sym8_180k_ho80',\n"
             "                 'r10_policy_ch256_b12_k8_sym8_240k')\n"
             "META6, META9, META10 = f'{PROJ}/meta/{R06}', f'{PROJ}/meta/{R09}', f'{PROJ}/meta/{R10}'\n"
             "EXTRA_ARGS = (f'--data /content/data/train '\n"
             "    f'--fit-feats \"{META9}/feats_holdout__{R09}.npz\" --fit-choice \"{META10}/meta_tied_choice.json\" '\n"
             "    f'--member \"{META6}/meta_tied_choice.json\" \"{META6}/feats_val__{R06}.npz\" '\n"
             "    f'\"{META6}/feats_test_public__{R06}.npz\" \"{META6}/feats_test_private__{R06}.npz\" '\n"
             "    f'--member \"{META10}/meta_tied_choice.json\" \"{META10}/feats_val__{R10}.npz\" '\n"
             "    f'\"{META10}/feats_test_public__{R10}.npz\" \"{META10}/feats_test_private__{R10}.npz\" '\n"
             "    f'--weights 0.5 0.5 --test-data /content/data/test_public /content/data/test_private')\n")

CELLS = [
    ("md", f"""# AI CUP 2026 圍棋 · 競賽二（棋力預測）— Colab 完整流程　**v{VERSION}**

搭配的程式碼：**`AICUP2026_Go_code_v{VERSION}.zip`**（檔名裡的版本要和這裡一樣）

**一切都放在 Google Drive 的「比賽」資料夾底下**，程式碼也直接跑在 Drive 上，
所以訓練出來的模型、實驗紀錄、submission 全部自動保存，不需要手動同步。

```
我的雲端硬碟/比賽/
├── AICUP2026_Go_code_v….zip   ← 你只需要上傳這個（檔名帶版本，舊版可以留著）
└── AICUP2026_Go/              ← 以下全部由 notebook 自動建立
    ├── code/                  程式碼（從 zip 解出來）
    ├── raw_official/          官方壓縮檔（v1.1，210MB）
    ├── packed/                打包好的訓練資料（約 450MB）
    ├── checkpoints/           模型、訓練紀錄、experiments.json
    ├── predictions/           推論結果、快取與 submission
    └── .numba_cache/          加速用的快取
```

唯一的例外：**訓練時讀的資料會先複製一份到 Colab 本機**（`/content/data`）。
直接從 Drive 讀會慢上百倍。這份複製隨時能從 `packed/` 重建，關掉就消失也沒關係。

**每一格都可以原封不動重跑。** 做過的步驟會自動跳過、訓練會從上次的進度接著跑。
斷線、額度用完、隔天再來，都是「從第 0 節一路往下按」就好。

---

## 開始前（只做一次）

1. 在 Google Drive 的「我的雲端硬碟」裡要有一個叫 **比賽** 的資料夾
2. 把 **`AICUP2026_Go_code_v{VERSION}.zip`** 上傳到「比賽」資料夾裡，**不要自己解壓縮**
3. Colab 選單：「執行階段」→「變更執行階段類型」→ 選 **A100 GPU**

之後拿到新版時，zip 和 notebook 的檔名都帶版本（例如 `_v2026-10-13`）。新的 zip 直接上傳到「比賽」，
舊的可以留著：第 0 節會自動用**版本最新**的那個，並檢查它和這份 notebook 對得上。"""),

    ("md", "## 0. 掛載 Drive、準備程式碼、看目前進度"),
    ("code", "from google.colab import drive\n"
             "drive.mount('/content/drive')\n"
             "\n"
             "import os, json\n"
             "# ===== 設定（整份 notebook 只需要改這裡）=====\n"
             f"DRIVE_ROOT = '{DRIVE_ROOT}'    # 你在 Drive 建的資料夾\n"
             "PROJ = f'{DRIVE_ROOT}/AICUP2026_Go'\n"
             "CODE = f'{PROJ}/code'\n"
             "RUN  = 'r07_policy_ch192_b10_k8_sym8_180k_s1_hcp'    # 目前的 CNN 實驗代號（實驗紀錄見第 6 節）\n"
             "# ==========================================\n"
             "\n"
             "if not os.path.isdir(DRIVE_ROOT):\n"
             "    print('找不到資料夾：', DRIVE_ROOT)\n"
             "    print('「我的雲端硬碟」底下目前有：', sorted(os.listdir('/content/drive/MyDrive')))\n"
             "    raise SystemExit('請確認資料夾名稱完全一致（例如「比賽」不是「比赛」），或修改上面的 DRIVE_ROOT')\n"
             "for d in ['raw_official', 'packed', 'checkpoints', 'predictions', '.numba_cache']:\n"
             "    os.makedirs(f'{PROJ}/{d}', exist_ok=True)\n"
             "\n"
             "def rank_test_file(split):\n"
             "    \"\"\"官方 Rank 測試檔（第 8 節用）。官方 README 叫 rank_prediction_test_*.csv，教學投影片寫 rank_test_*.csv，兩種都認。\"\"\"\n"
             "    for name in (f'rank_prediction_test_{split}.csv', f'rank_test_{split}.csv'):\n"
             "        p = f'{PROJ}/raw_official/tests/{name}'\n"
             "        if os.path.exists(p):\n"
             "            return p\n"
             "    return None\n"
             "print('Drive 已掛載，專案目錄：', PROJ)"),

    ("code", "# 從 zip 安裝程式碼。zip 換成新版時會自動重新安裝；沒換就什麼都不做。\n"
             "import glob, re, shutil\n"
             f"NEED_CODE = '{VERSION}'   # 這份 notebook 需要的程式碼版本\n"
             "# 雲端可能同時有好幾版 zip（檔名帶 _v日期；Drive 也可能自動加「 (1)」），用版本最新的那個\n"
             "def _zip_key(p):\n"
             "    m = re.search(r'_v(\\d{4}-\\d{2}-\\d{2}[a-z]?)', os.path.basename(p))\n"
             "    return (m.group(1) if m else '', os.path.getmtime(p))   # 沒寫版本的舊檔排最前面\n"
             "zips = sorted(glob.glob(f'{DRIVE_ROOT}/AICUP2026_Go_code*.zip') + glob.glob(f'{PROJ}/AICUP2026_Go_code*.zip'),\n"
             "              key=_zip_key)\n"
             "ZIP = zips[-1] if zips else None\n"
             "if ZIP:\n"
             "    print('使用程式碼：', os.path.basename(ZIP))\n"
             "# 「比賽」資料夾只留最新的 zip：舊版搬進 AICUP2026_Go/舊版程式碼/（只搬不刪；競賽一的 zip 不動）\n"
             "OLD_ZIPS = f'{PROJ}/舊版程式碼'\n"
             "moved = []\n"
             "for z in (zips[:-1] if ZIP and os.path.dirname(ZIP) == DRIVE_ROOT else []):   # 競賽一只找「比賽」裡的共用 zip\n"
             "    if os.path.dirname(z) == DRIVE_ROOT:\n"
             "        os.makedirs(OLD_ZIPS, exist_ok=True)\n"
             "        dst = f'{OLD_ZIPS}/{os.path.basename(z)}'\n"
             "        if os.path.exists(dst):   # 同名的已經收過（例如 Drive 自動加了「 (1)」的重複檔）\n"
             "            dst = f'{OLD_ZIPS}/{int(os.path.getmtime(z))}_{os.path.basename(z)}'\n"
             "        shutil.move(z, dst); moved.append(os.path.basename(z))\n"
             "if moved:\n"
             "    print(f'舊版 zip 已收進 AICUP2026_Go/舊版程式碼/：', '、'.join(moved))\n"
             "marker = f'{CODE}/.installed_from_zip'\n"
             "if ZIP:\n"
             "    st = os.stat(ZIP)\n"
             "    sig = f'{st.st_size}-{int(st.st_mtime)}'\n"
             "    old = open(marker).read() if os.path.exists(marker) else ''\n"
             "    if sig != old:\n"
             "        # 只覆蓋同名檔案、不刪除其他檔案：競賽一放進 code/ 的 task1_* 檔案會保留\n"
             "        !rm -rf /content/_unzip && mkdir -p /content/_unzip && unzip -q -o \"{ZIP}\" -d /content/_unzip\n"
             "        !mkdir -p \"{CODE}\" && cp -r /content/_unzip/aicup2026_go/. \"{CODE}/\"\n"
             "        open(marker, 'w').write(sig)\n"
             "        print('已安裝新版程式碼')\n"
             "    else:\n"
             "        print('程式碼已是最新版，不用重裝')\n"
             "assert os.path.exists(f'{CODE}/src/train_rank.py'), \\\n"
             "    f'找不到程式碼：請把 AICUP2026_Go_code_v{NEED_CODE}.zip 上傳到 Drive 的「比賽」資料夾'\n"
             "# 版本檢查：notebook 換新了但 zip 沒換，後面會出現看不懂的錯誤，所以在這裡就擋下來\n"
             "ver = '0'\n"
             "for line in open(f'{CODE}/src/__init__.py', encoding='utf-8'):\n"
             "    if line.startswith('CODE_VERSION'):\n"
             "        ver = line.split('=')[1].strip().strip('\\'\"')\n"
             "if ver < NEED_CODE:\n"
             "    raise SystemExit(f'程式碼版本 {ver} 太舊，這份 notebook 需要 {NEED_CODE}。'\n"
             "                     f'請把 AICUP2026_Go_code_v{NEED_CODE}.zip 上傳到「比賽」資料夾，再從第 0 節重跑')\n"
             "# 之後每一格的 python -m src.xxx 都要在程式碼資料夾裡執行，所以在這裡就切過去\n"
             "os.chdir(CODE)\n"
             "os.environ['NUMBA_CACHE_DIR'] = f'{PROJ}/.numba_cache'   # 下次開 session 不用重新編譯\n"
             "print('程式碼位置：', CODE, f'（版本 {ver}，已切換到這個資料夾）')"),

    ("code", "# 這一格不做事，只回報現況。每次開 session 先按這格就知道從哪接下去。\n"
             "def look(path, what):\n"
             "    if not os.path.exists(path):\n"
             "        print(f'[ ] {what:<16} 還沒做'); return\n"
             "    st = os.path.join(path, '.stamp.json')\n"
             "    note = ''\n"
             "    if os.path.exists(st):\n"
             "        d = json.load(open(st))\n"
             "        note = f\"  {d.get('num_games','')} 盤 · {d.get('at','')}\"\n"
             "    print(f'[v] {what:<16} 已完成{note}')\n"
             "\n"
             "look(f'{PROJ}/raw_official/aicup2026_go_training_v1.1.tar.xz', '官方資料 v1.1 已下載')\n"
             "look(f'{PROJ}/packed/train', '訓練集已打包')\n"
             "_m = f'{PROJ}/packed/train/meta.json'\n"
             "if os.path.exists(_m):\n"
             "    _hc = json.load(open(_m, encoding='utf-8')).get('handicap_counts') or {}\n"
             "    if not any(v > 0 for k, v in _hc.items() if not k.startswith('HD0')):\n"
             "        print('    ↳ 這是 v1.0 打包的（沒有讓子資訊）：第 3 節會下載 v1.1 重新打包')\n"
             "    else:\n"
             "        print('    ↳ 訓練資料：官方 v1.1（有讓子資訊）→ 不用重新下載或打包，第 3 節會直接跳過')\n"
             "look('/content/data/train', '已複製到本機')\n"
             "look(f'{PROJ}/checkpoints/gbdt_r01/model.pkl', '保底方案已訓練')\n"
             "print()\n"
             "if os.path.exists(f'{PROJ}/checkpoints/experiments.json'):\n"
             "    !python -m src.run_registry --dir \"{PROJ}/checkpoints\" --sort best\n"
             "else:\n"
             "    print('[ ] 還沒有任何 CNN 訓練紀錄')"),

    ("md", """## 1. 環境檢查與安裝

確認拿到的 GPU 是你選的那張，以及 Drive 還剩多少空間（整個專案約需 **1.5 GB**）。"""),
    ("code", "!nvidia-smi --query-gpu=name,memory.total --format=csv\n"
             "import torch\n"
             "print('torch', torch.__version__, '| cuda', torch.cuda.is_available())\n"
             "print('CPU', os.cpu_count(), 'cores')\n"
             "!free -g | head -2\n"
             "!echo '--- Drive ---' && df -h /content/drive/MyDrive | tail -1\n"
             "!echo '--- 本機 ---'  && df -h /content | tail -1"),
    ("code", "!pip install -q numba scikit-learn\n"
             "!python -m tests.test_go_core | tail -3"),

    ("md", """## 2. 先用假資料跑通（不需要官方資料）

假資料裡埋了「等級 → 落子偏好」的訊號，最後一行 `[eval]` 的「模擬測試題」分數
應該從亂猜的 **0.166** 上升到 **0.7 以上**（實測約 0.96）。沒有上升就是管線有問題，先停下來。

約 1～3 分鐘。出現 `DataLoader ... worker` 開頭的黃色警告可以忽略。"""),
    ("code", "!python -m src.make_fake_games --out /content/data/dummy --games 4000 --players 400\n"
             "!python -m src.train_rank --data /content/data/dummy --ckpt /content/ckpt/smoke \\\n"
             "    --k 4 --batch-games 64 --ch 48 --blocks 3 --steps 600 --warmup 60 \\\n"
             "    --eval-every 300 --save-every 300 --log-every 300 \\\n"
             "    --workers 2 --lr 2e-3"),

    ("md", """## 3. 下載並打包官方訓練資料（只做一次）

官方訓練集：[`AILAB-NDHU/aicup2026-go-dataset`](https://github.com/AILAB-NDHU/aicup2026-go-dataset)
的 Release **v1.1**，`aicup2026_go_training_v1.1.tar.xz`（210MB，解壓約 1.3GB）。

* **壓縮檔存 Drive**（210MB，之後不必重下載）
* **解壓到 Colab 本機**（1.3GB 不佔 Drive 空間，速度也快）
* **打包結果存 Drive**（約 450MB，之後每次開 session 直接用）

| 實測資料特性（v1.1） | 數值 |
|---|---|
| 棋譜 | 1,000,000 盤，10 個等級各 100,000 |
| 玩家 | 8,007 位，每人只屬於一個等級 |
| 每盤手數 | 100 ~ 445，中位數 228 |
| 讓子數 `HD[n]` | 互先 HD0 79.3% · 讓先 HD1 17.1% · 讓 2～9 子 3.6% |

**v2026-11-04：官方 11/02 公告，v1.0 的訓練資料漏了讓子資訊 `HD[n]`，v1.1 補上了**（其他內容——列順序、
`player_id`、`game_id`、`rank`、`color`、棋步——和 v1.0 完全相同，所以驗證玩家不變、r01～r06 照樣能用）。
v1.0 的檔名是 `aicup2026_go_training.tar.xz`，v1.1 換了新檔名，所以下一格會另外下載新檔；
打包這格發現 Drive 上的打包結果「沒有任何讓子棋」（＝ v1.0 打包的）就會自動用 v1.1 重做，約 3～5 分鐘。
**舊的 `raw_official/aicup2026_go_training.tar.xz` 之後用不到，可以刪掉省 214MB。**

打包過之後，下次開 session 這兩格都會秒回：壓縮檔在就不重下載、打包結果在就直接跳過。
重新打包會刪掉舊的 `packed/train/handicap.json`（它是用舊資料算的），第 6.0 節要重跑一次。"""),
    ("code", "# 下載官方 v1.1 到 Drive 並校驗（已下載過就跳過）。最後一行要看到 OK\n"
             "DATA_VER = 'v1.1'\n"
             "TAR = 'aicup2026_go_training_v1.1.tar.xz'\n"
             "URL = f'https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/download/{DATA_VER}/{TAR}'\n"
             "SHA = 'e0880a3e8723f776e931ecce7fbc09eace9a0dd42b18a1d8ebac4a1628d2395e'\n"
             "!mkdir -p \"{PROJ}/raw_official\"\n"
             "!cd \"{PROJ}/raw_official\" && [ -f {TAR} ] || wget -q --show-progress \"{URL}\"\n"
             "!cd \"{PROJ}/raw_official\" && echo '{SHA}  {TAR}' | sha256sum -c -"),
    ("code", "# 打包。打包過而且資料沒變，會直接印「跳過」或「直接沿用」，秒回。\n"
             "# 第一次約 3~5 分鐘（含解壓），預期：label_counts 每級 100000、num_sets 8007、has_handicap_info true\n"
             "import json, sys\n"
             "sys.path.insert(0, CODE)\n"
             "from src.sgf_to_packed import meta_has_handicap_info\n"
             "meta_p = f'{PROJ}/packed/train/meta.json'\n"
             "packed_ok = (os.path.exists(f'{PROJ}/packed/train/hd.npy') and os.path.exists(meta_p)\n"
             "             and meta_has_handicap_info(json.load(open(meta_p, encoding='utf-8'))))   # v1.0 打包的：沒有讓子棋 → 重做\n"
             "if os.path.exists(meta_p) and not packed_ok:\n"
             "    print('Drive 上的打包結果是舊的（沒有 hd.npy，或是 v1.0 打包、沒有讓子資訊）→ 用 v1.1 重新打包')\n"
             "tar_path = f'{PROJ}/raw_official/{TAR}'\n"
             "RAW = '/content/raw_official_v1.1'   # 和 v1.0 解壓的位置分開，同一個 session 裡不會混到舊檔\n"
             "assert packed_ok or os.path.exists(tar_path), '還沒有官方 v1.1 資料：請先跑上一格下載'\n"
             "if not packed_ok and not os.path.isdir(f'{RAW}/training'):\n"
             "    !mkdir -p \"{RAW}\" && tar xf \"{tar_path}\" -C \"{RAW}\" 2>/dev/null\n"
             "!mkdir -p \"{RAW}/training\"\n"
             "!python -m src.sgf_to_packed --input \"{RAW}/training\" --out \"{PROJ}/packed/train\" --require-handicap-info"),

    ("md", """## 4. 複製訓練資料到 Colab 本機（**每次開新 session 都要做**）

這是整個流程的效能關鍵。`-u` 是「只複製比較新的」，重跑這格幾乎不花時間。"""),
    ("code", "!mkdir -p /content/data/train && cp -ru \"{PROJ}/packed/train/.\" /content/data/train/\n"
             "!du -sh /content/data/train && cat /content/data/train/meta.json"),

    ("md", """## 5. 保底方案：手工特徵 + 梯度提升樹（CPU，T4 就可以）

**在開 A100 之前先跑這節**：

1. **它一定學得起來。** 每一手棋的棋力訊號非常微弱，CNN 要到 A100 規模才知道學不學得起來；
   這個方案只用 37 個簡單特徵，約 10 分鐘就有 **0.33** 左右（模擬測試題分數，亂猜是 0.166）。
2. **它是 CNN 的參考線。** CNN 沒贏過它，就代表 CNN 還沒學到東西。
3. **測試資料 11/04 開放後，它能立刻產出第一份 submission。**

最後一行要看到「模擬測試題」的分數。跑過之後再跑會直接讀存好的模型。"""),
    ("code", "!python -m src.feature_baseline_rank --data /content/data/train \\\n"
             "    --out \"{PROJ}/checkpoints/gbdt_r01\" --train-games 150000"),

    ("md", """## 6. CNN 訓練（A100）

先「執行階段」→「變更執行階段類型」→ **A100 GPU**。換了執行階段會清空 Colab 本機，
所以換完要**重跑第 0、1、4 節**（第 3 節的打包結果在 Drive 上，不用重做）。

### 實驗紀錄

| 實驗（`RUN`） | 和前一個的差別 | best | recent5 | 單盤（最後） | A100 時間 |
|---|---|---|---|---|---|
| `r01_ch128_b8_k8` | 基準 | 0.5438 | 0.5285 | 0.360 | 1.4 小時 |
| `r02_ch128_b8_k8_sym8` | 訓練時把局面隨機旋轉/翻轉（`--augment d4`） | 0.5499 | **0.5456** | **0.378** | 1.4 小時 |
| `r03_ch192_b10_k8_sym8` | 模型加寬加深（`--ch 192 --blocks 10`，計算量約 2.8 倍） | 0.5467 | 0.5425 | 0.376 | 3.0 小時 |
| `r04_policy_ch128_b8_k8_sym8` | 改成「依等級模仿落子」的模型（`--model policy`），大小同 r02 | 0.5851 | **0.5806** | **0.401** | 1.5 小時 |
| `r05_policy_ch192_b10_k8_sym8` | r04 的做法 + r03 的大小（ch 192、10 blocks） | 0.6049 | **0.5891** | **0.411** | 3.1 小時 |
| `r06_policy_ch192_b10_k8_sym8_180k` | r05 練久一點：120,000 → **180,000 步** | 0.6063 | **0.6016** | 0.408 | 4.6 小時 |
| `r07_policy_ch192_b10_k8_sym8_180k_s1_hcp` | r06 的設定，換初始權重（`--init-seed 1`），並用 v1.1 還原讓子棋（`--handicap fix`，color＝actual）→ 和 r06 做 ensemble | 0.6003 | 0.5929 | 0.404 | 4.7 小時 |

* **best** 是 60 次 eval 裡挑最高的那次，偏樂觀；**recent5** 是最後 5 次的平均，**比較實驗看這個**。
  所有實驗用同一批驗證玩家，分數可以直接比；recent5 差不到 0.01 視為誤差內。
* **r02 有用**：recent5 +0.017、單盤 +0.018。r01 的訓練 loss 每看完一輪資料就階梯式下降（在背棋譜），
  r02 沒有這個現象，驗證分數一直爬到約 100,000 步。
* **r03 沒有比 r02 好**（recent5 −0.003，在誤差內），而且花了兩倍時間。模型變大、訓練和驗證玩家的分數
  還是一樣（過擬合 +0.007）——瓶頸不在模型大小，而在模型能拿到的**資訊**。
* **為什麼做 r04**：前三個實驗每盤棋只有一個「這盤是幾級」的標籤可以學。但每一手棋本身就是一道題：
  「這個等級的人在這個局面會下哪裡」（361 選 1），100 萬盤裡有兩億多道這樣的題目。
  r04 讓模型對 10 個等級各學一張「會下哪裡」的機率圖，再看實際那一手**最像哪個等級的人會下的**。
  這是 Maia、KataGo 人類模型那一派的做法（見 `docs/prior_work_survey.md`），差別是只用比賽的訓練資料從頭學。
  開頭幾百步會看到「落子」損失從 5 點多快速往下掉，那是在學「人會下哪裡」，正常。
* **r04 大幅進步**：recent5 0.5456 → **0.5806**（+0.035，門檻 0.01 的三倍多），單盤 0.378 → 0.401。
* **為什麼做 r05**：r04 的落子損失到最後還在往下降（1.603 → 1.597），訓練和驗證玩家的分數也一樣（過擬合 +0.005）。
  直接分類時加大模型沒用（r03），但「預測人會下哪裡」是公認越大越準的任務，所以這次在 r04 的做法上加大模型。
* **r05 比 r04 好一點**：recent5 +0.0085（差一點到 0.01 門檻），但單盤 0.401 → **0.411**（單盤用 5,187 盤算，比模擬測試題穩得多），
  k=24+TTA 0.5833 → **0.5953**。注意 best 0.6049 是 60 次 eval 裡挑最高的，偏高很多。
* **為什麼做 r06**：r05 到最後還在進步（每 20,000 步的平均：0.546 → 0.571 → **0.588**），落子損失也還在降，
  過擬合只有 +0.010。模型還沒學飽，所以同樣大小、**練 1.5 倍久**（學習率排程跟著拉長）。
* **r06 有效**：recent5 0.5891 → **0.6016**（+0.0125，過了 0.01 門檻）。第 7.5 節表二（換一組取樣、測試盤數分布、k=24+TTA）
  r05 0.5857 → **r06 0.5974**。但進步在變小：每 20,000 步的平均 0.5778 → 0.5875 → 0.5946 → **0.5992**（+0.010、+0.007、+0.005），
  過擬合從 +0.010 升到 **+0.017**。再拉長訓練的收穫會越來越少。
* **為什麼做 r07**：r05 + r06 一起（0.5939）沒有比 r06 單獨（0.5974）好，因為 r05 比 r06 弱了 0.012。
  兩個**一樣強、但不一樣**的模型平均起來，各自的隨機誤差會互相抵消，這是最穩定的進步方式（官方教學也建議 multi-seed ensemble）。
  所以 r07 = r06 的設定原封不動、只換初始權重（`--init-seed 1`）；驗證玩家由 `--seed` 決定，**沒有變**，兩個模型可以直接比、直接 ensemble。
  r07 單獨的分數也順便告訴我們：同樣設定重練一次，分數會差多少（訓練本身的隨機性）。
* **r07 另外還原讓子棋（官方 Q&A 10/22、資料 v1.1）**：讓子棋（HD[2]～HD[9]，v1.1 實測 3.6%）的讓子石沒有記錄、B/W 標記和實際相反。
  r01～r06 用的是 v1.0（根本沒有 HD[n]），沒辦法處理：盤面少了讓子石；而且 color 欄位是「實際顏色」（6.0 的檢查結果），
  這 3.6% 的棋取到的其實是**對手**的手。
  `--handicap fix` 補上讓子石、黑白對調；color 欄位的意思照下一格（6.0 讓子棋檢查）的結果（`--handicap-color auto`）。
  所以 r07 和 r06 差兩件事（初始權重、讓子棋），只影響 3.6% 的棋，和 r06 一起用仍然是「兩個差不多強的模型」。
* **已經用 v2026-10-31 開始練 r07 的話**：那時的資料是 v1.0（沒有讓子資訊），讓子棋其實沒有被還原。
  這一格會發現「checkpoint 是用不同資料練的」並停下來——把 Drive 上的 `checkpoints/r07_…` 資料夾改名（或刪掉）再重跑。

### 怎麼跑

* 這一格**原封不動按下去**就好，跑到 180,000 步會自己停。開頭幾行的 `ms/step` 乘上 180,000
  就是總時間（r05 這個大小是 91 ms/step，180,000 步 ≈ 4.6 小時，加上 eval 約 4.9 小時）。
  `--max-hours 5.5` 是保險：萬一到時間還沒練完，下次把這一格再跑一次就會接著練完。
  **已經練完的實驗會直接跳過**（印「已經練完」），所以「全部執行」也不會重練。
* **斷線、額度用完、隔天再來：把這一格原封不動再跑一次**，會從上次的進度續訓。
* 開頭那行要看到「**擴增 d4**」和「**模型 policy**」，驗證集那行要是 **200 位玩家 / 5187 盤**（所有實驗都一樣）。
* eval 會印兩種分數，**看「模擬測試題」那個**：它模擬官方考法（同一位玩家 5~20 盤一題）。
* **想開新實驗就改第 0 節的 `RUN`**。沿用同一個名字但改了模型大小（`--ch` / `--blocks`）
  或驗證集的切法（`--val-*`、`--seed`）會被擋下來，不會污染舊實驗。

**參考線**（模擬測試題分數）：亂猜 0.166、保底方案 **0.332**、官方 baseline 的 public 分數 **0.4631**。"""),

    ("md", """### 6.0 讓子棋檢查（官方 Q&A 10/22；不用訓練，約 1～2 分鐘，**訓練 r07 前先跑**）

官方 Q&A 第 13 題：讓子棋（HD[2]～HD[9]）的讓子石沒有記錄、棋譜的 B/W 標記和實際相反。
但「color 欄位要不要一起對調」那一句官方留了兩個選項沒定案——這決定讓子棋要取**哪一位玩家**的手，選錯就是拿對手（差好幾級）的手。
這一格用資料自己回答，結果寫進 `packed/train/handicap.json`，之後訓練與推論都照它：

* **證據一（不用模型）**：讓先（HD1）的標記和實際一致，弱的一方執黑，所以「color 是 B 的比例」從最弱到最強大致往下掉。
  讓子棋裡也是弱的一方實際執黑：color 是實際顏色 → 讓子棋的比例**同樣往下掉**；color 對應棋譜標記 → **反過來往上升**。
  v2026-11-04 起要「斜率」和「兩端（最弱 D − 最強 6D）」**兩種量法都同意**才下結論（中間幾級不單調，見下表）。
* **證據二（用 r06）**：在驗證玩家的讓子棋上，四種處理方式各量一次單盤分數，看哪一種取到的手最像這位玩家。
  `off` = 舊做法；`flip` = 不補子、取另一色；`fix-label` / `fix-actual` = 補讓子石、黑白對調。
  **判斷顏色只比補子的兩種**（v2026-11-04c）：r06 訓練時就是用 `off` 看這些棋，`off` 是它看慣的輸入，
  不管 color 的真正意思都會占便宜。11/04 實測（驗證玩家 308 盤，真實等級的平均 log 機率）：
  `off` −2.42、`flip` −3.28、`fix-label` −2.84、`fix-actual` **−2.67**——補子的兩種裡 `fix-actual` 較高（訓練玩家 3,000 盤也一樣：
  −2.76 vs −2.91），和證據一同方向。v2026-11-04b 把 `off` 也算進來比，才會印出「兩種證據不一致」。
* 舊模型（r06）**推論**時用四種裡單盤分數最高的（就是 `off`）；官方測試題沒有讓子棋，這一項只影響本機驗證。
* 最後一行要看到「結論：color 欄位 = …」。兩種證據不一致時會印「注意」，把輸出貼給我。
* 沒有重新打包成 v1.1 的話，這一格會直接停下來（v1.0 沒有任何讓子棋可以檢查）。

**我在 v1.1 上先算過證據一（11/04）**，你跑出來的前半段應該和這張表一樣：

| color 是 B 的比例 | D | C | B | A | 1D | 2D | 3D | 4D | 5D | 6D | 斜率 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 讓先 HD1 | .543 | .515 | .511 | .513 | .392 | .403 | .422 | .546 | .503 | .435 | −0.0096 |
| 讓子 HD≥2 | .637 | .592 | .634 | .661 | .638 | .671 | .745 | .643 | .774 | **.275** | −0.0235 |

兩端：讓先 D − 6D = +0.108、讓子 +0.362，和斜率一樣**同方向** → **color 欄位是實際顏色（`actual`）**，r07 會用 `fix-actual`。
直觀的讀法：最強的 6D 在讓子棋裡只有 27.5% 的盤 color 是 B——強的一方是讓子的白棋，這和「color＝實際顏色」相符；
若 color 是棋譜標記，就變成 6D 有 72.5% 的盤在被讓子，不合理。

讓子棋集中在少數玩家：8,007 位裡 3,474 位下過讓子棋，**208 位有一半以上的棋是讓子棋**；等級越高越多（5D 6.8%、6D 8.3%，
最少的 B 級 1.3%）。照測試題的盤數分布模擬，約 **16%** 的題目含至少一盤讓子棋——對這些題目，r06 取到的有一部分是對手的手。"""),
    ("code", "R06 = 'r06_policy_ch192_b10_k8_sym8_180k'\n"
             "ck06 = f'{PROJ}/checkpoints/{R06}/last.pt'\n"
             "use_ck = f'--ckpt \"{ck06}\"' if os.path.exists(ck06) else ''\n"
             "!python -m src.handicap --data /content/data/train {use_ck} --copy-to \"{PROJ}/packed/train\""),
    ("code", "!python -m src.train_rank --data /content/data/train \\\n"
             "    --ckpt \"{PROJ}/checkpoints/{RUN}\" \\\n"
             "    --steps 180000 --batch-games 96 --k 8 \\\n"
             "    --ch 192 --blocks 10 --lr 1e-3 --soft-alpha 0.3 --loss-level game \\\n"
             "    --model policy --augment d4 --workers 8 \\\n"
             "    --eval-every 2000 --save-every 1000 --max-hours 5.5 --init-seed 1 \\\n"
             "    --handicap fix --handicap-color auto"),

    ("md", """## 7. 所有實驗的訓練曲線與排名

每個實驗一條線。**中間那張（模擬測試題）才是重點**；左邊的訓練 loss 越低不代表越好
（r01 就是 loss 一路降、驗證分數卻早就停了）。"""),
    ("code", "import pandas as pd, matplotlib.pyplot as plt\n"
             "import sys; sys.path.insert(0, CODE)\n"
             "from src.run_registry import recent_score\n"
             "CK = f'{PROJ}/checkpoints'\n"
             "runs = sorted(r for r in os.listdir(CK) if os.path.exists(f'{CK}/{r}/log.csv'))\n"
             "fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))\n"
             "for r in runs:\n"
             "    df = pd.read_csv(f'{CK}/{r}/log.csv')\n"
             "    d, e = df.dropna(subset=['loss']), df.dropna(subset=['score_question'])\n"
             "    ax[0].plot(d['step'], d['loss'], lw=1, label=r)\n"
             "    ax[1].plot(e['step'], e['score_question'], lw=2, label=r)\n"
             "    ax[2].plot(e['step'], e['score_bayes'], lw=1.5, label=r)\n"
             "ax[0].axhline(2.3026, ls='--', c='gray', label='ln10 (uniform)')\n"
             "ax[1].axhline(0.332, ls='-.', c='darkorange', label='GBDT 0.332')\n"
             "ax[1].axhline(0.4631, ls=':', c='crimson', label='official baseline 0.4631')\n"
             "ax[1].axhline(0.1662, ls='--', c='gray', label='random 0.166')\n"
             "for a_, t in zip(ax, ['train loss', 'simulated question (leaderboard-like)', 'single game (bayes)']):\n"
             "    a_.set_title(t); a_.set_xlabel('step'); a_.legend(fontsize=8)\n"
             "plt.tight_layout(); plt.show()\n"
             "for r in runs:\n"
             "    e = pd.read_csv(f'{CK}/{r}/log.csv').dropna(subset=['score_question'])\n"
             "    if e.empty:\n"
             "        print(f'{r:<26} 還沒有 eval'); continue\n"
             "    print(f'{r:<26} 最後 step {int(e.step.iloc[-1]):>7}   best {e.score_question.max():.4f}'\n"
             "          f'   recent5 {recent_score(f\"{CK}/{r}\"):.4f}   單盤最後 {e.score_bayes.iloc[-1]:.4f}')"),
    ("code", "!python -m src.run_registry --dir \"{PROJ}/checkpoints\" --sort best"),

    ("md", """## 7.5 推論設定與過擬合檢查（不用訓練，A100 約 6～8 分鐘）

訓練時的 eval 固定「每盤取 8 手、不轉盤面」。正式推論可以**多取幾手**（`k=24`，或 **`k=0` = 這位玩家在這盤的每一手都用**，v2026-10-23 新增），
也可以把 **8 種對稱各算一次再平均**（TTA）。這一格在同一批驗證玩家上量，印出兩張表：

* **表一**：和訓練時的 eval 同一組取樣。第一行（k=8、不轉）要和第 6 節的 eval 幾乎一樣——核對用；
  最後一行用**訓練過的玩家**考同一種題目，兩者的差距就是過擬合程度。
* **表二（v2026-10-21 新增，挑設定看這張）**：best.pt 是在表一那組取樣上挑出來的最高分，
  同一組取樣再量一次一定偏高（r05：best 0.6049，最後 5 次平均只有 0.5891）。表二**換一組取樣**，
  而且**題目的盤數照官方測試題的分布**出。**v2026-11-04b 起**是官方 10/30 發佈的測試題實測：
  public、private 都是 **5／10／15／20 盤各 100 題**（之前用的是更早一版公開測試檔的分布：三成只有 5 盤、平均 8.1）。
  所以下面 r06 的「測試分布」舊數字偏低，重跑後會變高、和排行榜更接近。
* 表二後面幾欄是「**聚合溫度**」：每題把各盤的 log 機率平均之後，盤數越多、證據越多，機率應該越集中。
  它在驗證玩家上挑兩個參數 τ、β，並用「一半玩家挑參數、另一半玩家計分」估計真正的效果。
  **v2026-10-23 起**：τ、β 改用**對數損失**挑（讓機率校準，期望得分決策才是最佳決策，而且比直接看分數穩），
  交叉驗證的進步 **> 0.001 就採用**。舊規則要求進步超過 2 個標準誤，r06 的 k=24+TTA 交叉驗證明明 +0.019 卻被擋下；
  模擬測試（`docs/calibration_sim.py`）：舊規則常放掉大半的進步，新規則拿到七成五以上、也不會讓分數變差。表裡會印出「進步 ± 標準誤」。
* **k 越多越好**：r06 表二 k=8 → 24 的測試分布模擬題 0.5806 → 0.5974（都有 TTA），單盤 0.431 → 0.443。
  k=0（每一手都用，每盤約 100 手）是這個趨勢的延伸，推論時間約為 k=24 的 4 倍（800 題仍只要幾分鐘）。
* 這格量的是 `last.pt`（學習率退火到 0 的最後模型，沒被驗證分數挑過）。結果存在 checkpoint 旁邊，重跑秒回。

**舊版（表一）實測**（模擬測試題 / 單盤，k=24+TTA）：r02 0.5648 / 0.404 · r03 0.5584 / 0.407 ·
r04 0.5833 / 0.428 · r05 0.5953 / 0.433（best.pt；過擬合 r04 +0.005、r05 +0.010）。
**r06 last.pt 表二**（舊的測試分布、平均 8.1 盤；模擬題 / 單盤）：k=8 0.5684 / 0.412 · k=8+TTA 0.5806 / 0.431 · k=24 0.5895 / 0.427 ·
**k=24+TTA 0.5974 / 0.443**（過擬合 +0.017）。"""),
    ("code", "!python -m src.eval_rank --data /content/data/train \\\n"
             "    --ckpt \"{PROJ}/checkpoints/{RUN}/last.pt\" \\\n"
             "    --k 8 24 0 --tta none d4 --train-check"),

    ("md", """### 7.6 決定要交哪一份（約 25～30 分鐘）

把幾個候選（單一模型，或幾個模型一起 = ensemble）× 推論設定，全部用第 7.5 節**表二的方式**量一次，
挑最好的寫進 `checkpoints/submission_choice.json`。**第 8 節的 8-B 會直接照這個檔推論，不用手動抄設定。**

* 挑法：測試分布的模擬測試題在最高分 0.005 以內的視為一樣好，其中取單盤分數最高的。
* 用 `last.pt`（學習率退火到 0 的最後模型）。v2026-10-22 想順便比 `best.pt`，但「練完了沒」誤用了 best.pt 的步數，
  所有 best.pt 都被當成沒練完而略過（v2026-10-23 已修正：一律看 last.pt）。r06 的 best.pt 在 172,000 步、
  和 last.pt 只差 8,000 步的退火，而且 best 是挑過的（偏高），所以這裡不再比 best.pt，省一半時間。
* **還沒練完的實驗會自動略過**（r07 練完後再跑一次這格，就會把它加進來比）。
* k 比 24 與 0（每一手都用）；都加 8 向對稱（TTA 在每個實驗都穩定加分）。
* 讓子棋的處理方式每個候選各自決定：有 `--handicap fix` 訓練的模型（r07）照它訓練時的設定，
  舊模型（r06）照第 6.0 節讓子棋檢查的建議；不是 `off` 時表上會標「讓子 …」，8-B 會照著推論。
* 算過的組合存在 `checkpoints/choose_cache.json`，重跑只算新的。
* **官方測試題沒有讓子棋（HD≥2）**，所以 v2026-11-04c 起這裡的驗證也拿掉讓子棋（驗證玩家 5,187 盤裡的 308 盤），
  分數才和測試題同一種棋；要保留就在指令後面加 `--keep-handicap-games`。

**第一次上傳（11/04，v2026-11-04b）**：r06 last.pt、每一手都用 + 8 向對稱、聚合 τ=2 β=0.25，
這格估 **0.6285**，Public **0.6269**（33 隊第 11）——本機估計和排行榜只差 0.002，之後可以放心照這格挑。

**r07 練完之後（11/05，v2026-11-04c，驗證拿掉讓子棋、4,879 盤）**：測試分布模擬題 / 單盤，都是 + 8 向對稱——
r06 k=24 **0.6443** / 0.446 · r06 k=全部 0.6426 / 0.451 · r06+r07 k=全部 0.6313 / 0.453 · r07 k=24 0.6217 / 0.443。
**r07 沒有幫上忙**：單盤和 r06 差不多，但模擬題低 0.02～0.025，一起用也比 r06 單獨低。
讓子棋上兩個模型各自用訓練時的處理方式（r06 `off`、r07 `fix-actual`）分數也差不多（308 盤：0.407 vs 0.415），
所以讓子棋還原本身影響很小，r07 比較弱主要是換初始權重的隨機差異。
照這格的挑法交的是 r06 k=全部、τ=2.5（和第一次只差 7 題），Public **0.6294**（55 隊第 18）。

之前的紀錄：r02 + r03 + r04 一起 0.5725 / 0.418，比 r04 單獨還差（弱模型把平均拉低）；
r04 + r05 一起 0.5911 / 0.434，和 r05 單獨（0.5953 / 0.433）差不多。
v2026-10-22（測試分布、k=24+TTA、last.pt）：**r06 0.5974 / 0.443** · r05 + r06 0.5939 / 0.440 · r05 0.5857 / 0.439。
所以這裡放 r06、r07 和它們的組合；r05 只放在三個一起的組合裡看看。"""),
    ("code", "R05, R06 = 'r05_policy_ch192_b10_k8_sym8', 'r06_policy_ch192_b10_k8_sym8_180k'\n"
             "CANDIDATES = [R06, RUN, f'{R06}+{RUN}', f'{R05}+{R06}+{RUN}']   # 一個 = 單一模型；用 + 連起來 = ensemble\n"
             "cands = ' '.join(dict.fromkeys(CANDIDATES))\n"
             "!python -m src.choose_submission --data /content/data/train --ckpt-dir \"{PROJ}/checkpoints\" \\\n"
             "    --candidates {cands} --which last --k 24 0 --tta d4"),

    ("md", """## 8. 推論並產生 submission（11/04 測試資料開放後）

**官方時程**（教學投影片 2026/10 版）：報名到 **11/03 23:59** · Public Test 提交 **11/04 11:00 ~ 11/24 23:59** ·
結果發佈 11/25 16:00 · 上傳報告 11/26 ~ 12/06。最終名次看 **Private**（賽後才公布），Public 只當「有沒有傳錯版本」的檢查，
不要每天照 Public 分數調參——要交哪一份由第 7.6 節的本機驗證決定。

1. 把官方的 Rank 測試檔 public 與 private 兩份（README 叫 `rank_prediction_test_public.csv` / `..._private.csv`，
   教學投影片寫作 `rank_test_public.csv` / `rank_test_private.csv`，兩種檔名都可以）
   放到 Drive 的 `比賽/AICUP2026_Go/raw_official/tests/`
2. 先跑「打包測試題」那格（測試題還沒放進來時，第 8 節每一格都會直接跳過，不會出錯）
3. 再依你要交哪一份，跑 **8-A（保底方案）** 或 **8-B（CNN）**
4. 最後**一定要跑 8-C**：逐條對照官方上傳格式檢查，**通過才會產生並下載 `submission_rank.csv`**

官方規定（任何一條不符整份不計分）：UTF-8、含表頭、逗號分隔；欄位 `question_id, pred_rank`；
public + private 共 800 題，不可缺題、重複或出現未知題號；`pub_` / `priv_` 前綴原樣照抄；
`pred_rank` 只能是 `D C B A 1D 2D 3D 4D 5D 6D`（大寫）；**題目順序要和測試檔一致**（public 在前、private 在後）。
8-C 會逐條檢查，順序不對時上傳用的副本會自動照官方順序重排。"""),
    ("code", "# 打包兩份測試題，並複製到本機\n"
             "T = f'{PROJ}/raw_official/tests'\n"
             "tests_ready = all(rank_test_file(s) for s in ['public', 'private'])\n"
             "if not tests_ready:\n"
             "    print('官方測試題還沒放進', T, '，第 8 節先跳過（測試題釋出後再跑）')\n"
             "    if os.path.isdir(T):\n"
             "        print('（目前資料夾裡有：', sorted(os.listdir(T)), '）')\n"
             "else:\n"
             "    for split in ['public', 'private']:\n"
             "        src = rank_test_file(split)\n"
             "        print('測試檔：', os.path.basename(src))\n"
             "        dst = f'{PROJ}/packed/test_{split}'\n"
             "        loc = f'/content/data/test_{split}'\n"
             "        !python -m src.sgf_to_packed --input \"{src}\" --out \"{dst}\"\n"
             "        !mkdir -p \"{loc}\" && cp -ru \"{dst}/.\" \"{loc}/\""),
    ("code", "# 8-A 保底方案的 submission（不需要 CNN；測試資料開放當天先交這份確認流程）\n"
             "T = f'{PROJ}/raw_official/tests'\n"
             "if not all(rank_test_file(s) for s in ['public', 'private']):\n"
             "    print('（測試題還沒放進來，這格跳過）')\n"
             "else:\n"
             "    from datetime import datetime\n"
             "    stamp = datetime.now().strftime('%Y%m%d_%H%M')\n"
             "    out = f'{PROJ}/predictions/submission_task2_rank__gbdt_r01__{stamp}.csv'\n"
             "    !python -m src.feature_baseline_rank --data /content/data/train \\\n"
             "        --out \"{PROJ}/checkpoints/gbdt_r01\" \\\n"
             "        --predict /content/data/test_public /content/data/test_private \\\n"
             "        --submission \"{out}\"\n"
             "    print('接著跑 8-C 檢查並下載')"),
    ("code", "# 8-B CNN 的 submission：public 與 private 分別推論，再合併成一份\n"
             "# 要交的模型與推論設定來自第 7.6 節寫的 submission_choice.json；還沒跑 7.6 時用下面的預設值\n"
             "CHOICE = f'{PROJ}/checkpoints/submission_choice.json'\n"
             "if os.path.exists(CHOICE):\n"
             "    ch = json.load(open(CHOICE, encoding='utf-8'))\n"
             "    SUBMIT_RUNS, WHICH = ch['runs'], ch['which']\n"
             "    K_INFER, TTA, TAU, BETA = ch['k'], ch['tta'], ch['tau'], ch['beta']\n"
             "    HCP = ch.get('handicap', 'off')   # 讓子棋處理方式（v2026-10-23 以前的選擇沒有這一項 = off）\n"
             "    print(f\"照第 7.6 節的選擇（{ch['chosen_at']}）：測試分布模擬題 {ch['q_final']:.4f}、單盤 {ch['score_bayes']:.4f}\")\n"
             "else:\n"
             "    SUBMIT_RUNS, WHICH = ['r06_policy_ch192_b10_k8_sym8_180k'], 'last'\n"
             "    K_INFER, TTA, TAU, BETA = 24, 'd4', 1.0, 0.0\n"
             "    HCP = 'auto'\n"
             "    print('還沒跑第 7.6 節，先用預設：r06 的 last.pt、每盤 24 手 + 8 向對稱、不校準')\n"
             "print('模型：', ' + '.join(SUBMIT_RUNS), f'（{WHICH}.pt）| k={K_INFER or \"全部\"} tta={TTA} τ={TAU:g} β={BETA:g} 讓子棋={HCP}')\n"
             "T = f'{PROJ}/raw_official/tests'\n"
             "if not all(rank_test_file(s) for s in ['public', 'private']):\n"
             "    print('（測試題還沒放進來，這格跳過）')\n"
             "else:\n"
             "    import pandas as pd\n"
             "    from datetime import datetime\n"
             "    NAME = '+'.join(SUBMIT_RUNS) + ('' if WHICH == 'last' else f'_{WHICH}')\n"
             "    ckpts = ' '.join(f'\"{PROJ}/checkpoints/{r}/{WHICH}.pt\"' for r in SUBMIT_RUNS)\n"
             "    for split in ['public', 'private']:\n"
             "        cmd = (f'python -m src.predict_rank --data /content/data/test_{split} --ckpt {ckpts} '\n"
             "               f'--out \"{PROJ}/predictions/{NAME}_{split}.csv\" --k {K_INFER} --tta {TTA} '\n"
             "               f'--tau {TAU} --beta {BETA} --handicap {HCP} --by-set --cache-dir \"{PROJ}/predictions/.predcache\"')\n"
             "        !{cmd}\n"
             "    parts = [pd.read_csv(f'{PROJ}/predictions/{NAME}_{s}.csv', dtype=str, keep_default_na=False)\n"
             "             for s in ['public', 'private']]\n"
             "    stamp = datetime.now().strftime('%Y%m%d_%H%M')\n"
             "    out = f'{PROJ}/predictions/submission_task2_rank__{NAME}__{stamp}.csv'\n"
             "    pd.concat(parts, ignore_index=True).to_csv(out, index=False, encoding='utf-8', lineterminator='\\n')\n"
             "    print('已合併 ->', out)\n"
             "    print('接著跑 8-C 檢查並下載')"),
    ("code", "# 8-C 上傳前檢查：逐條對照官方上傳格式說明。通過才產生 submission_rank.csv 並下載\n" + CHECK_SRC),

    ("md", """## 9. 備註

**換執行階段 / 斷線 / 隔天再來**：一定要**從第 0 節重跑**（第 0 節設定的路徑變數、
工作目錄在斷線後都會消失）。如果看到 `{PROJ}` 原封不動出現在錯誤訊息裡，就是忘了跑第 0 節。
接著跑第 4 節（複製資料到本機），然後直接跑你要的那一節。

**程式碼更新**：新版的 zip 和 notebook 檔名都帶版本（`_v日期`），兩個的版本要一樣。zip 上傳到「比賽」資料夾即可，
舊版 zip 可以留著，第 0 節會自動用版本最新的那個並重新安裝；notebook 比程式碼新的時候，第 0 節會直接停下來提醒你換 zip。
請不要直接改 `code/` 裡的檔案，重新安裝時會被覆蓋。

**Drive 空間**：每個 CNN 實驗約 0.2GB。實驗多了可以刪掉不用的資料夾，
`experiments.json` 裡的紀錄會留著。

**A100 額度**：正式訓練時 `--max-hours` 建議 4~5，讓它自己收工存檔，比被 Colab 中途砍掉安全。"""),

    ("md", """## 10. 試跑：KataGo 人類棋風模型（A100 約 30～40 分鐘）

**為什麼做**：r07 證明「同樣的 CNN 換 seed 重練」幫不上忙（第 7.6 節）。KataGo 的人類棋風模型
`b18c384nbt-humanv0` 用大量真人棋譜訓練，可以指定要模仿的棋力（`rank_20k`～`rank_9d`），
回答「這個棋力的人在這個局面會下哪裡」——和 r04～r06 的做法一樣，但模型大得多、資料多得多。
文獻回顧（`docs/prior_work_survey.md` §2.4）也把「多棋力的落子機率」列為最強的一類特徵。

**做法**：每盤取目標玩家 24 手，對 16 個棋力各問一次「實際那一手的機率」，當特徵進分類器，
在驗證玩家上（按玩家分 5 折）和 r06 比。這一節**只試跑、不產生 submission**；
「KataGo + r06」比 r06 高 0.01 以上，才值得做正式版（訓練玩家的特徵約 3 小時 + 測試題約 20 分鐘）。

**外部資源（報告要揭露）**
* KataGo v1.18.2（Linux CUDA 12.8 + cuDNN 9.8 版）：https://github.com/lightvector/KataGo
* 模型 `b18c384nbt-humanv0.bin.gz`（KataGo v1.15.0 釋出）：KataGo Neural Network License（MIT 類，要附版權與授權聲明），
  https://katagotraining.org/network_license/
* 只用網路的原始落子機率（maxVisits=1，不搜尋）；兩個檔案都存在 Drive 的 `AICUP2026_Go/external/katago/`，第一次會自動下載。

**怎麼跑**：先跑第 0、1、4 節，再照順序按這四格。
1. 安裝：缺的 NVIDIA 函式庫會用 pip 裝到 `/content/katago/pylibs`（約 1GB，不動 PyTorch 用的版本）。最後一行要看到 KataGo 的版本。
2. 自我檢查：要看到「座標正確」「profile 有作用」，以及一秒幾個局面（決定後面要跑多久）。
3. 驗證玩家的特徵：4,879 盤 × 24 手 × 16 個棋力，約 190 萬次查詢；每 500 盤存一次，斷線後重跑會接著做。
4. 評估：印出四種的分數。r06 那一列要和第 7.6 節表上「r06 k=全部 + TTA」一樣（**0.6426**），代表比較的基準相同。"""),
    ("code", "# 10.1 安裝 KataGo 與人類棋風模型（下載檔存在 Drive，之後的 session 不用重下載）\n"
             "!python -m src.katago_setup --dir /content/katago --cache \"{PROJ}/external/katago\"\n"
             "KG = '/content/katago/katago.sh'\n"
             "KG_MODEL = f'{PROJ}/external/katago/b18c384nbt-humanv0.bin.gz'"),
    ("code", "# 10.2 自我檢查：訓練集的前 50 盤、rank_20k 與 rank_9d\n"
             "!python -m src.katago_features --check --data /content/data/train --katago {KG} --model \"{KG_MODEL}\" \\\n"
             "    --limit 50 --k 24 --threads 128 --batch 128 --max-inflight 1024"),
    ("code", "# 10.3 驗證玩家的特徵（約 190 萬次查詢）\n"
             "R06 = 'r06_policy_ch192_b10_k8_sym8_180k'\n"
             "KG_VAL = f'{PROJ}/katago/val_pilot16_k24'\n"
             "!python -m src.katago_features --data /content/data/train --split val \\\n"
             "    --ckpt \"{PROJ}/checkpoints/{R06}/last.pt\" --out \"{KG_VAL}\" \\\n"
             "    --katago {KG} --model \"{KG_MODEL}\" --profiles pilot16 --k 24 \\\n"
             "    --threads 128 --batch 128 --max-inflight 1024"),
    ("code", "# 10.4 評估：KataGo、r06、兩者一起\n"
             "!python -m src.katago_eval --data /content/data/train --features \"{KG_VAL}\" \\\n"
             "    --ckpt \"{PROJ}/checkpoints/{R06}/last.pt\""),

    ("md", """## 11. 對手的棋也當證據（11.1 約 5～8 分鐘；11.2 約 10～15 分鐘）

**為什麼做**：r07 和 KataGo 都是「單盤分數變好、同一位玩家多盤合起來卻沒變好」——瓶頸是某些玩家整體被判錯等級。
原本每盤只看目標玩家自己下的手；但線上對弈通常配對棋力相近的人，**對手下得像幾段**也透露了目標玩家的棋力，
而且每盤的對手都不同，剛好分散「同一位玩家」的誤差。

**做法**：r06 在驗證玩家的每盤上，各算一次「目標玩家的手」和「對手的手」的每盤 log 機率，
用 `(1 − a) × 目標 + a × 對手` 出題計分（和第 7.6 節同一套），a = 0 那一列就是原本的 r06（**0.6425**，核對用）。
讓先的棋弱的一方執黑，所以另外列出「讓先時把對手的等級平移一級」（只參考，正式推論不用）。
誠實估計：玩家分兩半，一半挑 a 與聚合 τβ、另一半計分，重複 300 次取平均；**比 a = 0 高 0.01 以上**才做正式推論。

**11/05 的結果（L4）**：對手的估計等級和目標玩家幾乎一樣（和真實等級的相關 0.850 vs 0.851）。
a = 0.8 最好：測試分布模擬題 **0.6682**（a = 0 是 0.6425；只看對手 0.6674），誠實估計 **+0.023**、300 次分半沒有一次變差。
單盤分數反而略降（0.4515 → 0.4469）——進步來自「每盤的對手不同、誤差互相抵消」，不是單盤判得更準。讓先平移在 a ≥ 0.4 都比較差。

**怎麼跑**：先跑第 0、1、4 節與第 8 節的「打包測試題」那格，再照順序按 11.1 → 11.2 → 11.3。
11.2 的「目標玩家」那一半會直接用第 8 節算過的快取，只需要多算對手的手。"""),
    ("code", "# 11.1 對手的棋：r06 在驗證玩家上各算一次目標玩家與對手（結果存 Drive，重跑秒回）\n"
             "R06 = 'r06_policy_ch192_b10_k8_sym8_180k'\n"
             "!python -m src.opponent_eval --data /content/data/train \\\n"
             "    --ckpt \"{PROJ}/checkpoints/{R06}/last.pt\" --out \"{PROJ}/opponent/{R06}\""),
    ("code", "# 11.2 正式推論：每盤 = (1 − a) × 目標玩家 + a × 對手（a、τ、β 來自 11.1 的結果檔）\n"
             "R06 = 'r06_policy_ch192_b10_k8_sym8_180k'\n"
             "OPP = f'{PROJ}/opponent/{R06}/opponent_eval__{R06}.json'\n"
             "CHOICE = f'{PROJ}/checkpoints/submission_choice.json'\n"
             "T = f'{PROJ}/raw_official/tests'\n"
             "if not os.path.exists(OPP):\n"
             "    print('先跑 11.1')\n"
             "elif not all(rank_test_file(s) for s in ['public', 'private']):\n"
             "    print('（測試題還沒放進來，這格跳過）')\n"
             "else:\n"
             "    rec = json.load(open(OPP, encoding='utf-8'))['recommended']\n"
             "    if not rec['worth_it']:\n"
             "        print('11.1 判斷不值得（誠實估計進步不到 0.01），這格不產生 submission；照第 8 節交原本的')\n"
             "    else:\n"
             "        import pandas as pd\n"
             "        from datetime import datetime\n"
             "        A, TAU, BETA = rec['opponent_weight'], rec['tau'], rec['beta']\n"
             "        ch = json.load(open(CHOICE, encoding='utf-8')) if os.path.exists(CHOICE) else {}\n"
             "        HCP = ch.get('handicap', 'off') if ch.get('runs') == [R06] else 'auto'   # 和第 8 節一樣，目標玩家才能用快取\n"
             "        print(f\"對手權重 a={A:g}、τ={TAU:g}、β={BETA:g}、讓子棋={HCP}｜驗證：測試分布模擬題 {rec['q_final']:.4f}\"\n"
             "              f\"（只看目標玩家 {rec['base_q_final']:.4f}；誠實估計 {rec['honest_gain']:+.4f}）\")\n"
             "        NAME = f'{R06}_opp{A:g}'\n"
             "        for split in ['public', 'private']:\n"
             "            cmd = (f'python -m src.predict_rank --data /content/data/test_{split} '\n"
             "                   f'--ckpt \"{PROJ}/checkpoints/{R06}/last.pt\" --out \"{PROJ}/predictions/{NAME}_{split}.csv\" '\n"
             "                   f'--k 0 --tta d4 --tau {TAU} --beta {BETA} --handicap {HCP} --opponent-weight {A} '\n"
             "                   f'--by-set --cache-dir \"{PROJ}/predictions/.predcache\"')\n"
             "            !{cmd}\n"
             "        parts = [pd.read_csv(f'{PROJ}/predictions/{NAME}_{s}.csv', dtype=str, keep_default_na=False)\n"
             "                 for s in ['public', 'private']]\n"
             "        stamp = datetime.now().strftime('%Y%m%d_%H%M')\n"
             "        out = f'{PROJ}/predictions/submission_task2_rank__{NAME}__{stamp}.csv'\n"
             "        pd.concat(parts, ignore_index=True).to_csv(out, index=False, encoding='utf-8', lineterminator='\\n')\n"
             "        print('已合併 ->', out)\n"
             "        print('接著跑 11.3 檢查並下載')"),
    ("code", "# 11.3 上傳前檢查（和 8-C 同一格）：通過才產生 submission_rank.csv 並下載\n" + CHECK_SRC),

    ("md", """## 12. 訓練時也看對手的手：從 r06 微調（r08）

**為什麼做**：第 11 節證明對手的手是很強的證據（只看對手 0.6674 > 只看目標玩家 0.6425），
但 r06 是在「只看目標玩家的手」上訓練的：拿它判斷對手，等於假設「對手的棋力 = 目標玩家的棋力」。
r08 直接學「從這盤棋**雙方**的手，判斷目標玩家是幾級」：訓練時每盤取 8 手、不分顏色（平均一半是對手的），
標籤還是目標玩家的等級——線上對弈的配對誤差（對手比目標強或弱一點）也一起學進去；可以學的局面也多一倍。

**做法**：從 r06 的 last.pt 開始微調 30,000 步（學習率 3e-4，其他設定和 r06 一樣），
練完和 r06、r07 一起比「哪幾個模型 × 對手權重多少」（12.3）。訓練時的 eval 仍然只看目標玩家的手（和 r01～r07 同一把尺），
所以 eval 分數不一定變高；要看的是 12.3 的表。

**時間**：A100 約 50～60 分鐘（r06 這個大小 91 ms/step）；12.2 約 15 分鐘；12.4 視挑到的模型而定（每個新模型、每份測試題、每一方 A100 約 5～6 分鐘）。

**怎麼跑**：先跑第 0、1、4 節與第 8 節的「打包測試題」那格，再照順序按 12.1 → 12.5。
12.3 判斷「維持目前交的」時，12.4 不會產生 submission。"""),
    ("code", "# 12.1 r08：從 r06 微調、訓練取雙方的手（斷線後再按一次會續訓；練完再按會直接跳過）\n"
             "R06 = 'r06_policy_ch192_b10_k8_sym8_180k'\n"
             "R08 = 'r08_policy_ch192_b10_k8_sym8_both_ft30k'\n"
             "!python -m src.train_rank --data /content/data/train \\\n"
             "    --ckpt \"{PROJ}/checkpoints/{R08}\" --init-from \"{PROJ}/checkpoints/{R06}/last.pt\" --train-side both \\\n"
             "    --steps 30000 --warmup 1000 --batch-games 96 --k 8 \\\n"
             "    --ch 192 --blocks 10 --lr 3e-4 --soft-alpha 0.3 --loss-level game \\\n"
             "    --model policy --augment d4 --workers 8 \\\n"
             "    --eval-every 2000 --save-every 1000 --max-hours 3"),
    ("code", "# 12.2 r07、r08 在驗證玩家上各算一次目標玩家與對手（和 11.1 同一套；結果存 Drive，重跑秒回）\n"
             "R07 = 'r07_policy_ch192_b10_k8_sym8_180k_s1_hcp'\n"
             "for R in [R07, R08]:\n"
             "    !python -m src.opponent_eval --data /content/data/train \\\n"
             "        --ckpt \"{PROJ}/checkpoints/{R}/last.pt\" --out \"{PROJ}/opponent/{R}\" | tail -32"),
    ("code", "# 12.3 哪幾個模型 × 對手權重多少（不用 GPU，約 1～2 分鐘）；和目前交的 r06 + a=0.8 比\n"
             "!python -m src.opponent_combo --data /content/data/train --ckpt-dir \"{PROJ}/checkpoints\" \\\n"
             "    --opp-dir \"{PROJ}/opponent\" --runs {R06} {R07} {R08} --current {R06}:0.8"),
    ("code", "# 12.4 照 12.3 的結果推論 public 與 private 並合併（每個模型、每一方各自快取，算過的不重算）\n"
             "COMBO = f'{PROJ}/opponent/combo_choice.json'\n"
             "CHOICE = f'{PROJ}/checkpoints/submission_choice.json'\n"
             "T = f'{PROJ}/raw_official/tests'\n"
             "if not os.path.exists(COMBO):\n"
             "    print('先跑 12.3')\n"
             "elif not all(rank_test_file(s) for s in ['public', 'private']):\n"
             "    print('（測試題還沒放進來，這格跳過）')\n"
             "else:\n"
             "    rec = json.load(open(COMBO, encoding='utf-8'))['recommended']\n"
             "    if not rec['switch']:\n"
             "        print(f\"12.3 判斷維持目前交的（{rec['current']}；誠實估計 {rec['honest_gain_vs_current']:+.4f}），這格不產生 submission\")\n"
             "    else:\n"
             "        import pandas as pd\n"
             "        from datetime import datetime\n"
             "        RUNS, A, TAU, BETA = rec['runs'], rec['opponent_weight'], rec['tau'], rec['beta']\n"
             "        HCP = json.load(open(CHOICE, encoding='utf-8')).get('handicap', 'auto') if os.path.exists(CHOICE) else 'auto'\n"
             "        print(f\"模型 {' + '.join(RUNS)}｜對手權重 a={A:g}、τ={TAU:g}、β={BETA:g}、讓子棋={HCP}\"\n"
             "              f\"｜驗證：測試分布模擬題 {rec['q_final']:.4f}（目前交的 {rec['current_q_final']:.4f}；誠實估計 {rec['honest_gain_vs_current']:+.4f}）\")\n"
             "        NAME = '+'.join(r.split('_')[0] for r in RUNS) + f'_opp{A:g}'\n"
             "        ckpts = ' '.join(f'\"{PROJ}/checkpoints/{r}/last.pt\"' for r in RUNS)\n"
             "        for split in ['public', 'private']:\n"
             "            cmd = (f'python -m src.predict_rank --data /content/data/test_{split} --ckpt {ckpts} '\n"
             "                   f'--out \"{PROJ}/predictions/{NAME}_{split}.csv\" '\n"
             "                   f'--k 0 --tta d4 --tau {TAU} --beta {BETA} --handicap {HCP} --opponent-weight {A} '\n"
             "                   f'--by-set --cache-dir \"{PROJ}/predictions/.predcache\"')\n"
             "            !{cmd}\n"
             "        parts = [pd.read_csv(f'{PROJ}/predictions/{NAME}_{s}.csv', dtype=str, keep_default_na=False)\n"
             "                 for s in ['public', 'private']]\n"
             "        stamp = datetime.now().strftime('%Y%m%d_%H%M')\n"
             "        out = f'{PROJ}/predictions/submission_task2_rank__{NAME}__{stamp}.csv'\n"
             "        pd.concat(parts, ignore_index=True).to_csv(out, index=False, encoding='utf-8', lineterminator='\\n')\n"
             "        print('已合併 ->', out)\n"
             "        print('接著跑 12.5 檢查並下載')"),
    ("code", "# 12.5 上傳前檢查（和 8-C 同一格）：通過才產生 submission_rank.csv 並下載\n" + CHECK_SRC),

    ("md", """## 13. 階段 A：每一手的細節特徵 + 分類器（11/06 起）

**為什麼做**：題目給的盤數變多，分數卻漲得很慢（驗證玩家：10 盤 0.673、20 盤 0.687，把一位玩家的 25 盤全用上也只有 0.707）。
主辦單位實驗室的論文（Kuboki et al., AIIDE 2025）在類似的野狐資料上 20 盤有 91.7% 準確率；他們把「實際那一手在各棋力 policy 下的機率」
整理成特徵再交給分類器判斷，我們現在只把每盤每個等級的平均 log 機率直接相加，沒有用到「哪個階段、哪種手」的分布。

**13.1（GPU）**：r06 對驗證玩家與兩份測試題，**雙方**每一手都算（k=全部、8 向對稱）：等級 log 機率、各等級 policy 對實際那一手的機率、
是不是第一選擇、熵；存成每一手的原始檔（之後加新特徵不用重算 GPU），並整理成每盤 186 維特徵。
驗證玩家那一份會核對「目標玩家每盤平均 log 機率」和第 11.1 節的快取一致（要看到「一致」）。

**時間**：A100 約 16 分鐘（3 份資料 × 雙方）。先跑第 0、1、4 節與第 8 節的「打包測試題」那格。

**11/06 的結果**：每盤分類器（LR、LightGBM）單盤 0.447 → 0.473，題目分數卻掉到 0.61～0.62；
**等級共用權重**（每個等級的分數 = Σ 權重 × 該等級的特徵，權重只有幾個）在驗證玩家上 +0.013～+0.017，
但巢狀交叉驗證的誠實估計只有 +0.007——能拿來學的只有 198 位驗證玩家。

**13.2～13.4（v2026-11-06b）**：從訓練玩家每個等級抽 200 位、每人最多 25 盤（約 4.8 萬盤；r06 訓練時看過這些玩家），
在他們身上學權重、挑特徵組（按玩家分 5 折），再到 198 位驗證玩家上**誠實**計分，和目前交的 r06 + a=0.8 比。
進步超過 0.01 才產生 submission。13.2 A100 約 50 分鐘，13.3 只用 CPU 約 5～10 分鐘。"""),
    ("code", "# 13.1 每一手的細節特徵：驗證玩家 + 兩份測試題（結果存 Drive，重跑秒回）\n"
             "R06 = 'r06_policy_ch192_b10_k8_sym8_180k'\n"
             "META = f'{PROJ}/meta/{R06}'\n"
             "CK = f'{PROJ}/checkpoints/{R06}/last.pt'\n"
             "!python -m src.move_features --data /content/data/train --ckpt \"{CK}\" --out \"{META}\" --split val \\\n"
             "    --check-cache \"{PROJ}/opponent/{R06}/lp_target__{R06}.npz\"\n"
             "for split in ['public', 'private']:\n"
             "    !python -m src.move_features --data /content/data/test_{split} --ckpt \"{CK}\" --out \"{META}\" \\\n"
             "        --split all --tag test_{split}"),
    ("code", "# 13.2 訓練玩家抽樣：每個等級 200 位、每人最多 25 盤（A100 約 50 分鐘；存 Drive，重跑秒回）\n"
             "!python -m src.move_features --data /content/data/train --ckpt \"{CK}\" --out \"{META}\" \\\n"
             "    --split train-sample --players-per-rank 200 --games-per-player 25"),
    ("code", "# 13.3 在訓練玩家上學權重、在驗證玩家上誠實計分；進步超過 0.01 才產生 submission（只用 CPU）\n"
             "from datetime import datetime\n"
             "SUB = f\"{PROJ}/predictions/submission_task2_rank__r06_meta_tied__{datetime.now().strftime('%Y%m%d_%H%M')}.csv\"\n"
             "!python -m src.meta_tied --fit \"{META}/feats_train-sample__{R06}.npz\" --eval \"{META}/feats_val__{R06}.npz\" \\\n"
             "    --out \"{META}\" --test \"{META}/feats_test_public__{R06}.npz\" \"{META}/feats_test_private__{R06}.npz\" \\\n"
             "    --submission \"{SUB}\"\n"
             "if os.path.exists(SUB):\n"
             "    out = SUB\n"
             "    print('接著跑 13.4 檢查並下載')\n"
             "else:\n"
             "    print('判斷不值得（或還沒有測試題特徵），沒有產生 submission')"),
    ("code", "# 13.4 上傳前檢查（和 8-C 同一格）：通過才產生 submission_rank.csv 並下載\n" + CHECK_SRC),

    ("md", """## 14. 階段 B：保留玩家，在「沒看過的玩家」上學怎麼合併證據（11/07 起）

**為什麼做**：13.3 是在訓練玩家身上學權重，r06 訓練時看過他們，所以他們的 lp 特別準、學到的權重偏向這批玩家
（--fit 交叉驗證 0.73，到了驗證玩家只剩 0.68）；挑哪一組特徵也被這個偏差帶歪。
**r09 = r06 的設定原封不動**（同樣的驗證玩家、同樣的初始權重），只多**保留每個等級 80 位玩家（約 800 位）完全不訓練**，
在這批玩家身上學權重：沒有偏差，--fit 上的交叉驗證也變成可信的估計。學到的權重有兩種用法：
① r09 的特徵 + 權重；② **r06 的特徵 + 同一組權重**（r06 多看了這約 1 成的資料）。
兩種都在 198 位驗證玩家上誠實計分，並和**目前交的**（v2026-11-06b 的設定，Public 0.7139）配對比較；
比目前交的進步超過 0.005 才產生 submission。

**時間**：14.1 A100 約 5 小時（r06 是 4.6 小時；L4 約慢 2.5～3 倍）；14.2 A100 約 30～40 分鐘；14.3 只用 CPU 約 5～10 分鐘。

**怎麼跑**：先跑第 0、1、4 節、複製訓練資料那格與第 8 節「打包測試題」那格，再按 14.1 → 14.4（可以一次排好）。
* 14.1 開頭要看到「**保留玩家：約 800 位 / 拿掉 … 盤**」，驗證集那行要和 r06 一樣（**200 位玩家 / 5187 盤**）。
* 斷線、額度用完：把 14.1 原封不動再按一次會續訓；練完再按會直接跳過。14.2 會先確認 r09 練完才開始算。"""),
    ("code", "# 14.1 r09 = r06 的設定 + 每個等級保留 80 位玩家不訓練（斷線後再按一次會續訓；練完再按會直接跳過）\n"
             "R06 = 'r06_policy_ch192_b10_k8_sym8_180k'\n"
             "R09 = 'r09_policy_ch192_b10_k8_sym8_180k_ho80'\n"
             "!python -m src.train_rank --data /content/data/train \\\n"
             "    --ckpt \"{PROJ}/checkpoints/{R09}\" \\\n"
             "    --steps 180000 --batch-games 96 --k 8 \\\n"
             "    --ch 192 --blocks 10 --lr 1e-3 --soft-alpha 0.3 --loss-level game \\\n"
             "    --model policy --augment d4 --workers 8 \\\n"
             "    --eval-every 2000 --save-every 1000 --max-hours 20 \\\n"
             "    --holdout-per-rank 80 --holdout-games-per-player 25"),
    ("code", "# 14.2 r09 的每一手細節特徵：保留玩家、驗證玩家、兩份測試題（結果存 Drive，重跑秒回）\n"
             "import torch\n"
             "R06, R09 = 'r06_policy_ch192_b10_k8_sym8_180k', 'r09_policy_ch192_b10_k8_sym8_180k_ho80'\n"
             "META9, META6 = f'{PROJ}/meta/{R09}', f'{PROJ}/meta/{R06}'\n"
             "CK9 = f'{PROJ}/checkpoints/{R09}/last.pt'\n"
             "step9 = torch.load(CK9, map_location='cpu', weights_only=False)['step'] if os.path.exists(CK9) else 0\n"
             "if step9 < 180000:\n"
             "    print(f'r09 還沒練完（{step9} / 180000 步）：先把 14.1 再按一次練完')\n"
             "else:\n"
             "    !python -m src.move_features --data /content/data/train --ckpt \"{CK9}\" --out \"{META9}\" --split holdout\n"
             "    !python -m src.move_features --data /content/data/train --ckpt \"{CK9}\" --out \"{META9}\" --split val\n"
             "    for split in ['public', 'private']:\n"
             "        !python -m src.move_features --data /content/data/test_{split} --ckpt \"{CK9}\" --out \"{META9}\" \\\n"
             "            --split all --tag test_{split}"),
    ("code", "# 14.3 在保留玩家上學權重；r09、r06 各套一次，在驗證玩家上和目前交的比（只用 CPU）\n"
             "from datetime import datetime\n"
             "R06, R09 = 'r06_policy_ch192_b10_k8_sym8_180k', 'r09_policy_ch192_b10_k8_sym8_180k_ho80'\n"
             "META9, META6 = f'{PROJ}/meta/{R09}', f'{PROJ}/meta/{R06}'\n"
             "SUB = f\"{PROJ}/predictions/submission_task2_rank__phaseB_tied__{datetime.now().strftime('%Y%m%d_%H%M')}.csv\"\n"
             "!python -m src.meta_tied --fit \"{META9}/feats_holdout__{R09}.npz\" --eval \"{META9}/feats_val__{R09}.npz\" \\\n"
             "    --out \"{META9}\" --eval-alt \"{META6}/feats_val__{R06}.npz\" \\\n"
             "    --test \"{META9}/feats_test_public__{R09}.npz\" \"{META9}/feats_test_private__{R09}.npz\" \\\n"
             "    --test-alt \"{META6}/feats_test_public__{R06}.npz\" \"{META6}/feats_test_private__{R06}.npz\" \\\n"
             "    --current \"{META6}/meta_tied_choice.json\" --current-eval \"{META6}/feats_val__{R06}.npz\" \\\n"
             "    --submission \"{SUB}\"\n"
             "if os.path.exists(SUB):\n"
             "    out = SUB\n"
             "    print('接著跑 14.4 檢查並下載')\n"
             "else:\n"
             "    globals().pop('out', None)\n"
             "    print('判斷不值得換（或還沒有特徵），沒有產生 submission；目前交的維持不變')"),
    ("code", "# 14.4 上傳前檢查（和 8-C 同一格）：通過才產生 submission_rank.csv 並下載\n" + CHECK_SRC),

    ("md", """## 15. r10：模型加大、練更久（11/08 起）

**為什麼做**：到目前為止真正有效的進步都來自模型本身（r05 模型加大 +0.0085、r06 練久一點 +0.0125）；
換 seed（r07）、雙方一起訓練（r08）、合併方式（階段 A／B）都沒有明顯幫助——第 14 節的結論是「合併證據這條路大概到頂」。
r06 到最後每 2 萬步還有 +0.005 的進步、過擬合 +0.017，模型還沒學飽，所以 r10 同時加大與練久：
**通道 192 → 256、10 → 12 層（計算量約 2.1 倍）、18 萬 → 24 萬步**，其他和 r06 一樣（全部訓練玩家，不保留）。

合併權重直接用第 14 節在**保留玩家**上學的那一組（14.3 證明可以搬到別的模型上用：r09 學、套到 r06 比 r09 自己還好），
不用再保留玩家、也不用重學。15.3 和目前交的（v2026-11-06b 的設定）配對比較，進步超過 0.005 才產生 submission。

**時間**：15.1 A100 約 13～14 小時（約 195 ms/step；Colab Pro+ 可以關分頁背景跑）；15.2 A100 約 15～20 分鐘；15.3 CPU 約 5～10 分鐘。

**怎麼跑**：先跑第 0、1、4 節、複製訓練資料那格與第 8 節「打包測試題」那格，再按 15.1 → 15.4（可以一次排好）。
15.1 開頭的 `ms/step` 乘上 240,000 就是總時間；驗證集那行要是 **200 位玩家 / 5187 盤**（和 r06 一樣）。
斷線、額度用完：15.1 原封不動再按一次會續訓。15.2 會先確認 r10 練完才開始算。
**第 14 節要先跑過**（15.3 用到 r09 的保留玩家特徵；結果都在 Drive 上，不用重跑）。"""),
    ("code", "# 15.1 r10：通道 256、12 層、24 萬步，全部訓練玩家（斷線後再按一次會續訓；練完再按會直接跳過）\n"
             "R10 = 'r10_policy_ch256_b12_k8_sym8_240k'\n"
             "!python -m src.train_rank --data /content/data/train \\\n"
             "    --ckpt \"{PROJ}/checkpoints/{R10}\" \\\n"
             "    --steps 240000 --batch-games 96 --k 8 \\\n"
             "    --ch 256 --blocks 12 --lr 1e-3 --soft-alpha 0.3 --loss-level game \\\n"
             "    --model policy --augment d4 --workers 8 \\\n"
             "    --eval-every 2000 --save-every 1000 --max-hours 20"),
    ("code", "# 15.2 r10 的每一手細節特徵：驗證玩家 + 兩份測試題（結果存 Drive，重跑秒回）\n"
             "import torch\n"
             "R06, R09, R10 = ('r06_policy_ch192_b10_k8_sym8_180k', 'r09_policy_ch192_b10_k8_sym8_180k_ho80',\n"
             "                 'r10_policy_ch256_b12_k8_sym8_240k')\n"
             "META6, META9, META10 = f'{PROJ}/meta/{R06}', f'{PROJ}/meta/{R09}', f'{PROJ}/meta/{R10}'\n"
             "CK10 = f'{PROJ}/checkpoints/{R10}/last.pt'\n"
             "step10 = torch.load(CK10, map_location='cpu', weights_only=False)['step'] if os.path.exists(CK10) else 0\n"
             "if step10 < 240000:\n"
             "    print(f'r10 還沒練完（{step10} / 240000 步）：先把 15.1 再按一次練完')\n"
             "else:\n"
             "    !python -m src.move_features --data /content/data/train --ckpt \"{CK10}\" --out \"{META10}\" --split val\n"
             "    for split in ['public', 'private']:\n"
             "        !python -m src.move_features --data /content/data/test_{split} --ckpt \"{CK10}\" --out \"{META10}\" \\\n"
             "            --split all --tag test_{split}"),
    ("code", "# 15.3 保留玩家上學的權重套到 r10，在驗證玩家上和目前交的比（只用 CPU）\n"
             "from datetime import datetime\n"
             "R06, R09, R10 = ('r06_policy_ch192_b10_k8_sym8_180k', 'r09_policy_ch192_b10_k8_sym8_180k_ho80',\n"
             "                 'r10_policy_ch256_b12_k8_sym8_240k')\n"
             "META6, META9, META10 = f'{PROJ}/meta/{R06}', f'{PROJ}/meta/{R09}', f'{PROJ}/meta/{R10}'\n"
             "SUB = f\"{PROJ}/predictions/submission_task2_rank__r10_tied__{datetime.now().strftime('%Y%m%d_%H%M')}.csv\"\n"
             "!python -m src.meta_tied --fit \"{META9}/feats_holdout__{R09}.npz\" --eval \"{META9}/feats_val__{R09}.npz\" \\\n"
             "    --out \"{META10}\" --eval-alt \"{META10}/feats_val__{R10}.npz\" \\\n"
             "    --test \"{META9}/feats_test_public__{R09}.npz\" \"{META9}/feats_test_private__{R09}.npz\" \\\n"
             "    --test-alt \"{META10}/feats_test_public__{R10}.npz\" \"{META10}/feats_test_private__{R10}.npz\" \\\n"
             "    --current \"{META6}/meta_tied_choice.json\" --current-eval \"{META6}/feats_val__{R06}.npz\" \\\n"
             "    --submission \"{SUB}\"\n"
             "if os.path.exists(SUB):\n"
             "    out = SUB\n"
             "    print('接著跑 15.4 檢查並下載')\n"
             "else:\n"
             "    globals().pop('out', None)\n"
             "    print('判斷不值得換（或還沒有特徵），沒有產生 submission；目前交的維持不變')"),
    ("code", "# 15.4 上傳前檢查（和 8-C 同一格）：通過才產生 submission_rank.csv 並下載\n" + CHECK_SRC),
    ("md", """## 16. 棋譜重疊檢查（v2026-11-09，只用 CPU、不訓練、不產生 submission）

**要回答的問題**：測試題裡的棋，有沒有同一盤也出現在訓練集？競賽一的說明寫「查詢棋譜與候選棋譜……兩者互斥
（不會同一盤棋兩邊都出現）」，表示官方原始資料裡同一盤棋可能**分別記在對局雙方名下**；競賽二沒提。
如果有，訓練集那一筆會帶著對手（或同一位玩家）的等級，這是目前模型完全沒用到的資訊——
**但這算不算合理使用要先想清楚（可能要問主辦單位），這一節只負責量有多少，不改任何預測。**

本機已先查過：兩份測試題 1 萬盤、加上競賽一的題目與候選 9 萬盤，彼此之間**沒有任何一盤**手順相同。

印出三件事：(1) 訓練集內部同一盤出現幾次、是不是雙方各記一次；(2) 驗證玩家的棋有多少也記在別的玩家名下
（之後若要評估這個訊號值多少，就用這些）；(3) 兩份測試題各有多少盤在訓練集找得到、是對手那一方還是同一方。
結果存在 Drive 的 `overlap/`。

**怎麼跑**：執行階段選 CPU 就夠（不花 GPU 額度）；先跑第 0、1 節、複製訓練資料那格與第 8 節「打包測試題」那格，再按 16.1。約 2～4 分鐘。"""),
    ("code", "# 16.1 測試題 vs 訓練集：同一盤棋（手順完全相同）出現幾次（只用 CPU）\n"
             "!python -m src.game_overlap --train /content/data/train \\\n"
             "    --tests /content/data/test_public /content/data/test_private \\\n"
             "    --out \"{PROJ}/overlap\" --min-len 20"),
    ("md", """## 17. 目前交的「各半合併版」（11/09 12:47 上傳，Public 0.7111）——重現用

B'（第 13 節，r06 特徵）和 r10+H（第 15 節，r10 特徵）各自算出每題 10 個等級的 log 機率，各取一半相加，再貝氏決策。
驗證玩家 198 位 / 15,760 題：B' 0.6800、r10+H 0.6856、各半 **0.6856**（比 B' +0.0056 ± 0.0044）。
11/09 交的那份是在本機用同樣的特徵檔算的；這一格在 Colab 重算一次，**產生的檔要和上傳的那份逐字相同**
（md5 `f9b01cf48bd4af2e2f7c5ab1021720c0`）。只用 CPU、幾秒鐘；需要第 13.1、15.2、15.3 的結果（都在 Drive 上）。"""),
    ("code", "# 17.1 合併版：B'（r06）＋ r10+H 各半（只用 CPU）\n"
             "import hashlib\n"
             "from datetime import datetime\n"
             "R06, R10 = 'r06_policy_ch192_b10_k8_sym8_180k', 'r10_policy_ch256_b12_k8_sym8_240k'\n"
             "META6, META10 = f'{PROJ}/meta/{R06}', f'{PROJ}/meta/{R10}'\n"
             "SUB = f\"{PROJ}/predictions/submission_task2_rank__blend_r06tied_r10tied__{datetime.now().strftime('%Y%m%d_%H%M')}.csv\"\n"
             "!python -m src.meta_blend \\\n"
             "    --member \"{META6}/meta_tied_choice.json\" \"{META6}/feats_val__{R06}.npz\" \\\n"
             "             \"{META6}/feats_test_public__{R06}.npz\" \"{META6}/feats_test_private__{R06}.npz\" \\\n"
             "    --member \"{META10}/meta_tied_choice.json\" \"{META10}/feats_val__{R10}.npz\" \\\n"
             "             \"{META10}/feats_test_public__{R10}.npz\" \"{META10}/feats_test_private__{R10}.npz\" \\\n"
             "    --weights 0.5 0.5 --submission \"{SUB}\"\n"
             "if os.path.exists(SUB):\n"
             "    md5 = hashlib.md5(open(SUB, 'rb').read()).hexdigest()\n"
             "    print('md5', md5, '（和 11/09 上傳的', '相同' if md5 == 'f9b01cf48bd4af2e2f7c5ab1021720c0' else '不同！先別交', '）')\n"
             "    out = SUB"),
    ("md", """## 18. CNN 沒看到的資訊：讓子方向、KataGo 每一手損失幾目（v2026-11-10）

**為什麼**：第 16 節確認資料沒有重複的棋；剩下的誤差多半是「每位玩家固定偏一級」，要再進步得加**新的資訊**。
* **讓子方向**：讓先／讓子時，目標玩家是讓人的一方（比對手強）還是被讓的一方。我們的「對手證據」假設對手和目標玩家同級，
  讓子棋正好違反這個假設。驗證玩家上先試（係數在同一批人身上交叉驗證）：+0.004 ± 0.003。
* **KataGo 每一手損失幾目**：用 KataGo **標準網路**評估每個局面的目差，一手的損失 = 下之前 − 下之後（下的人的角度）。
  第 10 節試的人類棋風模型量的是「像不像某個棋力的人」，和 CNN 重複；這裡量的是「下得準不準」，另外終局目差可以近似勝負。

每盤一個小的邏輯迴歸（特徵 → 10 級）在**保留玩家**（第 14 節，r09 沒看過的 800 位）上學，加到目前交的合併版上；
係數也在保留玩家上學，驗證玩家只用來誠實計分。比目前交的進步超過 0.005 才產生 submission。

**18.1 只用 CPU**（讓子方向，不需要 KataGo）：先跑第 0、1 節、複製訓練資料那格與第 8 節「打包測試題」那格。
**18.2、18.3 要 A100**：KataGo 標準網路 kata1-b28c512nbt（約 0.3 GB，存 Drive 的 `external/katago/`），
約 3.5 萬盤 × 220 手 ≈ 770 萬個局面（每個局面一次網路評估、不搜尋），預估 1～2 小時；斷線後同一格再按會從沒算完的那一塊接著算。
18.4 合併並判斷要不要換（只用 CPU），18.5 上傳前檢查。

外部資源（報告要揭露）：KataGo（https://github.com/lightvector/KataGo）、網路 kata1-b28c512nbt-s13255194368-d5935380940
（https://katagotraining.org/，KataGo Neural Network License：https://katagotraining.org/network_license/）。"""),
    ("code", "# 18.1 只加讓子方向（只用 CPU，約 1 分鐘）：保留玩家上學、驗證玩家上和目前交的合併版比\n"
             + EXTRA_DEF +
             "!python -m src.meta_extra {EXTRA_ARGS} --out \"{PROJ}/meta/extra_hcap\""),
    ("code", "# 18.2 安裝 KataGo 與標準網路（A100；下載檔存 Drive，之後秒回）\n"
             "!python -m src.katago_setup --dir /content/katago --cache \"{PROJ}/external/katago\" --net b28\n"
             "KG = '/content/katago/katago.sh'\n"
             "KG_STD = f'{PROJ}/external/katago/kata1-b28c512nbt-s13255194368-d5935380940.bin.gz'"),
    ("code", "# 18.3 每個局面的目差：驗證玩家 → 兩份測試題 → 保留玩家（A100，1～2 小時；斷線後再按會接著算）\n"
             "R06, R09 = 'r06_policy_ch192_b10_k8_sym8_180k', 'r09_policy_ch192_b10_k8_sym8_180k_ho80'\n"
             "META6, META9 = f'{PROJ}/meta/{R06}', f'{PROJ}/meta/{R09}'\n"
             "KL = f'{PROJ}/katago_loss'\n"
             "JOBS = [('/content/data/train', f'{META6}/feats_val__{R06}.npz', 'val'),\n"
             "        ('/content/data/test_public', f'{META6}/feats_test_public__{R06}.npz', 'test_public'),\n"
             "        ('/content/data/test_private', f'{META6}/feats_test_private__{R06}.npz', 'test_private'),\n"
             "        ('/content/data/train', f'{META9}/feats_holdout__{R09}.npz', 'holdout')]\n"
             "for data, gf, name in JOBS:\n"
             "    print('==', name)\n"
             "    !python -m src.katago_loss --data {data} --games-from \"{gf}\" --out \"{KL}/{name}\" \\\n"
             "        --katago {KG} --model \"{KG_STD}\" --threads 64 --batch 64"),
    ("code", "# 18.4 讓子方向 + KataGo：保留玩家上學、驗證玩家上和目前交的合併版比；進步超過 0.005 才產生 submission（只用 CPU）\n"
             "from datetime import datetime\n"
             + EXTRA_DEF +
             "KL = f'{PROJ}/katago_loss'\n"
             "SUB = f\"{PROJ}/predictions/submission_task2_rank__blend_extra__{datetime.now().strftime('%Y%m%d_%H%M')}.csv\"\n"
             "!python -m src.meta_extra {EXTRA_ARGS} --fit-loss \"{KL}/holdout\" --eval-loss \"{KL}/val\" \\\n"
             "    --test-loss \"{KL}/test_public\" \"{KL}/test_private\" --out \"{PROJ}/meta/extra\" --submission \"{SUB}\"\n"
             "if os.path.exists(SUB):\n"
             "    out = SUB\n"
             "    print('接著跑 18.5 檢查並下載')\n"
             "else:\n"
             "    globals().pop('out', None)\n"
             "    print('判斷不值得換，沒有產生 submission；目前交的維持不變')"),
    ("code", "# 18.5 上傳前檢查（和 8-C 同一格）：通過才產生 submission_rank.csv 並下載\n" + CHECK_SRC),
    ("md", """## 19. r11：再練一個 CNN，三個合併（v2026-11-10c）

**為什麼**：第 16～18 節確認資料沒有漏洞、讓子方向和 KataGo 都沒有提供 CNN 以外的資訊，剩下能動的只有 CNN 本身。
r10（加大、練久）在同一組權重下比 r06 +0.0027 ± 0.0042，訓練中的評估反而略低（最後 5 次 0.594 vs 0.602），可能是過擬合
（r06 時量到訓練玩家比驗證玩家高 0.017）。所以 r11 = **r10 的架構，權重衰減 1e-4 → 5e-4（AdamW、cosine 學習率：整段訓練累積約縮 6%，原本約 1%）**、
換初始化 seed（`--init-seed 1`；驗證玩家的切法不變），其他完全一樣。
合併：B'（r06）＋ r10＋保留玩家權重 ＋ r11＋同一組權重，三個各 1/3，和目前交的（前兩個各半）配對比較，**進步超過 0.005 才產生 submission**。
誠實的預期：+0.000～+0.004（r06、r10 平均時沒有進步），所以多半不會換；但如果 r11 單獨比 r10 好，就是過擬合的證據。

**時間**：19.1 A100 約 10～11 小時（r10 實測 153 ms/step × 24 萬步；可以關分頁背景跑）；19.2 A100 約 25 分鐘；19.3 只用 CPU。
**怎麼跑**：先跑第 0、1 節、複製訓練資料那格與第 8 節「打包測試題」那格，再按 19.1 → 19.4（可以一次排好）。
驗證集那行要是 **200 位玩家 / 5187 盤**（和 r06、r10 一樣）。斷線：19.1 原封不動再按一次會續訓；19.2 會先確認 r11 練完。"""),
    ("code", "# 19.1 r11：r10 的架構 + 權重衰減 5e-4 + init-seed 1（斷線後再按一次會續訓；練完再按會直接跳過）\n"
             "R11 = 'r11_policy_ch256_b12_k8_sym8_240k_wd5e-4'\n"
             "!python -m src.train_rank --data /content/data/train \\\n"
             "    --ckpt \"{PROJ}/checkpoints/{R11}\" \\\n"
             "    --steps 240000 --batch-games 96 --k 8 \\\n"
             "    --ch 256 --blocks 12 --lr 1e-3 --wd 5e-4 --soft-alpha 0.3 --loss-level game \\\n"
             "    --model policy --augment d4 --workers 8 --init-seed 1 \\\n"
             "    --eval-every 2000 --save-every 1000 --max-hours 20"),
    ("code", "# 19.2 r11 的每一手細節特徵：驗證玩家 + 兩份測試題（結果存 Drive，重跑秒回）\n"
             "import torch\n"
             "R11 = 'r11_policy_ch256_b12_k8_sym8_240k_wd5e-4'\n"
             "META11 = f'{PROJ}/meta/{R11}'\n"
             "CK11 = f'{PROJ}/checkpoints/{R11}/last.pt'\n"
             "step11 = torch.load(CK11, map_location='cpu', weights_only=False)['step'] if os.path.exists(CK11) else 0\n"
             "if step11 < 240000:\n"
             "    print(f'r11 還沒練完（{step11} / 240000 步）：先把 19.1 再按一次練完')\n"
             "else:\n"
             "    !python -m src.move_features --data /content/data/train --ckpt \"{CK11}\" --out \"{META11}\" --split val\n"
             "    for split in ['public', 'private']:\n"
             "        !python -m src.move_features --data /content/data/test_{split} --ckpt \"{CK11}\" --out \"{META11}\" \\\n"
             "            --split all --tag test_{split}"),
    ("code", "# 19.3 三個合併 vs 目前交的（前兩個各半）：進步超過 0.005 才產生 submission（只用 CPU）\n"
             "from datetime import datetime\n"
             "R06, R10, R11 = ('r06_policy_ch192_b10_k8_sym8_180k', 'r10_policy_ch256_b12_k8_sym8_240k',\n"
             "                 'r11_policy_ch256_b12_k8_sym8_240k_wd5e-4')\n"
             "META6, META10, META11 = f'{PROJ}/meta/{R06}', f'{PROJ}/meta/{R10}', f'{PROJ}/meta/{R11}'\n"
             "SUB = f\"{PROJ}/predictions/submission_task2_rank__blend3_r06_r10_r11__{datetime.now().strftime('%Y%m%d_%H%M')}.csv\"\n"
             "!python -m src.meta_blend \\\n"
             "    --member \"{META6}/meta_tied_choice.json\" \"{META6}/feats_val__{R06}.npz\" \\\n"
             "             \"{META6}/feats_test_public__{R06}.npz\" \"{META6}/feats_test_private__{R06}.npz\" \\\n"
             "    --member \"{META10}/meta_tied_choice.json\" \"{META10}/feats_val__{R10}.npz\" \\\n"
             "             \"{META10}/feats_test_public__{R10}.npz\" \"{META10}/feats_test_private__{R10}.npz\" \\\n"
             "    --member \"{META10}/meta_tied_choice.json\" \"{META11}/feats_val__{R11}.npz\" \\\n"
             "             \"{META11}/feats_test_public__{R11}.npz\" \"{META11}/feats_test_private__{R11}.npz\" \\\n"
             "    --baseline-members 2 --submission \"{SUB}\"\n"
             "if os.path.exists(SUB):\n"
             "    out = SUB\n"
             "    print('接著跑 19.4 檢查並下載')\n"
             "else:\n"
             "    globals().pop('out', None)\n"
             "    print('沒有產生 submission；目前交的維持不變')"),
    ("code", "# 19.4 上傳前檢查（和 8-C 同一格）：通過才產生 submission_rank.csv 並下載\n" + CHECK_SRC),

    ("md", """## 20. 強度分數模型：另一種證據（v2026-11-11）

> **實測（11/11，A100 訓練 1 小時 40 分＋特徵 35 分）：沒有幫助，不用再跑。** β 和等級的相關 0.92，單獨用 0.6315（cls 0.6391、兩個都用 0.6426；目前交的 0.6856）；
> 加到目前交的合併版：**+0.0002 ± 0.0020**（cls 是 +0.0000），沒過 0.005 的門檻，沒有產生 submission。
> 原因：每位玩家「標籤 − 估出來的等級」的固定偏差，強度分數和 r09 的直接頭幾乎一樣（相關 0.97～0.99）——換一種目標函數讀同一批棋，讀到的是同一件事。接著看第 21 節。

**為什麼**：11/10 排行榜前段已經到 0.75～0.78（我們 0.7111），而且確認測試題的玩家不在訓練集裡、官方檔案沒有其他資訊可用，
所以差距只能來自「從棋譜裡讀出更多」。拆開來看，現在的證據裡**目標玩家自己的手**帶著很大的個人棋風偏差
（每位玩家的固定誤差 1.16 級；對手每盤換人，只有 0.67 級）——r06～r11 都是「這一手像哪個等級的人會下的」，棋風不典型的人就會被看錯。

**做法**（Chen et al., ICLR 2025 的 strength estimator；主辦單位的 Kuboki et al., AIIDE 2025 把它加在各等級落子似然上，10 盤 +6.1、20 盤 +4.0 個百分點）：
* 網路對每一手打一個**強度分數 β**（主幹看得到這一手）。
* 一個 batch = 5 份名單，每份名單每個等級一格、每格 16 手，來自**同等級的 8 位不同玩家**；
  β 在每一格**平均之後**才算損失（listwise Bradley-Terry：只要求各等級的平均照等級排好），所以沒有壓力去記住哪一位玩家。
* 另外保留 10 級的分類頭（cls），同樣是平均之後才算損失。
* 主幹從 **r09** 的權重開始（同架構；r09 沒看過保留玩家和驗證玩家），保留玩家、驗證玩家的切法完全一樣。

**怎麼判斷有沒有用**：20.3 在**保留玩家**（約 800 位）上學「怎麼把 β／cls 加到目前交的合併版」，用哪一種也只看保留玩家的交叉驗證；
198 位驗證玩家完全沒參與，和目前交的合併版配對比較，**進步超過 0.005 才產生 submission**。
誠實的預期：不確定（文獻的資料是每盤都有當時的段位，我們是每位玩家一個標籤）；沒過門檻就不換。

**時間**：20.1 A100 約 1.5～2 小時（6 萬步，約 95 ms/step）；20.2 A100 約 30～40 分鐘；20.3 只用 CPU 約 3 分鐘。
**怎麼跑**：先跑第 0、1 節、複製訓練資料那格與第 8 節「打包測試題」那格，再按 20.1 → 20.4（可以一次排好）。
* 第 14、15、17 節要先跑過（用到 r09 的 checkpoint 與保留玩家特徵、r06／r10 的特徵與權重；都在 Drive 上，不用重跑）。
* 20.1 開頭要看到「**保留玩家…：800 位 / 拿掉 101800 盤**」（和 r09 一樣）「[init] 主幹與直接頭來自 …r09…」，val 是 **200 位玩家**。
* 每 2,000 步印一次：β 和等級的相關、β 與 cls 各自的模擬測試題分數。斷線：20.1 原封不動再按一次會續訓。"""),
    ("code", "# 20.1 強度分數模型 s01：r09 的主幹 + 跨玩家聚合的 Bradley-Terry 損失（斷線後再按一次會續訓；練完再按會直接跳過）\n"
             "R09 = 'r09_policy_ch192_b10_k8_sym8_180k_ho80'\n"
             "S01 = 's01_score_ch192_b10_m16_60k_ho80'\n"
             "CK9 = f'{PROJ}/checkpoints/{R09}/last.pt'\n"
             "if not os.path.exists(CK9):\n"
             "    print('找不到 r09 的 checkpoint：', CK9, '（第 14 節要先跑過）')\n"
             "else:\n"
             "    !python -m src.train_strength --data /content/data/train \\\n"
             "        --ckpt \"{PROJ}/checkpoints/{S01}\" --init-from \"{CK9}\" \\\n"
             "        --ch 192 --blocks 10 --steps 60000 --lists 5 --m 16 --plies-per-game 2 \\\n"
             "        --lr 3e-4 --soft-alpha 0.3 --augment d4 --workers 8 \\\n"
             "        --eval-every 2000 --save-every 1000 --max-hours 6 \\\n"
             "        --holdout-per-rank 80 --holdout-games-per-player 25"),
    ("code", "# 20.2 強度特徵：保留玩家、驗證玩家、兩份測試題（雙方每一手、8 向對稱；結果存 Drive，重跑秒回）\n"
             "import torch\n"
             "S01 = 's01_score_ch192_b10_m16_60k_ho80'\n"
             "METAS = f'{PROJ}/meta/{S01}'\n"
             "CKS = f'{PROJ}/checkpoints/{S01}/last.pt'\n"
             "stepS = torch.load(CKS, map_location='cpu', weights_only=False)['step'] if os.path.exists(CKS) else 0\n"
             "if stepS < 60000:\n"
             "    print(f's01 還沒練完（{stepS} / 60000 步）：先把 20.1 再按一次練完')\n"
             "else:\n"
             "    !python -m src.strength_features --data /content/data/train --ckpt \"{CKS}\" --out \"{METAS}\" --split holdout\n"
             "    !python -m src.strength_features --data /content/data/train --ckpt \"{CKS}\" --out \"{METAS}\" --split val\n"
             "    for split in ['public', 'private']:\n"
             "        !python -m src.strength_features --data /content/data/test_{split} --ckpt \"{CKS}\" --out \"{METAS}\" \\\n"
             "            --split all --tag test_{split}"),
    ("code", "# 20.3 把強度分數加到目前交的合併版：保留玩家上學、驗證玩家上誠實計分；進步超過 0.005 才產生 submission（只用 CPU）\n"
             "from datetime import datetime\n"
             "R06, R09, R10 = ('r06_policy_ch192_b10_k8_sym8_180k', 'r09_policy_ch192_b10_k8_sym8_180k_ho80',\n"
             "                 'r10_policy_ch256_b12_k8_sym8_240k')\n"
             "S01 = 's01_score_ch192_b10_m16_60k_ho80'\n"
             "META6, META9, META10, METAS = f'{PROJ}/meta/{R06}', f'{PROJ}/meta/{R09}', f'{PROJ}/meta/{R10}', f'{PROJ}/meta/{S01}'\n"
             "SUB = f\"{PROJ}/predictions/submission_task2_rank__blend_r06_r10_plus_strength__{datetime.now().strftime('%Y%m%d_%H%M')}.csv\"\n"
             "if not os.path.exists(f'{METAS}/sfeats_test_private__{S01}.npz'):\n"
             "    print('強度特徵還沒算完：先跑 20.2')\n"
             "else:\n"
             "    !python -m src.meta_strength \\\n"
             "        --fit-feats \"{META9}/feats_holdout__{R09}.npz\" --fit-choice \"{META10}/meta_tied_choice.json\" \\\n"
             "        --fit-sfeats \"{METAS}/sfeats_holdout__{S01}.npz\" \\\n"
             "        --member \"{META6}/meta_tied_choice.json\" \"{META6}/feats_val__{R06}.npz\" \\\n"
             "                 \"{META6}/feats_test_public__{R06}.npz\" \"{META6}/feats_test_private__{R06}.npz\" \\\n"
             "        --member \"{META10}/meta_tied_choice.json\" \"{META10}/feats_val__{R10}.npz\" \\\n"
             "                 \"{META10}/feats_test_public__{R10}.npz\" \"{META10}/feats_test_private__{R10}.npz\" \\\n"
             "        --weights 0.5 0.5 --eval-sfeats \"{METAS}/sfeats_val__{S01}.npz\" \\\n"
             "        --test-sfeats \"{METAS}/sfeats_test_public__{S01}.npz\" \"{METAS}/sfeats_test_private__{S01}.npz\" \\\n"
             "        --out \"{METAS}\" --submission \"{SUB}\"\n"
             "if os.path.exists(SUB):\n"
             "    out = SUB\n"
             "    print('接著跑 20.4 檢查並下載')\n"
             "else:\n"
             "    globals().pop('out', None)\n"
             "    print('沒有產生 submission；目前交的維持不變')"),
    ("code", "# 20.4 上傳前檢查（和 8-C 同一格）：通過才產生 submission_rank.csv 並下載\n" + CHECK_SRC),

    ("md", """## 21. 三個合併 + 等級平移（v2026-11-11c）

> **正式結果（11/11 下午，CPU）：過門檻，已上傳。** 驗證 0.6856 → **0.6962（+0.0106 ± 0.0048）**，和本機預跑逐位元相同；
> 2026-11-11 15:48 上傳 AIdea，**Public 0.7209**（原本 0.7111），排名 28 → 24／119。**現在交的就是這一份**，不用再跑；
> 之後的候選要和這一份比。Public 只有 400 題，這個變化不能當成證明。

**為什麼**：第 20 節確認「換一種方式讀棋」讀到的是同一件事，剩下的誤差主要是「標籤 ≠ 這位玩家的棋看起來的等級」。
但模型輸出裡有幾個**純量**和這個差距有關：控制了估出來的等級之後，**目標玩家的手越好猜**（在 10 個等級的 policy 下平均 log 機率越高），標籤越高
（每位玩家用全部的盤算偏相關：保留玩家 794 位 +0.11、驗證玩家 198 位 +0.26）。

**做法**（`src/meta_shift.py`）：每題的 log 機率改成 `L[k] + (F·w) × (k − 4.5)`——F·w > 0 整題往高等級推、< 0 往低等級推。
* F = 每題各盤平均的 7 個純量（雙方的「好不好猜」、第一選擇命中率、policy 的熵，以及雙方估出來的等級差），每個特徵檔先在自己的棋上標準化。
* w 在**保留玩家**（794 位）上學；用哪幾個純量、L2 多大也只看保留玩家的交叉驗證。198 位驗證玩家完全沒參與。
* L = 三個合併（B'（r06）＋ r10 ＋ r11，各 1/3；第 19 節單獨看是 +0.0021 ± 0.0023，沒過門檻）。
* 和目前交的（前兩個各半）配對比較，**進步超過 0.005 才產生 submission**。

**本機預跑的結果**（保留玩家特徵用的是 float16 的副本，這裡用 Drive 上的原檔重算，數字可能差在第 4 位）：
驗證 0.6856 → **0.6962（+0.0106 ± 0.0048）**；其中三個合併 +0.0021、平移 +0.0085 ± 0.0043；保留玩家交叉驗證（只算平移）+0.0051 ± 0.0031。
5／10／15／20 盤的題目都有進步（+0.009～+0.015）；800 題測試題裡有 66 題的答案會變，全部只差一級。

**誠實的提醒**：這個方向是分析時同時看了保留玩家和驗證玩家才找到的，所以驗證玩家的 +0.0106 略偏樂觀，保留玩家交叉驗證的 +0.005 比較保守；
真正的進步估計在 **+0.005～+0.010** 之間（Public 只有 400 題，單次分數的誤差約 ±0.02，上傳後的分數不能拿來判斷）。

**時間**：只用 CPU，約 1 分鐘。**怎麼跑**：第 0、1 節 → 21.1 → 21.2（不用複製訓練資料；用到的特徵檔都在 Drive 上，第 15、17、19 節跑過就有）。"""),
    ("code", "# 21.1 三個合併 + 等級平移 vs 目前交的（前兩個各半）：進步超過 0.005 才產生 submission（只用 CPU，約 1 分鐘）\n"
             "from datetime import datetime\n"
             "R06, R09, R10, R11 = ('r06_policy_ch192_b10_k8_sym8_180k', 'r09_policy_ch192_b10_k8_sym8_180k_ho80',\n"
             "                      'r10_policy_ch256_b12_k8_sym8_240k', 'r11_policy_ch256_b12_k8_sym8_240k_wd5e-4')\n"
             "META6, META9, META10, META11 = (f'{PROJ}/meta/{R06}', f'{PROJ}/meta/{R09}', f'{PROJ}/meta/{R10}', f'{PROJ}/meta/{R11}')\n"
             "SHIFT = f'{PROJ}/meta/shift_r06_r10_r11'\n"
             "SUB = f\"{PROJ}/predictions/submission_task2_rank__blend3_shift__{datetime.now().strftime('%Y%m%d_%H%M')}.csv\"\n"
             "need = [f'{META9}/feats_holdout__{R09}.npz', f'{META6}/meta_tied_choice.json', f'{META10}/meta_tied_choice.json',\n"
             "        f'{META11}/feats_test_private__{R11}.npz']\n"
             "miss = [p for p in need if not os.path.exists(p)]\n"
             "if miss:\n"
             "    print('缺這些檔（第 15、17、19 節要先跑過）：', miss)\n"
             "else:\n"
             "    !python -m src.meta_shift \\\n"
             "        --fit-feats \"{META9}/feats_holdout__{R09}.npz\" --fit-choice \"{META10}/meta_tied_choice.json\" \\\n"
             "        --member \"{META6}/meta_tied_choice.json\" \"{META6}/feats_val__{R06}.npz\" \\\n"
             "                 \"{META6}/feats_test_public__{R06}.npz\" \"{META6}/feats_test_private__{R06}.npz\" \\\n"
             "        --member \"{META10}/meta_tied_choice.json\" \"{META10}/feats_val__{R10}.npz\" \\\n"
             "                 \"{META10}/feats_test_public__{R10}.npz\" \"{META10}/feats_test_private__{R10}.npz\" \\\n"
             "        --member \"{META10}/meta_tied_choice.json\" \"{META11}/feats_val__{R11}.npz\" \\\n"
             "                 \"{META11}/feats_test_public__{R11}.npz\" \"{META11}/feats_test_private__{R11}.npz\" \\\n"
             "        --baseline-members 2 --out \"{SHIFT}\" --submission \"{SUB}\"\n"
             "if os.path.exists(SUB):\n"
             "    out = SUB\n"
             "    print('接著跑 21.2 檢查並下載')\n"
             "else:\n"
             "    globals().pop('out', None)\n"
             "    print('沒有產生 submission；目前交的維持不變')"),
    ("code", "# 21.2 上傳前檢查（和 8-C 同一格）：通過才產生 submission_rank.csv 並下載\n" + CHECK_SRC),

    ("md", """## 22. KataGo 人類棋風網路當主幹（v2026-11-12）

**為什麼做**：到第 21 節為止，讀棋的主幹都是我們從頭練的 CNN。KataGo 的人類棋風網路（b18c384nbt-humanv0）看過的人類對局遠多於這份資料，
本機用官方測試題量過：它**不經任何訓練**，實際那一手就有 54% 是它的第一選擇。第 10 節只拿它現成的輸出當特徵，沒有幫助，
原因是它的段位刻度對不上這份資料（D 最像 6 級、6D 最像 2 段）。這一節改成**把它當主幹，用比賽的 100 萬盤微調成這份資料的 10 個等級**，
做法和 r04 起的「依等級模仿落子」完全一樣，只是主幹換掉——這是目前唯一有機會進步超過 0.01 的方向，但也可能沒有效果。

**做法**（`src/kata_model.py`、`src/kata_board.py`）
* 輸入換成 KataGo 自己的 22 個盤面平面 + 19 個全域數值（含征子），用 numba 照官方程式改寫，和官方 Python 逐格核對過（6.6 萬個真實局面零誤差）。
* 每個等級的落點分數 = KataGo 原本的人類落子分數 + 等級各自的修正（從 0 開始）；評估、每盤特徵、合併證據都沿用原本的程式。
* 和 r09 一樣每個等級保留 80 位玩家不訓練（同一批 794 位），之後在他們身上學怎麼合併。
* 階段一：主幹凍結，只練新的頭（看現成的特徵有多少訊號）。階段二：接著階段一，整個主幹一起練（主幹的學習率是頭的 0.2 倍）。

**時間（A100）**：22.1 約 5 分鐘（會印出實測的速度與估計時間，**先看這格的輸出再決定要不要跑後面**）；
22.2、22.3、22.4 的時間以 22.1 印出來的為準（預估：階段一 0.5 小時內、階段二 6～10 小時、特徵 1～3 小時）。

**怎麼跑**：第 0、1 節 → 複製訓練資料那格 → 第 8 節「打包測試題」那格 → 22.1。22.2 之後每一格斷線再按一次都會接著做。

外部資源（報告要揭露）：KataGo v1.15.3 的 python 程式（MIT 授權）與 b18c384nbt-humanv0.ckpt（KataGo Neural Network License）。"""),
    ("code", "# 22.1 準備 KataGo 的程式與權重（存 Drive，之後秒回），再檢查對齊與速度（約 5 分鐘）\n"
             "K1, K2 = 'k01_kata_b18_frozen_ho80', 'k02_kata_b18_ft_ho80'\n"
             "KCACHE = f'{PROJ}/katago'\n"
             "KCKPT = f'{KCACHE}/b18c384nbt-humanv0.ckpt'\n"
             "os.environ['KATAGO_PY'] = '/content/KataGo/python'\n"
             "!python -m src.kata_setup --cache \"{KCACHE}\"\n"
             "!python -m src.kata_check --data /content/data/train --kata-ckpt \"{KCKPT}\""),
    ("code", "# 22.2 階段一：主幹凍結，只練新的頭（斷線後再按一次會續訓；練完再按會直接跳過）\n"
             "K1, K2 = 'k01_kata_b18_frozen_ho80', 'k02_kata_b18_ft_ho80'\n"
             "KCACHE = f'{PROJ}/katago'; KCKPT = f'{KCACHE}/b18c384nbt-humanv0.ckpt'\n"
             "os.environ['KATAGO_PY'] = '/content/KataGo/python'\n"
             "!python -m src.kata_setup --cache \"{KCACHE}\" | tail -3\n"
             "!python -m src.train_rank --data /content/data/train \\\n"
             "    --ckpt \"{PROJ}/checkpoints/{K1}\" \\\n"
             "    --model kata --kata-ckpt \"{KCKPT}\" --kata-unfreeze 0 \\\n"
             "    --steps 3000 --warmup 300 --batch-games 96 --k 8 \\\n"
             "    --lr 1e-3 --soft-alpha 0.3 --loss-level game --augment d4 --workers 8 \\\n"
             "    --eval-every 1000 --save-every 500 --max-hours 1.5 \\\n"
             "    --holdout-per-rank 80 --holdout-games-per-player 25"),
    ("code", "# 22.3 階段二：接著階段一，整個主幹一起練（斷線後再按一次會續訓；練完再按會直接跳過）\n"
             "K1, K2 = 'k01_kata_b18_frozen_ho80', 'k02_kata_b18_ft_ho80'\n"
             "KCACHE = f'{PROJ}/katago'\n"
             "os.environ['KATAGO_PY'] = '/content/KataGo/python'\n"
             "!python -m src.kata_setup --cache \"{KCACHE}\" | tail -3\n"
             "if not os.path.exists(f'{PROJ}/checkpoints/{K1}/last.pt'):\n"
             "    print('階段一（22.2）還沒跑')\n"
             "else:\n"
             "    !python -m src.train_rank --data /content/data/train \\\n"
             "        --ckpt \"{PROJ}/checkpoints/{K2}\" --init-from \"{PROJ}/checkpoints/{K1}/last.pt\" \\\n"
             "        --model kata --kata-unfreeze -1 --kata-lr-mult 0.2 \\\n"
             "        --steps 60000 --warmup 2000 --batch-games 64 --k 8 \\\n"
             "        --lr 5e-4 --soft-alpha 0.3 --loss-level game --augment d4 --workers 8 \\\n"
             "        --eval-every 2000 --save-every 1000 --max-hours 12 \\\n"
             "        --holdout-per-rank 80 --holdout-games-per-player 25"),
    ("code", "# 22.4 階段二模型的每一手細節特徵：保留玩家、驗證玩家、兩份測試題（結果存 Drive，重跑秒回）\n"
             "import torch\n"
             "K2 = 'k02_kata_b18_ft_ho80'\n"
             "KCACHE = f'{PROJ}/katago'\n"
             "os.environ['KATAGO_PY'] = '/content/KataGo/python'\n"
             "!python -m src.kata_setup --cache \"{KCACHE}\" | tail -3\n"
             "CKK, METAK = f'{PROJ}/checkpoints/{K2}/last.pt', f'{PROJ}/meta/{K2}'\n"
             "stepk = torch.load(CKK, map_location='cpu', weights_only=False)['step'] if os.path.exists(CKK) else 0\n"
             "if stepk < 60000:\n"
             "    print(f'階段二還沒練完（{stepk} / 60000 步）：先把 22.3 再按一次練完')\n"
             "else:\n"
             "    !python -m src.move_features --data /content/data/train --ckpt \"{CKK}\" --out \"{METAK}\" --split holdout --syms 4\n"
             "    !python -m src.move_features --data /content/data/train --ckpt \"{CKK}\" --out \"{METAK}\" --split val --syms 4\n"
             "    for split in ['public', 'private']:\n"
             "        !python -m src.move_features --data /content/data/test_{split} --ckpt \"{CKK}\" --out \"{METAK}\" \\\n"
             "            --split all --tag test_{split} --syms 4"),
    ("md", """### 22.5～22.7 把 KataGo 主幹那個模型（k02）加進合併（v2026-11-12b，只用 CPU）

k02 練完的單盤 bayes 是 0.4416（r11 0.4113）。11/12 傍晚在本機用同樣的特徵檔先跑過一次（`docs/kata_backbone/README.md` 第 6 節）：

| 驗證玩家 198 位（都加等級平移） | 分數 | 比現在交的 |
|---|---|---|
| 現在交的（r06、r10、r11 三個合併） | 0.6962 | — |
| 四個各 1/4 | 0.7030 | +0.0068 ± 0.0030 |
| k02 佔 0.5 | 0.7094 | +0.0132 ± 0.0039 |
| **k02 佔 0.9（這一節用的）** | **0.7116** | **+0.0154 ± 0.0074** |
| 只用 k02 | 0.7125 | +0.0163 ± 0.0078 |

* **22.5**：在保留玩家上學「怎麼合併一題裡的每一盤」（和第 14 節同一支程式；學的和套的都是 k02 自己的特徵，
  因為它本來就沒看過保留玩家和驗證玩家）。k02 **單獨**在驗證玩家上 0.7045（B' 0.6800、三個合併 0.6877，都還沒平移）。
* **22.6**：四個成員合併，權重 1:1:1:27（k02 佔 0.9：在驗證玩家上按玩家分 5 折、用其他折的對數損失挑，各折都挑到 0.8～1.0，
  挑過之後的誠實分數比現在交的 +0.0132 ± 0.0074）。等級平移改在 **k02 的保留玩家特徵**上學（合併裡九成是它）。
  配對比較的對象是**現在交的那一份**（三個合併 + 11/11 那次的平移，驗證 0.6962，用 `--baseline-shift` 還原）。
  進步超過 0.005 才產生 submission。
* **22.7**：上傳前檢查。**上傳 AIdea 之前先看 22.6 的輸出再決定**；上傳後不依 Public 分數換版本。"""),
    ("code", "# 22.5 KataGo 主幹那個模型：在保留玩家上學每盤怎麼合併，單獨在驗證玩家上計分（只用 CPU，約 2 分鐘）\n"
             "K2, R06 = 'k02_kata_b18_ft_ho80', 'r06_policy_ch192_b10_k8_sym8_180k'\n"
             "METAK, META6 = f'{PROJ}/meta/{K2}', f'{PROJ}/meta/{R06}'\n"
             "need = [f'{METAK}/feats_holdout__{K2}.npz', f'{METAK}/feats_val__{K2}.npz', f'{META6}/meta_tied_choice.json', f'{META6}/feats_val__{R06}.npz']\n"
             "miss = [p for p in need if not os.path.exists(p)]\n"
             "if miss:\n"
             "    print('缺這些檔（22.4 要先跑完）：', miss)\n"
             "else:\n"
             "    !python -m src.meta_tied --fit \"{METAK}/feats_holdout__{K2}.npz\" --eval \"{METAK}/feats_val__{K2}.npz\" \\\n"
             "        --out \"{METAK}\" --current \"{META6}/meta_tied_choice.json\" --current-eval \"{META6}/feats_val__{R06}.npz\""),
    ("code", "# 22.6 四個合併（k02 佔 0.9）+ 等級平移 vs 現在交的（三個合併 + 11/11 的平移）：進步超過 0.005 才產生 submission（只用 CPU，約 2 分鐘）\n"
             "from datetime import datetime\n"
             "K2 = 'k02_kata_b18_ft_ho80'\n"
             "R06, R09, R10, R11 = ('r06_policy_ch192_b10_k8_sym8_180k', 'r09_policy_ch192_b10_k8_sym8_180k_ho80',\n"
             "                      'r10_policy_ch256_b12_k8_sym8_240k', 'r11_policy_ch256_b12_k8_sym8_240k_wd5e-4')\n"
             "META6, META9, META10, META11, METAK = (f'{PROJ}/meta/{R06}', f'{PROJ}/meta/{R09}', f'{PROJ}/meta/{R10}', f'{PROJ}/meta/{R11}', f'{PROJ}/meta/{K2}')\n"
             "PREV = f'{PROJ}/meta/shift_r06_r10_r11/meta_shift_choice.json'      # 11/11 交的那一份（第 21 節）\n"
             "SHIFTK = f'{PROJ}/meta/shift_r06_r10_r11_k02'\n"
             "SUB = f\"{PROJ}/predictions/submission_task2_rank__blend4_kata_shift__{datetime.now().strftime('%Y%m%d_%H%M')}.csv\"\n"
             "need = [f'{METAK}/feats_holdout__{K2}.npz', f'{META10}/meta_tied_choice.json', PREV, f'{METAK}/meta_tied_choice.json',\n"
             "        f'{METAK}/feats_val__{K2}.npz', f'{METAK}/feats_test_public__{K2}.npz', f'{METAK}/feats_test_private__{K2}.npz']\n"
             "miss = [p for p in need if not os.path.exists(p)]\n"
             "if miss:\n"
             "    print('缺這些檔（第 21 節、22.4、22.5 要先跑過）：', miss)\n"
             "else:\n"
             "    !python -m src.meta_shift \\\n"
             "        --fit-feats \"{METAK}/feats_holdout__{K2}.npz\" --fit-choice \"{METAK}/meta_tied_choice.json\" \\\n"
             "        --member \"{META6}/meta_tied_choice.json\" \"{META6}/feats_val__{R06}.npz\" \\\n"
             "                 \"{META6}/feats_test_public__{R06}.npz\" \"{META6}/feats_test_private__{R06}.npz\" \\\n"
             "        --member \"{META10}/meta_tied_choice.json\" \"{META10}/feats_val__{R10}.npz\" \\\n"
             "                 \"{META10}/feats_test_public__{R10}.npz\" \"{META10}/feats_test_private__{R10}.npz\" \\\n"
             "        --member \"{META10}/meta_tied_choice.json\" \"{META11}/feats_val__{R11}.npz\" \\\n"
             "                 \"{META11}/feats_test_public__{R11}.npz\" \"{META11}/feats_test_private__{R11}.npz\" \\\n"
             "        --member \"{METAK}/meta_tied_choice.json\" \"{METAK}/feats_val__{K2}.npz\" \\\n"
             "                 \"{METAK}/feats_test_public__{K2}.npz\" \"{METAK}/feats_test_private__{K2}.npz\" \\\n"
             "        --weights 1 1 1 27 --baseline-members 3 --baseline-shift \"{PREV}\" --out \"{SHIFTK}\" --submission \"{SUB}\"\n"
             "if os.path.exists(SUB):\n"
             "    out = SUB\n"
             "    print('接著跑 22.7 檢查並下載')\n"
             "else:\n"
             "    globals().pop('out', None)\n"
             "    print('沒有產生 submission；目前交的維持不變')"),
    ("code", "# 22.7 上傳前檢查（和 8-C 同一格）：通過才產生 submission_rank.csv 並下載\n" + CHECK_SRC),
    ("md", """### 22.8～22.9 階段三：接著階段二再練（v2026-11-12b；11/12 17:15 起在 A100 40 GB 上跑，指令和 22.8 逐字相同）

階段二（k02）練到最後分數都還在升（單盤 bayes：30,000 步 0.4096 → 40,000 步 0.4314 → 60,000 步 0.4416），而且它只看了
3,072 萬個局面（r11 是 1.84 億個）。22.8 從 k02 的權重開始，學習率重新從 2.5e-4（k02 分數開始明顯上升時的學習率）降到 0 再練一輪。
保留玩家、驗證玩家和 k02 相同（`--seed` 不能改，它決定驗證玩家；資料順序用 `--init-seed 1` 換一組）。

**每步 48 盤 × 80,000 步**：原本打算和 k02 一樣每步 64 盤 × 60,000 步，但這次分到的是 40 GB 的 A100，64 盤要 38.3 GB 放不下，
改成 48 盤、步數等比例加長，看過的總盤數一樣（384 萬盤次）。80 GB 的 A100 上想照原計畫跑，把 `--batch-games 64 --steps 60000 --warmup 500` 換回去即可。
**時間（A100 40 GB）**：每步 0.47 秒，約 10.7 小時（上限設 12 小時）。22.9 算特徵約 2.6 小時。"""),
    ("code", "# 22.8 階段三：接著階段二（k02）再練，學習率從 2.5e-4 降到 0（斷線後再按一次會續訓；練完再按會直接跳過）\n"
             "# A100 40 GB：每步 48 盤 x 80,000 步（看過的盤數 = 原計畫 64 盤 x 60,000 步；64 盤要 38.3 GB 放不下）\n"
             "K2, K3 = 'k02_kata_b18_ft_ho80', 'k03_kata_b18_ft2_ho80'\n"
             "KCACHE = f'{PROJ}/katago'\n"
             "os.environ['KATAGO_PY'] = '/content/KataGo/python'\n"
             "!python -m src.kata_setup --cache \"{KCACHE}\" | tail -3\n"
             "!python -m src.train_rank --data /content/data/train \\\n"
             "    --ckpt \"{PROJ}/checkpoints/{K3}\" --init-from \"{PROJ}/checkpoints/{K2}/last.pt\" \\\n"
             "    --model kata --kata-unfreeze -1 --kata-lr-mult 0.2 \\\n"
             "    --steps 80000 --warmup 700 --batch-games 48 --k 8 \\\n"
             "    --lr 2.5e-4 --soft-alpha 0.3 --loss-level game --augment d4 --workers 8 \\\n"
             "    --eval-every 2000 --save-every 1000 --max-hours 12 --init-seed 1 \\\n"
             "    --holdout-per-rank 80 --holdout-games-per-player 25"),
    ("code", "# 22.9 階段三模型的每一手細節特徵：保留玩家、驗證玩家、兩份測試題（結果存 Drive，重跑秒回；要先跑過第 8 節「打包測試題」那格）\n"
             "import torch\n"
             "K3 = 'k03_kata_b18_ft2_ho80'\n"
             "KCACHE = f'{PROJ}/katago'\n"
             "os.environ['KATAGO_PY'] = '/content/KataGo/python'\n"
             "!python -m src.kata_setup --cache \"{KCACHE}\" | tail -3\n"
             "CKK3, METAK3 = f'{PROJ}/checkpoints/{K3}/last.pt', f'{PROJ}/meta/{K3}'\n"
             "stepk3 = torch.load(CKK3, map_location='cpu', weights_only=False)['step'] if os.path.exists(CKK3) else 0\n"
             "if stepk3 < 80000:\n"
             "    print(f'階段三還沒練完（{stepk3} / 80000 步）：先把 22.8 再按一次練完')\n"
             "elif not all(os.path.exists(f'/content/data/test_{s}/meta.json') for s in ['public', 'private']):\n"
             "    print('/content/data 裡沒有測試題：先跑第 8 節「打包測試題」那格')\n"
             "else:\n"
             "    !python -m src.move_features --data /content/data/train --ckpt \"{CKK3}\" --out \"{METAK3}\" --split holdout --syms 4\n"
             "    !python -m src.move_features --data /content/data/train --ckpt \"{CKK3}\" --out \"{METAK3}\" --split val --syms 4\n"
             "    for split in ['public', 'private']:\n"
             "        !python -m src.move_features --data /content/data/test_{split} --ckpt \"{CKK3}\" --out \"{METAK3}\" \\\n"
             "            --split all --tag test_{split} --syms 4"),
    ("md", """### 22.10 第二個 KataGo 主幹 k04（v2026-11-15 補進筆記本；11/13 22:25 起在 A100 40 GB 上跑的指令和這格逐字相同）

**為什麼做**：k03（接著 k02 再練）單盤 bayes +0.005，但題目層級和 k02 一樣（保留玩家 −0.0001 ± 0.0028），
兩個合起來也沒有好處——k03 是從 k02 接著練的，太像了。這一格從階段一（k01）**重新**微調一次，設定和 k02 相同，
只換資料順序（`--init-seed 2`），看兩個獨立練出來的 KataGo 主幹合在一起能不能互補。不保證有效。

**做法**：訓練 → 每盤特徵（4 向對稱）→ 保留玩家特徵另存 float16 切三份 → 同步 Drive → 釋放執行階段，**全部在同一格**
（11/12 的教訓：排在後面的格子會因為分頁關掉或閒置而沒跑）。80 GB 的 A100 用每步 64 盤 × 60,000 步，40 GB 用 48 盤 × 80,000 步
（看過的盤數相同），第一次決定後存在 `checkpoints/k04_kata_b18_ft_s2_ho80_plan.json`，續訓沿用。

**時間（A100 40 GB）**：訓練約 10.7 小時、特徵約 2.6 小時。斷線就再按一次這一格（會接著練／跳過已經算好的特徵）。

**結果（11/14）：和 k02 幾乎一樣，不換。** 驗證玩家 k04 0.7048、k02 0.7045（+0.0003 ± 0.0048），每題期望等級的相關 0.9994；r06/r10/r11/k02/k04 = 1:1:1:13.5:13.5 + 平移，比現在交的 +0.0013 ± 0.0027，沒過 0.005。細節在 `docs/kata_backbone/README.md` 第 9 節。"""),
    ("code", "# 22.10 第二個 KataGo 主幹 k04：從階段一（k01）重新微調一次，只換資料順序（--init-seed 2），其餘和 k02 相同；\n# 練完接著算每盤特徵、把保留玩家特徵切成小檔，最後同步 Drive 並釋放執行階段。全部在這一格：關掉分頁也會跑完；斷線再按一次會接著做。\nimport json, time, numpy as np, torch\nfrom google.colab import drive, runtime\nK1, K4 = 'k01_kata_b18_frozen_ho80', 'k04_kata_b18_ft_s2_ho80'\nKCACHE = f'{PROJ}/katago'\nos.environ['KATAGO_PY'] = '/content/KataGo/python'\n!python -m src.kata_setup --cache \"{KCACHE}\" | tail -3\nPLAN = f'{PROJ}/checkpoints/{K4}_plan.json'      # 第一次決定的每步盤數／步數，續訓時沿用\nif os.path.exists(PLAN):\n    BG, STEPS, WARM = json.load(open(PLAN))\nelse:\n    big = torch.cuda.get_device_properties(0).total_memory > 60 * 2**30\n    BG, STEPS, WARM = (64, 60000, 2000) if big else (48, 80000, 2700)   # 看過的盤數相同（384 萬盤次）\n    json.dump([BG, STEPS, WARM], open(PLAN, 'w'))\nprint('GPU', torch.cuda.get_device_name(0), f'→ 每步 {BG} 盤 × {STEPS} 步（暖機 {WARM}）')\n!python -m src.train_rank --data /content/data/train \\\n    --ckpt \"{PROJ}/checkpoints/{K4}\" --init-from \"{PROJ}/checkpoints/{K1}/last.pt\" \\\n    --model kata --kata-unfreeze -1 --kata-lr-mult 0.2 \\\n    --steps {STEPS} --warmup {WARM} --batch-games {BG} --k 8 \\\n    --lr 5e-4 --soft-alpha 0.3 --loss-level game --augment d4 --workers 8 \\\n    --eval-every 2000 --save-every 1000 --max-hours 12 --init-seed 2 \\\n    --holdout-per-rank 80 --holdout-games-per-player 25\nCK4, META4 = f'{PROJ}/checkpoints/{K4}/last.pt', f'{PROJ}/meta/{K4}'\nstep4 = torch.load(CK4, map_location='cpu', weights_only=False)['step'] if os.path.exists(CK4) else 0\nif step4 < STEPS:\n    print(f'還沒練完（{step4} / {STEPS} 步）：這一格再按一次會接著練')\nelse:\n    for s in ['public', 'private']:\n        !mkdir -p /content/data/test_{s} && cp -ru \"{PROJ}/packed/test_{s}/.\" /content/data/test_{s}/\n    !python -m src.move_features --data /content/data/train --ckpt \"{CK4}\" --out \"{META4}\" --split holdout --syms 4\n    !python -m src.move_features --data /content/data/train --ckpt \"{CK4}\" --out \"{META4}\" --split val --syms 4\n    for s in ['public', 'private']:\n        !python -m src.move_features --data /content/data/test_{s} --ckpt \"{CK4}\" --out \"{META4}\" --split all --tag test_{s} --syms 4\n    # 保留玩家的特徵檔 12.5 MB：另存 float16、切成三份（Drive 連接器下載上限 10 MB，本機分析用）\n    z = np.load(f'{META4}/feats_holdout__{K4}.npz')\n    n = len(z['y']); q = [0, n // 3, 2 * n // 3, n]\n    for i in range(3):\n        d = {}\n        for k in z.files:\n            a = z[k]\n            if a.shape[:1] == (n,):\n                a = a[q[i]:q[i + 1]]\n            d[k] = a.astype(np.float16) if a.dtype == np.float32 else a\n        np.savez_compressed(f'{META4}/feats_holdout__k04_f16_part{i}.npz', **d)\n    print('特徵：', sorted(f for f in os.listdir(META4) if f.startswith('feats_')))\n    time.sleep(30)\n    drive.flush_and_unmount()\n    print('Drive 已同步，釋放執行階段')\n    runtime.unassign()"),
    ("md", """### 22.11 k05：保留玩家也拿來訓練（v2026-11-15 補進筆記本；11/15 00:55 起在 A100 80 GB 上跑的指令和這格逐字相同）

**為什麼做**：k03（接著練）、k04（換資料順序重練）和 k02 幾乎一樣（每題期望等級的相關 0.9994），合在一起沒有互補。
剩下的誤差主要是「每位玩家固定偏一級」，多看一些不同的玩家可能稍微有幫助：k05 把原本保留不練的 800 位玩家（101,800 盤，訓練盤數的 10.5%）
也放進訓練，只留驗證玩家，其餘設定和 k02／k04 相同（`--init-seed 3`）。預估 +0.002～0.004，不保證。

**合併**：k05 看過保留玩家，不能在他們身上學合併權重；沿用 k02 在保留玩家上學的每盤合併權重與等級平移（和 r10+H 用 r09 權重的做法一樣），
只在驗證玩家上和現在交的那一份配對比較。所以這一格只算驗證玩家與兩份測試題的特徵。

**時間（A100 80 GB）**：每步 64 盤 × 60,000 步約 9.5 小時、特徵約 1.3 小時。斷線就再按一次這一格。

**結果（11/15）：沒有比現在交的好，不換。** 實際訓練 9.2 小時、特徵 1.2 小時。驗證玩家 k05 0.6984（比 k02 −0.0061 ± 0.0058；對數損失 0.9919 略好於 k02 的 0.9955），和 k02 的相關 0.9993。四種合併 + 平移和現在交的比，最好的是 k02:k04:k05 各 9：+0.0010 ± 0.0029，沒過 0.005。**KataGo 主幹這條路到此為止**（細節在 `docs/kata_backbone/README.md` 第 10.1 節）。"""),
    ("code", "# 22.11 k05：KataGo 主幹，原本保留不練的 800 位玩家也拿來訓練（只留驗證玩家），其餘和 k04 相同、資料順序換一組（--init-seed 3）；\n# 練完算驗證玩家與兩份測試題的特徵，最後同步 Drive 並釋放執行階段。全部在這一格：關掉分頁也會跑完；斷線再按一次會接著做。\n# k05 看過保留玩家，所以合併權重與平移沿用 k02 在保留玩家上學的（同 r10+H 的做法），只在驗證玩家上誠實比較。\nimport json, time, numpy as np, torch\nfrom google.colab import drive, runtime\nK1, K5 = 'k01_kata_b18_frozen_ho80', 'k05_kata_b18_ft_all_s3'\nKCACHE = f'{PROJ}/katago'\nos.environ['KATAGO_PY'] = '/content/KataGo/python'\n!python -m src.kata_setup --cache \"{KCACHE}\" | tail -3\nPLAN = f'{PROJ}/checkpoints/{K5}_plan.json'      # 第一次決定的每步盤數／步數，續訓時沿用\nif os.path.exists(PLAN):\n    BG, STEPS, WARM = json.load(open(PLAN))\nelse:\n    big = torch.cuda.get_device_properties(0).total_memory > 60 * 2**30\n    BG, STEPS, WARM = (64, 60000, 2000) if big else (48, 80000, 2700)\n    json.dump([BG, STEPS, WARM], open(PLAN, 'w'))\nprint('GPU', torch.cuda.get_device_name(0), f'→ 每步 {BG} 盤 × {STEPS} 步（暖機 {WARM}）')\n!python -m src.train_rank --data /content/data/train \\\n    --ckpt \"{PROJ}/checkpoints/{K5}\" --init-from \"{PROJ}/checkpoints/{K1}/last.pt\" \\\n    --model kata --kata-unfreeze -1 --kata-lr-mult 0.2 \\\n    --steps {STEPS} --warmup {WARM} --batch-games {BG} --k 8 \\\n    --lr 5e-4 --soft-alpha 0.3 --loss-level game --augment d4 --workers 8 \\\n    --eval-every 2000 --save-every 1000 --max-hours 12 --init-seed 3 \\\n    --holdout-per-rank 0\nCK5, META5 = f'{PROJ}/checkpoints/{K5}/last.pt', f'{PROJ}/meta/{K5}'\nstep5 = torch.load(CK5, map_location='cpu', weights_only=False)['step'] if os.path.exists(CK5) else 0\nif step5 < STEPS:\n    print(f'還沒練完（{step5} / {STEPS} 步）：這一格再按一次會接著練')\nelse:\n    for s in ['public', 'private']:\n        !mkdir -p /content/data/test_{s} && cp -ru \"{PROJ}/packed/test_{s}/.\" /content/data/test_{s}/\n    !python -m src.move_features --data /content/data/train --ckpt \"{CK5}\" --out \"{META5}\" --split val --syms 4\n    for s in ['public', 'private']:\n        !python -m src.move_features --data /content/data/test_{s} --ckpt \"{CK5}\" --out \"{META5}\" --split all --tag test_{s} --syms 4\n    print('特徵：', sorted(f for f in os.listdir(META5) if f.startswith('feats_')))\n    time.sleep(30)\n    drive.flush_and_unmount()\n    print('Drive 已同步，釋放執行階段')\n    runtime.unassign()"),
    ("md", """## 23. 對局配對的階層模型：「對手是尺」（v2026-11-15b，只用 CPU，約 3 分鐘）

**為什麼**（`docs/breakthrough/README.md`）：k02 的保留玩家上，**只看目標玩家自己的落子** 0.601、10 盤以後不再進步；
**只看對手的落子** 0.704、20 盤還在往上。拆開每盤的誤差：自己的落子有一半是「整個人共用」的（1.02 級，盤數再多也平均不掉），
對手每盤換人，誤差大多每盤獨立。線上對局通常和段位相近的人下，所以把對手的等級當成隱變數、用配對規則（含讓先方向）連到目標玩家。

**做法**（`src/meta_matchmaking.py`）：log P(r) = Σ_g log Σ_o K(o − r; δ_g)·exp(τ_o·O_g(o)) + log Σ_b p(b)·exp(Σ_g τ_t·T_g(r + b)) + 截距。
K = 寬 σ_m 的配對核，讓先的棋中心挪 ±δ（目標執黑 = 弱的一方）；b = 自己整個人共用的偏移（寬 σ_b）。T、O = k02 每盤的證據。
6 個參數在 **k02 的保留玩家**上學，等級平移也在那裡學；驗證玩家完全沒參與，和**現在交的**（四個合併 + 11/12 的平移）配對比較，
進步超過 0.005 才產生 submission。

**本機先跑過（11/15）**：保留玩家（按玩家 5 折）線性合併 0.7347 → 階層模型 0.7366（+0.0019 ± 0.0037）；
學到 σ_b 1.31 級、σ_m 0.58 級、讓先挪移 級位 0.30／段位 0.76 級（一個段級位）。
驗證玩家：現在交的 0.7116 → **0.7250（+0.0134 ± 0.0057）**，換三組抽題種子都是 +0.014～+0.016；800 題改 89 題、全部只差一級。
保留玩家上進步小、驗證玩家上大，兩批合起來估計約 +0.005。**上傳 AIdea 之前先看 23.1 的輸出再決定**；上傳後不依 Public 分數換版本。"""),
    ("code", "# 23.1 對局配對的階層模型（k02 單獨）vs 現在交的（四個合併 + 11/12 的平移）：進步超過 0.005 才產生 submission（只用 CPU，約 3 分鐘）\n"
             "from datetime import datetime\n"
             "K2 = 'k02_kata_b18_ft_ho80'\n"
             "R06, R10, R11 = 'r06_policy_ch192_b10_k8_sym8_180k', 'r10_policy_ch256_b12_k8_sym8_240k', 'r11_policy_ch256_b12_k8_sym8_240k_wd5e-4'\n"
             "META6, META10, META11, METAK = f'{PROJ}/meta/{R06}', f'{PROJ}/meta/{R10}', f'{PROJ}/meta/{R11}', f'{PROJ}/meta/{K2}'\n"
             "CUR = f'{PROJ}/meta/shift_r06_r10_r11_k02/meta_shift_choice.json'     # 11/12 17:51 交的那一份（22.6）\n"
             "MMK = f'{PROJ}/meta/mm_k02'\n"
             "SUB = f\"{PROJ}/predictions/submission_task2_rank__mm_k02__{datetime.now().strftime('%Y%m%d_%H%M')}.csv\"\n"
             "need = [f'{METAK}/feats_holdout__{K2}.npz', f'{METAK}/meta_tied_choice.json', CUR, f'{META6}/meta_tied_choice.json', f'{META10}/meta_tied_choice.json']\n"
             "need += [f'{d}/feats_{s}__{r}.npz' for d, r in ((META6, R06), (META10, R10), (META11, R11), (METAK, K2)) for s in ('val', 'test_public', 'test_private')]\n"
             "miss = [p for p in need if not os.path.exists(p)]\n"
             "if miss:\n"
             "    print('缺這些檔（第 21、22 節要先跑過）：', miss)\n"
             "else:\n"
             "    !python -m src.meta_matchmaking \\\n"
             "        --fit-feats \"{METAK}/feats_holdout__{K2}.npz\" --fit-choice \"{METAK}/meta_tied_choice.json\" \\\n"
             "        --feats \"{METAK}/feats_val__{K2}.npz\" \"{METAK}/feats_test_public__{K2}.npz\" \"{METAK}/feats_test_private__{K2}.npz\" \\\n"
             "        --baseline-member \"{META6}/meta_tied_choice.json\" \"{META6}/feats_val__{R06}.npz\" \\\n"
             "                          \"{META6}/feats_test_public__{R06}.npz\" \"{META6}/feats_test_private__{R06}.npz\" \\\n"
             "        --baseline-member \"{META10}/meta_tied_choice.json\" \"{META10}/feats_val__{R10}.npz\" \\\n"
             "                          \"{META10}/feats_test_public__{R10}.npz\" \"{META10}/feats_test_private__{R10}.npz\" \\\n"
             "        --baseline-member \"{META10}/meta_tied_choice.json\" \"{META11}/feats_val__{R11}.npz\" \\\n"
             "                          \"{META11}/feats_test_public__{R11}.npz\" \"{META11}/feats_test_private__{R11}.npz\" \\\n"
             "        --baseline-member \"{METAK}/meta_tied_choice.json\" \"{METAK}/feats_val__{K2}.npz\" \\\n"
             "                          \"{METAK}/feats_test_public__{K2}.npz\" \"{METAK}/feats_test_private__{K2}.npz\" \\\n"
             "        --baseline-shift \"{CUR}\" --out \"{MMK}\" --submission \"{SUB}\"\n"
             "if os.path.exists(SUB):\n"
             "    out = SUB\n"
             "    print('接著跑 23.2 檢查並下載')\n"
             "else:\n"
             "    globals().pop('out', None)\n"
             "    print('沒有產生 submission；目前交的維持不變')"),
    ("code", "# 23.2 上傳前檢查（和 8-C 同一格）：通過才產生 submission_rank.csv 並下載\n" + CHECK_SRC),
    ("md", '### 23.3 k06：雙方的手都練（v2026-11-16 補進筆記本；11/15 23:21 起在 A100 40 GB 上跑的指令和這格逐字相同）\n\n**為什麼做**：階層模型（23.1）主要靠**對手的落子**判斷等級，但 k02 只在目標玩家的手上練過。k06 從 k02 接著微調，\n`--train-side both`：對手的手也用目標玩家的等級當標籤（線上對局配對棋力相近的人），讓主幹多看很多不同的人。\n保留玩家、驗證玩家和 k02 相同，所以保留玩家特徵仍然乾淨、可以照樣學階層模型。不保證有效。\n\n**做法**：訓練 → 保留／驗證／兩份測試題的每盤特徵（4 向對稱）→ 保留玩家特徵另存 float16 切三份 → 同步 Drive → 釋放執行階段，全部在同一格。\n40 GB 用每步 48 盤 × 26,700 步（80 GB 用 64 盤 × 20,000 步，看過的盤數相同），學習率 2e-4。\n\n**時間（A100 40 GB，實際）**：訓練 3.6 小時（experiments.json 12,843 秒）＋特徵約 2.9 小時。\n\n**結果（11/16，本機）：沒有比現在交的好，不換。** 見 23.4。'),
    ("code", '# 23.3 k06：從 k02 接著微調，「雙方的手都練」（--train-side both：對手的手也用目標玩家的等級當標籤；線上對局配對棋力相近的人）。\n# 理由：階層模型（第 23 節）主要靠對手的落子，但 k02 只在目標玩家的手上練過；對手是很多不同的人，練過應該更會判斷沒見過的人。\n# 保留玩家、驗證玩家和 k02 相同（保留玩家特徵仍然乾淨）。練完算保留／驗證／兩份測試題的特徵、保留玩家特徵切小檔，\n# 最後同步 Drive 並釋放執行階段。全部在這一格：關掉分頁也會跑完；斷線再按一次會接著做。\nimport json, time, numpy as np, torch\nfrom google.colab import drive, runtime\nK2, K6 = \'k02_kata_b18_ft_ho80\', \'k06_kata_b18_both_ho80\'\nKCACHE = f\'{PROJ}/katago\'\nos.environ[\'KATAGO_PY\'] = \'/content/KataGo/python\'\n!python -m src.kata_setup --cache "{KCACHE}" | tail -3\nPLAN = f\'{PROJ}/checkpoints/{K6}_plan.json\'      # 第一次決定的每步盤數／步數，續訓時沿用\nif os.path.exists(PLAN):\n    BG, STEPS, WARM = json.load(open(PLAN))\nelse:\n    big = torch.cuda.get_device_properties(0).total_memory > 60 * 2**30\n    BG, STEPS, WARM = (64, 20000, 500) if big else (48, 26700, 700)   # 看過的盤數相同（128 萬盤次）\n    json.dump([BG, STEPS, WARM], open(PLAN, \'w\'))\nprint(\'GPU\', torch.cuda.get_device_name(0), f\'→ 每步 {BG} 盤 × {STEPS} 步（暖機 {WARM}）\')\n!python -m src.train_rank --data /content/data/train \\\n    --ckpt "{PROJ}/checkpoints/{K6}" --init-from "{PROJ}/checkpoints/{K2}/last.pt" \\\n    --model kata --kata-unfreeze -1 --kata-lr-mult 0.2 --train-side both \\\n    --steps {STEPS} --warmup {WARM} --batch-games {BG} --k 8 \\\n    --lr 2e-4 --soft-alpha 0.3 --loss-level game --augment d4 --workers 8 \\\n    --eval-every 2000 --save-every 1000 --max-hours 8 --init-seed 6 \\\n    --holdout-per-rank 80 --holdout-games-per-player 25\nCK6, META6K = f\'{PROJ}/checkpoints/{K6}/last.pt\', f\'{PROJ}/meta/{K6}\'\nstep6 = torch.load(CK6, map_location=\'cpu\', weights_only=False)[\'step\'] if os.path.exists(CK6) else 0\nif step6 < STEPS:\n    print(f\'還沒練完（{step6} / {STEPS} 步）：這一格再按一次會接著練\')\nelse:\n    for s in [\'public\', \'private\']:\n        !mkdir -p /content/data/test_{s} && cp -ru "{PROJ}/packed/test_{s}/." /content/data/test_{s}/\n    !python -m src.move_features --data /content/data/train --ckpt "{CK6}" --out "{META6K}" --split holdout --syms 4\n    !python -m src.move_features --data /content/data/train --ckpt "{CK6}" --out "{META6K}" --split val --syms 4\n    for s in [\'public\', \'private\']:\n        !python -m src.move_features --data /content/data/test_{s} --ckpt "{CK6}" --out "{META6K}" --split all --tag test_{s} --syms 4\n    # 保留玩家的特徵檔約 12.5 MB：另存 float16、切成三份（Drive 連接器下載上限 10 MB，本機分析用）\n    z = np.load(f\'{META6K}/feats_holdout__{K6}.npz\')\n    n = len(z[\'y\']); q = [0, n // 3, 2 * n // 3, n]\n    for i in range(3):\n        d = {}\n        for k in z.files:\n            a = z[k]\n            if a.shape[:1] == (n,):\n                a = a[q[i]:q[i + 1]]\n            d[k] = a.astype(np.float16) if a.dtype == np.float32 else a\n        np.savez_compressed(f\'{META6K}/feats_holdout__k06_f16_part{i}.npz\', **d)\n    print(\'特徵：\', sorted(f for f in os.listdir(META6K) if f.startswith(\'feats_\')))\n    time.sleep(30)\n    drive.flush_and_unmount()\n    print(\'Drive 已同步，釋放執行階段\')\n    runtime.unassign()'),
    ("md", '### 23.4 k06 的結果（v2026-11-16；本機跑過，Colab 上沒有跑——沒過門檻、不需要產生 submission）\n\nk06 在自己的保留玩家上學的每盤合併權重：驗證玩家 0.7050（k02 0.7045）。當階層模型的證據，和 11/15 22:35 交的那一份配對比較：\n\n| 證據 | 保留玩家（按玩家 5 折；交的那一份 0.7366） | 驗證玩家（交的那一份 0.7250） | 和交的答案不同 |\n|---|---|---|---|\n| k06 單獨 | 0.7402 | 0.7220（−0.0030 ± 0.0051） | 68 / 800 |\n| k02 + k06 | 0.7389 | 0.7262（+0.0012 ± 0.0019） | 34 / 800 |\n| k02 + k03 + k04 + k06 | 0.7394 | 0.7253（+0.0003 ± 0.0022） | 36 / 800 |\n\n都沒過 0.005：雙方都練讓 k06 單獨在保留玩家上好一點、驗證玩家上差一點，和 k02 平均後幾乎沒有差別。**維持 11/15 22:35 交的那一份。**\n（k02+k03+k04+k06 那一列用了本機另外學的 k03／k04 每盤權重，這格沒有重跑。）'),
    ("code", '# 23.4 k06 的結果：先在 k06 的保留玩家上學每盤合併權重（meta_tied），再把 k06 當階層模型的證據（單獨、和 k02 平均），\n# 和 11/15 22:35 交的那一份（23.1 的 mm_choice.json，參數原樣重現）配對比較；進步超過 0.005 才產生 submission（只用 CPU，約 5 分鐘）\nfrom datetime import datetime\nK2, K6 = \'k02_kata_b18_ft_ho80\', \'k06_kata_b18_both_ho80\'\nR06 = \'r06_policy_ch192_b10_k8_sym8_180k\'\nMETA6, METAK, METAK6 = f\'{PROJ}/meta/{R06}\', f\'{PROJ}/meta/{K2}\', f\'{PROJ}/meta/{K6}\'\nMMK = f\'{PROJ}/meta/mm_k02\'      # 11/15 22:35 交的那一份（23.1）\nneed = [f\'{MMK}/mm_choice.json\', f\'{METAK}/meta_tied_choice.json\', f\'{META6}/meta_tied_choice.json\', f\'{META6}/feats_val__{R06}.npz\']\nneed += [f\'{d}/feats_{s}__{k}.npz\' for d, k in ((METAK, K2), (METAK6, K6)) for s in (\'holdout\', \'val\', \'test_public\', \'test_private\')]\nmiss = [p for p in need if not os.path.exists(p)]\nsubs = []\nif miss:\n    print(\'缺這些檔（23.1、23.3 要先跑過）：\', miss)\nelse:\n    if not os.path.exists(f\'{METAK6}/meta_tied_choice.json\'):\n        !python -m src.meta_tied --fit "{METAK6}/feats_holdout__{K6}.npz" --eval "{METAK6}/feats_val__{K6}.npz" --out "{METAK6}" \\\n            --current "{META6}/meta_tied_choice.json" --current-eval "{META6}/feats_val__{R06}.npz" | tail -6\n    ev = lambda d, k: (f\'--evidence "{d}/feats_holdout__{k}.npz" "{d}/meta_tied_choice.json" "{d}/feats_val__{k}.npz" \'\n                       f\'"{d}/feats_test_public__{k}.npz" "{d}/feats_test_private__{k}.npz"\')\n    for name, evs in ((\'k06\', ev(METAK6, K6)), (\'k02_k06\', ev(METAK, K2) + \' \' + ev(METAK6, K6))):\n        SUB = f"{PROJ}/predictions/submission_task2_rank__mm_{name}__{datetime.now().strftime(\'%Y%m%d_%H%M\')}.csv"\n        subs.append(SUB)\n        print(f\'== 證據：{name}\')\n        !python -m src.meta_matchmaking {evs} --baseline-mm "{MMK}/mm_choice.json" --out "{PROJ}/meta/mm_{name}" --submission "{SUB}"\nmade = [p for p in subs if os.path.exists(p)]\nif made:\n    out = made[-1]\n    print(\'有一份過門檻：\', out, \'→ 接著跑 23.2 檢查；上傳 AIdea 前先確認\')\nelse:\n    globals().pop(\'out\', None)\n    print(\'沒有產生 submission；目前交的（11/15 22:35）維持不變\')'),
    ("md", '## 24. 對手證據重尾＋四個主幹（v2026-11-16b，只用 CPU，約 6 分鐘）\n\n**為什麼**（`docs/breakthrough/README.md` 第 4 節）：11/16 只用 CPU 試了十幾種階層模型的改法，只有一個在保留玩家和驗證玩家上都站得住：\n**對手的證據是重尾的**。讓每盤對手的證據有 ε 的機率「沒有資訊」，在 k02 保留玩家上學到 ε ≈ 0.47，同時 τ_o 變成約 2.3 倍——\n大約一半的盤對手的落子幾乎沒有參考價值，另一半比原本以為的準。讓先和互先的盤學到的 ε 一樣（不是配對規則的例外，而是對手個人的偏差有長尾）。\n\n**做法**：`src.meta_matchmaking --robust`，證據用 k02、k03、k04、k06 四個 KataGo 主幹每盤平均（各自在保留玩家上學的每盤合併權重）。\n其餘和第 23 節相同：參數與平移在保留玩家上學，驗證玩家和 11/15 22:35 交的那一份（`mm_k02/mm_choice.json`，參數原樣重現）配對比較。\n\n**本機先跑過（11/16）**：\n\n| | 保留玩家（5 折，和上一次的設定同折重新學） | 驗證玩家（和交的那一份配對） | 對數損失（驗證） |\n|---|---|---|---|\n| 抽題種子 1（正式） | 0.7366 → 0.7411（+0.0045 ± 0.0029） | 0.7251 → 0.7297（+0.0047 ± 0.0057） | 0.960 → 0.937 |\n| 抽題種子 2 | +0.0041 ± 0.0027 | +0.0023 ± 0.0052 | 0.965 → 0.943 |\n| 抽題種子 3 | +0.0032 ± 0.0029 | −0.0007 ± 0.0059 | 0.953 → 0.933 |\n\n學到的參數：ε 0.48、τ_o 0.52、σ_m 0.63 級、σ_b 1.36 級。800 題改 76 題（75 題差一級、1 題差兩級；往上 39、往下 37）。\n綜合估計約 +0.003，**低於原本的換版門檻 0.005**；使用者 11/16 看過這些數字後決定做成正式版、門檻用 0.002（`--min-gain 0.002`），\n上傳 AIdea 前一樣先確認。上傳後不依 Public 分數換版本。'),
    ("code", '# 24.1 對手證據重尾（--robust）＋四個 KataGo 主幹（k02、k03、k04、k06）的證據平均 vs 11/15 22:35 交的那一份；\n# 驗證玩家進步超過 0.002（11/16 使用者決定的門檻）才產生 submission（只用 CPU，約 6 分鐘）\nfrom datetime import datetime\nKS = [\'k02_kata_b18_ft_ho80\', \'k03_kata_b18_ft2_ho80\', \'k04_kata_b18_ft_s2_ho80\', \'k06_kata_b18_both_ho80\']\nR06 = \'r06_policy_ch192_b10_k8_sym8_180k\'\nMETA6 = f\'{PROJ}/meta/{R06}\'\nMMK = f\'{PROJ}/meta/mm_k02\'           # 11/15 22:35 交的那一份（23.1）\nMMR = f\'{PROJ}/meta/mm_k4_robust\'\nSUB = f"{PROJ}/predictions/submission_task2_rank__mm_k4_robust__{datetime.now().strftime(\'%Y%m%d_%H%M\')}.csv"\nneed = [f\'{MMK}/mm_choice.json\', f\'{META6}/meta_tied_choice.json\', f\'{META6}/feats_val__{R06}.npz\']\nneed += [f\'{PROJ}/meta/{k}/feats_{s}__{k}.npz\' for k in KS for s in (\'holdout\', \'val\', \'test_public\', \'test_private\')]\nmiss = [p for p in need if not os.path.exists(p)]\nif miss:\n    print(\'缺這些檔（第 22、23 節要先跑過）：\', miss)\nelse:\n    for k in KS:          # 每個主幹在自己的保留玩家上學每盤合併權重（k02 已經有；其他沒有就先算，一個約 1 分鐘）\n        M = f\'{PROJ}/meta/{k}\'\n        if not os.path.exists(f\'{M}/meta_tied_choice.json\'):\n            print(\'meta_tied：\', k)\n            !python -m src.meta_tied --fit "{M}/feats_holdout__{k}.npz" --eval "{M}/feats_val__{k}.npz" --out "{M}" \\\n                --current "{META6}/meta_tied_choice.json" --current-eval "{META6}/feats_val__{R06}.npz" | tail -4\n    EV = \' \'.join(f\'--evidence "{PROJ}/meta/{k}/feats_holdout__{k}.npz" "{PROJ}/meta/{k}/meta_tied_choice.json" \'\n                  f\'"{PROJ}/meta/{k}/feats_val__{k}.npz" "{PROJ}/meta/{k}/feats_test_public__{k}.npz" \'\n                  f\'"{PROJ}/meta/{k}/feats_test_private__{k}.npz"\' for k in KS)\n    !python -m src.meta_matchmaking {EV} --robust --baseline-mm "{MMK}/mm_choice.json" --min-gain 0.002 --out "{MMR}" --submission "{SUB}"\nif os.path.exists(SUB):\n    out = SUB\n    print(\'接著跑 24.2 檢查並下載；上傳 AIdea 前先確認\')\nelse:\n    globals().pop(\'out\', None)\n    print(\'沒有產生 submission；目前交的維持不變\')'),
    ("code", "# 24.2 上傳前檢查（和 8-C 同一格）：通過才產生 submission_rank.csv 並下載\n" + CHECK_SRC),
    ("md", '## 25. 每一手的證據換個合併法＋8 向對稱小樣本（v2026-11-18，A100 約 40 分鐘）\n\n**為什麼**：11/18 使用者決定截止前再試幾個方向（`docs/breakthrough/README.md` 第 4b、4c 節）。這一節只**算資料**，比較都在本機做：\n\n* **25.1 前半（只用 CPU）**：`src.move_extra` 從第 22、23 節存下的每一手原始檔（`moves_<tag>_<side>__<主幹>.npz`），依這一手的難度（各等級 policy 熵的平均，三等分）分組、把每一手的證據截斷、改成每一手投一票，多算 9 種每盤證據（k02、k03、k04、k06 × 保留／驗證／兩份測試題，每份 < 10 MB，本機用 Drive 連接器下載）。不用重算 GPU。\n* **25.1 後半（A100）**：k02 的驗證玩家 4,879 盤用**另一半的 4 種轉法**（`--sym-set 1,3,4,6`）再算一次，和原本的 4 向（0,2,5,7）合併成 8 向（`--merge-tags`，lp/lik/top1/ent 都是各轉法的平均，所以合併後和直接算 8 向相同）。本機比 4 向 vs 8 向，明顯有用才考慮四個主幹全部重算（約 10 個 A100 小時，到時再問）。\n\n**時間**：前半約 10 分鐘（讀 Drive 上的原始檔），後半約 25 分鐘（11/12 估計：32,000 盤 4 向約 2.6 小時）。全部在同一格；最後同步 Drive 並釋放執行階段，關掉分頁也會跑完。這一節不產生 submission。'),
    ("code", '# 25.1 每一手證據的其他合併法（move_extra，CPU）＋ k02 驗證玩家 8 向對稱（另一半 4 種轉法，A100）；\n# 只算資料、不產生 submission；最後同步 Drive 並釋放執行階段（關掉分頁也會跑完；斷線再按一次會接著做）\nimport time\nfrom google.colab import drive, runtime\nKS = [\'k02_kata_b18_ft_ho80\', \'k03_kata_b18_ft2_ho80\', \'k04_kata_b18_ft_s2_ho80\', \'k06_kata_b18_both_ho80\']\nTAGS = [\'holdout\', \'val\', \'test_public\', \'test_private\']\nneed = [f\'{PROJ}/meta/{k}/moves_{t}_{s}__{k}.npz\' for k in KS for t in TAGS for s in (\'target\', \'opponent\')]\nmiss = [x for x in need if not os.path.exists(x)]\nif miss:\n    raise SystemExit(f\'缺每一手的原始檔（第 22、23 節要先跑過）：{miss[:4]} …共 {len(miss)} 個\')\nt0 = time.time()\nfor k in KS:\n    M = f\'{PROJ}/meta/{k}\'\n    if all(os.path.exists(f\'{M}/extra_{t}__{k}.npz\') for t in TAGS):\n        print(k, \'：已經算過\'); continue\n    !python -m src.move_extra --meta "{M}" --tags holdout val test_public test_private --ref-tag holdout\nprint(f\'move_extra 完成（{(time.time() - t0) / 60:.1f} 分鐘）\')\nK2 = \'k02_kata_b18_ft_ho80\'\nCK2, META2 = f\'{PROJ}/checkpoints/{K2}/last.pt\', f\'{PROJ}/meta/{K2}\'\nif not os.path.exists(f\'{META2}/feats_val_s8__{K2}.npz\'):\n    KCACHE = f\'{PROJ}/katago\'\n    os.environ[\'KATAGO_PY\'] = \'/content/KataGo/python\'\n    !python -m src.kata_setup --cache "{KCACHE}" | tail -3\n    t1 = time.time()\n    !python -m src.move_features --data /content/data/train --ckpt "{CK2}" --out "{META2}" --split val --sym-set 1,3,4,6 --tag val_c\n    !python -m src.move_features --data /content/data/train --ckpt "{CK2}" --out "{META2}" --split val --syms 4 --merge-tags val val_c --tag val_s8\n    print(f\'8 向對稱（另一半 4 種轉法）：{(time.time() - t1) / 60:.1f} 分鐘\')\nprint(\'產生的檔：\', sorted(f for k in KS for f in os.listdir(f\'{PROJ}/meta/{k}\') if f.startswith((\'extra_\', \'feats_val_s8\'))))\ntime.sleep(30)\ndrive.flush_and_unmount()\nprint(\'Drive 已同步，釋放執行階段\')\nruntime.unassign()'),
    ("md", '## 26. 全部玩家＋對手難手加權＋多抽題（v2026-11-18b，只用 CPU，約 10 分鐘）\n\n**為什麼**（`docs/breakthrough/README.md` 第 4c 節）：11/18 截止前再試的四個方向裡，留下三個方向一致的小改進，做成一個候選：\n\n* **全部玩家一起學**：A 只在 788 位保留玩家上學，197 位驗證玩家只拿來比；兩批都是主幹沒看過的玩家，最後一版全部 985 位一起學。\n* **likc 依這一手的難度分三組**（25.1 的 `src.move_extra`）：四個主幹學到的權重幾乎一樣——對手的難手最能分辨等級（簡單／中等／困難 ≈ 0.7／1.9／2.6），目標玩家的難手幾乎不加分。\n* **每位玩家用三個抽題種子**（抽題的雜訊小一點）。\n\n**怎麼比**：保留＋驗證合併、按玩家 5 折、**整條流程都在折內學**（每盤權重、階層模型、平移），和「A 的配方」用同樣的折、同一批題目配對比較。這一版沒有完全沒用過的驗證玩家可以比，所以門檻看合併 5 折（`--min-gain 0`：要有進步才寫）。\n\n**本機先跑過（11/18）**：A 的配方 0.7369 → 0.7392（**+0.0024 ± 0.0015**；保留玩家 +0.0031、驗證玩家 −0.0003）。和 A 不同 36 / 800 題（public 24、private 12；沒有差兩級以上），本機檔 md5 `1298edca…`。試了六種每一手的合併法才挑到這一種，有選模偏差，誠實估計約 +0.001～0.002。使用者 11/18 看過這些數字後決定做成正式版；**上傳 AIdea 前一樣先確認**，上傳後不依 Public 分數換版本。'),
    ("code", '# 26.1 全部玩家（保留＋驗證）＋ likc 依難度分組 ＋ 三個抽題種子（src.meta_pool，只用 CPU，約 10 分鐘）；\n# 和 A 的配方合併 5 折配對比較，有進步才寫 submission；再和目前交的 A（24.1 的 mm_choice.json）逐題比\nfrom datetime import datetime\nKS = [\'k02_kata_b18_ft_ho80\', \'k03_kata_b18_ft2_ho80\', \'k04_kata_b18_ft_s2_ho80\', \'k06_kata_b18_both_ho80\']\nTAGS = [\'holdout\', \'val\', \'test_public\', \'test_private\']\nMMR = f\'{PROJ}/meta/mm_k4_robust\'       # A：11/17 01:32 交的那一份（24.1）\nPOOL = f\'{PROJ}/meta/pool_k4_bins\'\nSUB = f"{PROJ}/predictions/submission_task2_rank__pool_k4_bins__{datetime.now().strftime(\'%Y%m%d_%H%M\')}.csv"\nneed = [f\'{MMR}/mm_choice.json\'] + [f\'{PROJ}/meta/{k}/meta_tied_choice.json\' for k in KS]\nneed += [f\'{PROJ}/meta/{k}/{p}_{t}__{k}.npz\' for k in KS for p in (\'feats\', \'extra\') for t in TAGS]\nmiss = [x for x in need if not os.path.exists(x)]\nif miss:\n    print(\'缺這些檔（第 24 節、25.1 要先跑過）：\', miss)\nelse:\n    EV = \' \'.join(f\'--evidence "{PROJ}/meta/{k}/feats_holdout__{k}.npz" "{PROJ}/meta/{k}/meta_tied_choice.json" \'\n                  f\'"{PROJ}/meta/{k}/feats_val__{k}.npz" "{PROJ}/meta/{k}/feats_test_public__{k}.npz" \'\n                  f\'"{PROJ}/meta/{k}/feats_test_private__{k}.npz"\' for k in KS)\n    !python -m src.meta_pool {EV} --likc-bins --question-seeds 1 11 21 --baseline-mm "{MMR}/mm_choice.json" \\\n        --min-gain 0 --out "{POOL}" --submission "{SUB}"\nif os.path.exists(SUB):\n    out = SUB\n    print(\'接著跑 26.2 檢查並下載；上傳 AIdea 前先確認\')\nelse:\n    globals().pop(\'out\', None)\n    print(\'沒有產生 submission；目前交的維持不變\')'),
    ("code", "# 26.2 上傳前檢查（和 8-C 同一格）：通過才產生 submission_rank.csv 並下載\n" + CHECK_SRC),
    ("md", '## 27. 讓模型自己學每一手的權重（v2026-11-18c，只用 CPU，約 1 小時）\n\n**為什麼**（`docs/breakthrough/README.md` 第 4d 節）：26 節把 likc 依「這一手難不難」分三組、各自一個權重（合併 5 折 +0.0018）。這裡推廣成每一手的權重函數 a(x) = c + Σ_j g_j(x_j)：每一手 6 個描述值（難度、各等級看法分歧、是不是第一選擇、第幾手、這一手多常見、熵的差異），每個描述值一條 8 個節點的折線，目標玩家與對手各一組、四個主幹分開學。a 對參數是線性的，所以先把每盤的節點總和算好，學法就和每盤合併權重一樣是「整題」交叉熵的**凸問題**（起點 = 原本、只會往資料支持的方向偏）。（先試過的小網路版本在假資料上過擬合，不用。）\n\n**27.1**：`src.move_weight` 從第 22、23 節存的每一手原始檔（Drive 上，太大不能下載到本機）學，合併 5 折每一折只用那一折的訓練玩家（和 26 節同一組折），每個主幹輸出 `likw__<主幹>.npz`（約 5 MB，本機下載比較）；接著 `src.meta_pool --likc-learned` 產生候選 submission（和 A 的配方合併 5 折配對比較；**不上傳**，要不要換由本機和 26 節的 F 比過再決定）。\n\n**27.2**：上傳前檢查（決定換的時候才跑）。'),
    ("code", '# 27.1 讓模型自己學每一手的權重（src.move_weight，四個主幹、合併 5 折＋全部玩家）→ meta_pool --likc-learned 候選（只用 CPU，約 1 小時）\nfrom datetime import datetime\nKS = [\'k02_kata_b18_ft_ho80\', \'k03_kata_b18_ft2_ho80\', \'k04_kata_b18_ft_s2_ho80\', \'k06_kata_b18_both_ho80\']\nTAGS = [\'holdout\', \'val\', \'test_public\', \'test_private\']\nMMR = f\'{PROJ}/meta/mm_k4_robust\'        # A：11/17 01:32 交的那一份（24.1）\nPOOLW = f\'{PROJ}/meta/pool_k4_learned\'\nSUB = f"{PROJ}/predictions/submission_task2_rank__pool_k4_learned__{datetime.now().strftime(\'%Y%m%d_%H%M\')}.csv"\nneed = [f\'{MMR}/mm_choice.json\'] + [f\'{PROJ}/meta/{k}/meta_tied_choice.json\' for k in KS]\nneed += [f\'{PROJ}/meta/{k}/feats_{t}__{k}.npz\' for k in KS for t in TAGS]\nneed += [f\'{PROJ}/meta/{k}/moves_{t}_{s}__{k}.npz\' for k in KS for t in TAGS for s in (\'target\', \'opponent\')]\nmiss = [x for x in need if not os.path.exists(x)]\nif miss:\n    print(\'缺這些檔（第 22～24 節要先跑過）：\', miss[:6], f\'…共 {len(miss)} 個\')\nelse:\n    EV = \' \'.join(f\'--evidence "{PROJ}/meta/{k}/feats_holdout__{k}.npz" "{PROJ}/meta/{k}/meta_tied_choice.json" \'\n                  f\'"{PROJ}/meta/{k}/feats_val__{k}.npz" "{PROJ}/meta/{k}/feats_test_public__{k}.npz" \'\n                  f\'"{PROJ}/meta/{k}/feats_test_private__{k}.npz"\' for k in KS)\n    !python -m src.move_weight {EV} --question-seeds 1 11 21\n    !python -m src.meta_pool {EV} --likc-learned --question-seeds 1 11 21 --baseline-mm "{MMR}/mm_choice.json" \\\n        --min-gain 0 --out "{POOLW}" --submission "{SUB}"\nprint(\'likw 檔：\', [f\'{PROJ}/meta/{k}/likw__{k}.npz\' for k in KS if os.path.exists(f\'{PROJ}/meta/{k}/likw__{k}.npz\')])\nif os.path.exists(SUB):\n    out = SUB\n    print(\'候選 submission 已寫入（先不要上傳；本機和 F 比過再決定要不要跑 27.2）\')\nelse:\n    globals().pop(\'out\', None)\n    print(\'沒有產生 submission\')'),
    ("code", "# 27.2 上傳前檢查（和 8-C 同一格）：通過才產生 submission_rank.csv 並下載（決定換的時候才跑）\n" + CHECK_SRC),
    ("md", '## 28. k07：等級從 KataGo 的對局資訊入口進去（v2026-11-19，A100，分兩段）\n\n**為什麼**（`docs/kata_backbone/README.md` 第 12 節）：k02～k06 都把 KataGo 的段位設定固定成「2 級」，只在最後一層加每個等級的修正，五個主幹的答案相關 0.999。\nk07 改用 KataGo 原本的「對局資訊」入口：每個等級一個向量（起點 = KataGo 在 11 級／8 級／5 級／2 級／1～6 段設定下的編碼，之後再學），\n加在主幹入口、影響全部 18 個區塊。訓練時每個局面只算真實等級那一次（條件落子損失，和 KataGo 練人類棋風網路的方式相同，計算量和 k02 一樣）；\n推論時 10 個等級各算一次（計算量 10 倍），每盤特徵只算 1 向對稱。不保證有效，預期 +0～+0.004。\n\n**28.1 試跑（約 2～2.5 A100 小時）**：從 KataGo 原本的權重開始、整個主幹一起練 8,000 步（80 GB：64 盤 × 6,000 步，看過的盤數相同），\n算驗證玩家的每盤特徵；另外算 k02 驗證玩家 1 向的特徵當同條件對照。本機看 k07 單獨的分數、和 k02 的玩家偏差相關、k02＋k07 合起來有沒有進步，\n再決定要不要做 28.2。\n\n**28.2 第二段（約 9 A100 小時；28.1 過門檻、使用者確認後才跑）**：接著 28.1 再練 22,000 步（學習率重新開始），\n算保留／驗證／兩份測試題的每盤特徵（1 向），保留玩家特徵切小檔。之後在本機接進第 27 節的流程比較。'),
    ("code", '# 28.1 k07 試跑：等級從 KataGo 對局資訊入口進去（--kata-rank-input meta），從 KataGo 原本的權重開始、整個主幹一起練；\n# 練完算驗證玩家的每盤特徵（1 向；10 個等級各算一次主幹），另外算 k02 驗證玩家 1 向的特徵當同條件對照。\n# 最後同步 Drive 並釋放執行階段。全部在這一格：關掉分頁也會跑完；斷線再按一次會接著做。不產生 submission。\nimport json, time, numpy as np, torch\nfrom google.colab import drive, runtime\nK2, K7A = \'k02_kata_b18_ft_ho80\', \'k07a_kata_b18_meta_ho80\'\nKCACHE = f\'{PROJ}/katago\'; KCKPT = f\'{KCACHE}/b18c384nbt-humanv0.ckpt\'\nos.environ[\'KATAGO_PY\'] = \'/content/KataGo/python\'\n!python -m src.kata_setup --cache "{KCACHE}" | tail -3\nPLAN = f\'{PROJ}/checkpoints/{K7A}_plan.json\'      # 第一次決定的每步盤數／步數，續訓時沿用\nif os.path.exists(PLAN):\n    BG, STEPS, WARM = json.load(open(PLAN))\nelse:\n    big = torch.cuda.get_device_properties(0).total_memory > 60 * 2**30\n    BG, STEPS, WARM = (64, 6000, 300) if big else (48, 8000, 400)   # 看過的盤數相同（38.4 萬盤次）\n    json.dump([BG, STEPS, WARM], open(PLAN, \'w\'))\nprint(\'GPU\', torch.cuda.get_device_name(0), f\'→ 每步 {BG} 盤 × {STEPS} 步（暖機 {WARM}）\')\nt0 = time.time()\n!python -m src.train_rank --data /content/data/train \\\n    --ckpt "{PROJ}/checkpoints/{K7A}" --kata-ckpt "{KCKPT}" \\\n    --model kata --kata-rank-input meta --kata-unfreeze -1 --kata-lr-mult 0.2 \\\n    --steps {STEPS} --warmup {WARM} --batch-games {BG} --k 8 \\\n    --lr 5e-4 --augment d4 --workers 8 \\\n    --eval-every 2000 --save-every 1000 --max-hours 3 --init-seed 7 \\\n    --holdout-per-rank 80 --holdout-games-per-player 25\nprint(f\'訓練 {(time.time() - t0) / 3600:.2f} 小時\')\nCK7A, META7A = f\'{PROJ}/checkpoints/{K7A}/last.pt\', f\'{PROJ}/meta/{K7A}\'\nCK2, META2 = f\'{PROJ}/checkpoints/{K2}/last.pt\', f\'{PROJ}/meta/{K2}\'\nstep7 = torch.load(CK7A, map_location=\'cpu\', weights_only=False)[\'step\'] if os.path.exists(CK7A) else 0\nif step7 < STEPS:\n    print(f\'還沒練完（{step7} / {STEPS} 步）：這一格再按一次會接著練\')\nelse:\n    t1 = time.time()\n    !python -m src.move_features --data /content/data/train --ckpt "{CK7A}" --out "{META7A}" --split val --syms 1\n    print(f\'k07 驗證玩家特徵 {(time.time() - t1) / 3600:.2f} 小時\')\n    t1 = time.time()\n    !python -m src.move_features --data /content/data/train --ckpt "{CK2}" --out "{META2}" --split val --syms 1 --tag val_s1\n    print(f\'k02 驗證玩家 1 向特徵 {(time.time() - t1) / 60:.1f} 分鐘\')\n    print(\'特徵：\', sorted(f for f in os.listdir(META7A) if f.startswith(\'feats_\')), os.path.exists(f\'{META2}/feats_val_s1__{K2}.npz\'))\n    time.sleep(30)\n    drive.flush_and_unmount()\n    print(\'Drive 已同步，釋放執行階段\')\n    runtime.unassign()'),
    ("code", '# 28.2 k07 第二段（試跑過門檻、使用者確認後才跑；約 9 A100 小時）：接著 28.1 再練（學習率重新開始），\n# 算保留／驗證／兩份測試題的每盤特徵（1 向），保留玩家特徵另存 float16 切三份；最後同步 Drive 並釋放執行階段。\n# 全部在這一格：關掉分頁也會跑完；斷線再按一次會接著做（特徵已算完的部分會用快取）。不產生 submission。\nimport json, time, numpy as np, torch\nfrom google.colab import drive, runtime\nK7A, K7 = \'k07a_kata_b18_meta_ho80\', \'k07_kata_b18_meta_ho80\'\nKCACHE = f\'{PROJ}/katago\'\nos.environ[\'KATAGO_PY\'] = \'/content/KataGo/python\'\n!python -m src.kata_setup --cache "{KCACHE}" | tail -3\nif not os.path.exists(f\'{PROJ}/checkpoints/{K7A}/last.pt\'):\n    raise SystemExit(\'先跑 28.1\')\nPLAN = f\'{PROJ}/checkpoints/{K7}_plan.json\'\nif os.path.exists(PLAN):\n    BG, STEPS, WARM = json.load(open(PLAN))\nelse:\n    big = torch.cuda.get_device_properties(0).total_memory > 60 * 2**30\n    BG, STEPS, WARM = (64, 16500, 400) if big else (48, 22000, 500)   # 看過的盤數相同（105.6 萬盤次）\n    json.dump([BG, STEPS, WARM], open(PLAN, \'w\'))\nprint(\'GPU\', torch.cuda.get_device_name(0), f\'→ 每步 {BG} 盤 × {STEPS} 步（暖機 {WARM}）\')\nt0 = time.time()\n!python -m src.train_rank --data /content/data/train \\\n    --ckpt "{PROJ}/checkpoints/{K7}" --init-from "{PROJ}/checkpoints/{K7A}/last.pt" \\\n    --model kata --kata-rank-input meta --kata-unfreeze -1 --kata-lr-mult 0.2 \\\n    --steps {STEPS} --warmup {WARM} --batch-games {BG} --k 8 \\\n    --lr 5e-4 --augment d4 --workers 8 \\\n    --eval-every 4000 --save-every 1000 --max-hours 5 --init-seed 17 \\\n    --holdout-per-rank 80 --holdout-games-per-player 25\nprint(f\'訓練 {(time.time() - t0) / 3600:.2f} 小時\')\nCK7, META7 = f\'{PROJ}/checkpoints/{K7}/last.pt\', f\'{PROJ}/meta/{K7}\'\nstep7 = torch.load(CK7, map_location=\'cpu\', weights_only=False)[\'step\'] if os.path.exists(CK7) else 0\nif step7 < STEPS:\n    print(f\'還沒練完（{step7} / {STEPS} 步）：這一格再按一次會接著練\')\nelse:\n    for s in [\'public\', \'private\']:\n        !mkdir -p /content/data/test_{s} && cp -ru "{PROJ}/packed/test_{s}/." /content/data/test_{s}/\n    t1 = time.time()\n    !python -m src.move_features --data /content/data/train --ckpt "{CK7}" --out "{META7}" --split val --syms 1\n    for s in [\'public\', \'private\']:\n        !python -m src.move_features --data /content/data/test_{s} --ckpt "{CK7}" --out "{META7}" --split all --tag test_{s} --syms 1\n    !python -m src.move_features --data /content/data/train --ckpt "{CK7}" --out "{META7}" --split holdout --syms 1\n    print(f\'特徵 {(time.time() - t1) / 3600:.2f} 小時\')\n    # 保留玩家的特徵檔約 12.5 MB：另存 float16、切成三份（Drive 連接器下載上限 10 MB，本機分析用）\n    z = np.load(f\'{META7}/feats_holdout__{K7}.npz\')\n    n = len(z[\'y\']); q = [0, n // 3, 2 * n // 3, n]\n    for i in range(3):\n        d = {}\n        for k in z.files:\n            a = z[k]\n            if a.shape[:1] == (n,):\n                a = a[q[i]:q[i + 1]]\n            d[k] = a.astype(np.float16) if a.dtype == np.float32 else a\n        np.savez_compressed(f\'{META7}/feats_holdout__k07_f16_part{i}.npz\', **d)\n    print(\'特徵：\', sorted(f for f in os.listdir(META7) if f.startswith(\'feats_\')))\n    time.sleep(30)\n    drive.flush_and_unmount()\n    print(\'Drive 已同步，釋放執行階段\')\n    runtime.unassign()'),
    ("md", '## 29. 整盤池化的等級頭（v2026-11-19b，A100 約 2.5 小時，試跑）\n\n**為什麼**（來源：競賽一 11/18～19 的實驗）：競賽二到目前為止的等級證據都是「逐手」的——每一手各自算 10 級 log 似然或 logits，再平均或加權相加；\nk02 訓練時也只在 8 手的 log 機率上平均。模型裡沒有「先把一盤很多手的特徵池化、再判斷等級」。競賽一的認人模型改成「每一手過 MLP → 整盤平均」、\n訓練時每盤看 32 手之後，單獨訊號 0.46 → 0.58。\n\n**做法**（`src/rank_pool.py`）：每一手取「實際落點那一格的主幹特徵＋整盤平均＋主幹 10 級 policy 對這手的 log 機率」→ 兩層 MLP（512）→ 整盤平均 → 10 級 logits，\n等級交叉熵（軟標籤 0.3）。主幹 r09（`r09_policy_ch192_b10_k8_sym8_180k_ho80`，競賽一實際跑過）一起練（學習率 1e-4、頭 5e-4、暖機 500），\n每盤 32 手 × 每批 64 盤 × 30,000 步。訓練玩家和 r09 完全同一組切法，**驗證玩家與保留玩家都排除**。\n每 5,000 步在驗證玩家與「訓練玩家抽樣 5,000 盤」上各評估一次，並列出同一組手的 r09 逐手證據當對照（看有沒有背人）。\n\n練完把 r09 的四份每盤特徵檔（第 14.2 節）裡的 lp 換成池化頭的輸出（目標玩家的手、對手的手各算一次、8 向對稱），其他欄位不動，\n另存成新的證據成員 `pool09_r09_k32`；本機只比「頭」：同一個 r09 的逐手證據 vs 池化頭。\n\n**門檻（看結果之前定好）**：驗證玩家上，池化頭成員對 r09 逐手成員逐題配對 ≥ +0.005，而且訓練玩家與驗證玩家的差距沒有比 r09 自己的差距明顯變大，\n才換 k02 主幹做正式版（再約 4～5 小時，到時再問）。預期 +0.00～+0.01，主要在 5、10 盤的題。'),
    ("code", '# 29.1 池化頭試跑：r09 主幹一起練，每盤 32 手 × 每批 64 盤 × 30,000 步；練完算四份特徵（lp 換成池化頭的）、保留玩家特徵切小檔，\n# 最後同步 Drive 並釋放執行階段。全部在這一格：關掉分頁也會跑完；斷線再按一次會接著做。不產生 submission。\nimport time, numpy as np, torch\nfrom google.colab import drive, runtime\nR09, P09 = \'r09_policy_ch192_b10_k8_sym8_180k_ho80\', \'pool09_r09_k32\'\nCK9, META9 = f\'{PROJ}/checkpoints/{R09}/last.pt\', f\'{PROJ}/meta/{R09}\'\nCKP, METAP = f\'{PROJ}/checkpoints/{P09}\', f\'{PROJ}/meta/{P09}\'\nTAGS = [\'val\', \'holdout\', \'test_public\', \'test_private\']\nneed = [CK9] + [f\'{META9}/feats_{t}__{R09}.npz\' for t in TAGS]\nmiss = [x for x in need if not os.path.exists(x)]\nif miss:\n    raise SystemExit(f\'缺這些檔（第 14 節要先跑過）：{miss}\')\nSTEPS = 30000\nt0 = time.time()\n!python -m src.rank_pool train --data /content/data/train --init "{CK9}" --out "{CKP}" \\\n    --k 32 --batch 64 --steps {STEPS} --lr 5e-4 --lr-backbone 1e-4 --warmup 500 \\\n    --eval-every 5000 --save-every 1000 --log-every 500 --max-hours 4 --workers 8\nprint(f\'訓練 {(time.time() - t0) / 3600:.2f} 小時\')\nstepp = torch.load(f\'{CKP}/last.pt\', map_location=\'cpu\', weights_only=False)[\'step\'] if os.path.exists(f\'{CKP}/last.pt\') else 0\nif stepp < STEPS:\n    print(f\'還沒練完（{stepp} / {STEPS} 步）：這一格再按一次會接著練\')\nelse:\n    for s in [\'public\', \'private\']:\n        !mkdir -p /content/data/test_{s} && cp -ru "{PROJ}/packed/test_{s}/." /content/data/test_{s}/\n    t1 = time.time()\n    os.makedirs(METAP, exist_ok=True)\n    for t in TAGS:\n        data = \'/content/data/train\' if t in (\'val\', \'holdout\') else f\'/content/data/{t}\'\n        outp = f\'{METAP}/feats_{t}__{P09}.npz\'\n        if not os.path.exists(outp):\n            !python -m src.rank_pool feats --ckpt "{CKP}/last.pt" --data {data} --base "{META9}/feats_{t}__{R09}.npz" --out "{outp}" --syms 8\n    print(f\'特徵 {(time.time() - t1) / 60:.1f} 分鐘\')\n    z = np.load(f\'{METAP}/feats_holdout__{P09}.npz\')      # 約 12 MB：另存 float16、切成三份（Drive 連接器下載上限 10 MB）\n    n = len(z[\'y\']); q = [0, n // 3, 2 * n // 3, n]\n    for i in range(3):\n        d = {}\n        for k in z.files:\n            a = z[k]\n            if a.shape[:1] == (n,):\n                a = a[q[i]:q[i + 1]]\n            d[k] = a.astype(np.float16) if a.dtype == np.float32 else a\n        np.savez_compressed(f\'{METAP}/feats_holdout__pool09_f16_part{i}.npz\', **d)\n    print(\'特徵：\', sorted(f for f in os.listdir(METAP) if f.startswith(\'feats_\')))\n    !tail -16 "{CKP}/log.csv"\n    time.sleep(30)\n    drive.flush_and_unmount()\n    print(\'Drive 已同步，釋放執行階段\')\n    runtime.unassign()'),
    ("md", '## 30. 練更久（k08）與更大的等級頭（k09）（v2026-11-20，A100，一次跑一個）\n\n**為什麼**：11/20 使用者決定在目前最好的版本上「加大訓練次數或模型複雜度」都試試看，不因為之前的經驗（k03 接著練、k04 換種子、k05 多資料都和 k02 相關 0.999）就不試。\nL（v2026-11-18c）的四個 KataGo 主幹裡，k03 是練最多的（k02 再練 8 萬步）；等級頭只是一層 1×1 卷積（`rank_delta`：每個等級對共用落子分數的修正）。\n\n* **30.1 k08「練更久」**：從 k03 接著再練一輪，架構不變、學習率從 2.5e-4 降到 0（和 k03 同一套設定，`--init-seed 8`）。累計訓練量是 k02 的 3.7 倍。\n* **30.2 k09「模型更大」**：從 k03 接著練，等級頭另外加 2 個殘差塊（256 通道、3×3 卷積＋整盤池化偏移，約多 340 萬參數；`--kata-rank-tower 2`）。\n  新加的部分從 0 開始，一開始答案和 k03 完全一樣；其他設定和 k08 逐字相同（同一個 `--init-seed 8`），所以 k09 − k08 就是更大的等級頭的效果。\n\n每一格：訓練 → 保留／驗證／兩份測試題的每盤特徵（4 向）→ 保留玩家特徵切小檔 → 同步 Drive → 釋放執行階段。\n**時間（A100 40 GB，每步 48 盤 × 80,000 步）**：k08 訓練約 10.7 小時（470 毫秒／步）＋特徵約 2.6 小時；k09 每步約多 10～15%。\n\n**之後怎麼比**（看結果之前定好）：本機和 k07 同一套比法（`docs/breakthrough/cpu16/lab16.py`）——\nL 的整條流程（合併 5 折、同折同題配對）加入 k08／k09 當第五個主幹、或換掉 k03，和 L 配對比較；\n進步超過 0.005 才建議換，由使用者決定要不要上傳。不保證有效。'),
    ("code", '# 30.1 k08「練更久」：從 k03（k02 再練 8 萬步）接著再練一輪，架構不變，學習率從 2.5e-4 降到 0（和 k03 同一套設定，只換資料順序 --init-seed 8）。\n# 11/20 使用者決定「加大訓練次數／模型複雜度都試」；k08 先跑、k09（更大的等級頭）接著跑。不保證有效。\n# 練完算保留／驗證／兩份測試題的特徵（4 向）、保留玩家特徵切小檔、同步 Drive、釋放執行階段，全部在這一格。\n# 11/20 實際是在 v2026-11-19b 的筆記本裡用 exec 執行 Drive 上的 runs/k08_run.py（內容和這格逐字相同）。斷線再執行一次會續訓／跳過已算好的特徵。\nimport json, os, time\nimport numpy as np, torch\nfrom google.colab import drive, runtime\n_sh = get_ipython().system\nK3, K8 = \'k03_kata_b18_ft2_ho80\', \'k08_kata_b18_ft3_ho80\'\nKCACHE = f\'{PROJ}/katago\'\nos.environ[\'KATAGO_PY\'] = \'/content/KataGo/python\'\n_sh(f\'python -m src.kata_setup --cache "{KCACHE}" | tail -3\')\nPLAN = f\'{PROJ}/checkpoints/{K8}_plan.json\'      # 第一次決定的每步盤數／步數，續訓時沿用\nif os.path.exists(PLAN):\n    BG, STEPS, WARM = json.load(open(PLAN))\nelse:\n    big = torch.cuda.get_device_properties(0).total_memory > 60 * 2**30\n    BG, STEPS, WARM = (64, 60000, 500) if big else (48, 80000, 700)   # 看過的盤數相同（384 萬盤次，和 k03 一樣）\n    os.makedirs(os.path.dirname(PLAN), exist_ok=True)\n    json.dump([BG, STEPS, WARM], open(PLAN, \'w\'))\nprint(\'GPU\', torch.cuda.get_device_name(0), f\'→ 每步 {BG} 盤 × {STEPS} 步（暖機 {WARM}）\', flush=True)\n_sh(f\'python -m src.train_rank --data /content/data/train \'\n    f\'--ckpt "{PROJ}/checkpoints/{K8}" --init-from "{PROJ}/checkpoints/{K3}/last.pt" \'\n    f\'--model kata --kata-unfreeze -1 --kata-lr-mult 0.2 \'\n    f\'--steps {STEPS} --warmup {WARM} --batch-games {BG} --k 8 \'\n    f\'--lr 2.5e-4 --soft-alpha 0.3 --loss-level game --augment d4 --workers 8 \'\n    f\'--eval-every 2000 --save-every 1000 --max-hours 13 --init-seed 8 \'\n    f\'--holdout-per-rank 80 --holdout-games-per-player 25\')\nCK8, META8 = f\'{PROJ}/checkpoints/{K8}/last.pt\', f\'{PROJ}/meta/{K8}\'\nstep8 = torch.load(CK8, map_location=\'cpu\', weights_only=False)[\'step\'] if os.path.exists(CK8) else 0\nif step8 < STEPS:\n    print(f\'還沒練完（{step8} / {STEPS} 步）：再執行一次會接著練\')\nelse:\n    t1 = time.time()\n    for s in [\'public\', \'private\']:\n        _sh(f\'mkdir -p /content/data/test_{s} && cp -ru "{PROJ}/packed/test_{s}/." /content/data/test_{s}/\')\n    for sp in [\'holdout\', \'val\']:\n        if not os.path.exists(f\'{META8}/feats_{sp}__{K8}.npz\'):\n            _sh(f\'python -m src.move_features --data /content/data/train --ckpt "{CK8}" --out "{META8}" --split {sp} --syms 4\')\n    for s in [\'public\', \'private\']:\n        if not os.path.exists(f\'{META8}/feats_test_{s}__{K8}.npz\'):\n            _sh(f\'python -m src.move_features --data /content/data/test_{s} --ckpt "{CK8}" --out "{META8}" --split all --tag test_{s} --syms 4\')\n    # 保留玩家的特徵檔約 12.5 MB：另存 float16、切成三份（Drive 連接器下載上限 10 MB，本機分析用）\n    z = np.load(f\'{META8}/feats_holdout__{K8}.npz\')\n    n = len(z[\'y\']); q = [0, n // 3, 2 * n // 3, n]\n    for i in range(3):\n        d = {}\n        for k in z.files:\n            a = z[k]\n            if a.shape[:1] == (n,):\n                a = a[q[i]:q[i + 1]]\n            d[k] = a.astype(np.float16) if a.dtype == np.float32 else a\n        np.savez_compressed(f\'{META8}/feats_holdout__k08_f16_part{i}.npz\', **d)\n    print(f\'特徵 {(time.time() - t1) / 60:.1f} 分鐘：\', sorted(f for f in os.listdir(META8) if f.startswith((\'feats_\', \'moves_\'))))\n    _sh(f\'tail -3 "{PROJ}/checkpoints/{K8}/log.csv"\')\n    time.sleep(30)\n    drive.flush_and_unmount()\n    print(\'Drive 已同步，釋放執行階段\')\n    runtime.unassign()'),
    ("code", '# 30.2 k09「模型更大」：從 k03 接著練，等級頭加 2 個殘差塊（256 通道、3×3 卷積；--kata-rank-tower 2，v2026-11-20 的程式）。\n# 新加的部分從 0 開始（一開始答案和 k03 完全一樣）；其他設定和 k08 逐字相同（同一個 --init-seed 8、同樣的資料順序），\n# 所以 k09 − k08 = 「更大的等級頭」的效果。k08 跑完才跑（使用者 11/20 決定一次跑一個）。不保證有效。\n# 練完算保留／驗證／兩份測試題的特徵（4 向）、保留玩家特徵切小檔、同步 Drive、釋放執行階段，全部在這一格。斷線再執行一次會續訓／跳過已算好的特徵。\nimport json, os, time\nimport numpy as np, torch\nfrom google.colab import drive, runtime\n_sh = get_ipython().system\nK3, K9 = \'k03_kata_b18_ft2_ho80\', \'k09_kata_b18_tower2_ho80\'\nKCACHE = f\'{PROJ}/katago\'\nos.environ[\'KATAGO_PY\'] = \'/content/KataGo/python\'\n_ver = [l.split(\'=\')[1].strip().strip(\'"\') for l in open(\'src/__init__.py\', encoding=\'utf-8\') if l.startswith(\'CODE_VERSION\')][0]\nif _ver < \'2026-11-20\':\n    raise SystemExit(f\'k09 需要 v2026-11-20 以後的程式（現在 {_ver}）：先跑第 0 節換新的 zip\')\n_sh(f\'python -m src.kata_setup --cache "{KCACHE}" | tail -3\')\nPLAN = f\'{PROJ}/checkpoints/{K9}_plan.json\'      # 第一次決定的每步盤數／步數，續訓時沿用\nif os.path.exists(PLAN):\n    BG, STEPS, WARM = json.load(open(PLAN))\nelse:\n    big = torch.cuda.get_device_properties(0).total_memory > 60 * 2**30\n    BG, STEPS, WARM = (64, 60000, 500) if big else (48, 80000, 700)   # 看過的盤數相同（384 萬盤次，和 k03 一樣）\n    os.makedirs(os.path.dirname(PLAN), exist_ok=True)\n    json.dump([BG, STEPS, WARM], open(PLAN, \'w\'))\nprint(\'GPU\', torch.cuda.get_device_name(0), f\'→ 每步 {BG} 盤 × {STEPS} 步（暖機 {WARM}）\', flush=True)\n_sh(f\'python -m src.train_rank --data /content/data/train \'\n    f\'--ckpt "{PROJ}/checkpoints/{K9}" --init-from "{PROJ}/checkpoints/{K3}/last.pt" \'\n    f\'--model kata --kata-unfreeze -1 --kata-lr-mult 0.2 --kata-rank-tower 2 --kata-tower-ch 256 \'\n    f\'--steps {STEPS} --warmup {WARM} --batch-games {BG} --k 8 \'\n    f\'--lr 2.5e-4 --soft-alpha 0.3 --loss-level game --augment d4 --workers 8 \'\n    f\'--eval-every 2000 --save-every 1000 --max-hours 15 --init-seed 8 \'\n    f\'--holdout-per-rank 80 --holdout-games-per-player 25\')\nCK9, META9 = f\'{PROJ}/checkpoints/{K9}/last.pt\', f\'{PROJ}/meta/{K9}\'\nstep9 = torch.load(CK9, map_location=\'cpu\', weights_only=False)[\'step\'] if os.path.exists(CK9) else 0\nif step9 < STEPS:\n    print(f\'還沒練完（{step9} / {STEPS} 步）：再執行一次會接著練\')\nelse:\n    t1 = time.time()\n    for s in [\'public\', \'private\']:\n        _sh(f\'mkdir -p /content/data/test_{s} && cp -ru "{PROJ}/packed/test_{s}/." /content/data/test_{s}/\')\n    for sp in [\'holdout\', \'val\']:\n        if not os.path.exists(f\'{META9}/feats_{sp}__{K9}.npz\'):\n            _sh(f\'python -m src.move_features --data /content/data/train --ckpt "{CK9}" --out "{META9}" --split {sp} --syms 4\')\n    for s in [\'public\', \'private\']:\n        if not os.path.exists(f\'{META9}/feats_test_{s}__{K9}.npz\'):\n            _sh(f\'python -m src.move_features --data /content/data/test_{s} --ckpt "{CK9}" --out "{META9}" --split all --tag test_{s} --syms 4\')\n    # 保留玩家的特徵檔約 12.5 MB：另存 float16、切成三份（Drive 連接器下載上限 10 MB，本機分析用）\n    z = np.load(f\'{META9}/feats_holdout__{K9}.npz\')\n    n = len(z[\'y\']); q = [0, n // 3, 2 * n // 3, n]\n    for i in range(3):\n        d = {}\n        for k in z.files:\n            a = z[k]\n            if a.shape[:1] == (n,):\n                a = a[q[i]:q[i + 1]]\n            d[k] = a.astype(np.float16) if a.dtype == np.float32 else a\n        np.savez_compressed(f\'{META9}/feats_holdout__k09_f16_part{i}.npz\', **d)\n    print(f\'特徵 {(time.time() - t1) / 60:.1f} 分鐘：\', sorted(f for f in os.listdir(META9) if f.startswith((\'feats_\', \'moves_\'))))\n    _sh(f\'tail -3 "{PROJ}/checkpoints/{K9}/log.csv"\')\n    time.sleep(30)\n    drive.flush_and_unmount()\n    print(\'Drive 已同步，釋放執行階段\')\n    runtime.unassign()'),
    ("md", '## 31. 每盤最後局面的 KataGo 勝率（v2026-11-23，GPU 約 10 分鐘）\n\n**為什麼**（`docs/breakthrough/README.md` 第 4h 節）：官方棋譜沒有勝負（RE[]）、也沒有 pass。本機試了「誰下最後一手」（輸的人認輸時，最後一手通常是贏的人下的）：\nL 在目標玩家贏得多的題低估約 0.09 級、輸得多的題高估約 0.08 級（`cpu16/lab22.py`）；放進對局配對模型、每盤的配對核依勝負挪動（贏的那盤對手通常比較弱），\n五折都學到一致的 δ_win ≈ −0.5，合併 5 折 +0.0010～+0.0020 ± 0.0016（`lab23.py`）。「最後一手」只是勝負的粗略代理，\n這一節用 KataGo 人類棋風網路的**價值頭**估計每盤最後局面誰贏（`src/final_value.py`），看更準的勝負能不能讓這一項變大。\n\n**31.1**：保留玩家（17,282 盤）、驗證玩家、兩份測試題，每盤一個局面；輸出 `meta/final_value/fv_<tag>.npz`（盤號和 k02 的特徵檔相同），同步 Drive 並釋放執行階段。\n不產生 submission；本機比較過、使用者確認後才會做成新的一份。'),
    ("code", '# 31.1 每盤最後局面的 KataGo 勝率（src.final_value；保留／驗證／兩份測試題，GPU 約 10 分鐘）；最後同步 Drive 並釋放執行階段\nimport time\nfrom google.colab import drive, runtime\nK2 = \'k02_kata_b18_ft_ho80\'\nKCACHE = f\'{PROJ}/katago\'; KCKPT = f\'{KCACHE}/b18c384nbt-humanv0.ckpt\'\nos.environ[\'KATAGO_PY\'] = \'/content/KataGo/python\'\n!python -m src.kata_setup --cache "{KCACHE}" | tail -3\nfor s in [\'public\', \'private\']:\n    !mkdir -p /content/data/test_{s} && cp -ru "{PROJ}/packed/test_{s}/." /content/data/test_{s}/\nFV = f\'{PROJ}/meta/final_value\'\nt0 = time.time()\nfor t in [\'holdout\', \'val\', \'test_public\', \'test_private\']:\n    data = \'/content/data/train\' if t in (\'holdout\', \'val\') else f\'/content/data/{t}\'\n    out = f\'{FV}/fv_{t}.npz\'\n    if not os.path.exists(out):\n        !python -m src.final_value --data {data} --games "{PROJ}/meta/{K2}/feats_{t}__{K2}.npz" --kata-ckpt "{KCKPT}" --out "{out}"\nprint(f\'{(time.time() - t0) / 60:.1f} 分鐘；\', sorted(os.listdir(FV)))\ntime.sleep(30)\ndrive.flush_and_unmount()\nprint(\'Drive 已同步，釋放執行階段\')\nruntime.unassign()'),
    ("md", '## 32. 每一手損失幾目（v2026-11-23c，A100 約 1～1.5 小時）\n\n**為什麼**（`docs/breakthrough/README.md` 第 4i 節）：L 的每盤證據都是「這一手像不像某個等級的人會下的」（人類棋風網路的 policy 似然），\n沒有用到「這一手客觀上好不好」。L 最依賴對手的證據（對手當尺），而對手的 policy 證據是重尾的。\n11/23 使用者看完排名（Public 第 43 名）後決定最後再試這一個：用 KataGo 價值頭算每一手的目數損失（下之前輪到的一方領先 S_t，下完換對方、對方領先 S_{t+1}，\n損失 = S_t + S_{t+1}），目標玩家和對手各整理成每盤 10 個特徵（`src/move_value.py`）。\n\n**32.1**：驗證、保留、兩份測試題的每一個局面都算一次（約 700 萬個局面），輸出 `meta/move_value/mv_<tag>.npz`，同步 Drive 並釋放執行階段。\n本機接進 L 的整條流程比較（門檻照舊 +0.005），過了才做成 submission、上傳前先問使用者。'),
    ("code", '# 32.1 每一手損失幾目（src.move_value；驗證／保留／兩份測試題，A100 約 1～1.5 小時）；最後同步 Drive 並釋放執行階段\nimport time\nfrom google.colab import drive, runtime\nK2 = \'k02_kata_b18_ft_ho80\'\nKCACHE = f\'{PROJ}/katago\'; KCKPT = f\'{KCACHE}/b18c384nbt-humanv0.ckpt\'\nos.environ[\'KATAGO_PY\'] = \'/content/KataGo/python\'\n!python -m src.kata_setup --cache "{KCACHE}" | tail -3\nfor s in [\'public\', \'private\']:\n    !mkdir -p /content/data/test_{s} && cp -ru "{PROJ}/packed/test_{s}/." /content/data/test_{s}/\nMV = f\'{PROJ}/meta/move_value\'\nt0 = time.time()\nfor t in [\'val\', \'holdout\', \'test_public\', \'test_private\']:\n    data = \'/content/data/train\' if t in (\'holdout\', \'val\') else f\'/content/data/{t}\'\n    out = f\'{MV}/mv_{t}.npz\'\n    if not os.path.exists(out):\n        !python -m src.move_value --data {data} --games "{PROJ}/meta/{K2}/feats_{t}__{K2}.npz" --kata-ckpt "{KCKPT}" --out "{out}" --workers 8 --batch 1024\nprint(f\'{(time.time() - t0) / 60:.1f} 分鐘；\', sorted(os.listdir(MV)))\ntime.sleep(30)\ndrive.flush_and_unmount()\nprint(\'Drive 已同步，釋放執行階段\')\nruntime.unassign()'),
]


def cell(kind: str, src: str) -> dict:
    lines = src.splitlines(keepends=True)
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": lines}


nb = {
    "cells": [cell(k, s) for k, s in CELLS],
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "A100", "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

out = Path(__file__).with_name("AICUP2026_Go_Rank_Colab.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"寫入 {out}（{len(CELLS)} cells，v{VERSION}）")
