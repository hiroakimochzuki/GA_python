# GA 実行の手引書：シグモイド代理モデル・RHCR・A*

レイアウト最適化の GA を、3種類の適応度で回す方法をまとめた手引書です。
- **シグモイド**：シグモイド出力の代理モデルの予測値
- **RHCR**：RHCR シミュレーションの結果
- **A\***：衝突を無視した A\* の結果

GA の設定（100個体、500世代、ランダム突然変異、スループット最大化）は3つとも同じです。比較に使った `result_multiN/mNfesS_*`・`result_rhcr_ga/rhcr_*`・`result_astar_ga/astar_*` と同じ設定で回せます。

- 実行：`manual/run_ga.sh`
- 真のスループットの測定：`manual/eval_true.py`

---

## 1. 3つの方法の違い

| | シグモイド（sigmoid） | RHCR（rhcr） | A\*（astar） |
|---|---|---|---|
| 適応度 | 代理モデルの予測スループット | RHCR（PBS）を1回走らせた完了タスク数 ÷ 1000 | RHCR を `--solver ASTAR` で1回走らせた完了タスク数 ÷ 1000 |
| 混雑の考慮 | あり（学習で RHCR の結果をまねる） | あり（本物） | **なし**（各エージェントが最短経路を進み、すれ違い・衝突を無視） |
| 1レイアウトの評価 | CNN 2段（Stage 1 → Stage 2）、まとめて推論 | RHCR 1000 ステップ（RHCR シード 1） | 同左（ソルバーだけ A\*） |
| 30台・1コアでの GA 1本 | 約 0.2〜0.3 時間 | 約 88 時間 | 約 6.1 時間 |
| 同じ条件で回したとき | 毎回同じ結果 | 毎回同じ結果 | ほぼ同じ（下の注意 5 を参照） |

シグモイドの式は次のとおりです。
- 予測スループット ＝ η × N / d
  - d：Induct と Eject の間の平均最短距離
  - η：1.05 · sigmoid(L(N) + S(N)·z)
  - z：Stage 2 の CNN の出力
- 学習した台数は 10・30・50 台です。それ以外の台数でも η は 0〜1.05 に収まります。
- モデルの図は https://claude.ai/artifact/A11HTdREYorYbMNe45MEZi にあります。

---

## 2. 準備

### Python
- `/home/suzlab/miniconda3/bin/python` を使います。
  - 確認済みの版：Python 3.10.18、TensorFlow 2.19.1、Keras 3.12.0、NumPy 2.2.6、PyYAML 6.0.2
  - `python3`（システムの Python）には TensorFlow も pandas も入っていないので使えません。
- GPU は使いません。`CUDA_VISIBLE_DEVICES=""` で CPU だけにしています（`run_ga.sh` が自動で付けます）。
- 作業ディレクトリは `/home/suzlab/search/GA_python` です。`run_ga.sh` はどこから呼んでもここへ移動します。

### RHCR（RHCR と A\* で使う）
- 実行ファイル：`/home/suzlab/search/RHCR/lifelong`（`run_ga.py` の `--lifelong_exe` の既定値）
- 公開版の RHCR に手を加えたものです。A\* のソルバーなどは手元で足したもので、git には登録していません。
  - `src/IndependentAStar.cpp`、`inc/IndependentAStar.h`：`--solver ASTAR`
  - `src/driver.cpp`、`src/BasicSystem.cpp`：ASTAR のときは衝突判定をしない、など
  - 変更の一覧は `git -C /home/suzlab/search/RHCR status` で見られます。
- 作り直すとき（Boost が必要）：
  ```bash
  cd /home/suzlab/search/RHCR && cmake . && make
  ```

### 学習済みモデル（シグモイドで使う）
| ファイル | 中身 |
|---|---|
| `model/s1N_heatmap_predictor.keras` | Stage 1：レイアウトと台数から、通過マップ・滞在マップを予測する U-Net（FiLM で台数を入力、約 279 万パラメータ） |
| `model/mNf_etaS_s1N_throughput_predictor.keras` | Stage 2：6チャンネルの画像と台数から z を出し、シグモイドで η にする CNN（約 36 万パラメータ） |

それぞれ同じ名前の `.json` に学習の設定と検証の結果が入っています。

### 施設データ
- `dataset/facilities_2_3.yaml`：施設12個（2×3）
- `dataset/flows_2_3.yaml`：物の流れ

どちらも `run_ga.py` の既定値です。遺伝子は施設1個につき（x, y, 向き）の3つで、合計36個です。

---

## 3. 使うコード

| ファイル | 役割 | 使う方法 |
|---|---|---|
| `manual/run_ga.sh` | GA を1本回す（この手引書用） | 全部 |
| `manual/eval_true.py` | 最良レイアウトの真のスループットを測る（この手引書用） | 全部 |
| `run_ga.py` | GA のコマンドライン入口。引数を読んで `GeneticAlgorithm` を回し、最後に GIF を作る | 全部 |
| `src/ga.py` | GA 本体：トーナメント選択（2個体）、一様交叉（施設単位）、突然変異、エリート5個体、キャッシュ、`evolution_log.csv` の書き出し | 全部 |
| `src/facility.py` | 施設と流れの YAML 読み込み、回転・平行移動 | 全部 |
| `src/discrete.py` | 遺伝子 → グリッド上の位置、重なりの判定 | 全部 |
| `src/mapf_problem.py` | レイアウト → 障害物・Induct・Eject の配置 | 全部 |
| `src/direction.py` | 一方通行の設定（`run_ga.py` が読み込むが、この3つの方法では使わない） | 全部 |
| `src/evaluator.py` | `RHCREvaluator`：`.map`/`.scen`/`.grid` を書き、`lifelong` を実行して `tasks.txt`・`solver.csv` を読む | RHCR、A\* |
| `src/surrogate.py` | `SurrogateEvaluator`：レイアウト → 18×18×3 の画像、Stage 1・2 の推論、8方向の平均、η → スループット | シグモイド |
| `src/surrogate_models.py` | モデルの層の定義（FiLM など、読み込みに必要） | シグモイド |
| `visualize/visualize_evolution.py`、`visualize/visualize_paths.py` | 世代ごとの最良レイアウトの GIF、経路の図 | 全部（最後に自動で実行） |

モデルを学習し直すときのコードは `train/train_stage2_multiN.py`（Stage 2）にあります。シグモイド出力は `--eta_link sigmoid` で選びます。

---

## 4. GA の回し方

```bash
cd /home/suzlab/search/GA_python
bash manual/run_ga.sh METHOD N SEED [WORKERS] [OUT_DIR]
```
| 引数 | 意味 |
|---|---|
| `METHOD` | `sigmoid`、`rhcr`、`astar` のどれか |
| `N` | エージェント台数（例 10、30、50） |
| `SEED` | GA の乱数シード（比較では 1〜5 の5本） |
| `WORKERS` | RHCR / A\* を同時にいくつ走らせるか（既定 1）。sigmoid では使われない |
| `OUT_DIR` | 出力先（既定 `result_manual/<METHOD>_a<N>_s<SEED>`）。ログは `<OUT_DIR>.log` |

### 例
```bash
# シグモイド、30台、GA シード1（単独なら 15 分ほど）
bash manual/run_ga.sh sigmoid 30 1

# A*、30台、2つ同時に評価（数時間かかるので nohup で）
nohup bash manual/run_ga.sh astar 30 1 2 > /dev/null 2>&1 &

# RHCR、10台、GA シード 1〜5 を同時に（1本 4 つ同時に評価）
for s in 1 2 3 4 5; do
  nohup bash manual/run_ga.sh rhcr 10 $s 4 > /dev/null 2>&1 &
done
```

### 進み具合を見る
```bash
tail -f result_manual/astar_a30_s1.log      # "Gen 123/500: Best Fitness = -3.33, ..."
```

### 止まった RHCR / A\* を続きから回す
```bash
RESUME=1 bash manual/run_ga.sh rhcr 30 1 4
```
`fitness_cache.json` に評価済みの結果が残っているので、そこまでの世代は RHCR を回さずに再生してから続けます。シグモイドは最初から回し直してください。

### `run_ga.sh` が実際に打つコマンド
```bash
# sigmoid
python run_ga.py --pop_size 100 --generations 500 --metric throughput --num_agents N --seed S --output_dir OUT \
  --use_surrogate --disable_cache --solver PBS \
  --heatmap_model model/s1N_heatmap_predictor.keras \
  --throughput_model model/mNf_etaS_s1N_throughput_predictor.keras
# rhcr
python run_ga.py ...（同じ共通部分）... --solver PBS   --num_workers W --cache_file OUT/fitness_cache.json
# astar
python run_ga.py ...（同じ共通部分）... --solver ASTAR --num_workers W --cache_file OUT/fitness_cache.json
```
ほかの引数は既定値のままです。
- 交叉の確率 0.8、施設入れ替えの突然変異 0.2、位置・向きの突然変異 0.3
- 評価は 1000 ステップ、RHCR シード 0（= 1）

---

## 5. 出力

`OUT_DIR` に次のファイルができます。

| ファイル | 中身 |
|---|---|
| `evolution_log.csv` | 世代ごとの最良の適応度・平均・キャッシュ命中数・経過秒・最良の遺伝子 |
| `best_genes.txt` | 最良の遺伝子（36個の整数） |
| `best_layout.map` / `.scen` / `.grid` | 最良レイアウト（RHCR に渡せる形式） |
| `run_config.json` | 実行したコマンド、全引数、開始・終了時刻、経過秒、最良の適応度 |
| `fitness_cache.json` | 評価したレイアウトごとの RHCR の結果（RHCR / A\* のみ） |
| `paths.txt`、`tasks.txt`、`solver.csv`、`*.gif`、`*.png` | 最良レイアウトでの RHCR の出力と図（RHCR / A\* のみ） |

**適応度は「−スループット」です**（GA は最小化するため）。`Best Fitness = -2.72` はスループット 2.72（1ステップあたりの完了タスク数）という意味です。ただし、中身は方法ごとに違います。
- シグモイド：予測値
- A\*：衝突を無視した値（実際よりかなり高く出る）
- RHCR：シード1の1回分

そのため、**3つの方法を比べるときは、次の節の真値で比べてください**。

---

## 6. 真のスループットで比べる

```bash
/home/suzlab/miniconda3/bin/python manual/eval_true.py result_manual/sigmoid_a30_s1 result_manual/astar_a30_s1 result_manual/rhcr_a30_s1
```

- 各フォルダの `best_genes.txt` のレイアウトについて、RHCR（PBS、1000ステップ）を RHCR シード 1〜5 で回し、完了タスク数 ÷ 1000 の平均を出します。
  - 失敗した回は 0 として平均に入れます。
  - 比較のページ（`bench/data/astar/`）と同じ測り方です。
- 台数は `run_config.json` から読みます。`run_config.json` のない古い結果は、`--agents` で台数を指定してください。
  ```bash
  /home/suzlab/miniconda3/bin/python manual/eval_true.py result/out_pbs100_a30_seed1 --agents 30
  ```
- 結果は各フォルダの `true_throughput.csv` に保存されます。次に呼んだときは測り直さず、それを読みます（測り直すときは `--redo`）。
- 全体の表は `--csv 表.csv` で保存できます。
- 30台なら数秒〜数十秒で終わります。60台では1回が数分かかることがあります。

出力の例（`result_multiN/mNfesS_a30_s1` で確認した値）：
```
フォルダ                     台数  GA の値  真値(平均)   最小   最大 失敗
.../mNfesS_a30_s1             30    2.723      2.701  2.675  2.734 0
```

---

## 7. 計算時間の目安

GA 1本（500世代）を、1プロセス・1スレッド・1コアで回したときの時間です（`bench/data/timing/by_n.csv`）。

| 台数 | シグモイド | A\* | RHCR |
|---|---|---|---|
| 10 | 0.2〜0.55 h | 2.5 h | 6.8 h |
| 20 | 〃 | 4.8 h | 30 h |
| 30 | 〃 | 6.1〜6.5 h | 88 h |
| 40 | 〃 | 8.5 h | 217 h |
| 50 | 〃 | 10.6 h | 460 h |
| 60 | 〃 | 12.7 h | 743 h |

**シグモイドの時間**
- 台数によりません。1本だけ回すと 12〜18 分、12本同時に回すと約 0.55 h です。
- 同時に回す本数を増やすと遅くなります。CNN の推論がメモリを取り合うためで、6本同時で 1.4 倍、12本同時で 2.45 倍かかりました。

**RHCR / A\* の時間**
- `WORKERS` を増やすとそのぶん速くなります。
  - ただし、ほかのジョブと同時に回すと1回の評価が遅くなります。A\* 30台の 2並列は、混んだ状態で 1.23 倍にしかなりませんでした。
- 同じ実行でも、機械の混み具合で ±7% ほど変わります。
- RHCR の 40台以上は、1本に数百時間かかります。`WORKERS` を大きくし、`RESUME=1` で続きから回せるようにしておいてください。

---

## 8. 注意すること

1. **RHCR / A\* では、キャッシュを実行ごとに分けてください。**
   - `fitness_cache.json` のキーには、ソルバー・ステップ数・台数・RHCR シード・施設ファイルが入っています。なので、条件の違う結果を読み違えることはありません。
   - それでも分ける理由は2つあります。
     - 同時に回す実行が1つのファイルに書くと、互いに上書きしてしまいます。
     - 前の実行の結果が残っていると、評価を飛ばすぶん計算時間が短く出ます。
   - `run_ga.sh` は `OUT_DIR/fitness_cache.json` を使うので、このままで問題ありません。
2. **シグモイドで `--num_workers` は効きません。**
   - 代理モデルの評価は1世代分をまとめて推論するので、この値は使われません。
3. **罰則の値**：適応度は「−スループット」なので、正の大きな値は罰則です。
   - 施設が重なるレイアウト：1000
   - Induct / Eject が置けないレイアウト：500
   - RHCR が失敗・制限時間（300 秒）切れ：300
   - 平均の適応度が急に正の値になる世代は、この罰則が混ざっています。
4. **RHCR シード 0 と 1 は同じ実行です。**
   - RHCR の中で `srand(0)` が `srand(1)` と同じ扱いになるためです。GA の評価は既定の 0（= 1）です。
   - 真値は 1〜5 で測ります。
5. **A\* の実行で、ごくまれに RHCR が異常終了します（rc = −11）。**
   - A\* でたどり着けないエージェントがいるレイアウトで起きます。そのレイアウトは罰則 300 になります。
   - 起きるかどうかが実行ごとに変わることがあります。A\* 30台の再実行では 43,456 個中 4〜5 個で起き、そのため平均の適応度が5つの世代でずれました。
   - 最良の遺伝子・最良の適応度・各世代の最良値は、元の実行と完全に一致しました。
6. **シグモイドのログに出るエラー表示は無視してかまいません。**
   - 最後に `Error: Paths file .../paths.txt not found.` と出ます。代理モデルは RHCR を回さないので `paths.txt` がなく、経路の図は作れません。
   - `AttributeError: 'MessageFactory' object has no attribute 'GetPrototype'` が何回か出ます。TensorFlow と protobuf の版の組み合わせで出る表示です。
   - どちらも結果には影響しません。`run_ga.sh` で回した 30台・GA シード1は、`result_multiN/mNfesS_a30_s1` と最良の遺伝子・全500世代の値が一致しました（GA 本体 714 秒）。
7. **RHCR の一時ファイル**：評価中は `OUT_DIR/tmp/` に `.map`/`.grid` や RHCR の出力が書かれます。
   - 終わったあと消してもかまいません。
   - RHCR の経路表のキャッシュ（`*_heuristics_table.txt`）は、結果が変わってしまうので、評価のたびに消すようにしてあります（`src/evaluator.py`）。
