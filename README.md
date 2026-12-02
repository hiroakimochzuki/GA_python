# 施設レイアウト最適化のためのPython版遺伝的アルゴリズム (Genetic Algorithm)

このフォルダは、施設レイアウト最適化のための遺伝的アルゴリズム（GA）のPython実装を含んでいます。`/home/suzlab/search/optimization_multi (update_GA_2)` の離散GAフレームワークをPythonに移植し、レイアウト評価のために外部のライフロングMAPFソルバーである `RHCR` と連携しています。RHCR の代わりに、CNN の代理モデル（サロゲート）や古典的な FLP の搬送距離で評価することもできます。

シグモイド代理モデル・RHCR・A\* の3通りで GA を回す具体的な手順は [manual/README.md](manual/README.md) にまとめています。

## 特徴
- **回転処理とグリッドスケールの整合性**: 施設の境界形状とIOステーションを左上角 `(0, h)` を中心に回転させ、グリッドセル座標に変換します（Rust実装の動作を忠実に再現）。
- **近傍探索の優先順序**: 障害物セル上での重複したIOステーション位置を解決する際、Rustフレームワークと全く同じ近傍探索順序を使用します: (1) `(x, y + 1)`, (2) `(x, y - 1)`, (3) `(x + 1, y)`, (4) `(x - 1, y)`。
- **外部RHCRソルバーによる評価**: 染色体（レイアウト）を `.map` および `.scen` ファイルに変換し、さらにそれらを `.grid` ファイルに変換した上で、C++の `./lifelong` ソルバーを実行します。実行ログ（`tasks.txt` / `solver.csv`）からスループット（完了タスク数）やコストなどを解析して適合度（Fitness）を決定します。
- **代理モデル（サロゲート）による評価**: `--use_surrogate` を付けると、RHCR の代わりに学習済みの CNN（Stage 1：ヒートマップ予測、Stage 2：完了タスク数の予測）で1世代をまとめて評価します。
- **高性能な適合度キャッシュ**: 評価結果を `fitness_cache.json` にキャッシュすることで、同一の個体に対して外部ソルバーを再実行することを防ぎ、次世代以降の計算を高速化します。キャッシュのキーには、ソルバー・ステップ数・台数・RHCR のシード・施設とフローのファイル・モデルなど、評価結果を変える条件がすべて入るので、条件の違う実行の結果を取り違えることはありません。
- **領域外チェック最適化**: 施設の角およびIOステーションがすべて `[0, 18]` グリッドの範囲内に収まる座標のみを生成・変異させることで、有効な個体の生成率を高め、初期化処理を高速化しています。

## ディレクトリ構成
- `run_ga.py`: GA実行用のコマンドラインインターフェース。終了後に `visualize/` の可視化スクリプトを自動で実行します。
- `src/`: GA 本体と評価まわり
  - `facility.py`: YAMLファイルの読み込み、施設の形状、IOステーションの定義、および回転・並進操作。
  - `discrete.py`: グリッドスケーリング（18×18）、離散的な衝突判定、および領域外安全検証の実装。
  - `mapf_problem.py`: 形状の統合、有効性検証、IOステーション位置の確定、およびレイアウト辞書の作成。
  - `evaluator.py`: レイアウトのファイル保存、`.grid` 形式への変換、`./lifelong` の実行、および出力ログ（`tasks.txt` / `solver.csv`）のパース。
  - `ga.py`: トーナメント選択、交叉、突然変異、エリート保存、キャッシュ、および経過ログの保存を含むGAのコア処理。
  - `surrogate.py`, `surrogate_models.py`: 代理モデルの読み込みと推論（`--use_surrogate`）。
  - `guided_mutation.py`: ヒートマップで誘導する突然変異（`--mutation B1/B2/B2r`）。
  - `flow_cost.py`: 古典的な FLP の搬送距離（`--metric flow_cost`）。
  - `direction.py`, `direction_proposal.py`: 一方通行の通路（`--direction_rule`, `--direction_genes`, `--dir_search`）。
  - `online_update.py`: GA 中に RHCR でラベルを付けて Stage 2 を学習し直す（`--online_update_every`）。
  - `heatmap_labels.py`, `rank_metrics.py`: 学習ラベルの作成、順位の評価指標。
- `visualize/`: 可視化
  - `visualize_evolution.py`: GAの実行ログ（`evolution_log.csv`）から世代ごとのベストレイアウトを画像として出力し、GIFアニメーションを生成する可視化ツール。
  - `visualize_paths.py`, `visualize_grid_paths.py`: 最良レイアウトでのエージェントの経路の図・GIF。
- `train/`: 代理モデルの学習スクリプト。`model/`: 学習済みモデル。
- `bench/`: ベンチマークの作成・解析スクリプト。`manual/`: GA 実行の手引書。`changelog/`: 変更の記録。
- `dataset/`: 施設・フローの YAML と学習データ。

## 使い方

### Python
`/home/suzlab/miniconda3/bin/python` を使います。代理モデルには TensorFlow が必要で、システムの `python3` には入っていません。以下の例では `PY=/home/suzlab/miniconda3/bin/python` とします。作業ディレクトリは `/home/suzlab/search/GA_python` です。

### 簡単なテスト実行
正しく動作するか検証するために、少数の個体数と世代数でGAを実行します。
```bash
$PY run_ga.py --pop_size 4 --generations 2 --output_dir result/out_test --cache_file test_cache.json
```

### 本格的な最適化実行（RHCR で評価）
スループットを最大化するために、大規模な個体数・世代数で最適化を実行します。
```bash
$PY run_ga.py --pop_size 100 --generations 500 --metric throughput --solver PBS \
  --num_agents 30 --rhcr_seed 1 --num_workers 8 --output_dir result/out_run
```

### 代理モデルで評価する
```bash
CUDA_VISIBLE_DEVICES="" $PY run_ga.py --pop_size 100 --generations 500 --num_agents 30 \
  --use_surrogate \
  --heatmap_model model/s1N_heatmap_predictor.keras \
  --throughput_model model/mNf_etaS_s1N_throughput_predictor.keras \
  --output_dir result/out_sur
```
実験で使った設定は [manual/README.md](manual/README.md) と `manual/run_ga.sh` を参照してください。

### 途中で止まった実行を続ける
同じ `--output_dir`・`--seed`・`--cache_file` に `--resume` を付けて実行すると、キャッシュから世代を再現してから続きを回します（RHCR で評価する場合のみ。`--disable_cache` とは併用できません）。

## 出力ファイル（`--output_dir`）
- `run_config.json`: 実行コマンド、全引数、開始・終了時刻、経過時間、最良の適合度と遺伝子など
- `evolution_log.csv`: 世代ごとの記録
- `best_genes.txt`: 最良の染色体
- `best_layout.map` / `best_layout.scen` / `best_layout.grid`: 最良レイアウト
- `paths.txt`, `tasks.txt`: 最良レイアウトで `--target_step` までシミュレーションした経路とタスク（RHCR で評価した場合）
- `evolution.gif` と経路の図: 終了後に自動で作成
- `population_log.csv`（`--dump_population_every` 指定時）、`directions_log.csv`（一方通行を使う場合）
- `tmp/`: RHCR の作業用ファイル

## パラメータリファレンス
括弧内は既定値です。

### 問題と GA の基本設定
- `--facilities`: 施設定義YAMLファイルのパス（`/home/suzlab/search/GA_python/dataset/facilities_2_3.yaml`）
- `--flows`: フロー定義YAMLファイルのパス（`/home/suzlab/search/GA_python/dataset/flows_2_3.yaml`）
- `--pop_size`: 個体群（集団）サイズ。1世代に含まれるレイアウト個体の総数（`100`）
- `--generations`: 世代交代の総数（`500`）
- `--pc`: 交叉（Crossover）確率（`0.8`）
- `--pm_swap`: 施設入れ替え突然変異確率。2つの施設の配置（位置・向き）を互いに入れ替える確率（`0.2`）
- `--pm_pose`: 位置姿勢突然変異確率。施設の位置または向きをランダムに変化させる確率（`0.3`）
- `--tournament_size`: トーナメント選択のサイズ。値が大きいほど選択圧が高くなります（`2`）
- `--elite_size`: エリート保存数。上位何個体をそのまま次世代へ引き継ぐか（`5`）
- `--crossover_mode`: 交叉のアルゴリズム（`uniform_facility`）
  - `two_point_facility`: 施設単位での2点交叉
  - `uniform_facility`: 施設単位での一様交叉（親の施設配置を丸ごと入れ替える）
  - `uniform_element`: 要素単位（x, y, 向き個別）での一様交叉
  - `hybrid`: `uniform_facility` と `uniform_element` を確率で組み合わせたハイブリッド
- `--seed`: GA の乱数シード。負の値にするとシードを固定しません（`0`）

### 評価指標とシミュレーション
- `--metric`: 選択評価指標（`throughput`）
  - `throughput`: 完了タスク数 ÷ 評価ステップ数を最大化（内部では負の値に変換して最小化）
  - `completed_tasks`: 完了したタスクの総数を最大化
  - `cost`: 総移動コスト（移動ステップ数）を最小化
  - `runtime`: ソルバーの実行時間を最小化
  - `flow_cost`: 古典的な FLP の搬送距離（Induct と Eject の全組の平均最短距離）を最小化。シミュレーションはしません
- `--solver`: シミュレーションに使うソルバー（`ASTAR`）。`ASTAR`, `ECBS`, `EECBS`, `PBS`, `LACAM3`, `LLLG` から選択。`ASTAR` は衝突を無視した A\* です
- `--num_agents`: シミュレーションのエージェント台数（`10`）
- `--target_step`: 完了タスク数を数えるシミュレーションのステップ数（`1000`）
- `--use_dynamic_step`: 評価ステップ数を `--init_target_step` から始め、改善が止まるたびに増やします
  - `--init_target_step`: 最初のステップ数（`100`）
  - `--stagnation_patience`: 何世代改善しなければステップ数を増やすか（`50`）
- `--rhcr_seed`: RHCR に渡す乱数シード。初期位置とタスクの割り当てが変わります。`0` と `1` は同じ結果になります（`0`）
- `--stop_on_majority_wait`: 過半数のエージェントが同じステップで待機したら RHCR を止めます
- `--lifelong_exe`: コンパイル済みのC++ `lifelong` 実行ファイルのパス（`/home/suzlab/search/RHCR/lifelong`）
- `--num_workers`: 適合度評価を並列に回す数。`1` は逐次（`1`）
- `--enable_timeout`: GA 全体の時間制限を有効にします
  - `--timeout_seconds`: 時間制限（秒）（`86400`）

### キャッシュ・出力
- `--cache_file`: 適合度キャッシュファイルの保存先（`fitness_cache.json`）
- `--disable_cache`: キャッシュを使いません
- `--output_dir`: ログと最良レイアウトの出力先（`result/out`）
- `--resume`: `--output_dir` の中断した実行を続けます（上の「途中で止まった実行を続ける」）
- `--dump_population_every`: N 世代ごとに、重複を除いた上位 `--dump_top` 個体を `population_log.csv` に保存（`0` = 保存しない）
- `--dump_top`: 上の保存数（`20`）

### 代理モデル（サロゲート）
- `--use_surrogate`: RHCR の代わりに学習済みモデルで評価します
- `--heatmap_model`: Stage 1（ヒートマップ予測）のモデル（`model/filtered_heatmap_predictor.keras`）
- `--throughput_model`: Stage 2（完了タスク数の予測）のモデル（`model/filtered_throughput_predictor.keras`）。同じ名前の `.json` があれば、ラベルの設定として `run_config.json` に記録されます
- `--surrogate_step`: 予測した完了タスク数が何ステップ分に相当するか。`throughput` の計算でこの値で割ります（既定は `--target_step`）
- `--surrogate_batch_size`: 推論のバッチサイズ（`126`）
- 複数の台数をまとめた目的関数（台数を入力にとるモデルが必要）
  - `--objective_agents`: 評価する台数の一覧（例：`10 30 50`）
  - `--objective_refs`: 台数ごとの基準スループット `N:値`（例：`10:0.934 30:2.541`）。スコアは 予測 ÷ 基準 を台数でまとめたもの
  - `--objective_agg`: まとめ方。`mean`（平均）または `min`（最悪の台数）（`mean`）

### ヒートマップ誘導の突然変異
- `--mutation`: `random`（従来どおり）、または `B1`, `B2`, `B2r`（`--use_surrogate` が必要。`src/guided_mutation.py` を参照）（`random`）
- `--guide_eps`: 施設の選び方に混ぜる一様な選択の割合（`0.2`）
- `--guide_candidates`: `B2`/`B2r` で施設ごとに試す移動先の候補数（`4`）

### 一方通行の通路（`src/direction.py`）（使用していない）
既定ではどれも使いません。
- `--direction_rule`: すべてのレイアウトに同じ向きの規則を使います。例：`'rule:frac=0.5,min_len=3,phase_h=0,phase_v=0,axes=hv'`
- `--direction_genes`: 規則のパラメータ（frac, min_len, 位相, axes）を遺伝子に加え、GA で探索します
- `--pm_dir`: 規則パラメータの各遺伝子の突然変異率（`0.1`）
- `--dir_search`: 代理モデル上で通路の向きを局所探索します。例：`'top_k=10,rounds=3,proposals=16'`。`,init=model,proposal_model=PATH` を足すと、`--direction_rule` の代わりに提案モデルから始めます

### 代理モデルのオンライン更新（`src/online_update.py`）（使用していない）
`--online_update_every` が `0` より大きいときだけ動きます。
- `--online_update_every`: N 世代ごとに、個体を RHCR で評価して Stage 2 を学習し直します（`0` = 使わない）
- `--online_update_top`: 1回にラベルを付ける、予測の良い個体数（`8`）
- `--online_update_random`: 1回にラベルを付ける、ランダムな個体数（`4`）
- `--online_update_seeds`: ラベル用の RHCR シード。評価用のシード 1〜5 とは分けます（`101`）
- `--online_update_workers`: 並列に回す RHCR の数（`4`）
- `--online_update_steps`: 1回の更新の Adam のステップ数（`100`）
- `--online_update_lr`: 学習率（`1e-4`）
- `--online_update_l2sp`: GA 開始時の Stage 2 の重みへ引き戻す L2 の重み（`1e-2`）
- `--online_update_batch`: バッチサイズ（`32`）
- `--online_update_layers`: 学習し直す層。`dense`（すべての Dense 層）または `head`（fc2 以降）（`dense`）
- `--online_update_timeout`: ラベル1回の RHCR の時間制限（秒）（`600`）
- `--online_update_keep_prediction`: ラベルを付けた個体の適合度を予測値のままにします（既定では RHCR の値に置き換えます）

## 進捗の可視化
GA の終了後に `evolution.gif` と経路の図は自動で作られます。手で作り直すときは次のようにします。
```bash
$PY visualize/visualize_evolution.py --log_file result/out_run/evolution_log.csv \
  --facilities dataset/facilities_2_3.yaml --flows dataset/flows_2_3.yaml \
  --output_gif result/out_run/evolution.gif
```
※可視化された図上で、誘導（インダクト）ステーションは**緑色**、排出（エジェクト）ステーションは**赤色**でそれぞれプロットされます。
