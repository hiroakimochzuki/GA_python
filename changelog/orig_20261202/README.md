# 施設レイアウト最適化のためのPython版遺伝的アルゴリズム (Genetic Algorithm)

このフォルダは、施設レイアウト最適化のための遺伝的アルゴリズム（GA）のPython実装を含んでいます。`/home/suzlab/search/optimization_multi (update_GA_2)` の離散GAフレームワークをPythonに移植し、レイアウト評価のために外部のライフロングMAPFソルバーである `RHCR` と連携しています。

## 特徴
- **回転処理とグリッドスケールの整合性**: 施設の境界形状とIOステーションを左上角 `(0, h)` を中心に回転させ、グリッドセル座標に変換します（Rust実装の動作を忠実に再現）。
- **近傍探索の優先順序**: 障害物セル上での重複したIOステーション位置を解決する際、Rustフレームワークと全く同じ近傍探索順序を使用します: (1) `(x, y + 1)`, (2) `(x, y - 1)`, (3) `(x + 1, y)`, (4) `(x - 1, y)`。
- **外部RHCRソルバーによる評価**: 染色体（レイアウト）を `.map` および `.scen` ファイルに変換し、さらにそれらを `.grid` ファイルに変換した上で、C++の `./lifelong` ソルバーを実行します。実行ログ（`tasks.txt` / `solver.csv`）からスループット（完了タスク数）やコストなどを解析して適合度（Fitness）を決定します。
- **高性能な適合度キャッシュ**: 評価結果を `fitness_cache.json` にキャッシュすることで、同一の個体に対して外部ソルバーを再実行することを防ぎ、次世代以降の計算を高速化します。
- **領域外チェック最適化**: 施設の角およびIOステーションがすべて `[0, 18]` グリッドの範囲内に収まる座標のみを生成・変異させることで、有効な個体の生成率を高め、初期化処理を高速化しています。

## ディレクトリ構成
- `facility.py`: YAMLファイルの読み込み、施設の形状、IOステーションの定義、および回転・並進操作。
- `discrete.py`: グリッドスケーリング、離散的な衝突判定、および領域外安全検証の実装。
- `mapf_problem.py`: 形状の統合、有効性検証、IOステーション位置の確定、およびレイアウト辞書の作成。
- `evaluator.py`: レイアウトのファイル保存、`.grid` 形式への変換、`./lifelong` の実行、および出力ログ（`tasks.txt` / `solver.csv`）のパース。
- `ga.py`: トーナメント選択、交叉、突然変異、エリート保存、キャッシュ、および経過ログの保存を含むGAのコア処理。
- `run_ga.py`: GA実行用のコマンドラインインターフェース。
- `visualize_evolution.py`: GAの実行ログ（`evolution_log.csv`）から世代ごとのベストレイアウトを画像として出力し、GIFアニメーションを生成する可視化ツール。

## 使い方

### 簡単なテスト実行
正しく動作するか検証するために、少数の個体数と世代数でGAを実行します。
```bash
python3 run_ga.py --pop_size 4 --generations 2 --output_dir out_test --cache_file test_cache.json
```

### 本格的な最適化実行
スループットを最大化するために、大規模な個体数・世代数で最適化を実行します。
```bash
python3 run_ga.py --pop_size 50 --generations 30 --metric throughput --output_dir out_run
```

### パラメータリファレンス
- `--facilities`: 施設定義YAMLファイルのパス (デフォルト: `/home/suzlab/search/GA_python/dataset/facilities_10.yaml`)
- `--flows`: フロー定義YAMLファイルのパス (デフォルト: `/home/suzlab/search/GA_python/dataset/flows.yaml`)
- `--pop_size`: 個体群（集団）サイズ。1世代に含まれるレイアウト個体の総数。
- `--generations`: 世代交代の総数（ループ回数）。
- `--pc`: 交叉（Crossover）確率。親同士が交差して子供を作る確率（0.0〜1.0）。
- `--pm_swap`: 施設入れ替え突然変異（Facility swap mutation）確率。2つの施設の配置（位置・向き）を互いに入れ替える確率（0.0〜1.0）。
- `--pm_pose`: 位置姿勢突然変異（Individual pose mutation）確率。施設の位置または向きをランダムに変化させる確率（0.0〜1.0）。
- `--tournament_size`: トーナメント選択のサイズ。次世代の親を選ぶためにランダムに抽出される個体数。値が大きいほど選択圧が高くなります。
- `--elite_size`: エリート保存数。適合度の高い上位何個体をそのまま無条件で次世代へ引き継ぐか。
- `--crossover_mode`: 交叉のアルゴリズムモード。以下の4つから選択可能：
  - `two_point_facility`: 施設単位での2点交叉
  - `uniform_facility`: 施設単位での一様交叉（親の施設配置を丸ごと入れ替える）
  - `uniform_element`: 要素単位（x, y, 向き個別）での一様交叉
  - `hybrid`: `uniform_facility` と `uniform_element` を確率で組み合わせたハイブリッド
- `--metric`: 選択評価指標 (`throughput`, `completed_tasks`, `cost`, `runtime`)。
  - `throughput`: 単位ステップあたりの完了タスク数（完了タスク数 ÷ 評価ステップ数）を最大化（プログラム内部では負の値に変換して最小化）
  - `completed_tasks`: 完了したタスクの総数を最大化（従来の `throughput` と同じ挙動）
  - `cost`: 総移動コスト（移動ステップ数）を最小化
  - `runtime`: ソルバーの実行時間を最小化
- `--target_step`: `throughput` メトリック時に、完了タスク数をカウントする対象のタイムステップの上限値 (デフォルト: `94`)
- `--surrogate_step`: `--use_surrogate` 時に、サロゲートが予測する完了タスク数が何ステップ分に相当するか。`throughput` の計算でこの値で割る (デフォルト: `--target_step`)
- `--cache_file`: 重複評価を防ぐための適合度キャッシュファイルの保存先 (デフォルト: `fitness_cache.json`)
- `--output_dir`: ログ、最良の染色体、および最適レイアウトの各種ファイル（`.map`, `.scen`, `.grid`）、および経路（`paths.txt`）を出力するフォルダのパス (デフォルト: `out`)
- `--lifelong_exe`: コンパイル済みのC++ `lifelong` 実行ファイルのパス (デフォルト: `/home/suzlab/search/RHCR/lifelong`)

### 進捗の可視化
最適化実行で得られた `evolution_log.csv` から、世代ごとの最良レイアウトの変遷をGIFアニメーションとして保存できます。
```bash
python3 visualize_evolution.py --log_file out_run/evolution_log.csv --facilities dataset/facilities_10.yaml --flows dataset/flows.yaml --output_gif out_run/evolution.gif
```
※可視化された図上で、誘導（インダクト）ステーションは**緑色**、排出（エジェクト）ステーションは**赤色**でそれぞれプロットされます。
