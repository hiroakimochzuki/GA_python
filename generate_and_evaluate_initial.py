#!/usr/bin/env python3
"""
初期個体を生成して並列で評価し、.gridファイルと評価結果ファイルをそれぞれ保存するスクリプト

コマンドライン引数:
    --facilities: 施設YAMLファイルのパス (デフォルト: dataset/facilities_2_3.yaml)
    --flows: フロー(流れ)YAMLファイルのパス (デフォルト: dataset/flows_2_3.yaml)
    --population-size: 生成する初期個体の数 (デフォルト: 5)
    --target-step: シミュレーション実行ステップ数 (デフォルト: 5000)
    --output-dir: .gridファイルの保存先ディレクトリ (デフォルト: dataset/2_3fac)
    --result-dir: 完了タスク数などの結果保存先ディレクトリ (デフォルト: dataset/2_3fac_results)
    --lifelong-exe: lifelong実行ファイルのパス (デフォルト: /home/suzlab/search/RHCR/lifelong)
    --processes: 使用するプロセス数 (デフォルト: CPUコア数)
"""

import argparse
import os
import sys
import random
import time
from datetime import datetime
from multiprocessing import Pool, cpu_count

import src.facility as facility
import src.discrete as discrete
import src.mapf_problem as mapf_problem
import src.evaluator as evaluator

try:
    from tqdm import tqdm
    has_tqdm = True
except ImportError:
    has_tqdm = False


def parse_arguments():
    """コマンドライン引数を解析"""
    parser = argparse.ArgumentParser(
        description="初期個体を生成して並列で評価し、結果を保存するスクリプト"
    )
    
    parser.add_argument(
        "--facilities",
        type=str,
        default="/home/suzlab/search/GA_python/dataset/facilities_2_3.yaml",
        help="施設YAMLファイルのパス"
    )
    
    parser.add_argument(
        "--flows",
        type=str,
        default="/home/suzlab/search/GA_python/dataset/flows_2_3.yaml",
        help="フローYAMLファイルのパス"
    )
    
    parser.add_argument(
        "--population-size",
        type=int,
        default=50000,
        help="生成する初期個体の数"
    )
    
    parser.add_argument(
        "--target-step",
        type=int,
        default=1000,
        help="シミュレーション実行ステップ数"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="dataset/2_3fac_50000_1000",
        help=".gridファイルの保存先ディレクトリ"
    )

    parser.add_argument(
        "--result-dir",
        type=str,
        default="dataset/2_3fac_results_50000_1000",
        help="完了タスク数などの評価結果保存先ディレクトリ"
    )
    
    parser.add_argument(
        "--lifelong-exe",
        type=str,
        default="/home/suzlab/search/RHCR/lifelong",
        help="lifelong実行ファイルのパス"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="乱数シード値 (デフォルト: None)"
    )

    # 追加: プロセス数指定用の引数
    parser.add_argument(
        "--processes",
        type=int,
        default=28,
        help="並列処理に使用するプロセス数 (デフォルト: CPUコア数)"
    )
    
    return parser.parse_args()


def generate_random_individual(facilities):
    """ランダムな個体を生成"""
    num_facilities = len(facilities)
    genes = []
    for f in facilities:
        valid = False
        while not valid:
            x = random.randint(0, discrete.GRID_SIZE - 1)
            y = random.randint(0, discrete.GRID_SIZE - 1)
            rot = random.randint(0, 3)
            if discrete.is_bounds_valid(f, x, y, rot):
                valid = True
        genes.extend([x, y, rot])
    return genes


def generate_initial_population(facilities, flow_data, pop_size):
    """初期個体群を生成（重複判定なし、有効性のみチェック）"""
    population = []
    attempts = 0
    print(f"初期個体群を生成中 (目標サイズ: {pop_size})...")
    
    while len(population) < pop_size:
        genes = generate_random_individual(facilities)
        poses = discrete.genes_to_grid_poses(genes)
        
        if discrete.has_collision(facilities, poses):
            attempts += 1
            continue
            
        grid_facilities = discrete.scale_facilities_to_grid(facilities)
        layout = {}
        layout['workspace'] = (discrete.WORKSPACE, discrete.WORKSPACE)
        layout['facilities'] = grid_facilities
        layout['poses'] = [p.to_continuous_pose(gf) for p, gf in zip(poses, grid_facilities)]
        
        layout_info = mapf_problem.create_layout(layout, flow_data, discrete.CELL_SIZE)
        
        if layout_info is not None:
            population.append(genes)
            if len(population) % 10 == 0 or len(population) == pop_size:
                print(f"  配置生成済み: {len(population)}/{pop_size} 個体", end="\r")
        
        attempts += 1
        if attempts > 100000 and len(population) == 0:
            raise ValueError("有効な個体を生成できません。施設の設定またはフローを確認してください。")
    
    print(f"\n初期個体群の配置生成完了: {len(population)} 個体 (評価フェーズへ移ります)")
    return population


def evaluate_single_worker(task_args):
    """
    並列ワーカーが実行する、1個体分の評価とファイル保存関数
    """
    individual_id, genes, facilities, flow_data, lifelong_exe, target_step, output_dir, result_dir = task_args
    
    # プロセスごとに個別の一時ディレクトリを作るため、PIDを利用
    worker_tmp_dir = os.path.join(output_dir, f"tmp_{individual_id}_{os.getpid()}")
    os.makedirs(worker_tmp_dir, exist_ok=True)
    
    # 各プロセス内で evaluator を初期化
    eval_obj = evaluator.RHCREvaluator(
        lifelong_exe=lifelong_exe,
        tmp_dir=worker_tmp_dir,
        solver="PBS",
        num_agents=30
        )
    
    poses = discrete.genes_to_grid_poses(genes)
    grid_facilities = discrete.scale_facilities_to_grid(facilities)
    layout = {}
    layout['workspace'] = (discrete.WORKSPACE, discrete.WORKSPACE)
    layout['facilities'] = grid_facilities
    layout['poses'] = [p.to_continuous_pose(gf) for p, gf in zip(poses, grid_facilities)]
    
    layout_info = mapf_problem.create_layout(layout, flow_data, discrete.CELL_SIZE)
    
    if layout_info is None:
        if os.path.exists(worker_tmp_dir):
            import shutil
            shutil.rmtree(worker_tmp_dir)
        return None
    
    # ファイル名設定（評価前に実施）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_filename = f"individual_{individual_id:04d}_{timestamp}"
    
    # RHCR出力ファイル（tasks.txt, paths.txt）を保存するディレクトリを作成
    paths_output_dir = os.path.join(result_dir, f"individual_{individual_id:04d}_{timestamp}")
    os.makedirs(paths_output_dir, exist_ok=True)
    
    # 評価実行（save_paths_dirを指定してtasks.txtとpaths.txtを保存）
    result = eval_obj.evaluate(layout_info, individual_id, target_step, save_paths_dir=paths_output_dir)
    
    if result is None:
        if os.path.exists(worker_tmp_dir):
            import shutil
            shutil.rmtree(worker_tmp_dir)
        return None
    
    # 1. .grid ファイルの保存
    grid_filename = f"{base_filename}.grid"
    grid_path = os.path.join(output_dir, grid_filename)
    try:
        _save_grid_file(layout_info, grid_path)
    except Exception as e:
        print(f"\n[Error] 個体 {individual_id}: .grid保存失敗 - {e}")
        return None
    
    completed_tasks = result.get('completed_tasks', 0)
    total_runtime = result.get('total_runtime', 0.0)
    total_cost = result.get('total_cost', 0.0)

    # 2. 評価結果ファイルを別フォルダに保存
    result_filename = f"{base_filename}_result.txt"
    result_path = os.path.join(result_dir, result_filename)
    try:
        with open(result_path, 'w') as rf:
            rf.write(f"Individual ID: {individual_id:04d}\n")
            rf.write(f"Timestamp: {timestamp}\n")
            rf.write(f"Completed Tasks: {completed_tasks}\n")
            rf.write(f"Total Runtime: {total_runtime:.4f}\n")
            rf.write(f"Total Cost: {total_cost:.4f}\n")
            rf.write(f"Genes: {genes}\n")
    except Exception as e:
        print(f"\n[Warning] 個体 {individual_id}: 結果ファイル保存失敗 - {e}")
    
    # 一時フォルダのクリーンアップ
    if os.path.exists(worker_tmp_dir):
        import shutil
        shutil.rmtree(worker_tmp_dir)
        
    return {
        'individual_id': individual_id,
        'completed_tasks': completed_tasks,
        'total_runtime': total_runtime,
        'total_cost': total_cost,
        'grid_file': grid_filename,
        'result_file': result_filename,
        'paths_dir': paths_output_dir
    }


def _save_grid_file(layout_info, grid_path):
    """レイアウト情報を .grid ファイル形式で保存"""
    obstacles = layout_info['obstacles']
    agents = layout_info['agents']
    grid_size = layout_info['grid_size']
    max_x, max_y = grid_size
    
    special_nodes = {}
    for i, (src, dst) in enumerate(agents):
        sx, sy = src[0], src[1]
        gx, gy = dst[0], dst[1]
        
        if (sx, sy) not in special_nodes:
            special_nodes[(sx, sy)] = {"type": "Induct", "station": 1000 + i}
        if (gx, gy) not in special_nodes:
            special_nodes[(gx, gy)] = {"type": "Eject", "station": 2000 + i}
    
    with open(grid_path, 'w') as f:
        f.write("Grid size (x, y)\n")
        f.write(f"{max_x},{max_y}\n")
        f.write("id,type,station,x,y,weight_to_NORTH,weight_to_WEST,weight_to_SOUTH,weight_to_EAST,weight_for_WAIT\n")
        
        node_id = 0
        for y in range(max_y):
            for x in range(max_x):
                is_obstacle = (x, y) in obstacles
                node_type = "Obstacle" if is_obstacle else "Travel"
                station_val = "None"
                
                if not is_obstacle and (x, y) in special_nodes:
                    node_type = special_nodes[(x, y)]["type"]
                    station_val = str(special_nodes[(x, y)]["station"])
                
                w = {"N": "inf", "W": "inf", "S": "inf", "E": "inf"}
                if not is_obstacle:
                    if y > 0 and (x, y-1) not in obstacles:
                        w["N"] = "1"
                    if x > 0 and (x-1, y) not in obstacles:
                        w["W"] = "1"
                    if y < max_y - 1 and (x, y+1) not in obstacles:
                        w["S"] = "1"
                    if x < max_x - 1 and (x+1, y) not in obstacles:
                        w["E"] = "1"
                
                f.write(f"{node_id},{node_type},{station_val},{x},{y},{w['N']},{w['W']},{w['S']},{w['E']},1\n")
                node_id += 1


def main():
    """メイン処理"""
    args = parse_arguments()
    
    if args.seed is not None and args.seed >= 0:
        random.seed(args.seed)
        try:
            import numpy as np
            np.random.seed(args.seed)
        except ImportError:
            pass
        print(f"乱数シードを設定: {args.seed}")
    
    print(f"\n設定:")
    print(f"  施設ファイル: {args.facilities}")
    print(f"  フローファイル: {args.flows}")
    print(f"  評価個体数: {args.population_size}")
    print(f"  シミュレーションステップ: {args.target_step}")
    print(f"  .grid出力ディレクトリ: {args.output_dir}")
    print(f"  結果出力ディレクトリ: {args.result_dir}")
    print(f"  lifelong実行ファイル: {args.lifelong_exe}")
    num_processes = args.processes if args.processes is not None else cpu_count()
    print(f"  使用プロセス数: {num_processes}\n")
    
    try:
        facilities_data = facility.load_facilities_from_file(args.facilities)
        flow_data = facility.load_flow_pair_from_file(args.flows)
        print(f"施設読み込み: {len(facilities_data)} 個の施設")
        print(f"フロー読み込み: {len(flow_data)} 個のフローペア\n")
    except Exception as e:
        print(f"エラー: ファイルの読み込みに失敗しました\n  {e}")
        sys.exit(1)
    
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.result_dir, exist_ok=True)
    
    # 1. 遺伝子の組み合わせを事前に生成
    try:
        population = generate_initial_population(facilities_data, flow_data, args.population_size)
    except Exception as e:
        print(f"エラー: 初期個体群の生成に失敗しました\n  {e}")
        sys.exit(1)
    
    # 2. 並列ワーカーへ渡すタスク引数のリストを構築
    tasks = [
        (idx, genes, facilities_data, flow_data, args.lifelong_exe, args.target_step, args.output_dir, args.result_dir)
        for idx, genes in enumerate(population)
    ]
    
    print(f"\n{len(tasks)} 個体の並列シミュレーション評価を開始します...")
    
    results = []
    # 3. マルチプロセスPoolの実行
    with Pool(processes=num_processes) as pool:
        if has_tqdm:
            # tqdmが利用可能な場合は、きれいな進捗バーを出す
            raw_results = list(tqdm(pool.imap_unordered(evaluate_single_worker, tasks), total=len(tasks)))
        else:
            print("評価中 (tqdm未検出のため進捗バーなしで実行)...")
            raw_results = list(pool.imap_unordered(evaluate_single_worker, tasks))
            
    # 有効な結果のみ抽出
    results = [r for r in raw_results if r is not None]
    results.sort(key=lambda x: x['individual_id']) # ID順に並び替え
    
    # サマリー結果を表示
    print(f"\n\n========== 評価結果サマリー ==========")
    print(f"正常に評価完了した個体数: {len(results)}/{len(population)}")
    
    # 最初の数件と最後の数件のみ表示（大量出力によるログ埋まり防止）
    display_limit = 10
    for i, res in enumerate(results):
        if len(results) > display_limit and display_limit // 2 <= i < len(results) - display_limit // 2:
            if i == display_limit // 2:
                print("  ... (中略) ...")
            continue
        print(f"個体 {res['individual_id']:04d}: タスク完了数={res['completed_tasks']}, 時間={res['total_runtime']:.2f}, グリッド={res['grid_file']}, 出力={res['paths_dir']}")
    
    print(f"\nすべて完了。.gridは '{args.output_dir}'、結果は '{args.result_dir}' に格納されました。")


if __name__ == "__main__":
    main()