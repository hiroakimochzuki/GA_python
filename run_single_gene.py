import os
import sys
import json
import csv
import subprocess
from datetime import datetime

from src.ga import GeneticAlgorithm

def evaluate_and_save_specific_gene():
    # ---------------------------------------------------------
    # 1. 評価対象遺伝子と各種設定
    # ---------------------------------------------------------
    target_genes = [7, 16, 3, 11, 16, 3, 5, 12, 0, 3, 5, 2, 8, 1, 1, 8, 5, 1, 15, 6, 2, 4, 7, 0, 13, 13, 0, 12, 4, 0, 9, 12, 0, 3, 10, 2]

    
    facilities_path = "dataset/facilities_2_3.yaml"  # 環境に合わせて変更してください
    flows_path = "dataset/flows_2_3.yaml"            # 環境に合わせて変更してください
    output_dir = "result/out_cnn_all/best_pbs"
    
    print("--- 遺伝子評価＆詳細ログ保存スクリプト ---")
    
    if not os.path.exists(facilities_path) or not os.path.exists(flows_path):
        print("[Error] 入力ファイルが見つかりません。パスを確認してください。")
        return

    # ---------------------------------------------------------
    # 2. GAインスタンスの初期化
    # ---------------------------------------------------------
    ga_evaluator = GeneticAlgorithm(
        facilities_path=facilities_path,
        flows_path=flows_path,
        pop_size=1, generations=0,
        pc=0.0, pm_swap=0.0, pm_pose=0.0, tournament_size=1, elite_size=0,
        lifelong_exe="/home/suzlab/search/RHCR/lifelong", 
        metric="throughput",      # "throughput", "cost", "runtime"
        target_step=1000,          
        cache_file=None,
        output_dir=output_dir,
        solver="PBS",
        num_agents=30            
    )

    # ---------------------------------------------------------
    # 3. 事前チェックとシミュレーション実行
    # ---------------------------------------------------------
    import src.discrete as discrete
    import src.mapf_problem as mapf_problem

    poses = discrete.genes_to_grid_poses(target_genes)
    if discrete.has_collision(ga_evaluator.facilities, poses):
        print("[-] 衝突検出のため評価できません (Fitness = 1000.0)")
        return

    layout = discrete.to_continuous_layout(ga_evaluator.facilities, poses)
    layout_info = mapf_problem.create_layout(layout, ga_evaluator.flow, discrete.CELL_SIZE)
    if layout_info is None:
        print("[-] レイアウト作成失敗のため評価できません (Fitness = 300.0)")
        return

    print("[+] シミュレータを実行中...")
    individual_id = "single_eval_run"
    res = ga_evaluator.evaluator.evaluate(
        layout_info, 
        individual_id, 
        target_step=ga_evaluator.target_step,
        save_paths_dir=ga_evaluator.output_dir
    )
    
    if res is None:
        print("[-] シミュレーション結果の取得に失敗しました。")
        return

    fitness_score = ga_evaluator._calculate_score_from_metrics(res)

    # ---------------------------------------------------------
    # 4. 詳細メトリクスの保存処理
    # ---------------------------------------------------------
    os.makedirs(ga_evaluator.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    save_data = {
        "evaluation_time": timestamp,
        "solver": ga_evaluator.solver,
        "target_metric": ga_evaluator.metric,
        "fitness_score": fitness_score,
        "genes": target_genes,
        "metrics": res  
    }

    if ga_evaluator.solver == "ASTAR":
        print("[Option] ECBSでのクロス再評価を実行中...")
        ecbs_tasks = ga_evaluator._reevaluate_with_ecbs(target_genes, "single_eval")
        save_data["ecbs_reeval_completed_tasks"] = ecbs_tasks

    # --- 保存形式 1: JSONファイル ---
    json_path = os.path.join(ga_evaluator.output_dir, f"metrics_{timestamp}.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(save_data, f, indent=4, ensure_ascii=False)
    print(f"[Save] 詳細なJSONログを保存しました: {json_path}")

    # --- 保存形式 2: CSVファイル ---
    csv_path = os.path.join(ga_evaluator.output_dir, "evaluation_history.csv")
    file_exists = os.path.exists(csv_path)
    
    csv_row = {
        "evaluation_time": save_data["evaluation_time"],
        "solver": save_data["solver"],
        "target_metric": save_data["target_metric"],
        "fitness_score": save_data["fitness_score"],
        "ecbs_tasks": save_data.get("ecbs_reeval_completed_tasks", "N/A"),
        **res,  
        "genes": " ".join(map(str, target_genes))
    }
    
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=csv_row.keys())
        if not file_exists:
            writer.writeheader()  
        writer.writerow(csv_row)
    print(f"[Save] CSV履歴に追記しました: {csv_path}")

    # --- 新機能: 保存形式 3: TXTファイル (コンソール出力をそのままテキストに保存) ---
    txt_lines = []
    txt_lines.append("="*40)
    txt_lines.append(" 評価完了サマリー ")
    txt_lines.append("="*40)
    txt_lines.append(f"評価日時       : {save_data['evaluation_time']}")
    txt_lines.append(f"ソルバー       : {save_data['solver']}")
    txt_lines.append(f"評価対象遺伝子 : {' '.join(map(str, target_genes))}")
    txt_lines.append(f"設定指標 (Metric) : {ga_evaluator.metric}")
    txt_lines.append(f"総合スコア (Fitness) : {fitness_score}")
    txt_lines.append("-"*40)
    txt_lines.append("詳細メトリクス:")
    for k, v in res.items():
        txt_lines.append(f"  - {k}: {v}")
    if "ecbs_reeval_completed_tasks" in save_data:
        txt_lines.append(f"  - ecbs_tasks_reeval: {save_data['ecbs_reeval_completed_tasks']}")
    txt_lines.append("="*40)

    txt_content = "\n".join(txt_lines)
    txt_path = os.path.join(ga_evaluator.output_dir, f"summary_{timestamp}.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(txt_content)
    print(f"[Save] サマリーテキストを保存しました: {txt_path}")

    # ---------------------------------------------------------
    # 5. コンソールへの結果表示
    # ---------------------------------------------------------
    print("\n" + txt_content)

    # ---------------------------------------------------------
    # 6. 可視化 (パス軌跡PNG + GIFアニメーション + レイアウト画像)
    # ---------------------------------------------------------
    import src.evaluator as evaluator_module

    # best_genes.txt を保存（可視化スクリプトの入力として必要）
    genes_path = os.path.join(ga_evaluator.output_dir, "best_genes.txt")
    with open(genes_path, 'w') as f:
        f.write(" ".join(map(str, target_genes)) + "\n")

    # .grid ファイルを生成
    grid_path = os.path.join(ga_evaluator.output_dir, "best_layout.grid")
    map_path = os.path.join(ga_evaluator.output_dir, "best_layout.map")
    scen_path = os.path.join(ga_evaluator.output_dir, "best_layout.scen")
    evaluator_module.save_map_file(layout_info['obstacles'], layout_info['grid_size'], map_path)
    evaluator_module.save_scenario_file(layout_info['agents'], "best_layout.map", layout_info['grid_size'], scen_path)
    evaluator_module.convert_to_grid(map_path, scen_path, grid_path)

    # パスファイルが存在していれば可視化を実行
    paths_file = os.path.join(ga_evaluator.output_dir, "paths.txt")
    if os.path.exists(paths_file):
        print("\n[Vis] 可視化を生成中...")
        vis_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "visualize", "visualize_grid_paths.py")
        vis_command = [
            sys.executable, vis_script,
            "--grid", grid_path,
            "--paths_file", paths_file,
            "--output_dir", ga_evaluator.output_dir,
            "--gif_interval", "1",
            "--layout-only"
        ]
        tasks_file = os.path.join(ga_evaluator.output_dir, "tasks.txt")
        if os.path.exists(tasks_file):
            vis_command.extend(["--tasks_file", tasks_file])

        try:
            subprocess.run(vis_command, check=True)
            print("[Vis] 可視化完了！")
        except Exception as e:
            print(f"[Vis] Warning: 可視化に失敗しました: {e}")
    else:
        print("[Vis] paths.txt が見つからないため可視化をスキップしました。")

def evaluate_genes_from_log():
    log_path = "/home/suzlab/search/GA_python/result/out_cnn100_a30_seed5/evolution_log.csv"
    output_dir = "result/out_cnn100_a30_seed5/sequential_eval_rhcr"

    
    print("--- ログファイルから遺伝子を順次評価 ---")
    print(f"ログファイル: {log_path}")
    
    if not os.path.exists(log_path):
        print(f"[Error] ログファイルが見つかりません: {log_path}")
        return

    facilities_path = "dataset/facilities_2_3.yaml"
    flows_path = "dataset/flows_2_3.yaml"

    ga_evaluator = GeneticAlgorithm(
        facilities_path=facilities_path,
        flows_path=flows_path,
        pop_size=1, generations=0,
        pc=0.0, pm_swap=0.0, pm_pose=0.0, tournament_size=1, elite_size=0,
        lifelong_exe="/home/suzlab/search/RHCR/lifelong", 
        metric="throughput",
        target_step=1000,          
        cache_file=None,
        output_dir=output_dir,
        solver="PBS",
        num_agents=30            
    )

    import src.discrete as discrete
    import src.mapf_problem as mapf_problem
    
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "sequential_evaluation.csv")
    file_exists = os.path.exists(csv_path)

    # Read genes from log
    genes_to_evaluate = []
    with open(log_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            gen = int(row['generation'])
            genes_str = row['best_genes']
            genes = list(map(int, genes_str.strip().split()))
            if not genes_to_evaluate or genes_to_evaluate[-1]['genes'] != genes:
                genes_to_evaluate.append({'gen': gen, 'genes': genes})

    print(f"評価対象のユニークな遺伝子数: {len(genes_to_evaluate)}")

    for item in genes_to_evaluate:
        gen = item['gen']
        target_genes = item['genes']
        print(f"\n[Generation {gen}] 評価開始...")
        
        poses = discrete.genes_to_grid_poses(target_genes)
        if discrete.has_collision(ga_evaluator.facilities, poses):
            print("[-] 衝突検出のため評価スキップ")
            continue

        layout = discrete.to_continuous_layout(ga_evaluator.facilities, poses)
        layout_info = mapf_problem.create_layout(layout, ga_evaluator.flow, discrete.CELL_SIZE)
        if layout_info is None:
            print("[-] レイアウト作成失敗のため評価スキップ")
            continue

        individual_id = f"gen_{gen}"
        res = ga_evaluator.evaluator.evaluate(
            layout_info, 
            individual_id, 
            target_step=ga_evaluator.target_step,
            save_paths_dir=ga_evaluator.output_dir
        )
        
        if res is None:
            print("[-] シミュレーション結果の取得に失敗しました。")
            continue

        fitness_score = ga_evaluator._calculate_score_from_metrics(res)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        csv_row = {
            "generation": gen,
            "evaluation_time": timestamp,
            "solver": ga_evaluator.solver,
            "target_metric": ga_evaluator.metric,
            "fitness_score": fitness_score,
            **res,  
            "genes": " ".join(map(str, target_genes))
        }
        
        with open(csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=csv_row.keys())
            if not file_exists:
                writer.writeheader()
                file_exists = True
            writer.writerow(csv_row)
        print(f"[Save] Generation {gen} の結果を記録しました。 Fitness: {fitness_score}")


if __name__ == "__main__":
    # evaluate_and_save_specific_gene()
    evaluate_genes_from_log()