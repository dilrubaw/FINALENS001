import os
import re
import csv
import time
from parser import parse_instance, compute_matrices, compute_ref_cost_from_solution
from tdtl_solver import (
    solve_tdtl, compute_makespan, check_battery,
    solution_to_pi_s_pi_t, pi_s_str, pi_t_str,
    format_truck_path, format_drone_segments,
)
from paper_singlecenter import bivector_to_route_assign
from plot_solution import plot_solution
from plot_convergence import plot_convergence
from plot_comparison import plot_comparison
import config

DATA_DIR = os.path.join(os.path.dirname(__file__), config.DATA_DIR_NAME)

def collect_targets():
    pattern = re.compile(r'singlecenter(?:-alpha_(\d+))?-(\d+)-n(\d+)')
    targets = []
    for f in os.listdir(DATA_DIR):
        if not f.endswith('.txt'):
            continue
        bn = f.replace('.txt', '')
        m = pattern.match(bn)
        if not m:
            continue
        alpha_str, inst_id_str, n_str = m.groups()
        alpha = alpha_str if alpha_str else 'default'
        inst_id = int(inst_id_str)
        n_val = int(n_str)
        targets.append({
            'basename': bn,
            'data_file': os.path.join(DATA_DIR, f),
            'alpha': alpha,
            'n': n_val,
            'inst_id': inst_id,
        })
    return targets


def load_paper_baselines(csv_path):
    baselines = {}
    if not os.path.exists(csv_path):
        print(f"WARNING: paper baseline CSV not found at {csv_path}")
        return baselines
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            bn = row['Instance']
            pi_s = [int(x) for x in row['Pi_s'].split('->')]
            pi_t = [int(x) for x in row['Pi_t'].split(',')]
            makespan = float(row['Best_Makespan'])
            feasible = row['Is_Feasible'].strip() == 'True'
            baselines[bn] = {
                'makespan': makespan,
                'pi_s': pi_s,
                'pi_t': pi_t,
                'feasible': feasible,
            }
    return baselines

def run_single(entry, paper_baselines, num_restarts=config.NUM_RESTARTS, verbose=False, save_plot=False, plot_dir='results'):
    instance = parse_instance(entry['data_file'])
    dist_matrix, truck_time, drone_time = compute_matrices(instance)
    n = instance['n_nodes']
    
    dt_vals = [drone_time[i][j] for i in range(n) for j in range(n) if i != j]
    avg_dt = sum(dt_vals) / len(dt_vals)
    Q = 2.0 * avg_dt

    pb = paper_baselines.get(entry['basename'])
    if pb is None:
        print(f"WARNING: no paper baseline for {entry['basename']}, skipping")
        return None
    base_route, base_assign = bivector_to_route_assign(pb['pi_s'], pb['pi_t'])
    base_ms = pb['makespan']
    base_feas = pb['feasible']

    best = None
    for restart in range(num_restarts):
        seed = entry['inst_id'] * 100 + restart
        try:
            result = solve_tdtl(
                instance, truck_time, drone_time, dist_matrix=dist_matrix,
                random_seed=seed,
                max_iterations=config.MAX_ITERATIONS,
                initial_temperature=config.INITIAL_TEMPERATURE,
                cooling_rate=config.COOLING_RATE,
                verbose=False,
            )
            if best is None or (result['makespan'] < best['makespan'] and result['feasible']):
                best = result
        except Exception as e:
            if verbose:
                print(f"  Restart {restart} failed: {e}")
    
    if best is None:
        return None
    
    our_ref_cost = compute_ref_cost_from_solution(
        best['truck_route'], best['drone_assignments'], dist_matrix
    )

    if save_plot and best:
        from pathlib import Path
        plot_dir = Path(plot_dir)
        plot_dir.mkdir(parents=True, exist_ok=True)
        bn = entry['basename']

        sol_path = plot_dir / f'{bn}_hybrid_solution.png'
        plot_solution(instance, best['truck_route'], best['drone_assignments'],
                      best, sol_path)

        history = best.get('history', [])
        if history:
            conv_path = plot_dir / f'{bn}_hybrid_convergence.png'
            plot_convergence(history, conv_path)

        comp_path = plot_dir / f'{bn}_comparison.png'
        plot_comparison(
            instance, base_route, base_assign,
            {'makespan': base_ms, 'feasible': base_feas},
            best['truck_route'], best['drone_assignments'], best, comp_path,
        )

    hr = best['truck_route']
    ha = best['drone_assignments']

    b_ps, b_pt = pb['pi_s'], pb['pi_t']
    h_ps, h_pt = solution_to_pi_s_pi_t(hr, ha)

    return {
        'basename': entry['basename'],
        'type': entry['alpha'],
        'n': entry['n'],
        'inst_id': entry['inst_id'],
        'our_makespan': best['makespan'],
        'our_ref_cost': our_ref_cost,
        'feasible': best['feasible'],
        'runtime': best['runtime'],
        'paper_makespan': base_ms,
        'paper_feasible': base_feas,
        'base_route': base_route,
        'base_assign': base_assign,
        'base_pi_s': pi_s_str(b_ps),
        'base_pi_t': pi_t_str(b_pt),
        'base_truck_path': format_truck_path(base_route),
        'base_drone_seg': format_drone_segments(base_route, base_assign),
        'hyb_route': hr,
        'hyb_assign': ha,
        'hyb_pi_s': pi_s_str(h_ps),
        'hyb_pi_t': pi_t_str(h_pt),
        'hyb_truck_path': format_truck_path(hr),
        'hyb_drone_seg': format_drone_segments(hr, ha),
    }

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Compare hybrid IG-SA vs Paper algorithm')
    parser.add_argument('--plot-dir', default=config.OUTPUT_DIR_NAME,
                        help='Output directory for plots and CSVs')
    parser.add_argument('--node', type=int, nargs='+', help='Filter by node count(s), e.g. --node 20 50 100')
    parser.add_argument('--baseline-dir', default=config.BASELINE_DIR_NAME,
                        help='Directory with paper_experiment_results.csv')
    parser.add_argument('--no-plot', action='store_true', help='Disable plot generation')
    args = parser.parse_args()

    targets = collect_targets()
    if args.node:
        targets = [t for t in targets if t['n'] in args.node]
    print(f"Found {len(targets)} instances")

    baseline_csv = os.path.join(os.path.dirname(__file__),
                                args.baseline_dir, "paper_experiment_results.csv")
    paper_baselines = load_paper_baselines(baseline_csv)
    print(f"Loaded {len(paper_baselines)} paper baselines")

    results = []
    total_start = time.time()

    for idx, entry in enumerate(targets):
        if idx % 10 == 0:
            elapsed = time.time() - total_start
            pct = idx / len(targets) * 100
            print(f"Progress: {idx}/{len(targets)} ({pct:.1f}%) - elapsed: {elapsed:.1f}s")

        res = run_single(entry, paper_baselines,
                         save_plot=not args.no_plot, plot_dir=args.plot_dir)
        if res:
            results.append(res)

    total_time = time.time() - total_start

    out_dir = os.path.join(os.path.dirname(__file__), args.plot_dir)
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "results_comparison.csv")

    route_csv_path = os.path.join(out_dir, "experiment_results.csv")
    route_fields = [
        'Instance', 'Node_Count', 'Algorithm', 'Best_Makespan', 'Is_Feasible',
        'Pi_s', 'Pi_t', 'Truck_Path', 'Drone_Segments', 'Improvement_%', 'Runtime_s',
    ]
    with open(route_csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=route_fields)
        w.writeheader()
        for r in results:
            imp = ((r['paper_makespan'] - r['our_makespan']) / r['paper_makespan'] * 100) if r['paper_makespan'] > 0 else 0.0
            w.writerow({
                'Instance': r['basename'],
                'Node_Count': r['n'],
                'Algorithm': 'Baseline_Paper',
                'Best_Makespan': f"{r['paper_makespan']:.4f}",
                'Is_Feasible': str(r['paper_feasible']),
                'Pi_s': r['base_pi_s'],
                'Pi_t': r['base_pi_t'],
                'Truck_Path': r['base_truck_path'],
                'Drone_Segments': r['base_drone_seg'],
                'Improvement_%': '0.0',
                'Runtime_s': '0.0',
            })
            w.writerow({
                'Instance': r['basename'],
                'Node_Count': r['n'],
                'Algorithm': 'Hybrid_IG_SA',
                'Best_Makespan': f"{r['our_makespan']:.4f}",
                'Is_Feasible': str(r['feasible']),
                'Pi_s': r['hyb_pi_s'],
                'Pi_t': r['hyb_pi_t'],
                'Truck_Path': r['hyb_truck_path'],
                'Drone_Segments': r['hyb_drone_seg'],
                'Improvement_%': f"{imp:.2f}",
                'Runtime_s': f"{r['runtime']:.4f}",
            })
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow([
            'instance', 'type', 'n', 'inst_id',
            'paper_makespan', 'hybrid_makespan', 'improvement_pct',
            'hybrid_ref_cost', 'feasible', 'runtime',
        ])
        for r in results:
            imp = ((r['paper_makespan'] - r['our_makespan']) / r['paper_makespan'] * 100) if r['paper_makespan'] > 0 else 0.0
            w.writerow([
                r['basename'], r['type'], r['n'], r['inst_id'],
                f"{r['paper_makespan']:.4f}", f"{r['our_makespan']:.4f}", f"{imp:.2f}",
                f"{r['our_ref_cost']:.4f}",
                r['feasible'], f"{r['runtime']:.4f}",
            ])
        if results:
            avg_p = sum(r['paper_makespan'] for r in results) / len(results)
            avg_h = sum(r['our_makespan'] for r in results) / len(results)
            avg_imp = ((avg_p - avg_h) / avg_p * 100) if avg_p > 0 else 0.0
            w.writerow([])
            w.writerow(['ORTALAMA', '', '', '',
                        f"{avg_p:.4f}", f"{avg_h:.4f}", f"{avg_imp:.2f}",
                        '', '', ''])

    print(f"\n{'='*70}")
    print("RESULTS SUMMARY — Paper Algorithm vs Hybrid IG-SA")
    print(f"{'='*70}")

    feasible = sum(1 for r in results if r['feasible'])
    print(f"Total: {len(results)} | Feasible: {feasible}/{len(results)} ({feasible/len(results)*100:.1f}%)")
    print(f"Total runtime: {total_time:.2f}s | Avg: {total_time/max(1,len(results)):.4f}s")

    print(f"\n{'='*60}")
    print("INSTANCE DETAILS")
    print(f"{'='*60}")
    print(f"{'n':<5} {'Paper':<12} {'Hybrid':<12} {'İyileşme':<10} {'Süre':<8}")
    print("-" * 47)
    paper_vals = []
    hybrid_vals = []
    for r in sorted(results, key=lambda x: (x['n'], x['basename'])):
        imp = ((r['paper_makespan'] - r['our_makespan']) / r['paper_makespan'] * 100) if r['paper_makespan'] > 0 else 0.0
        imp_str = f"{imp:+.2f}%"
        dur_str = f"{r['runtime']:.2f}s"
        paper_vals.append(r['paper_makespan'])
        hybrid_vals.append(r['our_makespan'])
        print(f"{r['n']:<5} {r['paper_makespan']:<12.2f} {r['our_makespan']:<12.2f} {imp_str:<10} {dur_str:<8}")
    avg_p = sum(paper_vals) / len(paper_vals) if paper_vals else 0
    avg_h = sum(hybrid_vals) / len(hybrid_vals) if hybrid_vals else 0
    avg_imp = ((avg_p - avg_h) / avg_p * 100) if avg_p > 0 else 0.0
    print("-" * 47)
    print(f"{'ORT':<5} {avg_p:<12.2f} {avg_h:<12.2f} {avg_imp:+.2f}%")

    print(f"\nResults saved to:")
    print(f"  {csv_path}")
    print(f"  {route_csv_path}")

if __name__ == '__main__':
    main()
