import os
import csv
import time
from pathlib import Path
from collections import defaultdict
from parser import parse_instance, compute_matrices
from tdtl_solver import (
    solve_tdtl, nearest_neighbor_tsp, two_opt, route_time,
    solution_to_pi_s_pi_t, pi_s_str, pi_t_str,
    format_truck_path, format_drone_segments,
    max_pairwise_distance, check_battery,
    compute_battery_violation, compute_penalized_objective,
    drone_path_duration,
)
from evaluator import parse_operations, reconstruct_solution
from plot_solution import plot_solution
from plot_comparison import plot_comparison
from plot_convergence import plot_convergence
from plot_results_summary import plot_summary
import config

DATA_DIR = os.path.join(os.path.dirname(__file__), config.DATA_DIR_NAME)

OUTPUT_CSV = os.path.join(DATA_DIR, "../results", "experiment_results.csv")
OUTPUT_SUMMARY = os.path.join(DATA_DIR, "../results", "multi_run_summary.csv")

def is_default_instance(filename):
    return filename.endswith('.txt') and 'alpha' not in filename

def list_default_instances():
    files = []
    for f in sorted(os.listdir(DATA_DIR)):
        if is_default_instance(f):
            files.append(os.path.join(DATA_DIR, f))
    return files

def load_tsp_solution(tsp_path):
    ops = []
    with open(tsp_path) as f:
        content = f.read()
    for line in content.strip().split('\n'):
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].lstrip('-').isdigit() and parts[1].lstrip('-').isdigit():
            ops.append((int(parts[0]), int(parts[1])))
    if not ops:
        return None
    route = [s for s, e in ops]
    route.append(ops[-1][1])
    return route

def get_n_from_filename(filename):
    import re
    m = re.search(r'n(\d+)', filename)
    if m:
        return int(m.group(1))
    return 0

def get_basename_from_path(filepath):
    return os.path.basename(filepath).replace('.txt', '')

def generate_tsp_baseline(truck_time, n_nodes):
    all_nodes = list(range(n_nodes))
    route = nearest_neighbor_tsp(all_nodes, 0, 0, truck_time)
    route = two_opt(route, truck_time)
    ms = route_time(route, truck_time)
    return route, ms

def run_single_instance(filepath, verbose=False, save_plot=False, plot_dir='results'):
    instance = parse_instance(filepath)
    dist, truck_time, drone_time = compute_matrices(instance)
    n = instance['n_nodes']
    all_nodes = list(range(n))
    basename = get_basename_from_path(filepath)
    max_dist = max_pairwise_distance(instance['nodes'])
    drone_speed = instance['drone_speed']
    truck_speed = instance['truck_speed']
    
    dt_vals = [drone_time[i][j] for i in range(n) for j in range(n) if i != j]
    avg_dt = sum(dt_vals) / len(dt_vals)
    Q = 2.0 * avg_dt
    
    dp_sol_path = os.path.join(SOLUTIONS_DIR, basename + "-DP.txt")
    tsp_sol_path = os.path.join(SOLUTIONS_DIR, basename + "-tsp.txt")
    
    baseline_makespan = None
    baseline_route = None
    baseline_assign = None
    baseline_pi_s = None
    baseline_pi_t = None
    baseline_truck_path_str = None
    baseline_drone_seg_str = None
    
    if os.path.exists(dp_sol_path):
        ops = parse_operations(dp_sol_path)
        ms, feas, route, assign = None, None, None, None
        from evaluator import compute_ref_makespan as comp_ref
        ms, feas, route, assign = comp_ref(ops, truck_time, drone_time, Q)
        if ms is not None:
            baseline_makespan = ms
            baseline_route = route
            baseline_assign = assign
            ps, pt = solution_to_pi_s_pi_t(route, assign)
            baseline_pi_s = pi_s_str(ps)
            baseline_pi_t = pi_t_str(pt)
            baseline_truck_path_str = format_truck_path(route)
            baseline_drone_seg_str = format_drone_segments(route, assign)
    
    if baseline_makespan is None:
        tsp_route = None
        if os.path.exists(tsp_sol_path):
            tsp_route = load_tsp_solution(tsp_sol_path)
        if tsp_route is None:
            tsp_route, baseline_makespan = generate_tsp_baseline(truck_time, n)
        else:
            baseline_makespan = route_time(tsp_route, truck_time)
        
        baseline_route = tsp_route
        baseline_assign = {}
        ps, pt = solution_to_pi_s_pi_t(tsp_route, {})
        baseline_pi_s = pi_s_str(ps)
        baseline_pi_t = pi_t_str(pt)
        baseline_truck_path_str = format_truck_path(tsp_route)
        baseline_drone_seg_str = "None"
    
    baseline_feasible = True
    baseline_battery_violation = compute_battery_violation(
        baseline_route, baseline_assign, drone_time, Q
    )
    baseline_penalized = compute_penalized_objective(
        baseline_makespan, baseline_battery_violation, drone_speed, truck_speed
    ) if baseline_makespan else None
    baseline_feas = baseline_battery_violation <= 1e-9
    
    if n <= 20:
        num_restarts = 3
        max_iter = 500
    elif n <= 75:
        num_restarts = 2
        max_iter = 300
    elif n <= 175:
        num_restarts = 1
        max_iter = 200
    elif n <= 250:
        num_restarts = 1
        max_iter = 150
    else:
        num_restarts = 1
        max_iter = 80
    
    best_result = None
    for restart in range(num_restarts):
        seed = hash(basename) % (2**31) + restart * 100
        try:
            result = solve_tdtl(
                instance, truck_time, drone_time, dist_matrix=dist,
                random_seed=seed & 0x7FFFFFFF, max_iterations=max_iter,
                initial_temperature=10.0, cooling_rate=0.995,
                verbose=False,
            )
            if best_result is None or (result['makespan'] < best_result['makespan'] and result['feasible']):
                best_result = result
        except Exception as e:
            if verbose:
                print(f"  Restart {restart} failed: {e}")
    
    if best_result is None:
        return None, None, None, None
    
    hr = best_result['truck_route']
    ha = best_result['drone_assignments']
    h_ms = best_result['makespan']
    h_feas = best_result['feasible']
    h_pen = best_result['penalized_objective']
    h_bv = best_result['battery_violation']
    h_rt = best_result['runtime']
    
    h_ps, h_pt = solution_to_pi_s_pi_t(hr, ha)
    h_pi_s_str = pi_s_str(h_ps)
    h_pi_t_str = pi_t_str(h_pt)
    h_truck_path_str = format_truck_path(hr)
    h_drone_seg_str = format_drone_segments(hr, ha)
    
    truck_stops = sum(1 for t in h_pt if t == 0)
    baseline_truck_stops = sum(1 for t in (baseline_pi_t.split(',') if baseline_pi_t else []) if t == '0')
    
    improvement = ((baseline_makespan - h_ms) / baseline_makespan * 100) if baseline_makespan and baseline_makespan > 0 else 0.0
    
    rows = []
    b_pen = baseline_penalized if baseline_penalized else 0.0
    b_bv = baseline_battery_violation
    b_feas_str = str(baseline_feas)
    
    b_pi_s_str = baseline_pi_s if baseline_pi_s else ""
    b_pi_t_str = baseline_pi_t if baseline_pi_t else ""
    b_truck_str = baseline_truck_path_str if baseline_truck_path_str else ""
    b_drone_str = baseline_drone_seg_str if baseline_drone_seg_str else "None"
    
    rows.append({
        'Instance': basename,
        'Node_Count': n,
        'Algorithm': 'Baseline_IG_SA',
        'Best_Makespan': f"{baseline_makespan:.4f}" if baseline_makespan else "",
        'Penalized_Objective': f"{b_pen:.4f}",
        'Is_Feasible': b_feas_str,
        'Battery_Q': f"{max_dist:.4f}",
        'Battery_Violation': f"{b_bv:.4f}",
        'Truck_Stops': str(baseline_truck_stops),
        'Pi_s': b_pi_s_str,
        'Pi_t': b_pi_t_str,
        'Truck_Path': b_truck_str,
        'Drone_Segments': b_drone_str,
        'Runtime_s': "0.0",
        'Improvement_%': "0.0",
    })
    
    rows.append({
        'Instance': basename,
        'Node_Count': n,
        'Algorithm': 'Hybrid_IG_SA',
        'Best_Makespan': f"{h_ms:.4f}",
        'Penalized_Objective': f"{h_pen:.4f}",
        'Is_Feasible': str(h_feas),
        'Battery_Q': f"{max_dist:.4f}",
        'Battery_Violation': f"{h_bv:.4f}",
        'Truck_Stops': str(truck_stops),
        'Pi_s': h_pi_s_str,
        'Pi_t': h_pi_t_str,
        'Truck_Path': h_truck_path_str,
        'Drone_Segments': h_drone_seg_str,
        'Runtime_s': f"{h_rt:.4f}",
        'Improvement_%': f"{improvement:.4f}",
    })
    
    if save_plot:
        plot_dir = Path(plot_dir)
        plot_dir.mkdir(parents=True, exist_ok=True)

        # Comparison plot (baseline vs hybrid)
        base_result = {
            'makespan': baseline_makespan or 0.0,
            'feasible': baseline_feas,
        }
        base_route = baseline_route or [0, 0]
        base_assign = baseline_assign or {}
        comp_path = plot_dir / f'{basename}_comparison.png'
        plot_comparison(instance, base_route, base_assign, base_result,
                        hr, ha, best_result, comp_path)

        # Solution plot
        sol_path = plot_dir / f'{basename}_solution.png'
        plot_solution(instance, hr, ha, best_result, sol_path)

        # Convergence plot
        history = best_result.get('history', [])
        if history:
            conv_path = plot_dir / f'{basename}_convergence.png'
            plot_convergence(history, conv_path)

    return rows, n, best_result, instance

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Run TDTL benchmark with optional plots')
    parser.add_argument('--plot', action='store_true', help='Generate solution/convergence/comparison plots')
    parser.add_argument('--plot-dir', default='results', help='Output directory for plots')
    args = parser.parse_args()

    files = list_default_instances()
    files = [f for f in files if 5 <= get_n_from_filename(os.path.basename(f)) <= 175]
    files.sort(key=lambda fp: get_n_from_filename(os.path.basename(fp)))
    print(f"Found {len(files)} default instances (n=5,10,20; sorted by n)\n")
    
    all_rows = []
    best_results_by_n = {}
    total_start = time.time()
    ns_seen = set()
    
    for idx, filepath in enumerate(files):
        basename = get_basename_from_path(filepath)
        n = get_n_from_filename(basename)
        ns_seen.add(n)
        
        if idx % 10 == 0:
            elapsed = time.time() - total_start
            print(f"Progress: {idx}/{len(files)} - elapsed: {elapsed:.1f}s")
        
        try:
            result = run_single_instance(filepath, save_plot=args.plot, plot_dir=args.plot_dir)
            if result and result[0]:
                rows, n_val, best_res, inst = result
                all_rows.extend(rows)
                if n_val not in best_results_by_n:
                    best_results_by_n[n_val] = []
                if best_res:
                    best_results_by_n[n_val].append((best_res, inst, basename))
                b_ms = rows[0]['Best_Makespan']
                h_ms = rows[1]['Best_Makespan']
                elapsed = time.time() - total_start
                print(f"  {idx+1}/{len(files)} n={n_val} {basename}: base={b_ms}, hybrid={h_ms} ({elapsed:.1f}s)")
        except Exception as e:
            import traceback
            print(f"  Error {basename}: {e}")
            traceback.print_exc()
    
    total_time = time.time() - total_start
    print(f"\nTotal runtime: {total_time:.2f}s")
    
    fieldnames = [
        'Instance', 'Node_Count', 'Algorithm', 'Best_Makespan',
        'Penalized_Objective', 'Is_Feasible', 'Battery_Q',
        'Battery_Violation', 'Truck_Stops', 'Pi_s', 'Pi_t',
        'Truck_Path', 'Drone_Segments', 'Runtime_s', 'Improvement_%',
    ]
    
    with open(OUTPUT_CSV, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    print(f"Wrote {len(all_rows)} rows to {OUTPUT_CSV}")
    
    by_n = defaultdict(lambda: {'b_ms': [], 'h_ms': [], 'b_rt': [], 'h_rt': []})
    for row in all_rows:
        n = row['Node_Count']
        if row['Algorithm'] == 'Baseline_IG_SA':
            try:
                by_n[n]['b_ms'].append(float(row['Best_Makespan']))
                by_n[n]['b_rt'].append(float(row['Runtime_s']))
            except ValueError:
                pass
        else:
            try:
                by_n[n]['h_ms'].append(float(row['Best_Makespan']))
                by_n[n]['h_rt'].append(float(row['Runtime_s']))
            except ValueError:
                pass
    
    with open(OUTPUT_SUMMARY, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow([
            'nodes', 'avg_baseline_makespan', 'avg_hybrid_makespan',
            'avg_improvement_percent', 'avg_baseline_runtime', 'avg_hybrid_runtime'
        ])
        for n in sorted(by_n.keys()):
            d = by_n[n]
            avg_b = sum(d['b_ms']) / len(d['b_ms']) if d['b_ms'] else 0
            avg_h = sum(d['h_ms']) / len(d['h_ms']) if d['h_ms'] else 0
            avg_imp = ((avg_b - avg_h) / avg_b * 100) if avg_b > 0 else 0
            avg_b_rt = sum(d['b_rt']) / len(d['b_rt']) if d['b_rt'] else 0
            avg_h_rt = sum(d['h_rt']) / len(d['h_rt']) if d['h_rt'] else 0
            w.writerow([n, f"{avg_b:.15f}", f"{avg_h:.15f}",
                       f"{avg_imp:.15f}", f"{avg_b_rt:.15f}", f"{avg_h_rt:.15f}"])
    print(f"Wrote summary to {OUTPUT_SUMMARY}")
    
    print(f"\n{'='*70}")
    print(f"{'GIT2-FORMAT RESULTS TABLE':^70}")
    print(f"{'='*70}")
    print(f"{'n':<5} {'Baseline':<15} {'Hybrid':<15} {'İyileşme':<12} {'Süre':<10}")
    print(f"{'-'*5} {'-'*15} {'-'*15} {'-'*12} {'-'*10}")
    for n in sorted(by_n.keys()):
        d = by_n[n]
        avg_b = sum(d['b_ms']) / len(d['b_ms']) if d['b_ms'] else 0
        avg_h = sum(d['h_ms']) / len(d['h_ms']) if d['h_ms'] else 0
        avg_imp = ((avg_b - avg_h) / avg_b * 100) if avg_b > 0 else 0
        avg_rt = sum(d['h_rt']) / len(d['h_rt']) if d['h_rt'] else 0
        print(f"{n:<5} {avg_b:<15.2f} {avg_h:<15.2f} {avg_imp:<11.2f}% {avg_rt:<8.2f}s")

if __name__ == '__main__':
    main()
