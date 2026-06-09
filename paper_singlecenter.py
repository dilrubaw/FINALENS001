import os
import re
import csv
import math
import random
import time
import config

# ============================================================
#  HELPER FUNCTIONS
# ============================================================

def euclidean(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def route_time(route, tm):
    return sum(tm[route[i]][route[i + 1]] for i in range(len(route) - 1))


def nearest_neighbor_tsp(nodes, o, d, tm):
    unvisited = set(nodes) - {o, d}
    route = [o]
    cur = o
    while unvisited:
        nxt = min(unvisited, key=lambda n: tm[cur][n])
        route.append(nxt)
        unvisited.remove(nxt)
        cur = nxt
    route.append(d)
    return route


def two_opt(route, tm):
    improved = True
    while improved:
        improved = False
        n = len(route)
        for i in range(1, n - 2):
            for j in range(i + 1, n - 1):
                new = route[:i] + route[i:j + 1][::-1] + route[j + 1:]
                if route_time(new, tm) < route_time(route, tm):
                    route = new
                    improved = True
    return route


# ============================================================
#  BIVECTOR ENCODING (π_t, π_s)
# ============================================================
# π_s: node sequence, length n. First = origin o, last = end e.
# π_t: resource type, same length.
#   t(i) = 0 → both truck & drone (synchronization / rendezvous)
#   t(i) = 1 → drone only
#   t(i) = 2 → truck only
# ============================================================

def compute_makespan(pi_s, pi_t, truck_time, drone_time):
    n = len(pi_s)
    ms = 0.0
    i = 0
    while i < n:
        if pi_t[i] != 0:
            i += 1
            continue
        a = pi_s[i]
        j = i + 1
        while j < n and pi_t[j] != 0:
            j += 1
        if j >= n:
            break
        b = pi_s[j]

        drone_nodes = [pi_s[k] for k in range(i + 1, j) if pi_t[k] == 1]
        truck_nodes = [pi_s[k] for k in range(i + 1, j) if pi_t[k] == 2]

        prev = a
        td = 0.0
        for node in truck_nodes:
            td += truck_time[prev][node]
            prev = node
        td += truck_time[prev][b]

        prev = a
        dd = 0.0
        for node in drone_nodes:
            dd += drone_time[prev][node]
            prev = node
        dd += drone_time[prev][b]

        if not drone_nodes and not truck_nodes:
            ms += max(truck_time[a][b], drone_time[a][b])
        else:
            ms += max(td, dd)
        i = j
    return ms


def compute_drone_battery_usage(pi_s, pi_t, drone_time):
    usages = []
    n = len(pi_s)
    i = 0
    while i < n:
        if pi_t[i] != 0:
            i += 1
            continue
        j = i + 1
        while j < n and pi_t[j] != 0:
            j += 1
        if j >= n:
            break
        drone_nodes = [pi_s[k] for k in range(i + 1, j) if pi_t[k] == 1]
        if drone_nodes:
            prev = pi_s[i]
            total = 0.0
            for node in drone_nodes:
                total += drone_time[prev][node]
                prev = node
            total += drone_time[prev][pi_s[j]]
            usages.append(total)
        i = j
    return usages


def check_battery(pi_s, pi_t, drone_time, Q):
    for usage in compute_drone_battery_usage(pi_s, pi_t, drone_time):
        if usage > Q:
            return False
    return True


def battery_violation(pi_s, pi_t, drone_time, Q):
    total = 0.0
    for usage in compute_drone_battery_usage(pi_s, pi_t, drone_time):
        if usage > Q:
            total += usage - Q
    return total


def penalized_objective(pi_s, pi_t, truck_time, drone_time, Q, drone_speed, truck_speed):
    ms = compute_makespan(pi_s, pi_t, truck_time, drone_time)
    bv = battery_violation(pi_s, pi_t, drone_time, Q)
    alpha = drone_speed / truck_speed if truck_speed > 0 else 1.0
    return ms + alpha * bv


def is_feasible(pi_s, pi_t, drone_time, Q):
    return check_battery(pi_s, pi_t, drone_time, Q)


def bivector_to_route_assign(pi_s, pi_t):
    truck_route = [pi_s[0]]
    drone_assign = {}
    n = len(pi_s)
    i = 0
    while i < n:
        if pi_t[i] != 0:
            i += 1
            continue
        j = i + 1
        while j < n and pi_t[j] != 0:
            j += 1
        if j >= n:
            break

        truck_route.append(pi_s[j])

        drone_nodes = [pi_s[k] for k in range(i + 1, j) if pi_t[k] == 1]
        if drone_nodes:
            drone_assign[(pi_s[i], pi_s[j])] = drone_nodes

        i = j
    return truck_route, drone_assign


# ============================================================
#  PLOTTING (reuses existing plot functions)
# ============================================================

def plot_solution(instance, truck_route, drone_assign, result, path):
    from plot_solution import plot_solution as _ps
    _ps(instance, truck_route, drone_assign, result, path)


def plot_convergence(history, path):
    from plot_convergence import plot_convergence as _pc
    _pc(history, path)


# ============================================================
#  INITIAL SOLUTION (Algorithm 2: Construction of Set A')
# ============================================================

def build_initial_solution(nodes, truck_time, drone_time, Q):
    n = len(nodes)
    origin = 0
    end = n - 1 if n > 1 else 0
    all_nodes = list(range(n))

    tsp_route = nearest_neighbor_tsp(all_nodes, origin, end, truck_time)
    tsp_route = two_opt(tsp_route, truck_time)

    # s0 = TSP sequence as a list
    s0 = tsp_route

    # Map node -> position in s0
    pos_in_s0 = {node: idx for idx, node in enumerate(s0)}

    # Build graph G'(N, A')
    # Edge from position i to j (i<j in s0) if drone can fly subpath within Q
    INF = float('inf')
    size = len(s0)
    adj = [[] for _ in range(size)]

    for i in range(size):
        for j in range(i + 1, size):
            drone_subpath = 0.0
            prev = s0[i]
            for k in range(i + 1, j + 1):
                drone_subpath += drone_time[prev][s0[k]]
                prev = s0[k]
            if drone_subpath <= Q:
                truck_direct = truck_time[s0[i]][s0[j]]
                weight = max(truck_direct, drone_subpath)
                adj[i].append((j, weight))

    # Dijkstra from position of origin to position of end
    start_pos = 0  # origin is first in s0
    end_pos = size - 1  # end is last in s0

    dist = [INF] * size
    prev = [-1] * size
    dist[start_pos] = 0.0
    visited = [False] * size

    for _ in range(size):
        u = -1
        best = INF
        for v in range(size):
            if not visited[v] and dist[v] < best:
                best = dist[v]
                u = v
        if u == -1 or u == end_pos:
            break
        visited[u] = True
        for v, w in adj[u]:
            if not visited[v] and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                prev[v] = u

    # Reconstruct path positions
    sync_positions = []
    cur = end_pos
    while cur != -1:
        sync_positions.append(cur)
        cur = prev[cur]
    sync_positions.reverse()

    pi_s = list(s0)
    pi_t = [1] * size
    pi_t[0] = 0
    pi_t[-1] = 0
    for p in sync_positions:
        if 0 < p < size - 1:
            pi_t[p] = 0

    return pi_s, pi_t


# ============================================================
#  LOCAL SEARCH IN t  (Algorithm 3)
# ============================================================

def local_search_in_t(pi_s, pi_t, truck_time, drone_time, Q, drone_speed, truck_speed):
    n = len(pi_s)
    improved = True
    it = 0
    max_it = 200
    while improved and it < max_it:
        improved = False
        it += 1
        indices = list(range(1, n - 1))
        random.shuffle(indices)
        for i in indices:
            best_type = pi_t[i]
            best_obj = penalized_objective(pi_s, pi_t, truck_time, drone_time, Q, drone_speed, truck_speed)
            orig_type = pi_t[i]
            for new_type in [0, 1, 2]:
                if new_type == orig_type:
                    continue
                pi_t[i] = new_type
                obj = penalized_objective(pi_s, pi_t, truck_time, drone_time, Q, drone_speed, truck_speed)
                if obj < best_obj:
                    best_obj = obj
                    best_type = new_type
            if best_type != orig_type:
                pi_t[i] = best_type
                improved = True
    return pi_s, pi_t


# ============================================================
#  COMBINED LOCAL SEARCH  (Algorithm 4)
# ============================================================

def combined_local_search(pi_s, pi_t, truck_time, drone_time, Q, drone_speed, truck_speed, best_obj):
    n = len(pi_s)
    improved = True
    outer_it = 0
    max_outer = 50
    while improved and outer_it < max_outer:
        improved = False
        outer_it += 1
        indices = list(range(1, n - 1))
        random.shuffle(indices)
        for k_idx in indices:
            node_k = pi_s[k_idx]
            orig_t = pi_t[k_idx]

            new_pi_s = pi_s[:k_idx] + pi_s[k_idx + 1:]
            new_pi_t = pi_t[:k_idx] + pi_t[k_idx + 1:]

            best_pos = -1
            best_type = -1
            best_obj_local = float('inf')
            m = len(new_pi_s)

            for pos in range(1, m):
                for rtype in [0, 1, 2]:
                    cand_s = new_pi_s[:pos] + [node_k] + new_pi_s[pos:]
                    cand_t = new_pi_t[:pos] + [rtype] + new_pi_t[pos:]
                    obj = penalized_objective(cand_s, cand_t, truck_time, drone_time, Q, drone_speed, truck_speed)
                    if obj < best_obj_local:
                        best_obj_local = obj
                        best_pos = pos
                        best_type = rtype

            if best_obj_local < penalized_objective(pi_s, pi_t, truck_time, drone_time, Q, drone_speed, truck_speed):
                pi_s = pi_s[:k_idx] + pi_s[k_idx + 1:]
                pi_t = pi_t[:k_idx] + pi_t[k_idx + 1:]
                pi_s = pi_s[:best_pos] + [node_k] + pi_s[best_pos:]
                pi_t = pi_t[:best_pos] + [best_type] + pi_t[best_pos:]
                improved = True

                current_obj = penalized_objective(pi_s, pi_t, truck_time, drone_time, Q, drone_speed, truck_speed)
                if current_obj < best_obj:
                    best_obj = current_obj
                    pi_s, pi_t = local_search_in_t(pi_s, pi_t, truck_time, drone_time, Q, drone_speed, truck_speed)

    return pi_s, pi_t, best_obj


# ============================================================
#  DESTRUCTION + RECONSTRUCTION (Section 6.3)
# ============================================================

def destruction_reconstruction(pi_s, pi_t, truck_time, drone_time, Q, drone_speed, truck_speed):
    n = len(pi_s)
    if n <= 4:
        return list(pi_s), list(pi_t)

    i = random.randint(1, n - 3)
    j = random.randint(i + 1, min(i + max(2, n // 4), n - 2))
    if j <= i:
        j = i + 1

    block_s = pi_s[i:j + 1]
    block_t = pi_t[i:j + 1]

    new_s = pi_s[:i] + block_s[::-1] + pi_s[j + 1:]
    new_t = list(pi_t)

    new_s, new_t = local_search_in_t(new_s, new_t, truck_time, drone_time, Q, drone_speed, truck_speed)
    return new_s, new_t


# ============================================================
#  MAIN IG + SA ALGORITHM (Algorithm 1)
# ============================================================

def compute_t0(truck_time, drone_time, n, theta=1.0):
    total_truck = 0.0
    total_drone = 0.0
    for i in range(n):
        for j in range(n):
            if i != j:
                total_truck += truck_time[i][j]
                total_drone += drone_time[i][j]
    return (total_truck + total_drone) / n * theta


def solve_tdtl(instance, truck_time, drone_time, random_seed=42,
               max_no_improve=config.PAPER_MAX_NO_IMPROVE,
               time_limit=config.PAPER_TIME_LIMIT,
               verbose=False):
    random.seed(random_seed)

    n = instance['n_nodes']
    drone_speed = instance['drone_speed']
    truck_speed = instance['truck_speed']
    dt_vals = [drone_time[i][j] for i in range(n) for j in range(n) if i != j]
    avg_dt = sum(dt_vals) / len(dt_vals) if dt_vals else 1.0
    Q = config.Q_MULTIPLIER * avg_dt

    pi_s, pi_t = build_initial_solution(
        instance['nodes'], truck_time, drone_time, Q
    )

    T = compute_t0(truck_time, drone_time, n, theta=config.PAPER_SA_THETA)
    SA_alpha = config.PAPER_SA_ALPHA

    best_s = list(pi_s)
    best_t = list(pi_t)
    best_obj = penalized_objective(best_s, best_t, truck_time, drone_time, Q, drone_speed, truck_speed)
    best_feas = is_feasible(best_s, best_t, drone_time, Q)
    best_ms = compute_makespan(best_s, best_t, truck_time, drone_time)
    current_obj = best_obj

    no_improve = 0
    start = time.time()
    history = []
    iteration = 0

    while True:
        iteration += 1
        elapsed = time.time() - start
        if elapsed > time_limit:
            break
        if no_improve >= max_no_improve:
            break

        new_s, new_t = destruction_reconstruction(
            pi_s, pi_t, truck_time, drone_time, Q, drone_speed, truck_speed
        )

        new_s, new_t, _ = combined_local_search(
            new_s, new_t, truck_time, drone_time, Q, drone_speed, truck_speed, best_obj
        )

        new_obj = penalized_objective(new_s, new_t, truck_time, drone_time, Q, drone_speed, truck_speed)
        new_feas = is_feasible(new_s, new_t, drone_time, Q)
        current_feas = is_feasible(pi_s, pi_t, drone_time, Q)

        accept = False
        imp = False

        if new_obj < current_obj:
            if new_feas or not current_feas:
                accept = True
                imp = True
        else:
            delta = new_obj - current_obj
            prob = math.exp(-delta / max(T, 0.001))
            if random.random() < prob:
                accept = True

        if accept:
            pi_s, pi_t = list(new_s), list(new_t)
            current_obj = new_obj
            current_feas = new_feas

        if imp:
            no_improve = 0
        else:
            no_improve += 1

        if current_feas and current_obj < best_obj:
            best_s = list(pi_s)
            best_t = list(pi_t)
            best_obj = current_obj
            best_feas = True
            best_ms = compute_makespan(best_s, best_t, truck_time, drone_time)

        if current_feas and not best_feas:
            best_s = list(pi_s)
            best_t = list(pi_t)
            best_obj = current_obj
            best_feas = True
            best_ms = compute_makespan(best_s, best_t, truck_time, drone_time)

        T *= SA_alpha

        current_ms = compute_makespan(pi_s, pi_t, truck_time, drone_time)
        history.append({
            'iteration': iteration,
            'current_obj': current_obj,
            'best_obj': best_obj,
            'current_ms': current_ms,
            'best_ms': best_ms,
            'temperature': T,
            'feasible': current_feas,
            'no_improve': no_improve,
        })

        if verbose and iteration % 100 == 0:
            print(f"  iter {iteration}: obj={current_obj:.4f}, best={best_obj:.4f}, T={T:.4f}, no_imp={no_improve}")

    elapsed = time.time() - start
    truck_route, drone_assign = bivector_to_route_assign(best_s, best_t)
    best_ms = compute_makespan(best_s, best_t, truck_time, drone_time)

    return {
        'pi_s': best_s,
        'pi_t': best_t,
        'truck_route': truck_route,
        'drone_assignments': drone_assign,
        'makespan': best_ms,
        'penalized_objective': best_obj,
        'feasible': best_feas,
        'runtime': elapsed,
        'Q': Q,
        'battery_violation': battery_violation(best_s, best_t, drone_time, Q),
        'drone_speed': drone_speed,
        'truck_speed': truck_speed,
        'history': history,
    }


# ============================================================
#  INSTANCE PARSING
# ============================================================

def parse_instance(filepath):
    nodes = []
    with open(filepath) as f:
        lines = f.readlines()

    truck_speed = float(lines[1].strip())
    drone_speed_raw = float(lines[3].strip())
    drone_speed = 1.0 / drone_speed_raw if drone_speed_raw > 0 else 2.0
    n_nodes = int(lines[5].strip())

    depot_line = lines[7].strip()
    parts = depot_line.split()
    depot = (float(parts[0]), float(parts[1]))
    nodes.append(depot)

    for i in range(9, 9 + n_nodes - 1):
        parts = lines[i].strip().split()
        node = (float(parts[0]), float(parts[1]))
        nodes.append(node)

    return {
        'truck_speed': truck_speed,
        'drone_speed': drone_speed,
        'n_nodes': n_nodes,
        'nodes': nodes,
        'depot': 0,
        'filepath': filepath,
    }


def compute_matrices(instance):
    n = instance['n_nodes']
    nodes = instance['nodes']
    v_t = instance['truck_speed']
    v_d = instance['drone_speed']

    dist = [[0.0] * n for _ in range(n)]
    truck_time = [[0.0] * n for _ in range(n)]
    drone_time = [[0.0] * n for _ in range(n)]

    for i in range(n):
        for j in range(n):
            if i != j:
                d = euclidean(nodes[i], nodes[j])
                dist[i][j] = d
                truck_time[i][j] = d / v_t
                drone_time[i][j] = d / v_d

    return dist, truck_time, drone_time


def format_pi_s(pi_s):
    return "->".join(str(n) for n in pi_s)


def format_pi_t(pi_t):
    return ",".join(str(t) for t in pi_t)


# ============================================================
#  DATASET SCANNING
# ============================================================

def collect_targets(data_dir):
    pattern = re.compile(r'singlecenter(?:-alpha_(\d+))?-(\d+)-n(\d+)')
    targets = []
    for f in os.listdir(data_dir):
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
            'data_file': os.path.join(data_dir, f),
            'alpha': alpha,
            'n': n_val,
            'inst_id': inst_id,
        })
    return targets


# ============================================================
#  RUN SINGLE
# ============================================================

def run_single(entry, num_restarts=config.NUM_RESTARTS, verbose=False, save_plot=False, plot_dir='results'):
    instance = parse_instance(entry['data_file'])
    dist_matrix, truck_time, drone_time = compute_matrices(instance)
    n = instance['n_nodes']

    best = None
    for restart in range(num_restarts):
        seed = entry['inst_id'] * 100 + restart
        try:
            result = solve_tdtl(
                instance, truck_time, drone_time,
                random_seed=seed,
                max_no_improve=config.PAPER_MAX_NO_IMPROVE,
                time_limit=config.PAPER_TIME_LIMIT,
                verbose=verbose,
            )
            if best is None or (result['makespan'] < best['makespan'] and result['feasible']):
                best = result
        except Exception as e:
            if verbose:
                print(f"  Restart {restart} failed: {e}")

    if best is None:
        return None

    if save_plot:
        from pathlib import Path
        pdir = Path(plot_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        bn = entry['basename']
        sol_path = pdir / f'{bn}_paper_solution.png'
        plot_solution(instance, best['truck_route'], best['drone_assignments'],
                      best, sol_path)
        history = best.get('history', [])
        if history:
            conv_path = pdir / f'{bn}_paper_convergence.png'
            plot_convergence(history, conv_path)

    pi_s_str_v = format_pi_s(best['pi_s'])
    pi_t_str_v = format_pi_t(best['pi_t'])

    return {
        'basename': entry['basename'],
        'type': entry['alpha'],
        'n': entry['n'],
        'inst_id': entry['inst_id'],
        'makespan': best['makespan'],
        'penalized_objective': best['penalized_objective'],
        'feasible': best['feasible'],
        'runtime': best['runtime'],
        'pi_s': pi_s_str_v,
        'pi_t': pi_t_str_v,
        'Q': best['Q'],
        'battery_violation': best['battery_violation'],
        'history': best['history'],
        'truck_route': best['truck_route'],
        'drone_assignments': best['drone_assignments'],
    }


# ============================================================
#  MAIN
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Paper Single-Center TDTL (Gonzalez-R et al. 2020)')
    parser.add_argument('--plot-dir', default=config.BASELINE_DIR_NAME,
                        help='Output directory for CSVs and plots')
    parser.add_argument('--node', type=int, nargs='+', help='Filter by node count(s), e.g. --node 20 50 100')
    parser.add_argument('--no-plot', action='store_true', help='Disable plot generation')
    args = parser.parse_args()

    DATA_DIR = os.path.join(os.path.dirname(__file__), config.DATA_DIR_NAME)
    targets = collect_targets(DATA_DIR)
    if args.node:
        targets = [t for t in targets if t['n'] in args.node]
    print(f"Found {len(targets)} instances")

    results = []
    total_start = time.time()

    for idx, entry in enumerate(targets):
        elapsed = time.time() - total_start
        pct = idx / len(targets) * 100
        print(f"[{elapsed:6.1f}s] {idx+1}/{len(targets)} ({pct:.1f}%) - {entry['basename']}")

        res = run_single(entry, save_plot=not args.no_plot, plot_dir=args.plot_dir)
        if res:
            results.append(res)
            print(f"  -> makespan={res['makespan']:.2f}, feasible={res['feasible']}, runtime={res['runtime']:.2f}s")
        else:
            print(f"  -> FAILED (no feasible solution)")

    total_time = time.time() - total_start

    out_dir = os.path.join(os.path.dirname(__file__), args.plot_dir)
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "paper_results_comparison.csv")
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow([
            'instance', 'type', 'n', 'inst_id',
            'makespan', 'penalized_objective', 'feasible', 'runtime',
            'Q', 'battery_violation',
        ])
        for r in results:
            w.writerow([
                r['basename'], r['type'], r['n'], r['inst_id'],
                f"{r['makespan']:.4f}", f"{r['penalized_objective']:.4f}",
                r['feasible'], f"{r['runtime']:.4f}",
                f"{r['Q']:.4f}", f"{r['battery_violation']:.4f}",
            ])

    route_csv_path = os.path.join(out_dir, "paper_experiment_results.csv")
    with open(route_csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow([
            'Instance', 'Node_Count', 'Best_Makespan', 'Is_Feasible',
            'Pi_s', 'Pi_t', 'Runtime_s',
        ])
        for r in results:
            w.writerow([
                r['basename'], r['n'],
                f"{r['makespan']:.4f}", str(r['feasible']),
                r['pi_s'], r['pi_t'],
                f"{r['runtime']:.4f}",
            ])

    print(f"\n{'='*60}")
    print("RESULTS SUMMARY — Paper Algorithm (Gonzalez-R et al. 2020)")
    print(f"{'='*60}")

    feasible = sum(1 for r in results if r['feasible'])
    print(f"Total: {len(results)} | Feasible: {feasible}/{len(results)} ({feasible/len(results)*100:.1f}%)")
    print(f"Total runtime: {total_time:.2f}s | Avg: {total_time/max(1,len(results)):.4f}s")

    print(f"\n{'='*60}")
    print("INSTANCE DETAILS")
    print(f"{'='*60}")
    print(f"{'n':<5} {'Makespan':<12} {'Obj':<12} {'Feas':<6} {'Süre':<8}")
    print("-" * 43)
    for r in sorted(results, key=lambda x: (x['n'], x['basename'])):
        dur = f"{r['runtime']:.2f}s"
        print(f"{r['n']:<5} {r['makespan']:<12.2f} {r['penalized_objective']:<12.2f} {str(r['feasible']):<6} {dur:<8}")

    print(f"\nResults saved to:")
    print(f"  {csv_path}")
    print(f"  {route_csv_path}")


if __name__ == '__main__':
    main()
