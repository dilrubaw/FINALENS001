import math
import random
import time
from copy import deepcopy
import config
from parser import compute_ref_cost_from_solution

def euclidean(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def route_time(route, tm):
    return sum(tm[route[i]][route[i+1]] for i in range(len(route)-1))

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
        for i in range(1, n-2):
            for j in range(i+1, n-1):
                new = route[:i] + route[i:j+1][::-1] + route[j+1:]
                if route_time(new, tm) < route_time(route, tm):
                    route = new
                    improved = True
    return route

def reduce_route(full, keep_every, o, d):
    middle = full[1:-1]
    if not middle:
        return [o, d]
    selected = [o]
    for idx, node in enumerate(middle):
        if idx % keep_every == 0:
            selected.append(node)
    if selected[-1] != d:
        selected.append(d)
    return selected

def make_edges(route):
    return [(route[i], route[i+1]) for i in range(len(route)-1)]

def drone_path_duration(path, a, b, drone_time):
    if not path:
        return drone_time[a][b]
    dur = 0.0
    prev = a
    for node in path:
        dur += drone_time[prev][node]
        prev = node
    dur += drone_time[prev][b]
    return dur

def compute_makespan(truck_route, drone_assign, truck_time, drone_time):
    ms = 0.0
    for i in range(len(truck_route)-1):
        a, b = truck_route[i], truck_route[i+1]
        td = truck_time[a][b]
        dd = drone_path_duration(drone_assign.get((a,b), []), a, b, drone_time)
        ms += max(td, dd)
    return ms

def compute_ref_cost(truck_route, drone_assign, dist_matrix, drone_speed, truck_speed):
    cost = 0.0
    for i in range(len(truck_route)-1):
        a, b = truck_route[i], truck_route[i+1]
        if a == b:
            path = drone_assign.get((a,b), [])
            if path:
                cost += dist_matrix[a][path[0]]
        else:
            cost += dist_matrix[a][b]
    return cost

def check_battery(drone_assign, drone_time, Q):
    for (a,b), path in drone_assign.items():
        dur = drone_path_duration(path, a, b, drone_time)
        if dur > Q:
            return False
    return True

def assign_drone_customers(truck_route, all_nodes, drone_time):
    route = list(truck_route)
    truck_set = set(route)
    drone_only = [n for n in all_nodes if n not in truck_set]
    edges = make_edges(route)
    assign = {e: [] for e in edges}
    for c in drone_only:
        best_e = None
        best_x = float('inf')
        for e in edges:
            a, b = e
            x = drone_time[a][c] + drone_time[c][b] - drone_time[a][b]
            if x < best_x:
                best_x = x
                best_e = e
        assign[best_e].append(c)
    for e in edges:
        a, b = e
        custs = assign[e]
        if not custs:
            continue
        ordered = []
        unvisited = list(custs)
        cur = a
        while unvisited:
            nxt = min(unvisited, key=lambda x: drone_time[cur][x])
            ordered.append(nxt)
            unvisited.remove(nxt)
            cur = nxt
        assign[e] = ordered
    return route, assign

def repair_battery(truck_route, drone_assign, all_nodes, drone_time, Q, truck_time):
    route = list(truck_route)
    assign = {k: list(v) for k, v in drone_assign.items()}
    for _ in range(100):
        violated = False
        for (a,b), path in list(assign.items()):
            dur = drone_path_duration(path, a, b, drone_time)
            if dur > Q and path:
                violated = True
                if len(path) == 1:
                    worst = path[0]
                else:
                    worst = max(path, key=lambda x: drone_time[a if x==path[0] else path[path.index(x)-1]][x])
                path.remove(worst)
                b_idx = len(route) - 1 - route[::-1].index(b)
                route.insert(b_idx, worst)
                route, assign = assign_drone_customers(route, all_nodes, drone_time)
                break
        if not violated:
            break
    return route, assign

def clean_route(route, origin=0, destination=0):
    r = list(route)
    if r[0] != origin:
        r = [origin] + r
    if r[-1] != destination:
        r = r + [destination]
    cleaned = [r[0]]
    for node in r[1:]:
        if node != cleaned[-1]:
            cleaned.append(node)
    if len(cleaned) < 2:
        cleaned = [cleaned[0], cleaned[0]]
    return cleaned

def build_full_schedule(truck_route, all_nodes, drone_time, Q, truck_time):
    route = clean_route(truck_route)
    route, assign = assign_drone_customers(route, all_nodes, drone_time)
    route, assign = repair_battery(route, assign, all_nodes, drone_time, Q, truck_time)
    route = clean_route(route)
    return route, assign

def neighbor_route(route, op, nodes_coords, truck_time=None):
    n = len(route)
    if n <= 3:
        return list(route)
    if op == 'swap':
        i = random.randint(1, n-2)
        j = random.randint(1, n-2)
        while j == i: j = random.randint(1, n-2)
        r = list(route)
        r[i], r[j] = r[j], r[i]
        return r
    elif op == 'reverse':
        i = random.randint(1, n-3)
        j = random.randint(i+1, n-2)
        r = list(route)
        r[i:j+1] = reversed(r[i:j+1])
        return r
    elif op == 'insert':
        i = random.randint(1, n-2)
        r = list(route)
        node = r.pop(i)
        j = random.randint(1, n-2)
        r.insert(j, node)
        return r
    elif op == 'add':
        in_route = set(route)
        available = [i for i in range(len(nodes_coords)) if i not in in_route]
        if not available:
            return list(route)
        node = random.choice(available)
        pos = random.randint(1, len(route)-1)
        r = list(route)
        r.insert(pos, node)
        return r
    elif op == 'remove':
        if n <= 3:
            return list(route)
        pos = random.randint(1, n-2)
        r = list(route)
        r.pop(pos)
        return r
    elif op == 'or_opt':
        if n <= 4:
            return list(route)
        seg_len = random.randint(1, min(3, n - 2))
        i = random.randint(1, n - seg_len - 1)
        segment = route[i:i + seg_len]
        remaining = route[:i] + route[i + seg_len:]
        j = random.randint(1, len(remaining) - 1)
        return remaining[:j] + segment + remaining[j:]
    elif op == 'worst_position':
        if n <= 4:
            return list(route)
        d = min(3, n - 2)
        costs = []
        for idx in range(1, n - 1):
            prev, curr, nxt = route[idx - 1], route[idx], route[idx + 1]
            mc = euclidean(nodes_coords[prev], nodes_coords[curr]) + \
                 euclidean(nodes_coords[curr], nodes_coords[nxt]) - \
                 euclidean(nodes_coords[prev], nodes_coords[nxt])
            costs.append((mc, idx))
        costs.sort(key=lambda x: x[0], reverse=True)
        remove_indices = sorted([idx for _, idx in costs[:d]], reverse=True)
        removed = [route[i] for i in remove_indices]
        remaining = [node for i, node in enumerate(route) if i not in remove_indices]
        for node in reversed(removed):
            pos = random.randint(1, len(remaining) - 1)
            remaining.insert(pos, node)
        return remaining
    elif op == 'zone_based':
        if n <= 4:
            return list(route)
        d = min(3, n - 2)
        middle_indices = list(range(1, n - 1))
        center_idx = random.choice(middle_indices)
        center_coord = nodes_coords[route[center_idx]]
        others = [(idx, euclidean(nodes_coords[route[idx]], center_coord)) for idx in middle_indices if idx != center_idx]
        others.sort(key=lambda x: x[1])
        remove_indices = sorted([center_idx] + [idx for idx, _ in others[:d - 1]], reverse=True)
        removed = [route[i] for i in remove_indices]
        remaining = [node for i, node in enumerate(route) if i not in remove_indices]
        for node in removed:
            pos = random.randint(1, len(remaining) - 1)
            remaining.insert(pos, node)
        return remaining
    return list(route)

def solve_tdtl(instance, truck_time, drone_time, dist_matrix=None, random_seed=42,
               max_iterations=config.MAX_ITERATIONS,
               initial_temperature=config.INITIAL_TEMPERATURE,
               cooling_rate=config.COOLING_RATE,
               verbose=False):
    random.seed(random_seed)
    
    n = instance['n_nodes']
    all_nodes = list(range(n))
    origin = destination = 0
    
    dt_vals = [drone_time[i][j] for i in range(n) for j in range(n) if i != j]
    avg_dt = sum(dt_vals) / len(dt_vals)
    Q = config.Q_MULTIPLIER * avg_dt
    
    T_full = nearest_neighbor_tsp(all_nodes, origin, destination, truck_time)
    T_full = two_opt(T_full, truck_time)
    
    candidates = []
    for keep in range(1, min(6, n)):
        red = reduce_route(T_full, keep, origin, destination)
        r, a = build_full_schedule(red, all_nodes, drone_time, Q, truck_time)
        ms = compute_makespan(r, a, truck_time, drone_time)
        feasible = check_battery(a, drone_time, Q)
        candidates.append((ms, feasible, r, a))
    
    candidates.sort(key=lambda x: (0 if x[1] else 1, x[0]))
    _, _, truck_route, drone_assign = candidates[0]
    
    best_route = list(truck_route)
    best_assign = deepcopy(drone_assign)
    best_ms = compute_makespan(best_route, best_assign, truck_time, drone_time)
    best_feas = check_battery(best_assign, drone_time, Q)
    
    T = initial_temperature
    ops = ['swap', 'reverse', 'insert', 'add', 'remove', 'or_opt', 'worst_position', 'zone_based']
    n_ops = len(ops)
    weights = [1.0/n_ops] * n_ops
    scores = [0.0] * n_ops
    counts = [0] * n_ops
    
    no_improve = 0
    start = time.time()
    history = []
    
    truck_route = list(best_route)
    drone_assign = deepcopy(best_assign)
    current_ms = best_ms
    current_feas = best_feas
    
    for it in range(max_iterations):
        op_idx = random.choices(range(n_ops), weights=weights)[0]
        counts[op_idx] += 1
        
        new_route = neighbor_route(truck_route, ops[op_idx], instance['nodes'])
        
        try:
            nr, na = build_full_schedule(new_route, all_nodes, drone_time, Q, truck_time)
        except:
            continue
        
        new_ms = compute_makespan(nr, na, truck_time, drone_time)
        new_feas = check_battery(na, drone_time, Q)
        
        accept = False
        imp = False
        if new_ms < current_ms:
            if new_feas or not current_feas:
                accept = True
                imp = True
        else:
            delta = new_ms - current_ms
            prob = math.exp(-delta / max(T, 0.001))
            if random.random() < prob:
                accept = True
        
        if accept:
            truck_route, drone_assign = nr, na
            current_ms, current_feas = new_ms, new_feas
        
        if imp:
            scores[op_idx] += 1.0
            no_improve = 0
        else:
            no_improve += 1
        
        if current_feas and current_ms < best_ms:
            best_route = list(truck_route)
            best_assign = deepcopy(drone_assign)
            best_ms = current_ms
            best_feas = current_feas
        
        if (it + 1) % config.ADAPTIVE_WEIGHT_INTERVAL == 0:
            for k in range(n_ops):
                if counts[k] > 0:
                    weights[k] = max(config.MIN_OP_WEIGHT, scores[k] / counts[k])
            sw = sum(weights)
            weights = [w/sw for w in weights]
            if no_improve > config.RESTART_NO_IMPROVE:
                truck_route = list(best_route)
                drone_assign = deepcopy(best_assign)
                current_ms = best_ms
                current_feas = best_feas
                T = min(initial_temperature, T * config.RESTART_T_FACTOR)
                no_improve = 0
        
        # Adaptive cooling
        if no_improve > config.ADAPTIVE_COOLING_TRIGGER:
            beta = min(config.ADAPTIVE_COOLING_MAX_BETA,
                       cooling_rate + config.ADAPTIVE_COOLING_BOOST)
        else:
            beta = cooling_rate
        T *= beta
        
        history.append({
            'iteration': it,
            'current_ms': current_ms,
            'best_ms': best_ms,
            'temperature': T,
            'feasible': current_feas,
        })
        
        if verbose and it % 100 == 0:
            print(f"  iter {it}: ms={current_ms:.4f}, best={best_ms:.4f}, T={T:.4f}, feas={current_feas}, rlen={len(truck_route)}")
    
    elapsed = time.time() - start
    
    best_feas = check_battery(best_assign, drone_time, Q)
    
    ref_cost = None
    if dist_matrix:
        ref_cost = compute_ref_cost_from_solution(best_route, best_assign, dist_matrix)
    
    battery_violation = compute_battery_violation(best_route, best_assign, drone_time, Q)
    drone_speed = instance.get('drone_speed', 0.5)
    truck_speed = instance.get('truck_speed', 1.0)
    penalized = compute_penalized_objective(best_ms, battery_violation, drone_speed, truck_speed)
    max_dist = max_pairwise_distance(instance['nodes'])
    
    return {
        'truck_route': best_route,
        'drone_assignments': best_assign,
        'makespan': best_ms,
        'penalized_objective': penalized,
        'feasible': best_feas,
        'runtime': elapsed,
        'ref_cost': ref_cost,
        'Q': Q,
        'battery_violation': battery_violation,
        'battery_q_distance': max_dist,
        'drone_speed': drone_speed,
        'truck_speed': truck_speed,
        'history': history,
    }

def max_pairwise_distance(nodes):
    max_dist = 0.0
    n = len(nodes)
    for i in range(n):
        for j in range(n):
            if i != j:
                d = euclidean(nodes[i], nodes[j])
                if d > max_dist:
                    max_dist = d
    return max_dist

def solution_to_pi_s_pi_t(truck_route, drone_assign):
    pi_s = [truck_route[0]]
    pi_t = [0]
    for i in range(len(truck_route) - 1):
        a, b = truck_route[i], truck_route[i + 1]
        drone_nodes = drone_assign.get((a, b), [])
        for dn in drone_nodes:
            pi_s.append(dn)
            pi_t.append(1)
        pi_s.append(b)
        pi_t.append(0)
    return pi_s, pi_t

def pi_s_str(pi_s):
    return "->".join(str(n) for n in pi_s)

def pi_t_str(pi_t):
    return ",".join(str(t) for t in pi_t)

def format_truck_path(truck_route):
    return "->".join(str(n) for n in truck_route)

def format_drone_segments(truck_route, drone_assign):
    segments = []
    for i in range(len(truck_route) - 1):
        a, b = truck_route[i], truck_route[i + 1]
        drone_nodes = drone_assign.get((a, b), [])
        if drone_nodes:
            dn_str = ",".join(str(n) for n in drone_nodes)
            segments.append(f"{a}->[{dn_str}]->{b}")
    return " | ".join(segments) if segments else "None"

def compute_battery_violation(truck_route, drone_assign, drone_time, Q):
    total = 0.0
    for i in range(len(truck_route) - 1):
        a, b = truck_route[i], truck_route[i + 1]
        dur = drone_path_duration(drone_assign.get((a, b), []), a, b, drone_time)
        if dur > Q:
            total += dur - Q
    return total

def compute_penalized_objective(makespan, battery_violation, drone_speed, truck_speed):
    alpha = drone_speed / truck_speed if truck_speed > 0 else 1.0
    return makespan + alpha * battery_violation

def tsp_only_baseline(truck_route, truck_time):
    return route_time(truck_route, truck_time)
