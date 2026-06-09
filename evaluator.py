import os
import re
from tdtl_solver import compute_makespan, check_battery, drone_path_duration

def parse_dp_solution(filepath):
    with open(filepath) as f:
        content = f.read()
    m = re.search(r'Total cost\s*:\s*([\d.]+)', content)
    if m:
        return float(m.group(1))
    return None

def parse_operations(filepath):
    with open(filepath) as f:
        content = f.read()
    
    ops = []
    lines = content.strip().split('\n')
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 4 and parts[0].isdigit():
            start = int(parts[0])
            end = int(parts[1])
            fly = int(parts[2])
            internal = int(parts[3])
            locations = []
            if internal > 0 and len(parts) > 4:
                for p in parts[4:4+internal]:
                    try:
                        locations.append(int(p))
                    except:
                        pass
            cost_match = re.search(r'Operation cost\s*:\s*([\d.]+)', line)
            cost = float(cost_match.group(1)) if cost_match else None
            ops.append({
                'start': start, 'end': end, 'fly': fly,
                'internal': internal, 'locations': locations, 'cost': cost
            })
    return ops

def reconstruct_solution(ops, n_nodes):
    truck_route = []
    drone_assign = {}
    all_drone_visited = set()
    
    ops = [op for op in ops if not (op['start'] == 0 and op['end'] == 0 and op['fly'] == -1 and op['cost'] == 0.0)]
    
    for op in ops:
        s, e, fly = op['start'], op['end'], op['fly']
        truck_route.append(s)
        
        cust_nodes = list(op['locations'])
        if fly > 0 and fly not in cust_nodes:
            cust_nodes.append(fly)
        
        for cn in cust_nodes:
            if cn not in all_drone_visited:
                all_drone_visited.add(cn)
                key = (s, e)
                drone_assign.setdefault(key, []).append(cn)
    
    if ops:
        truck_route.append(ops[-1]['end'])
    
    if truck_route and truck_route[0] != 0:
        truck_route.insert(0, 0)
    if not truck_route:
        truck_route = [0, 0]
    
    return truck_route, drone_assign

def compute_ref_makespan(ops, truck_time, drone_time, Q):
    try:
        n = len(truck_time)
        route, assign = reconstruct_solution(ops, n)
        ms = compute_makespan(route, assign, truck_time, drone_time)
        feas = check_battery(assign, drone_time, Q)
        return ms, feas, route, assign
    except Exception as e:
        return None, False, None, None

def get_reference_makespans(solutions_dir, instance, truck_time, drone_time, Q):
    result = {}
    for f in os.listdir(solutions_dir):
        if not f.endswith('-DP.txt'):
            continue
        path = os.path.join(solutions_dir, f)
        ops = parse_operations(path)
        ms, feas, route, assign = compute_ref_makespan(ops, truck_time, drone_time, Q)
        base = f.replace('-DP.txt', '')
        result[base] = {'makespan': ms, 'feasible': feas, 'route': route, 'assign': assign}
    return result
