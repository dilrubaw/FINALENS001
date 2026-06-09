import math
import os

def parse_instance(filepath):
    nodes = []
    with open(filepath) as f:
        lines = f.readlines()
    
    truck_speed = float(lines[1].strip())
    drone_speed = 1.0 / float(lines[3].strip())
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
        'filepath': filepath
    }

def euclidean(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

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

def compute_ref_cost_from_solution(truck_route, drone_assign, dist_matrix):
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

def get_instance_id(filepath):
    basename = os.path.basename(filepath).replace('.txt', '')
    return basename

def list_instances(data_dir):
    files = []
    for f in sorted(os.listdir(data_dir)):
        if f.endswith('.txt') and os.path.isfile(os.path.join(data_dir, f)):
            files.append(os.path.join(data_dir, f))
    return files
