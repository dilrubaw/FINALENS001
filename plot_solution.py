import math
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path


def build_drone_paths(truck_route, drone_assign):
    paths = []
    for i in range(len(truck_route) - 1):
        a, b = truck_route[i], truck_route[i + 1]
        custs = drone_assign.get((a, b), [])
        if custs:
            paths.append([a] + custs + [b])
    return paths


def plot_solution(instance, truck_route, drone_assign, result, output_path, title=None):
    nodes_coords = instance['nodes']
    drone_paths = build_drone_paths(truck_route, drone_assign)
    sync_set = set(truck_route)

    fig, ax = plt.subplots(figsize=(10, 7))

    for i, path in enumerate(drone_paths):
        xs = [nodes_coords[n][0] for n in path]
        ys = [nodes_coords[n][1] for n in path]
        ax.plot(xs, ys, 'r--', linewidth=1.5, alpha=0.65,
                label='Drone' if i == 0 else '_nolegend_', zorder=1)

    truck_xs = [nodes_coords[n][0] for n in truck_route]
    truck_ys = [nodes_coords[n][1] for n in truck_route]
    ax.plot(truck_xs, truck_ys, 'b-', linewidth=3.5, alpha=0.9,
            label='Truck', zorder=4)

    for node_id, (x, y) in enumerate(nodes_coords):
        if node_id == 0:
            color, size, marker = 'green', 120, 's'
        elif node_id in sync_set:
            color, size, marker = 'blue', 60, 'D'
        else:
            color, size, marker = 'black', 35, 'o'
        ax.scatter(x, y, color=color, s=size, marker=marker, zorder=6)
        ax.text(x + 0.8, y + 0.8, str(node_id), fontsize=7, color='black', zorder=7)

    feas_str = 'Feasible' if result.get('feasible', False) else 'Infeasible'
    label = title or 'Two-Stage Hybrid Heuristic'
    ax.set_title(
        f'{label}\nMakespan: {result["makespan"]:.2f}  [{feas_str}]',
        fontsize=10
    )
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.grid(True, alpha=0.3)

    depot_patch = mpatches.Patch(color='green', label='Depot (sync)')
    sync_patch = mpatches.Patch(color='blue', label='Truck sync stop')
    drone_node_patch = mpatches.Patch(color='black', label='Drone-only node')
    truck_line = mpatches.Patch(color='blue', alpha=0.9, label='Truck path')
    drone_line = mpatches.Patch(color='red', alpha=0.65, label='Drone path')
    ax.legend(handles=[depot_patch, sync_patch, drone_node_patch,
                       truck_line, drone_line],
              fontsize=7, loc='best')

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f'Saved solution plot: {output_path}')
