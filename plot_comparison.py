from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from plot_solution import build_drone_paths


def _draw_on_ax(ax, instance, truck_route, drone_assign, result, title):
    nodes_coords = instance['nodes']
    drone_paths = build_drone_paths(truck_route, drone_assign)
    sync_set = set(truck_route)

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
    ax.set_title(
        f'{title}\nMakespan: {result["makespan"]:.2f}  [{feas_str}]',
        fontsize=10
    )
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.grid(True, alpha=0.3)

    depot_patch = mpatches.Patch(color='green', label='Depot')
    sync_patch = mpatches.Patch(color='blue', label='Truck sync')
    drone_node_patch = mpatches.Patch(color='black', label='Drone-only')
    truck_line = mpatches.Patch(color='blue', alpha=0.9, label='Truck')
    drone_line = mpatches.Patch(color='red', alpha=0.65, label='Drone')
    ax.legend(handles=[depot_patch, sync_patch, drone_node_patch,
                       truck_line, drone_line],
              fontsize=7, loc='best')


def plot_comparison(instance, base_route, base_assign, base_result,
                    hybrid_route, hybrid_assign, hybrid_result, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    _draw_on_ax(axes[0], instance, base_route, base_assign, base_result,
                'Baseline IG-SA')
    _draw_on_ax(axes[1], instance, hybrid_route, hybrid_assign, hybrid_result,
                'Hybrid Two-Stage')

    improvement = 0.0
    if base_result['makespan'] > 0:
        improvement = ((base_result['makespan'] - hybrid_result['makespan'])
                       / base_result['makespan'] * 100)

    fig.suptitle(
        f'Truck-Drone Team Logistics  |  '
        f'Improvement: {improvement:+.2f}%',
        fontsize=13, fontweight='bold'
    )

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f'Saved comparison plot: {output_path}')
    print(f'  Baseline makespan: {base_result["makespan"]:.4f}')
    print(f'  Hybrid   makespan: {hybrid_result["makespan"]:.4f}')
    print(f'  Improvement       : {improvement:+.2f}%')
