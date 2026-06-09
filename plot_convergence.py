import matplotlib.pyplot as plt
from pathlib import Path


def plot_convergence(history, output_path, title=None):
    if not history:
        print('No history to plot')
        return

    iterations = [h['iteration'] for h in history]
    current_costs = [h['current_ms'] for h in history]
    best_costs = [h['best_ms'] for h in history]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(iterations, current_costs, 'b-', alpha=0.4, label='Current makespan', linewidth=0.8)
    ax.plot(iterations, best_costs, 'r-', label='Best makespan', linewidth=2.0)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Makespan')
    ax.set_title(title or 'Convergence of Two-Stage Hybrid Heuristic')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f'Saved convergence plot: {output_path}')
