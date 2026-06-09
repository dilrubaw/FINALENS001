import argparse
from pathlib import Path
from parser import parse_instance, compute_matrices
from tdtl_solver import solve_tdtl
from plot_solution import plot_solution
from plot_convergence import plot_convergence
from plot_comparison import plot_comparison


def solve_and_plot(instance_path, output_dir='results', time_limit=30):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    instance = parse_instance(instance_path)
    dist_matrix, truck_time, drone_time = compute_matrices(instance)
    n = instance['n_nodes']
    basename = Path(instance_path).stem

    print(f'Solving {basename} (n={n})...')
    result = solve_tdtl(
        instance, truck_time, drone_time, dist_matrix=dist_matrix,
        random_seed=42, max_iterations=300,
        initial_temperature=10.0, cooling_rate=0.995,
        verbose=True,
    )

    print(f'  Makespan: {result["makespan"]:.4f}')
    print(f'  Feasible: {result["feasible"]}')
    print(f'  Runtime: {result["runtime"]:.4f}s')

    history = result.get('history', [])

    sol_path = output_dir / f'{basename}_solution.png'
    plot_solution(instance, result['truck_route'], result['drone_assignments'],
                  result, sol_path, title=f'Two-Stage Hybrid  |  {basename}')

    if history:
        conv_path = output_dir / f'{basename}_convergence.png'
        plot_convergence(history, conv_path,
                         title=f'Convergence  |  {basename}')

    print(f'\nOutputs saved to {output_dir}/')
    return result


def main():
    parser = argparse.ArgumentParser(
        description='TDTL Two-Stage Hybrid Heuristic Visualization'
    )
    parser.add_argument('--instance', required=True,
                        help='Path to instance .txt file')
    parser.add_argument('--output', default='results',
                        help='Output directory for PNG files')
    args = parser.parse_args()

    solve_and_plot(args.instance, args.output)


if __name__ == '__main__':
    main()
