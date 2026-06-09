import matplotlib.pyplot as plt
from pathlib import Path
import sys

try:
    import pandas as pd
except ImportError:
    pd = None
    print('Warning: pandas not installed. Install with: pip install pandas')


def plot_summary(csv_path, output_dir='results'):
    if pd is None:
        print("pandas is required for summary plots. Install with: pip install pandas")
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = Path(csv_path)
    if not csv_path.exists():
        print(f'File not found: {csv_path}')
        sys.exit(1)

    summary = pd.read_csv(csv_path)
    nodes = summary['nodes']

    plt.figure(figsize=(8, 5))
    plt.plot(nodes, summary['avg_baseline_makespan'], marker='o', label='Baseline')
    plt.plot(nodes, summary['avg_hybrid_makespan'], marker='o', label='Hybrid')
    plt.xlabel('Node Count')
    plt.ylabel('Makespan')
    plt.title('Hybrid vs Baseline Makespan')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / 'hybrid_vs_baseline_makespan.png', dpi=200)
    plt.close()
    print(f'Saved: {output_dir / "hybrid_vs_baseline_makespan.png"}')

    plt.figure(figsize=(8, 5))
    plt.plot(nodes, summary['avg_improvement_percent'], marker='o', color='green')
    plt.xlabel('Node Count')
    plt.ylabel('Improvement (%)')
    plt.title('Hybrid Improvement Percentage')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / 'hybrid_improvement_percent.png', dpi=200)
    plt.close()
    print(f'Saved: {output_dir / "hybrid_improvement_percent.png"}')

    plt.figure(figsize=(8, 5))
    plt.plot(nodes, summary['avg_baseline_runtime'], marker='o', label='Baseline')
    plt.plot(nodes, summary['avg_hybrid_runtime'], marker='o', label='Hybrid')
    plt.xlabel('Node Count')
    plt.ylabel('Runtime (seconds)')
    plt.title('Runtime Comparison')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / 'hybrid_vs_baseline_runtime.png', dpi=200)
    plt.close()
    print(f'Saved: {output_dir / "hybrid_vs_baseline_runtime.png"}')

    print('\nAll summary plots generated.')


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Generate summary plots from CSV')
    parser.add_argument('csv_path', help='Path to multi_run_summary.csv')
    parser.add_argument('--output', default='results', help='Output directory')
    args = parser.parse_args()
    plot_summary(args.csv_path, args.output)


if __name__ == '__main__':
    main()
