"""Rebuild public assets, replay all experiments, or run fresh CPU training."""
import argparse
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['assets','replay','train'], default='assets')
    parser.add_argument('--seeds', type=int, default=30)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--output', type=Path, default=ROOT/'reproduction_runs/all')
    args = parser.parse_args()
    def run(script, *options):
        subprocess.run([sys.executable, str(ROOT/script), *map(str,options)], check=True, cwd=ROOT)
    if args.mode == 'assets':
        run('tools/build_release.py')
        run('tools/build_figure.py')
        return
    jobs = [('run_primary_centered.py','centered'), ('run_primary_causal.py','causal'),
            ('run_plain_gru.py','plain_gru'), ('run_ewma_robustness.py','ewma')]
    for script, model in jobs:
        run('experiments/'+script, '--mode',args.mode,'--seeds',args.seeds,'--epochs',args.epochs,
            '--output',args.output/model)
    for script, model, base in [('run_expanding_preprocessing.py','expanding','causal'),
                                 ('run_endpoint_intervention.py','endpoint','centered')]:
        options = ['--weights-from',args.output/base] if args.mode == 'train' else []
        run('experiments/'+script, '--seeds',args.seeds,'--output',args.output/model,*options)
    run('experiments/run_shorter_filter_sensitivity.py','--mode',args.mode,'--seeds',args.seeds,
        '--epochs',args.epochs,'--output',args.output/'shorter_filter')
    run('experiments/run_baselines.py','--output',args.output/'baselines')
    print('Completed',args.mode,'in',args.output)


if __name__ == '__main__':
    main()
