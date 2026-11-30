"""CLI wrapper for Member A's original model. Avoid its incorrect run_all argument order."""
from bilstm_crf import NERExperiment, get_baseparser

def main():
    args = get_baseparser()
    experiment = NERExperiment(args)
    experiment.load_data()
    if args.mode in ('cv', 'all'):
        experiment.run_cv()
    if args.mode in ('ablation', 'all'):
        experiment.run_ablation()
    if args.mode in ('final', 'all'):
        experiment.run_final_test(learning_rate=0.0005, hidden_dim=200)

if __name__ == '__main__':
    main()
