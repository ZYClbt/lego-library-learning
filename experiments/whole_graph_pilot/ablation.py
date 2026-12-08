"""Re-score the two frozen rule families separately, with a complete decoder in each stream."""
import json
import os

from evaluate import HERE, dataset, evaluate, fit_dictionary, program_blob, read_json


if __name__ == '__main__':
    train = dataset('train')[0]
    dictionary = fit_dictionary(train.values())
    proposals = read_json(os.path.join(HERE, 'proposals.json'))
    result = {}
    for operation in ('port_run', 'copy_path'):
        subset = [p for p in proposals if p['operation'] == operation]
        program = program_blob(subset)
        result[operation] = {}
        for split in ('historical', 'fresh'):
            metrics = evaluate(split, dictionary, subset, program, list(train)[:3])
            metrics.pop('rows')
            result[operation][split] = metrics
            print(operation, split, metrics['net_bits'], flush=True)
    with open(os.path.join(HERE, 'ablation.json'), 'w') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
