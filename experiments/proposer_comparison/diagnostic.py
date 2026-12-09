"""Charge shared candidates alone and quantify each frozen list's additional choices."""
import json
import os

from score import (HERE, choose_calls, dataset, fit_dictionary, measure, offers_for, read_json,
                   root_calls, upper_definitions)


def main(model_file='language_model'):
    first=read_json(os.path.join(HERE,model_file+'.json'))['frozen']
    second=read_json(os.path.join(HERE,'program_search.json'))['frozen']
    names=sorted(set(first)&set(second))
    matched=read_json('experiments/compression_controls/matched.json')
    dictionary=fit_dictionary(dataset('train')[0].values())
    results={'shared_rules':names}
    for split in ('historical','fresh'):
        data,calls,rs,hs=dataset(split)
        base=rs,hs,upper_definitions()
        roots=root_calls(data,calls,base[2])
        plans={row:choose_calls(g,dictionary,*base,calls.get(row,()),roots[row]) for row,g in data.items()}
        raw={row:offers_for(g,names) for row,g in data.items()}
        results[split]=measure(names,data,plans,raw,dictionary,base,matched[split]['learned'])
    with open(os.path.join(HERE,'shared.json' if model_file=='language_model' else 'constrained_shared.json'),'w') as out:
        json.dump(results,out,indent=2)
        out.write('\n')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--model-file',choices=('language_model','constrained'),default='language_model')
    main(parser.parse_args().model_file)
