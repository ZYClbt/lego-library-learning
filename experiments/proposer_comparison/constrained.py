"""A fresh greedy Gemma pass with the same prompt and an exact finite JSON grammar."""
import hashlib
import json
import os
import platform

import torch
import transformers
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration
from infer import MODEL
from language import HERE, RULES, prompt


class Menu:
    """Token-level JSON array automaton; allows zero to ten unique nominations."""
    def __init__(self, tokenizer, input_length, eos):
        self.start=input_length
        self.eos=eos
        def encode(s):
            return tuple(tokenizer.encode(s,add_special_tokens=False))
        self.open=encode('[')
        self.close=encode(']')
        self.comma=encode(',')
        self.entries={s:encode(json.dumps(s)) for s in RULES}
        assert len(set(self.entries.values()))==len(RULES)

    def __call__(self, batch_id, input_ids):
        remaining=tuple(input_ids[self.start:].tolist())
        used=set()
        phase='open'
        while True:
            if phase=='done':
                assert not remaining
                return [self.eos]
            if phase=='open':
                options={'open':self.open}
            elif phase=='after':
                options={'end':self.close}
                if len(used)<10:
                    options['comma']=self.comma
            else:
                options={s:seq for s,seq in self.entries.items() if s not in used}
                if phase=='first':
                    options['end']=self.close
            completed=[(k,seq) for k,seq in options.items() if remaining[:len(seq)]==seq]
            if not completed:
                allowed={seq[len(remaining)] for seq in options.values()
                         if len(seq)>len(remaining) and seq[:len(remaining)]==remaining}
                assert allowed
                return sorted(allowed)
            assert len(completed)==1
            key,seq=completed[0]
            remaining=remaining[len(seq):]
            if key=='open':
                phase='first'
            elif key=='comma':
                phase='next'
            elif key=='end':
                phase='done'
            else:
                used.add(key)
                phase='after'


def main():
    torch.manual_seed(966)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=Gemma3ForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,local_files_only=True,
                                                         attn_implementation='sdpa').to('cuda:0')
    model.eval()
    question=prompt()
    batch=tokenizer.apply_chat_template([{'role':'user','content':[{'type':'text','text':question}]}],
                                        add_generation_prompt=True,return_tensors='pt',return_dict=True).to('cuda:0')
    # (1, T) int64 - all prompt tokens framed by the same Gemma chat template as the unconstrained run.
    length=batch['input_ids'].shape[-1]
    with torch.inference_mode():
        result=model.generate(**batch,do_sample=False,max_new_tokens=768,use_cache=True,
                              prefix_allowed_tokens_fn=Menu(tokenizer,length,tokenizer.eos_token_id))
    raw=tokenizer.decode(result[0,length:],skip_special_tokens=True)
    chosen=json.loads(raw)
    assert len(chosen)<=10 and len(set(chosen))==len(chosen) and all(x in RULES for x in chosen)
    info=dict(model='google/gemma-3-12b-it',local_path=MODEL,torch=torch.__version__,transformers=transformers.__version__,
              python=platform.python_version(),gpu=torch.cuda.get_device_name(),dtype='bfloat16',attention='sdpa',
              seed=966,sampling=False,max_new_tokens=768,input_tokens=length,output_tokens=result.shape[1]-length,
              job=os.environ['SLURM_JOB_ID'],prompt_sha256=hashlib.sha256(question.encode()).hexdigest(),
              decoding='greedy, masked to valid unique JSON entries and optional termination',raw=raw,frozen=chosen)
    with open(os.path.join(HERE,'constrained.json'),'w') as out:
        json.dump(info,out,indent=2)
        out.write('\n')
    print(raw,flush=True)

if __name__=='__main__':
    main()
