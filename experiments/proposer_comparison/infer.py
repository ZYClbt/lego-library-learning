"""Offline, one-pass Gemma inference on the scheduler-allocated GPU."""
import hashlib
import json
import os
import platform
import re
import sys

import torch
import transformers
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration
from language import HERE, RULES, prompt

MODEL = '/mnt/ddn/shared/models/Gemma/gemma-3-12b-it'

def main():
    torch.manual_seed(966)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = Gemma3ForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={'':'cuda:0'},
                                                          local_files_only=True, attn_implementation='sdpa')
    model.eval()
    question = prompt()
    batch = tokenizer.apply_chat_template([{'role':'user','content':[{'type':'text','text':question}]}],
                                          add_generation_prompt=True, return_tensors='pt', return_dict=True).to('cuda:0')
    # (1, T) int64 - tokens encoding the entire fixed training prompt, with chat framing.
    length = batch['input_ids'].shape[-1]
    with torch.inference_mode():
        tokens = model.generate(**batch, do_sample=False, max_new_tokens=768, use_cache=True)
    raw = tokenizer.decode(tokens[0,length:], skip_special_tokens=True)
    blocks = re.findall(r'\[[^\[\]]*\]', raw)
    parsed = []
    for block in blocks:
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(obj,list):
            parsed = obj
            break
    valid = list(dict.fromkeys(v for v in parsed[:10] if isinstance(v,str) and v in RULES))
    info = dict(model='google/gemma-3-12b-it', local_path=MODEL, torch=torch.__version__, transformers=transformers.__version__,
                python=platform.python_version(), gpu=torch.cuda.get_device_name(), dtype='bfloat16', attention='sdpa',
                seed=966, sampling=False, max_new_tokens=768, input_tokens=length, output_tokens=tokens.shape[1]-length,
                job=os.environ['SLURM_JOB_ID'], prompt_sha256=hashlib.sha256(question.encode()).hexdigest(), raw=raw,
                parsed=parsed, frozen=valid)
    with open(os.path.join(HERE,'language_model.json'),'w') as f:
        json.dump(info,f,indent=2)
        f.write('\n')
    print(json.dumps(info), flush=True)

if __name__ == '__main__':
    main()
