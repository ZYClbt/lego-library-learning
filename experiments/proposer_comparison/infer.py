"""Nominate rules independently from full graph panels using a local checkpoint."""
import argparse
import hashlib
import json
import os
import torch
import transformers
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration, Qwen3_5ForConditionalGeneration
from freeze import design, freeze, save
from menu import Menu

MODELS = {
    'qwen27': ('Qwen/Qwen3.6-27B','/mnt/ddn/shared/models/Qwen/Qwen3.6-27B',Qwen3_5ForConditionalGeneration),
    'gemma27': ('google/gemma-3-27b-it','.cache/models/gemma-3-27b-it',Gemma3ForConditionalGeneration)
}


def main(label):
    name, directory, model_class = MODELS[label]
    directory = os.environ.get('LEGO_MODEL_PATH',directory)
    manifest, digest = design()
    cache = '.cache/lego/benchmark/panels'
    fingerprint = {}
    for filename in ('config.json','model.safetensors.index.json','tokenizer.json',
                     'tokenizer_config.json','generation_config.json','chat_template.jinja','chat_template.json'):
        path = os.path.join(directory,filename)
        if os.path.isfile(path):
            with open(path,'rb') as src:
                fingerprint[filename]=hashlib.sha256(src.read()).hexdigest()
    settings = dict(model=name,local_path=directory,files_sha256=fingerprint,torch=str(torch.__version__),
                    transformers=transformers.__version__,attention='sdpa',dtype='bfloat16',sampling=False,
                    thinking=False if label=='qwen27' else None,max_new_tokens=256,seed=966,
                    gpu=torch.cuda.get_device_name(),decoding='grammar-constrained greedy, 0 to 10 unique rules')
    generation_options = {}
    if label == "gemma27":
        generation_options["prefill_chunk_size"] = 2048
        settings.update(generation_options)
    key = hashlib.sha256(json.dumps([digest,settings],sort_keys=True).encode()).hexdigest()[:16]
    torch.manual_seed(966)
    tokenizer = AutoTokenizer.from_pretrained(directory,local_files_only=True)
    model = model_class.from_pretrained(directory,dtype=torch.bfloat16,local_files_only=True,
                                        attn_implementation='sdpa').to('cuda:0').eval()
    results = []
    for panel in manifest['panels']:
        path = os.path.join(cache,f"{label}-{key}-{panel['key']}.json")
        if os.path.exists(path):
            results.append(json.load(open(path)))
            continue
        with open(os.path.join(cache,panel['key']+'.txt')) as src:
            question=src.read()
        assert hashlib.sha256(question.encode()).hexdigest()==panel['sha256']
        message=[dict(role='user',content=[dict(type='text',text=question)])]
        batch=tokenizer.apply_chat_template(message,add_generation_prompt=True,return_tensors='pt',
                                            return_dict=True,enable_thinking=False).to('cuda:0')
        # (1, T) int64 - full, untruncated chat tokens for eight ordered training designs.
        length=batch['input_ids'].shape[-1]
        print(label,panel['key'],length,flush=True)
        with torch.inference_mode():
            generated=model.generate(**batch,do_sample=False,max_new_tokens=256,use_cache=True,
                                     eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.eos_token_id,
                                     prefix_allowed_tokens_fn=Menu(tokenizer,length,tokenizer.eos_token_id),
                                     **generation_options)
        raw=tokenizer.decode(generated[0,length:],skip_special_tokens=True)
        item=dict(**panel,rules=json.loads(raw),raw=raw,input_tokens=length,output_tokens=generated.shape[-1]-length,
                  job=os.environ['SLURM_JOB_ID'])
        save(path,item)
        results.append(item)
    freeze(label,results,settings)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=MODELS)
    main(parser.parse_args().model)
