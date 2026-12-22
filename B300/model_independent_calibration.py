"""Freeze single-domain calibration requests disjoint from the current test streams."""
import argparse
import json
from pathlib import Path
import random

from transformers import AutoTokenizer

import client
import run
import workload

COUNT=512


def input_hashes(paths):
    hashes=set()
    for path in paths:
        for row in map(json.loads,path.open()):
            hashes.add(row['input_sha256'])
    return hashes


def prepare(root,mid,domain):
    private=(root/'private').resolve(); folder=private/f'{mid}-independent-calibration-01';folder.mkdir(exist_ok=True)
    output=folder/f'{domain}-512-1024-1.jsonl'; metadata=output.with_suffix('.metadata.json')
    tests=[private/f'{mid}-fixed-formal-input-01/{d}-4096-1024-1.jsonl' for d in ('prover','book')]
    tests.append(private/f'{mid}-dual-input-01/prover_book-2048-1024-1.jsonl')
    excluded=input_hashes(tests)
    if output.exists():
        _,config=client.prepare(output); actual=input_hashes([output]);info=run.read(metadata)
        if actual&excluded or config['workload_sha256']!=info['calibration_workload_sha256'] or len(actual)!=COUNT:
            raise ValueError('Existing calibration is not disjoint or changed')
        info.update(test_unique_requests=len(excluded),overlap_requests=len(actual&excluded),
                    disjoint_from_test=True,test_stream_sha256=[run.sha(p) for p in tests])
        run.write(metadata,info)
        return info
    tokenizer=AutoTokenizer.from_pretrained(str((root/'models'/mid).resolve()),local_files_only=True,trust_remote_code=False)
    source=workload.ROOT/workload.SOURCES[domain]
    end='\n\n'+workload.INSTRUCTIONS[domain]+'<|im_end|>\n<|im_start|>assistant\n'
    user='<|im_start|>user\n';bodies=[];prefix=None
    for row in map(json.loads,source.open()):
        system,sep,body=row['prompt'].partition(user)
        if not sep or not body.endswith(end):raise ValueError('Unexpected corpus source template')
        if prefix is None:prefix=system+user
        if system+user!=prefix:raise ValueError('Mixed corpus source templates')
        bodies.append(body[:-len(end)])
    prefix,end=workload.chat_frame(tokenizer,domain,prefix,end)
    def encode(text):return tokenizer.encode(text,add_special_tokens=False)
    head,tail,join=encode(prefix),encode(end),encode('\n\n');budget=1024-len(head)-len(tail)
    if budget<1:raise ValueError('Insufficient body budget')
    indices=list(range(len(bodies)));random.Random(6401).shuffle(indices)
    cache={};accepted=[];unique=set();used_rows=set();cursor=0
    while len(accepted)<COUNT and cursor<4*len(indices):
        first=indices[cursor%len(indices)]; selected=[];body=[]
        while len(body)<budget:
            row=indices[cursor%len(indices)];cursor+=1;selected.append(row)
            if row not in cache:cache[row]=encode(bodies[row])
            tokens=cache[row]
            if domain=='book' and len(tokens)>budget:
                # Original streams use leading tokens; take a different real text window.
                tokens=tokens[-budget:]
            if body:body.extend(join)
            body.extend(tokens)
        ids=head+body[:budget]+tail;fingerprint=workload.digest(ids)
        if fingerprint in excluded or fingerprint in unique:continue
        unique.add(fingerprint);used_rows.update(selected)
        accepted.append(dict(index=len(accepted),phase=0,domain=domain,scenario=domain,count=COUNT,
                             input_len=1024,output_len=1,recipe=workload.RECIPE,source_start=first,
                             source_rows=len(selected),source_cycle=cursor//len(indices),input_sha256=fingerprint,input_ids=ids))
    if len(accepted)!=COUNT or unique&excluded:raise ValueError('Insufficient actual disjoint calibration inputs')
    with output.open('x') as fp:
        for row in accepted:fp.write(workload.encode(row).decode()+'\n')
    _,config=client.prepare(output)
    info=dict(model=mid,domain=domain,requests=COUNT,unique_requests=len(unique),test_unique_requests=len(excluded),
              overlap_requests=len(unique&excluded),disjoint_from_test=True,source_sha256=run.sha(source),
              reused_source_corpus=True,source_rows_used=len(used_rows),seed=6401,
              calibration_workload_sha256=config['workload_sha256'],test_stream_sha256=[run.sha(p) for p in tests],
              method='deterministic alternate real-body packing; Book uses a later text window')
    run.write(metadata,info);return info


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--model',choices=('v3','glm53','v41flash'),required=True);a=parser.parse_args()
    for domain in ('prover','book'):print(json.dumps(prepare(a.root,a.model,domain)),flush=True)
