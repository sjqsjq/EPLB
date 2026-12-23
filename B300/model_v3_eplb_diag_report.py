"""Compare actual native EPLB messages on both sides of each rank pair."""
import argparse, collections, json
from pathlib import Path
import run
from model_formal_arm_report import write_csv


def report(folder,out):
    by_layer=collections.defaultdict(dict);progress=collections.defaultdict(set);last_rank=[]
    for rank in range(8):
        path=folder/'diagnostic'/f'rank-{rank}.jsonl'
        if not path.is_file():continue
        last=None
        for line in path.open():
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            if r['rank']!=rank:raise ValueError('Recorded rank differs')
            last=r
            layer=r['layer'];progress[(layer,r['phase'])].add(rank)
            if r['phase']=='before_batch':by_layer[layer][rank]=r['ops']
        if last:last_rank.append(dict(rank=rank,physical_layer=last['layer'],last_host_event=last['phase'],actual_time_ns=last['time_ns']))
    layers=[];pairs=[];mismatch=[]
    for layer in sorted(by_layer):
        sends=collections.defaultdict(list);receives=collections.defaultdict(list)
        for rank,ops in by_layer[layer].items():
            for op in ops:
                peer=op['peer'];key=(rank,peer) if op['op']=='isend' else (peer,rank)
                (sends if op['op']=='isend' else receives)[key].append(op)
        for src,dst in sorted(set(sends)|set(receives)):
            a=sends[src,dst];b=receives[src,dst];both=src in by_layer[layer] and dst in by_layer[layer];same=(len(a)==len(b) and all((x['shape'],x['dtype'])==(y['shape'],y['dtype']) for x,y in zip(a,b))) if both else None
            pairs.append(dict(physical_layer=layer,source_rank=src,destination_rank=dst,send_messages=len(a),receive_messages=len(b),both_rank_records_present=both,shape_dtype_match=same,
                send_noncontiguous=sum(not x['contiguous'] for x in a),receive_noncontiguous=sum(not x['contiguous'] for x in b),stride_mismatch=sum(x['stride']!=y['stride'] for x,y in zip(a,b))))
            if same is False:
                for i,(x,y) in enumerate(zip(a,b)):
                    if (x['shape'],x['dtype'])!=(y['shape'],y['dtype']):mismatch.append(dict(layer=layer,source_rank=src,destination_rank=dst,index=i,send_shape=x['shape'],recv_shape=y['shape'],send_dtype=x['dtype'],recv_dtype=y['dtype']))
        q=[r for r in pairs if r['physical_layer']==layer]
        layers.append(dict(physical_layer=layer,before_ranks=len(progress[layer,'before_batch']),batch_return_ranks=len(progress[layer,'batch_return']),all_wait_return_ranks=len(progress[layer,'all_wait_return']),
            pairs=len(q),shape_dtype_mismatched_pairs=sum(x['shape_dtype_match'] is False for x in q),incomplete_rank_pairs=sum(x['shape_dtype_match'] is None for x in q),send_noncontiguous=sum(x['send_noncontiguous'] for x in q),receive_noncontiguous=sum(x['receive_noncontiguous'] for x in q)))
    out.mkdir(exist_ok=False,parents=True);write_csv(out/'layers.csv',layers);write_csv(out/'rank-pairs.csv',pairs);write_csv(out/'shape-mismatches.csv',mismatch);write_csv(out/'last-rank-events.csv',last_rank)
    stalled=[r for r in layers if r['before_ranks']!=8 or r['all_wait_return_ranks']!=8];run.write(out/'gate.json',dict(observed_layers=len(layers),actual_stalled_layers=stalled,actual_shape_dtype_mismatched_pairs=sum(x['shape_dtype_match'] is False for x in pairs),actual_incomplete_rank_pairs=sum(x['shape_dtype_match'] is None for x in pairs),actual_noncontiguous_messages=sum(x['send_noncontiguous']+x['receive_noncontiguous'] for x in pairs)))
    (out/'provenance.md').write_text('Actual diagnostic native Dynamic EPLB long-stream attempt, original transport retained. First-rebalance per-rank ordered P2P send and receive shape/dtype/stride/contiguous records are compared by directed rank pair. Before-batch, batch-return and all-wait-return events distinguish a stalled submission/wait from later map publication. Missing records remain missing; matching message metadata alone cannot establish the root cause. The return of req.wait is a host event and does not by itself establish GPU completion; incomplete peer records do not count as mismatched messages.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('out',type=Path);a=p.parse_args();report(a.folder,a.out)
