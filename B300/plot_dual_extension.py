"""Plot complete dual-domain groups with throughput and mean TTFT as primary metrics."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_prover_book import METHODS, LABELS, COLORS

METRICS = (('requests_per_s','Throughput (requests/s)',1),
           ('mean_ttft_ms','Mean TTFT (s)',1000),
           ('p90_ttft_ms','P90 TTFT (s)',1000))


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def format_axes(axes):
    for ax in np.asarray(axes).flat:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.22)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9)


def save(fig,out):
    for suffix in ('.pdf','.png'):
        fig.savefig(out.with_suffix(suffix),dpi=180,bbox_inches='tight')
    plt.close(fig)


def strong(results,out):
    root=results/'q235-strong-controls-128-01'
    rows={(r['control'],r['domain']):r for r in read(root/'summary.csv')}
    pairs=read(root/'pairs.csv')
    if len(pairs)!=9 or any(r['matching_outputs']!=r['requests'] for r in pairs):
        raise ValueError('Complete three-method strong pair required')
    fig,axes=plt.subplots(1,3,figsize=(11,4.2))
    fig.subplots_adjust(top=.76,bottom=.17,wspace=.30)
    domains=('full','prover','book');x=np.arange(len(domains))
    methods=('round','static0','eplb0')
    labels=('AERO (round)','Static +0','Dynamic +0')
    for ax,(metric,title,scale) in zip(axes,METRICS):
        for i,(method,label,color) in enumerate(zip(methods,labels,COLORS[1:])):
            vals=[float(rows[method,d][metric])/scale for d in domains]
            ax.bar(x+(i-1)*.25,vals,.23,label=label,color=color)
        ax.set_title(title,loc='left',fontweight='bold',fontsize=10)
        ax.set_xticks(x,['Full','Prover','Book'])
    format_axes(axes)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles,names,frameon=False,fontsize=9,loc='upper center',bbox_to_anchor=(.5,.88),ncol=3)
    fig.suptitle('Qwen3-235B-A22B-FP8 · same-runtime C128 zero-replica comparison',fontweight='bold',y=.96)
    fig.supxlabel('8,192 requests, 1,024 / 1 tokens. One measured arm per method; original full stream retained.',fontsize=9,y=.035)
    save(fig,out)


def scaling(results,out):
    concurrency=read(results/'q235-prover-book-concurrency-01/summary.csv')
    by_c={(int(r['concurrency']),r['method']):r for r in concurrency}
    lengths=(1024,2048,4096);counts=(64,128,256,512)
    by_len={(1024,m):by_c[128,m] for m in METHODS}
    for length in lengths[1:]:
        group=results/f'q235-prover-book-long-{length}'
        pairs=read(group/'pairs.csv')
        if len(pairs)!=6 or any(int(r['matching_requests'])!=8192 for r in pairs):
            raise ValueError(f'Incomplete {length}-token paired group')
        for method in METHODS:
            by_len[length,method]=next(r for r in read(results/f'{group.name}-{method}/segments.csv') if r['domain']=='full')
    fig,axes=plt.subplots(2,3,figsize=(11,6.2))
    fig.subplots_adjust(top=.84,bottom=.12,hspace=.45,wspace=.3)
    for i,(points,rows,label) in enumerate(((counts,by_c,'Concurrency · 1,024 input tokens'),
                                           (lengths,by_len,'Input length · C128'))):
        for ax,(metric,title,scale) in zip(axes[i],METRICS):
            for method,name,color in zip(METHODS,LABELS,COLORS):
                ax.plot(points,[float(rows[x,method][metric])/scale for x in points],
                        marker='o',markersize=4,color=color,label=name)
            ax.set_xscale('log',base=2);ax.set_xticks(points,[str(x) for x in points])
            ax.set_title(title,loc='left',fontweight='bold',fontsize=10)
            ax.set_xlabel(label,fontsize=9)
    format_axes(axes)
    handles, names = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,names,frameon=False,fontsize=9,loc='upper center',bbox_to_anchor=(.5,.94),ncol=4)
    fig.suptitle('Qwen3-235B-A22B-FP8 · dual-domain serving experiments',fontweight='bold',y=.98)
    fig.supxlabel('Full 8,192 requests. Frozen streams and measured revisions may differ across settings; comparisons are matched within each setting.',fontsize=9,y=.025)
    save(fig,out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path('B300/results'))
    parser.add_argument('--kind',choices=('strong','scaling'),required=True)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    (strong if args.kind=='strong' else scaling)(args.results,args.out)
