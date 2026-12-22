"""Read-only selected index-score/selection evidence at Flash layer 24."""
import torch
from . import cohort_trace as trace


def active():
    return trace.stage is not None and trace.stage.startswith('trace-') and trace.current_layer==24 and trace.global_extend


def fingerprints(values):
    return [trace.digest(v) for v in values if v is not None]


def effective(scores,lens=None):
    if lens is None:return trace.digest(scores),int(scores.numel())
    if scores.ndim!=2 or lens.numel()!=scores.shape[0]:raise ValueError('Unexpected index score window shape')
    valid=torch.arange(scores.shape[1],device=scores.device)[None,:]<lens.reshape(-1,1)
    return trace.digest(torch.where(valid,scores,0)),int(valid.sum().item())


def record(method,before,outputs):
    trace.emit(dict(kind='index_topk',layer=24,method=method,inputs=before[0],effective_score_sha256=before[1],
                    valid_score_elements=before[2],
                    ordered=fingerprints(outputs),sorted=fingerprints([v.sort(dim=-1).values for v in outputs])))


def install(selector):
    sparse=selector.sparse;ragged=selector.ragged;raw=selector.raw;dense=selector.dense
    def sparse_trace(self,logits,valid_lens,outputs):
        enabled=active();before=(fingerprints([logits,valid_lens]+[blocks for blocks,_ in outputs]),*effective(logits,valid_lens)) if enabled else None
        result=sparse(self,logits,valid_lens,outputs)
        if enabled:record('sparse',before,[out for _,out in outputs])
        return result
    def ragged_trace(self,scores,lens,*,out,offsets=None):
        enabled=active();before=(fingerprints([scores,lens,offsets]),*effective(scores,lens)) if enabled else None
        result=ragged(self,scores,lens,out=out,offsets=offsets)
        if enabled:record('ragged',before,[out])
        return result
    def raw_trace(self,scores,lens,*,out,plan):
        enabled=active();before=(fingerprints([scores,lens,plan]),*effective(scores,lens)) if enabled else None
        result=raw(self,scores,lens,out=out,plan=plan)
        if enabled:record('raw',before,[out])
        return result
    def dense_trace(self,scores,k,*,sorted=False):
        enabled=active();before=(fingerprints([scores]),*effective(scores)) if enabled else None
        result=dense(self,scores,k,sorted=sorted)
        if enabled:record('dense',before,[result[1]])
        return result
    selector.sparse=sparse_trace;selector.ragged=ragged_trace;selector.raw=raw_trace;selector.dense=dense_trace
