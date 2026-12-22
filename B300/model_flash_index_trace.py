"""Read-only selected index-score/selection evidence at Flash layer 24."""
from . import cohort_trace as trace


def active():
    return trace.stage is not None and trace.stage.startswith('trace-') and trace.current_layer==24 and trace.global_extend


def fingerprints(values):
    return [trace.digest(v) for v in values if v is not None]


def record(method,before,outputs):
    trace.emit(dict(kind='index_topk',layer=24,method=method,inputs=before,
                    ordered=fingerprints(outputs),sorted=fingerprints([v.sort(dim=-1).values for v in outputs])))


def install(selector):
    sparse=selector.sparse;ragged=selector.ragged;raw=selector.raw;dense=selector.dense
    def sparse_trace(self,logits,valid_lens,outputs):
        enabled=active();before=fingerprints([logits,valid_lens]+[blocks for blocks,_ in outputs]) if enabled else None
        result=sparse(self,logits,valid_lens,outputs)
        if enabled:record('sparse',before,[out for _,out in outputs])
        return result
    def ragged_trace(self,scores,lens,*,out,offsets=None):
        enabled=active();before=fingerprints([scores,lens,offsets]) if enabled else None
        result=ragged(self,scores,lens,out=out,offsets=offsets)
        if enabled:record('ragged',before,[out])
        return result
    def raw_trace(self,scores,lens,*,out,plan):
        enabled=active();before=fingerprints([scores,lens,plan]) if enabled else None
        result=raw(self,scores,lens,out=out,plan=plan)
        if enabled:record('raw',before,[out])
        return result
    def dense_trace(self,scores,k,*,sorted=False):
        enabled=active();before=fingerprints([scores]) if enabled else None
        result=dense(self,scores,k,sorted=sorted)
        if enabled:record('dense',before,[result[1]])
        return result
    selector.sparse=sparse_trace;selector.ragged=ragged_trace;selector.raw=raw_trace;selector.dense=dense_trace
