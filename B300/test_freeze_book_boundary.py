"""Eight real CPU/Gloo ranks exercise the isolated boundary interlock."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from src import controller
from src.padding_work import PaddingWorkAccumulator
from src.paper_scheduler import PaperScheduler


class Gather:
    cached = None
    def gather(self, value):
        agreed = [None]*dist.get_world_size()
        dist.all_gather_object(agreed,value)
        return agreed


def worker(rank, folder):
    torch.set_num_threads(1)
    root=Path(folder)
    dist.init_process_group('gloo',init_method='file://'+str(root/'rendezvous'),rank=rank,world_size=8)
    layout=torch.arange(128).repeat(94,1)
    digest=hashlib.sha256(layout.numpy().tobytes()).hexdigest()
    marker=root/'marker'
    if rank==0:
        marker.touch()
    dist.barrier()
    def make(mode, bad_map=False, pending=False, bad_weight=False):
        c=object.__new__(controller.PBOEPLBController)
        c._diag_mode=mode; c._diag_book_started=False; c._diag_boundary_file=str(marker); c._diag_layout_sha=digest
        c._diag_weight_file=str(root/'weights.json'); c._diag_routes_file=str(root/'routes.jsonl')
        c.dp_size=c.ep_size=8; c.cfg=SimpleNamespace(regular_window=16,recovery_window=8)
        c.num_layers=94; c.num_local=16; c._rank=rank; c._qwen_checked=True; c._forward_started=False
        c.total_swaps=0; c._aero=PaperScheduler(8); c._aero.state='QUIET' if mode=='freeze' else 'RECOVER'
        c._forward_id=163 if mode=='freeze' else 179; c._steps_since_last_check=7; c._sample_interval=4
        c._unflushed_samples=True; c.load=torch.zeros((94,128),dtype=torch.long); c._padded_load=torch.zeros_like(c.load)
        c._padding_work=PaddingWorkAccumulator(c.load,128,replicated_routes=False,track_metadata=True)
        c._padding_work.current.fill_(1); c._padding_work.finish_forward(); c.window_count=12
        c._meta=SimpleNamespace(physical_to_logical_map_cpu=layout)
        c._fetch_metadata=lambda:SimpleNamespace(physical_to_logical_map=layout.flip(1) if bad_map else layout)
        c.async_executor=SimpleNamespace(busy=pending,pending=object() if pending else None,ipc=Gather(),
            _get_routed_weights=lambda:{0:[torch.tensor([rank+int(bad_weight)])]})
        c.model_runner=SimpleNamespace(model=None)
        return c
    batch=SimpleNamespace(is_extend_in_batch=True)
    with patch.object(torch.cuda,'synchronize'), patch.object(controller,'_validate_fp8_weight_views'):
        a=make('freeze'); a._diagnostic_book_boundary(batch)
        b=make('adapt'); b._diagnostic_book_boundary(batch)
        assert a._diag_book_started and b._diag_book_started
        assert a._forward_id==b._forward_id==0
        assert a._steps_since_last_check==b._steps_since_last_check==0
        for c in (make('adapt',bad_map=(rank==2)),make('adapt',pending=(rank==1)),make('adapt',bad_weight=(rank==3))):
            try:
                c._diagnostic_book_boundary(batch)
            except RuntimeError:
                assert not c._diag_book_started
            else:
                raise AssertionError('accepted unequal boundary')
    dist.destroy_process_group()


class BoundaryTest(unittest.TestCase):
    def test_real_gloo_consensus(self):
        with tempfile.TemporaryDirectory() as folder:
            mp.start_processes(worker,args=(folder,),nprocs=8,start_method='fork',join=True)
            self.assertEqual(len(json.loads((Path(folder)/'weights.json').read_text())),8)


if __name__=='__main__':
    unittest.main()
