"""CPU tests for the early non-generation control-plane interlock."""
import asyncio
import json
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from aiohttp import web
from patch_early_book_gate import CONTROL


def worker(rank, directory):
    torch.set_num_threads(1)
    root=Path(directory)
    dist.init_process_group('gloo',init_method='file://'+str(root/'rendezvous'),rank=rank,world_size=8)
    def gather(value):
        out=[None]*8;dist.all_gather_object(out,value);return out
    class Controller:
        _diag_early_gate=True
        _diag_boundary_file=str(root/'marker')
        _diag_book_started=False
        _rank=rank
        ep_size=8
        async_executor=SimpleNamespace(ipc=SimpleNamespace(gather=gather))
        def _diagnostic_book_boundary(self,batch):
            assert batch is None
            assert all(gather(True))
            self._diag_book_started=True
    ns=dict(os=os,get_global_server_args=lambda:SimpleNamespace())
    exec('def rpc(self):\n'+CONTROL+'        return ret\n',ns)
    if rank==0:
        (root/'marker').touch()
    dist.barrier()
    obj=SimpleNamespace(tp_worker=SimpleNamespace(model_runner=SimpleNamespace(pb_oeplb_controller=Controller())),
         _is_no_request=lambda:rank!=3,max_total_num_tokens=990336,waiting_queue=[],chunked_req=None,grammar_queue=[],offload_tags=[])
    first=ns['rpc'](obj)['aero_diagnostic_book_gate']
    assert not first['ready'] and not first['all_idle']
    obj._is_no_request=lambda:True
    with patch.dict(os.environ,{'AERO_DIAG_EXPECTED_KV_TOKENS':'990336'}):
        obj.max_total_num_tokens=990272 if rank==5 else 990336
        try:
            ns['rpc'](obj)
        except RuntimeError:
            assert not obj.tp_worker.model_runner.pb_oeplb_controller._diag_book_started
        else:
            raise AssertionError('unequal KV reached Book gate')
        obj.max_total_num_tokens=990336
        second=ns['rpc'](obj)['aero_diagnostic_book_gate']
    assert second['rank']==rank and second['ready'] and second['all_idle']
    dist.destroy_process_group()


class EarlyGateTest(unittest.TestCase):
    def test_all_idle_control_rpc(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.start_processes(worker,args=(directory,),nprocs=8,start_method='fork',join=True)

    def test_actual_client_waits_before_book(self):
        # PYTHONPATH points to the actual isolated early-gate client.
        spec=spec_from_file_location("early_gate_client",os.environ["EARLY_GATE_TEST_CLIENT"])
        client=module_from_spec(spec);spec.loader.exec_module(client)
        async def run_case(marker):
            order=[]; polls=0
            async def generate(request):
                order.append('generate')
                if order.count('generate')==2:
                    assert polls==2 and Path(str(marker)+'.ack.json').exists()
                response=web.StreamResponse(headers={'Content-Type':'text/event-stream'})
                await response.prepare(request)
                payload=dict(output_ids=[2],meta_info=dict(prompt_tokens=1,completion_tokens=1,finish_reason={'type':'length'}))
                await response.write(('data: '+json.dumps(payload)+'\n\ndata: [DONE]\n\n').encode());await response.write_eof()
                return response
            async def state(_):
                nonlocal polls
                polls+=1;order.append('state')
                return web.json_response(dict(internal_states=[dict(aero_diagnostic_book_gate=dict(rank=r,ready=polls==2,all_idle=polls==2)) for r in range(8)]))
            app=web.Application();app.router.add_post('/generate',generate);app.router.add_get('/server_info',state)
            runner=web.AppRunner(app);await runner.setup();site=web.TCPSite(runner,'127.0.0.1',0);await site.start()
            port=site._server.sockets[0].getsockname()[1]
            try:
                jobs=[(dict(index=i,phase=i,domain=d,input_tokens=1,input_sha256='x'),b'{}') for i,d in enumerate(('prover','book'))]
                with patch.dict(os.environ,{'AERO_DIAG_EARLY_GATE':'1','AERO_DIAG_BOUNDARY_FILE':str(marker)}):
                    rows,timing=await client.measure(f'http://127.0.0.1:{port}/generate',jobs,1,1,5,scenario='prover_book')
                assert order==['generate','state','state','generate'] and len(rows)==2 and all('error' not in r for r in rows)
                ack=json.loads(Path(str(marker)+'.ack.json').read_text())
                assert rows[0]['end_s']<=ack['gate_start_s']<=ack['gate_ack_s']<=rows[1]['start_s']<=timing['duration_s']
            finally:
                await runner.cleanup()
        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(run_case(Path(directory)/'marker'))


if __name__=='__main__':
    unittest.main()
