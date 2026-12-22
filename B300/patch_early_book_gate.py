"""Move the diagnostic Book gate into SGLang's non-generation state RPC."""
import argparse
from pathlib import Path
import shutil
from patch_first_wave_trace import replace_once

CONTROL = '''        controller = self.tp_worker.model_runner.pb_oeplb_controller
        diagnostic = None
        if (controller is not None and controller._diag_early_gate and
                os.path.isfile(controller._diag_boundary_file)):
            # Existing GetInternalStateReq is broadcast to the full TP group
            # by recv_requests in DP-attention mode. Do not run a forward.
            local_idle = (self._is_no_request() and not self.waiting_queue and
                          self.chunked_req is None and not self.grammar_queue and not self.offload_tags)
            idle = controller.async_executor.ipc.gather(bool(local_idle))
            if len(idle) != controller.ep_size:
                raise RuntimeError("Diagnostic idle rank inventory incomplete")
            if all(idle) and not controller._diag_book_started:
                capacities = controller.async_executor.ipc.gather(int(self.max_total_num_tokens))
                expected = os.getenv("AERO_DIAG_EXPECTED_KV_TOKENS")
                if (len(capacities) != controller.ep_size or len(set(capacities)) != 1 or
                        (expected is not None and any(k != int(expected) for k in capacities))):
                    raise RuntimeError("Diagnostic Book KV capacity differs before submission")
                controller._diagnostic_book_boundary(None)
            diagnostic = dict(rank=controller._rank, ready=controller._diag_book_started,
                              all_idle=all(idle))
        ret = dict(vars(get_global_server_args()))
        if diagnostic is not None:
            ret["aero_diagnostic_book_gate"] = diagnostic
'''

CLIENT = '''                if os.getenv("AERO_DIAG_EARLY_GATE") == "1":
                    started = time.perf_counter() - start
                    deadline = time.monotonic() + 180
                    polls = 0
                    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=170)) as control:
                        while time.monotonic() < deadline:
                            polls += 1
                            async with control.get(url.removesuffix("/generate") + "/server_info") as response:
                                if response.status != 200:
                                    raise RuntimeError("Diagnostic state RPC failed")
                                result = await response.json()
                            states = [item.get("aero_diagnostic_book_gate") for item in result["internal_states"]]
                            if len(states) != 8 or any(item is None for item in states):
                                raise RuntimeError("Incomplete diagnostic state RPC")
                            if sorted(item["rank"] for item in states) != list(range(8)):
                                raise RuntimeError("Duplicate or missing diagnostic rank")
                            if all(item["ready"] and item["all_idle"] for item in states):
                                with open(marker + ".ack.json", "x") as ack:
                                    json.dump(dict(gate_start_s=started, gate_ack_s=time.perf_counter()-start,
                                                   polls=polls, ranks=sorted(states,key=lambda item:item["rank"])), ack)
                                break
                            await asyncio.sleep(.05)
                        else:
                            raise RuntimeError("Diagnostic state RPC did not establish idle gate")
'''


def patch(code,package):
    controller=code/'OEPLB/src/controller.py'
    text=replace_once(controller.read_text(),'        self._diag_book_started = False\n','        self._diag_book_started = False\n        self._diag_early_gate = os.getenv("AERO_DIAG_EARLY_GATE") == "1"\n')
    old='''        global_prefill = forward_batch.is_extend_in_batch if self.dp_size > 1 else forward_batch.forward_mode.is_extend()
        if not global_prefill or not os.path.isfile(self._diag_boundary_file):
            return
'''
    new='''        marker_exists = os.path.isfile(self._diag_boundary_file)
        if self._diag_early_gate:
            if forward_batch is not None:
                if marker_exists:
                    raise RuntimeError("Generation reached diagnostic boundary before state RPC gate")
                return
            if not marker_exists:
                return
        else:
            global_prefill = forward_batch.is_extend_in_batch if self.dp_size > 1 else forward_batch.forward_mode.is_extend()
            if not global_prefill or not marker_exists:
                return
'''
    text=replace_once(text,old,new)
    client=code/'B300/client.py';c=replace_once(client.read_text(),'                Path(marker).touch(exist_ok=False)\n','                Path(marker).touch(exist_ok=False)\n'+CLIENT)
    scheduler=package/'srt/managers/scheduler.py'
    s=replace_once(scheduler.read_text(),'    def get_internal_state(self, recv_req: GetInternalStateReq):\n        ret = vars(get_global_server_args())\n','    def get_internal_state(self, recv_req: GetInternalStateReq):\n'+CONTROL)
    preflight=code/'B300/preflight.py';p=replace_once(preflight.read_text(),'HOOKS = {\n','HOOKS = {\n    "managers/scheduler.py": ("aero_diagnostic_book_gate", "controller._diagnostic_book_boundary(None)"),\n')
    for path,value in ((controller,text),(client,c),(scheduler,s),(preflight,p)):
        compile(value,str(path),'exec');path.write_text(value)
    shutil.copyfile(controller,package/'srt/managers/pb_oeplb/controller.py')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('code',type=Path);p.add_argument('package',type=Path)
    a=p.parse_args();patch(a.code,a.package)
