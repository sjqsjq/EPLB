"""Exercise the runner offline. The fake service binds only to localhost."""
import contextlib
import datetime as dt
import importlib.util
import io
import json
import os
import random
from pathlib import Path
import socket
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import run, workload
else:
    import run
    import workload


# A child in a new session exercises the real runner, readiness path, native
# SSE client, audit, probes, shutdown and resume. No SGLang install or GPUs.
SERVER = r"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json, sys
port, model, method = sys.argv[1:]
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def send(self, data, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        assert self.path == "/model_info"
        self.send(json.dumps(dict(model_path=model, is_generation=True)).encode(), "application/json")
    def do_POST(self):
        assert self.path == "/generate"
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ids = request["input_ids"]
        if not self.server.started:
            self.server.started = True
            if method == "aero":
                print("[PB-OEPLB] qwen audit passed")
                print("[AERO] window=1 samples=6 state=TRACK change=None headroom=0.05 steps=12 checks=12 swaps=10 worst_ratio=1.5")
                print("[PB-OEPLB] window#1: issued 10 swap(s)")
                print("[PB-OEPLB] 10 swap(s) done (1.2ms) | total=10 | stage+commit host time")
            if method == "eplb":
                print("[EPLBManager] rebalance end time=0.02s")
        body = dict(output_ids=[ids[0]], meta_info=dict(prompt_tokens=len(ids), completion_tokens=1,
                    finish_reason={"type":"length"}, cached_tokens=0))
        self.send(b"data: " + json.dumps(body).encode() + b"\n\ndata: [DONE]\n\n", "text/event-stream")
server = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
server.started = False
if method == "identity":
    print("server_args=ServerArgs(enable_eplb=False, enable_pb_oeplb=False, ep_num_redundant_experts=0, init_expert_location='trivial')")
if method == "aero":
    print("[PB-OEPLB] planner work metric: fixed (mode=padded, alignment=128)")
    print("[AERO] TRACK: window=16 recovery=8 budget=300 min_swaps=8")
if method == "static":
    print("init_expert_location from init_by_eplb using ServerArgs.init_expert_location")
if method == "eplb":
    print("[EPLBManager] system started, will rebalance per 100 iterations.")
print("The server is fired up and ready to roll!")
server.serve_forever()
"""


class RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()
        self.args = SimpleNamespace(model=self.folder/"model", preflight=self.folder/"check.json",
                                    model_id="q235", through_block=None, baselines="default", run_dir=self.folder, port=31080, until=self.after(4))
        profile = self.folder/"profile.json"
        profile.write_text("{}")
        env = patch.dict(os.environ, B300_STATIC_PROFILE=str(profile), B300_STAGING_MIB="1024",
                         CUDA_VISIBLE_DEVICES="7,6,5,4,3,2,1,0")
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(os.umask, os.umask(0o077))

    def after(self, hours):
        return (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=hours)).isoformat()

    def test_deadline_session_and_resume(self):
        for invalid in (self.after(-1), self.after(49), "2026-12-18T01:00:00"):
            with self.assertRaises(ValueError):
                run.deadline(invalid)
        run.write(self.args.preflight, dict(status="passed", strict=True, model={"model_id": "q235", "revision": "a"*40},
                                           active_sglang=str(self.folder), source_sha256={}, versions={}))
        with patch.object(run.preflight, "check_model", return_value={"model_id": "q235", "revision": "a"*40}), \
                patch.object(run.preflight, "source_audit", return_value={}), \
                patch("importlib.util.find_spec", return_value=SimpleNamespace(origin=self.folder/"__init__.py")):
            manifest = run.session(self.args, self.folder)
            self.args.until = None
            self.assertEqual(run.session(self.args, self.folder), manifest)
            self.args.until = self.after(5)
            with self.assertRaises(RuntimeError):
                run.session(self.args, self.folder)
            self.args.until = None
            os.environ["B300_STAGING_MIB"] = "4096"
            with self.assertRaises(RuntimeError):
                run.session(self.args, self.folder)

    def test_prefill_paired_rotation(self):
        jobs = list(run.trials(["prefill"]))
        self.assertEqual(len(jobs), 36)
        self.assertEqual(len({j.stream for j in jobs}), 3)
        self.assertEqual({(j.ep, j.count, j.input_len, j.output_len, j.concurrency)
                          for j in jobs}, {(8, 8192, 1024, 1, 128)})
        for scenario in run.ALL:
            orders = [tuple(j.method for j in jobs if j.scenario == scenario and j.block == b)
                      for b in (1, 2, 3)]
            self.assertEqual(len(set(orders)), 3)
            for order in orders:
                self.assertCountEqual(order, run.BASE)
        stream = list(workload.scenario_order("switch", 8192))
        self.assertEqual(stream, [(i, domain) for i, domain in enumerate(
            ("prover", "book", "prover", "book")) for _ in range(2048)])

    def test_queue_and_isolation(self):
        jobs = list(run.trials(run.SUITES))
        self.assertEqual(len(jobs), len(set(j.key for j in jobs)))
        self.assertEqual(jobs[0].suite, "pilot")
        for job in jobs:
            if job.method == "static":
                continue
            kind, cmd, env = run.command(job, self.args.model, self.args.port)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "7,6,5,4" if job.ep == 4 else "7,6,5,4,3,2,1,0")
            self.assertEqual(env["AERO_EXPERIMENT_VARIANT"], job.method if job.method in run.VARIANTS else "")
            self.assertEqual("--enable-aero" in cmd, kind == "aero")
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3"):
            with self.assertRaises(ValueError):
                run.command(jobs[0], self.args.model, self.args.port)

    def test_pilot_required_and_stop_before_launch(self):
        with self.assertRaises(RuntimeError):
            run.check_pilot(self.folder)
        (self.folder/"STOP").touch()
        with patch.object(run, "session", return_value={"end": time.time()+7200}), \
                patch.object(run, "run_one") as start, contextlib.redirect_stdout(io.StringIO()):
            run.execute(self.args, ["pilot"])
            start.assert_not_called()
            self.assertEqual(run.read(self.folder/"status.json")["action"], "paused")

    def test_ready_and_pilot(self):
        log = self.folder / "server.log"
        log.write_text("The server is fired up and ready to roll!")
        info = {"model_path": str(self.args.model), "is_generation": True}
        with patch.object(run, "build_opener") as http:
            http.return_value.open.return_value = io.BytesIO(json.dumps(info).encode())
            run.ready(SimpleNamespace(poll=lambda: None), "http://localhost", self.args.model,
                      log, time.time() + 5)
            http.return_value.open.assert_called_once_with("http://localhost/model_info", timeout=10)
        for job in run.trials(["pilot"]):
            out = self.folder / "runs" / job.key
            out.mkdir(parents=True)
            run.write(out/"done.json", {"audit": {"commits": int(job.method == "aero"),
                                                "eplb_updates": int(job.method == "eplb")}})
            run.write(out/"summary.json", {"probes_match": True})
            probes = [dict(index=i, input_sha256=workload.digest([i]),
                           output_sha256=workload.digest([i+1])) for i in range(4)]
            (out/"probes_before.jsonl").write_text("".join(json.dumps(p) + "\n" for p in probes))
        run.check_pilot(self.folder)
        (out/"probes_before.jsonl").write_text("")
        with self.assertRaises(RuntimeError):
            run.check_pilot(self.folder)

    @unittest.skipUnless(os.getenv("B300_LOOPBACK_TEST") == "1", "set B300_LOOPBACK_TEST=1 for HTTP")
    @unittest.skipUnless(importlib.util.find_spec("aiohttp"), "needs the native HTTP client")
    def test_local_pilot_and_resume(self):
        for port in random.sample(range(18000, 31000), 32):
            try:
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", port))
                    self.args.port = port
                    break
            except OSError:
                continue
        else:
            self.fail("no loopback port available for test")
        pilot = (8, 8, 2, 1, 2, 1, ("switch",), run.SUITES["pilot"][-1])
        manifest = {"code_sha": "test", "end": time.time()+7200, "config": {"staging_mib": 1024, "index": {"revision": "a"*40, "index_sha256": "b"*64}}}
        def launch(model, method, ep, port, model_id):
            return [sys.executable, "-u", "-c", SERVER, str(port), model, method], {}
        clock = SimpleNamespace(time=time.time, monotonic=time.monotonic, time_ns=time.time_ns,
                                sleep=lambda n: time.sleep(min(n, .05)))
        with patch.dict(run.SUITES, pilot=pilot), patch.object(run, "session", return_value=manifest), \
                patch.object(run.engine, "build", side_effect=launch) as builds, \
                patch.object(run, "time", clock), contextlib.redirect_stdout(io.StringIO()):
            jobs = list(run.trials(["pilot"]))
            data = self.folder/"inputs"/jobs[0].stream
            data.parent.mkdir()
            with data.open("w") as out:
                for index, (phase, domain) in enumerate(workload.scenario_order("switch", 8)):
                    ids = [index, 10]
                    print(json.dumps(dict(scenario="switch", count=8, input_len=2, output_len=1,
                                          recipe=workload.RECIPE, phase=phase, domain=domain, index=index,
                                          input_ids=ids, input_sha256=workload.digest(ids))), file=out)
            data.with_suffix(".sha256").write_text(run.sha(data))
            try:
                run.execute(self.args, ["pilot"])
                run.execute(self.args, ["pilot"])
            except Exception:
                for p in (self.folder/"runs").glob("*/*"):
                    if p.suffix not in (".jsonl", ".log"):
                        continue
                    print(p, p.read_text()[-900:], file=sys.stderr)
                raise
            self.assertEqual(builds.call_count, len(jobs))
            self.assertEqual(run.read(self.folder/"status.json")["action"], "suite_complete")
            aero = self.folder/"runs"/next(j.key for j in jobs if j.method == "aero")
            done = run.read(aero/"done.json")
            self.assertEqual(done["audit"]["commits"], 1)
            self.assertTrue(run.read(aero/"summary.json")["probes_match"])
            probe_file = aero/"probes_before.jsonl"
            original = probe_file.read_text()
            probes = [json.loads(line) for line in original.splitlines()]
            probes[0]["output_sha256"] = workload.digest([5237])
            probe_file.write_text("".join(json.dumps(row) + "\n" for row in probes))
            with self.assertRaises(RuntimeError):
                run.check_pilot(self.folder)
            probe_file.write_text(original)
            done["audit"]["commits"] = 0
            run.write(aero/"done.json", done)
            with self.assertRaises(RuntimeError):
                run.check_pilot(self.folder)


if __name__ == "__main__":
    unittest.main()
