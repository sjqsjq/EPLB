"""Exercise command selection, resumability and stop paths without launching services."""
import contextlib
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import campaign as c
else:
    import campaign as c


def option(cmd, key):
    return cmd[cmd.index(key) + 1]


class CampaignTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "persistent disk"
        end = (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat()
        self.args = ["run", "--root", str(self.root), "--until", end, "--step"]
        self.commands = []
        patcher = patch.object(c.subprocess, "run", side_effect=self.fake)
        self.runner = patcher.start()
        self.addCleanup(patcher.stop)

    def fake(self, cmd, cwd):
        self.assertEqual(cwd, c.REPO)
        self.commands.append(cmd)
        if cmd[1].endswith("/run.py"):
            folder = Path(option(cmd, "--run-dir"))
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "status.json").write_text(json.dumps(
                dict(action="suite_complete", suite=option(cmd, "--suite"))))
        return SimpleNamespace(returncode=0)

    def test_offline_plan(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            self.assertEqual(c.main(["plan"]), 0)
        text = stream.getvalue()
        self.assertEqual(sum(h for h, _, _ in c.QUEUE), 48)
        self.assertIn("384 GPU", text)
        for step in c.STEPS:
            self.assertIn("--step " + step, text)
        for alias in ("glm53", "v41flash"):
            self.assertIn("modern.py run --model-id " + alias, text)
        self.runner.assert_not_called()

    def test_pilot_main_and_separate_exports(self):
        for model in ("q235", "v3"):
            self.assertEqual(c.main(self.args + [model + "-first"]), 0)
            pilot, first, main, second = self.commands[-4:]
            self.assertEqual(option(pilot, "--suite"), "pilot")
            self.assertEqual(option(main, "--suite"), "main")
            self.assertEqual(option(main, "--through-block"), "1")
            for cmd in (pilot, main):
                self.assertEqual(option(cmd, "--model-id"), model)
                self.assertEqual(Path(option(cmd, "--model")), self.root / "models" / model)
                self.assertEqual(Path(option(cmd, "--preflight")), self.root / "private" / f"{model}.strict.json")
            for cmd in (first, second):
                self.assertEqual(Path(cmd[1]).name, "export.py")
                self.assertEqual(Path(option(cmd, "--out")), c.HERE / "results" / (model + "-01"))
            for cmd in (pilot, main, first, second):
                self.assertEqual(Path(option(cmd, "--run-dir")), self.root / "private" / (model + "-01"))

    def test_prefill_separate_session(self):
        for block in (1, 2, 3):
            self.assertEqual(c.main(self.args + [f"q235-prefill-{block}",
                                                  "--session", "q235-prefill-01"]), 0)
            pilot, _, formal, export = self.commands[-4:]
            self.assertEqual(option(pilot, "--suite"), "pilot")
            self.assertEqual(option(formal, "--suite"), "prefill")
            self.assertEqual(option(formal, "--through-block"), str(block))
            self.assertEqual(Path(option(export, "--out")).name, "q235-prefill-01")

    def test_repetitions_and_optional_suites(self):
        for step in ("q235-second", "v3-third", "q235-scale", "q235-policy", "q235-long", "v3-long"):
            model, suffix = step.split("-")
            name = model + "-02"
            self.assertEqual(c.main(self.args + [step, "--session", name, "--baselines", "dynamic"]), 0)
            run, export = self.commands[-2:]
            self.assertEqual(option(run, "--baselines"), "dynamic")
            self.assertEqual(Path(option(export, "--out")).name, name)
            if suffix in ("second", "third"):
                self.assertEqual(option(run, "--suite"), "main")
                self.assertEqual(option(run, "--through-block"), "2" if suffix == "second" else "3")
            else:
                self.assertEqual(option(run, "--suite"), suffix)
                self.assertNotIn("--through-block", run)

    def test_pause_does_not_export_or_start_main(self):
        def paused(cmd, cwd):
            result = self.fake(cmd, cwd)
            path = Path(option(cmd, "--run-dir")) / "status.json"
            path.write_text('{"action":"paused"}')
            return result
        self.runner.side_effect = paused
        self.assertEqual(c.main(self.args + ["v3-first"]), c.PAUSED)
        self.assertEqual(len(self.commands), 1)

    def test_failure_or_stop_prevents_continuation(self):
        self.runner.side_effect = lambda *a, **kw: SimpleNamespace(returncode=7)
        self.assertEqual(c.main(self.args + ["q235-first"]), 7)
        self.assertEqual(self.runner.call_count, 1)
        folder = self.root / "private" / "q235-01"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "STOP").touch()
        self.assertEqual(c.main(self.args + ["q235-first"]), c.PAUSED)
        self.assertEqual(self.runner.call_count, 1)

    def test_invalid_inputs(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for args in (["v41flash-first"], ["q235-first", "--session", "../out"],
                         ["v3-first", "--until", "2100-01-01T00:00:00Z"]):
                with self.assertRaises(SystemExit):
                    c.main(self.args + args)
        self.runner.assert_not_called()


if __name__ == "__main__":
    unittest.main()
