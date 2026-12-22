from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from B300.qwen_variant_report import profile
from B300.qwen_extended_variant import audit_bytes


class VariantProfileTest(unittest.TestCase):
    def test_all_rank_profile_and_diagnostic(self):
        events=[{'event':'commit','window':2},{'event':'commit','window':3}]
        with TemporaryDirectory() as folder:
            path=Path(folder)
            lines=[]
            for window in (2,3):
                for rank in range(8):
                    prefix=f'[2026-12-22 00:00:00 EP{rank}] '
                    lines.extend(prefix+line for line in (
                        f'[AERO-IPC-PROF] plan window={window} plan_ms=10.000 pairs=2',
                        f'[AERO-IPC-PROF] cache_{"allocate" if window==2 else "hit"} rank={rank} requested=123 capacity=128',
                        f'[AERO-IPC-PROF] stage rank={rank} describe_ms=1.000 acquire_ms=2.000 enqueue_ms=3.000 requested=123 plan_sha256={"a"*64}',
                        f'[AERO-IPC-PROF] install rank={rank} wait_ms=4.000 install_ms=5.000 rendezvous_ms=6.000 wait_mode=event',
                        '[AERO-DIAGNOSTIC] IPC byte audit passed',
                        '[AERO-DIAGNOSTIC] published mapping audit passed',
                        f'[AERO-IPC-PROF] commit stage_ms=6.000 weight_commit_ms=15.000 metadata_ms=1.000 layout_sha256={"b"*64}',
                    ))
            logfile=path/'server.log'
            logfile.write_text('\n'.join(lines)+'\n')
            records,plans=profile(path,2,True,events)
            self.assertEqual(len(records),16)
            self.assertEqual(len(plans),16)
            self.assertTrue(all(r['wait_mode']=='event' for r in records))
            self.assertTrue(all(r['layout_sha256']=='b'*64 and r['plan_sha256']=='a'*64 for r in records))
            self.assertEqual(sum(r['cache_event']=='cache_hit' for r in records),8)
            self.assertTrue(all(r['allocated_staging_bytes']==128 for r in records))
            audit_bytes(path,2)
            logfile.write_text('\n'.join(lines[:-1])+'\n')
            with self.assertRaisesRegex(ValueError,'missing phase profile'):
                profile(path,2,True,events)
            logfile.write_text('\n'.join(lines[:-2])+'\n')
            with self.assertRaisesRegex(ValueError,'Missing all-rank'):
                audit_bytes(path,2)


if __name__=='__main__':
    unittest.main()
