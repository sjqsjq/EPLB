"""Two independent AERO scheduler controls with unchanged state transitions and planner gates."""
import argparse
from pathlib import Path
import shutil
from patch_first_wave_trace import replace_once


def patch(code, package):
    source=code/'OEPLB/src';config=source/'config.py';scheduler=source/'paper_scheduler.py';controller=source/'controller.py'
    c=replace_once(config.read_text(),'    experiment_variant: str = ""\n','    experiment_variant: str = ""\n    quiet_sample_interval: int = 4\n    recover_track_window: bool = False\n')
    c=replace_once(c,"            experiment_variant=os.environ.get('AERO_EXPERIMENT_VARIANT', ''),\n","            experiment_variant=os.environ.get('AERO_EXPERIMENT_VARIANT', ''),\n            quiet_sample_interval=int(os.environ.get('AERO_QUIET_SAMPLE_INTERVAL', 4)),\n            recover_track_window=os.environ.get('AERO_RECOVER_TRACK_WINDOW') == '1',\n")
    c=replace_once(c,'    def __post_init__(self):\n','''    def __post_init__(self):
        if self.quiet_sample_interval not in (1, 4):
            raise ValueError("Unsupported QUIET sample interval")
''')
    s=replace_once(scheduler.read_text(),'    def __init__(self, num_gpus: int, regular_window: int = 16, recovery_window: int = 8):','''    def __init__(self, num_gpus: int, regular_window: int = 16, recovery_window: int = 8,
                 quiet_sample_interval: int = 4, recover_track_window: bool = False):''')
    s=replace_once(s,'        self.recovery_window = recovery_window\n','        self.recovery_window = recovery_window\n        self.quiet_sample_interval = quiet_sample_interval\n        self.recover_track_window = recover_track_window\n')
    s=replace_once(s,'        return 4 if self.state == "QUIET" else 1','        return self.quiet_sample_interval if self.state == "QUIET" else 1')
    s=replace_once(s,'        return self.recovery_window if self.state == "RECOVER" else self.regular_window','        return self.recovery_window if self.state == "RECOVER" and not self.recover_track_window else self.regular_window')
    text=replace_once(controller.read_text(),'                self._aero = PaperScheduler(self.ep_size, cfg.regular_window, cfg.recovery_window)','''                self._aero = PaperScheduler(self.ep_size, cfg.regular_window, cfg.recovery_window,
                                            cfg.quiet_sample_interval, cfg.recover_track_window)
                logger.info("[AERO-SAMPLING-CONTROL] quiet_interval=%d recover_window=%d",
                            cfg.quiet_sample_interval, cfg.regular_window if cfg.recover_track_window else cfg.recovery_window)''')
    for path,value in ((config,c),(scheduler,s),(controller,text)):
        compile(value,str(path),'exec');path.write_text(value);shutil.copyfile(path,package/'srt/managers/pb_oeplb'/path.name)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('code',type=Path);p.add_argument('package',type=Path);a=p.parse_args();patch(a.code,a.package)
