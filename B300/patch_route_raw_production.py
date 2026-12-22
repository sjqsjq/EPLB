"""Apply the previously tested raw/padded policy switch to the pinned production overlay."""
import argparse
from pathlib import Path
import shutil
from patch_first_wave_trace import replace_once


def patch(code, package):
    config=code/'OEPLB/src/config.py'; controller=code/'OEPLB/src/controller.py'
    c=replace_once(config.read_text(),'    experiment_variant: str = ""\n','    experiment_variant: str = ""\n    raw_planner: bool = False\n')
    c=replace_once(c,'        if not self.enable_aero:\n            return','        if not self.enable_aero:\n            if self.raw_planner:\n                raise ValueError("Raw planner control requires AERO")\n            return')
    c=replace_once(c,"            experiment_variant=os.environ.get('AERO_EXPERIMENT_VARIANT', ''),\n","            experiment_variant=os.environ.get('AERO_EXPERIMENT_VARIANT', ''),\n            raw_planner=os.environ.get('AERO_RAW_PLANNER') == '1',\n")
    text=controller.read_text()
    anchor='                    source, cfg.padding_mode, tile_size)\n'
    text=replace_once(text,anchor,anchor+'''        if cfg.enable_aero:
            logger.info("[AERO-PLANNER-CONTROL] metric=%s collection=padded threshold_block=%s",
                        "raw" if cfg.raw_planner else "padded", 1 if cfg.raw_planner else tile_size)
''')
    text=replace_once(text,'        work = padded.cpu().numpy()\n','''        raw_planner = self.cfg.raw_planner
        work = (raw if raw_planner else padded).cpu().numpy()
        if raw_planner:
            blocks = 1
''')
    for path,source in ((config,c),(controller,text)):
        compile(source,str(path),'exec');path.write_text(source)
        shutil.copyfile(path,package/'srt/managers/pb_oeplb'/path.name)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('code',type=Path);p.add_argument('package',type=Path)
    a=p.parse_args();patch(a.code,a.package)
