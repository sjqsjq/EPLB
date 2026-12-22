"""Aggregate interval-aligned NVML samples from the private allocation monitor."""
from datetime import datetime
import json
import statistics


def summarize(path, start_ns, end_ns):
    if not path.is_file():
        return []
    start,end=start_ns/1e9,end_ns/1e9
    valid=[]
    for line in path.read_text().splitlines():
        try:
            sample=json.loads(line)
            a=datetime.fromisoformat(sample['started']).timestamp()
            b=datetime.fromisoformat(sample['ended']).timestamp()
        except (ValueError,KeyError):
            continue
        if start<=a<=b<=end and len(sample.get('devices',[]))==8:
            valid.append((a,b,sample['devices']))
    if not valid:
        return []
    rows=[]
    for rank in range(8):
        devices=[next((d for d in sample if d['index']==rank),None) for _,_,sample in valid]
        if any(d is None for d in devices):
            return []
        util=[d['util_pct'] for d in devices];mem=[d['memory_mib'] for d in devices]
        power=[d['power_w'] for d in devices if d['power_w'] is not None]
        rows.append(dict(rank=rank,samples=len(util),first_sample_offset_s=valid[0][0]-start,
            last_sample_offset_s=valid[-1][1]-start,measurement_duration_s=end-start,
            max_gap_s=max((b[0]-a[0] for a,b in zip(valid,valid[1:])),default=0),
            gpu_utilization_mean_pct=statistics.mean(util),gpu_utilization_min_pct=min(util),
            gpu_utilization_max_pct=max(util),gpu_memory_peak_sample_mib=max(mem),
            gpu_memory_mean_sample_mib=statistics.mean(mem),power_mean_sample_w=statistics.mean(power) if power else None))
    return rows
