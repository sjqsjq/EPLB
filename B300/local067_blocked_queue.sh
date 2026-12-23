#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo" || exit 1
source "$P/git-setup.sh"
end_utc=2026-12-24T03:08:21Z
end=$(date -d "$end_utc" +%s)
steps="$P/route-local067-blocked-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
exec 8>"$P/route-baselines-next.lock"
flock -n 8 || { status 'route lock busy'; exit 1; }
exec 9>"$P/.campaign.lock"
flock -n 9 || { status 'campaign lock busy'; exit 1; }
for mid in v41flash v3 glm53; do
 case "$mid" in
 v41flash) session=07; domain=prover;;
 v3) session=03; domain=book;;
 glm53) session=04; domain=prover;;
 esac
 label="$mid-fixed-formal-$session-$domain-blocked-01"
 if ((end-$(date +%s)<8100)); then status 'startup reserve reached';exit 0;fi
 git fetch origin B300 || exit 1
 if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-067 '* ]]; then status 'new LOCAL handoff';exit 0;fi
 if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]; then status 'GPU occupied';exit 1;fi
 if [[ -e "$steps/$mid.ok" || -e "$steps/$mid.failed" || -d "$P/$label" ]]; then status "preserve existing $mid";continue;fi
 status "starting $label"
 (
 if [[ "$mid" == v3 ]];then source "$P/env.sh";else source "$P/modern-env.sh";fi
 export END_UTC="$end_utc"
 timeout --kill-after=60s 600s python3 -u -B B300/model_blocked_formal.py run --root /sgl-workspace/dct/aero-b300 --model "$mid" --until "$end_utc"
 ) > "$steps/$mid.log" 2>&1
 rc=$?
 if ((rc==0)); then touch "$steps/$mid.ok";status "$label strict control passed";else printf '%s\n' "$rc" > "$steps/$mid.failed";status "$label failed rc=$rc; preserve observed data";fi
 # Report outside GPU service, and immediately archive using this independent checkout.
 report="$steps/$mid-report"
 if CUDA_VISIBLE_DEVICES='' python3 -B B300/model_blocked_formal.py report --root /sgl-workspace/dct/aero-b300 --model "$mid" --out "$report" > "$steps/$mid-report.log" 2>&1; then
  git fetch origin B300 && git merge --ff-only FETCH_HEAD || { status 'archive fetch conflict; preserve private report';continue; }
  out="B300/results/$label"
  if [[ -e "$out" ]];then status 'archive already exists';continue;fi
  cp -r "$report" "$out"
  git add -f -- "$out/summary.csv" "$out/rank-evidence.csv" "$out/provenance.md"
  python3 - "$mid" "$label" "$rc" "$out/summary.csv" <<'PY'
import csv,datetime,re,sys
from pathlib import Path
mid,label,rc,path=sys.argv[1:]
rows={r['arm']:r for r in csv.DictReader(open(path))};r=rows['blocked']
p=Path('B300/COMMUNICATION.md');doc=p.read_text();number=max(map(int,re.findall(r'^## REMOTE-(\d+)',doc,re.M)))+1
now=datetime.datetime.now(datetime.timezone.utc)
with p.open('a') as f:
 f.write(f'\n## REMOTE-{number:03d} · {now:%Y-%m-%d %H:%M:%S} UTC · LOCAL-067 blocked queue\n\n'
         f'{mid} 实际禁迁移臂退出码{rc}，严格门={r["strict_pass"]}，完成{r["completed"]}/4096、对原生/Repeat精确{r["exact_identity"]}/{r["exact_repeat"]}，'
         f'序列探针={r["serial_native_exact"]}，八rank有效301门={r["actual_blocked_all_ranks"]}，采样/搜索={r["route_samples"]}/{r["searches"]}，'
         f'下发对/提交={r["issued_pairs"]}/{r["commits"]}。实测 req/s 原生 {rows["identity"]["requests_per_s"]}、Repeat {rows["repeat"]["requests_per_s"]}、blocked {r["requests_per_s"]}、AERO {rows["aero"]["requests_per_s"]}。'
         f'B300/results/{label}/，rank池及失败诊断均保留。单例继续剩余臂，原新截止2026-12-24 03:08:21 UTC，下一半小时UTC同步。\n')
PY
  git add B300/COMMUNICATION.md
  if git diff --cached --check && git -c user.name='B300 experiment agent' -c user.email='b300-agent@users.noreply.github.com' commit -m "B300: archive $label"; then
   if ! git push origin HEAD:refs/heads/B300;then status 'push raced; private report and local commit retained for handoff';exit 1;fi
  fi
 else status "report failed; retain actual raw records in $label";fi
done
status 'LOCAL-067 three blocked arms attempted; see individual gates'
