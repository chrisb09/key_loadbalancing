#!/usr/bin/env bash
# Watches the CPU CMI 10-replicate chain; on completion runs analysis + CMI plots.
set -u

KEYLB="/rwthfs/rz/cluster/hpcwork/ro092286/smartsim/key_loadbalancing"
LOG="${KEYLB}/watch_cpu_cmi.log"

# CPU CMI chain resubmitted 2026-09-30 (config_keybalance.toml fix)
JOBIDS="4559307,4559311,4559313,4559315,4559317,4559320,4559322,4559327,4559329,4559332,4559335,4559338,4559340,4559343,4559346,4559348,4559351,4559354,4559356,4559360"

export PATH="${HOME}/opt/texlive/2026/bin/x86_64-linux:${PATH}"
cd "${KEYLB}" || exit 1

echo "[$(date)] CPU CMI watcher started" >> "${LOG}"

while true; do
    remaining=$(squeue -h -j "${JOBIDS}" 2>/dev/null | wc -l)
    echo "[$(date)] ${remaining} CPU job(s) still in queue" >> "${LOG}"
    if [ "${remaining}" -eq 0 ]; then
        sleep 30
        break
    fi
    sleep 60
done

echo "[$(date)] CPU chain left the queue. Running analysis." >> "${LOG}"
echo "=================== sacct ===================" >> "${LOG}"
sacct -j "${JOBIDS}" -o JobID,State,Elapsed,ExitCode -X >> "${LOG}" 2>&1
echo "=================== analyze_replicates.py ===================" >> "${LOG}"
python3 analyze_replicates.py --job-list cpu_cmi_replicates_jobs.txt >> "${LOG}" 2>&1
echo "=================== plot_cmi_comparison.py ===================" >> "${LOG}"
python3 plot_cmi_comparison.py >> "${LOG}" 2>&1
echo "[$(date)] CPU CMI watcher finished" >> "${LOG}"
