#!/usr/bin/env bash
# Watches the GPU CMI 10-replicate chain; on completion runs analysis + CMI plots.
set -u

KEYLB="/rwthfs/rz/cluster/hpcwork/ro092286/smartsim/key_loadbalancing"
LOG="${KEYLB}/watch_gpu_cmi.log"

# GPU CMI chain submitted 2026-09-30
JOBIDS="4546563,4546565,4546567,4546569,4546571,4546573,4546575,4546578,4546580,4546622,4546624,4546626,4546628,4546630,4546633,4546635,4546637,4546639,4546641,4546643"

export PATH="${HOME}/opt/texlive/2026/bin/x86_64-linux:${PATH}"
cd "${KEYLB}" || exit 1

echo "[$(date)] GPU CMI watcher started" >> "${LOG}"

while true; do
    remaining=$(squeue -h -j "${JOBIDS}" 2>/dev/null | wc -l)
    echo "[$(date)] ${remaining} GPU job(s) still in queue" >> "${LOG}"
    if [ "${remaining}" -eq 0 ]; then
        sleep 30
        break
    fi
    sleep 120
done

echo "[$(date)] GPU chain left the queue. Running analysis." >> "${LOG}"
echo "=================== sacct ===================" >> "${LOG}"
sacct -j "${JOBIDS}" -o JobID,State,Elapsed,ExitCode -X >> "${LOG}" 2>&1
echo "=================== analyze_replicates.py ===================" >> "${LOG}"
python3 analyze_replicates.py --job-list gpu_cmi_replicates_jobs.txt >> "${LOG}" 2>&1
echo "=================== plot_cmi_comparison.py ===================" >> "${LOG}"
python3 plot_cmi_comparison.py >> "${LOG}" 2>&1
echo "[$(date)] GPU watcher finished" >> "${LOG}"
