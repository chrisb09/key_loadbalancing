#!/usr/bin/env bash
# Watches the CPU config-fix validation job. If it succeeds, resubmits the full
# CPU CMI 10-replicate chain, waits for it, and runs the analysis + CMI plots.
set -u

KEYLB="/rwthfs/rz/cluster/hpcwork/ro092286/smartsim/key_loadbalancing"
MINIAPP="/rwthfs/rz/cluster/hpcwork/ro092286/smartsim/mini_app"
LOG="${KEYLB}/watch_cpu_resubmit.log"
VAL_JOB="4544555"

export PATH="${HOME}/opt/texlive/2026/bin/x86_64-linux:${PATH}"

echo "[$(date)] CPU validation watcher started (job ${VAL_JOB})" >> "${LOG}"

# 1. Wait for validation job to leave the queue.
while squeue -h -j "${VAL_JOB}" 2>/dev/null | grep -q .; do
    sleep 60
done
sleep 20

state=$(sacct -j "${VAL_JOB}" -X -n -o State 2>/dev/null | head -1 | tr -d ' ')
outfile="${MINIAPP}/output_${VAL_JOB}.txt"
mlsteps=$(grep -c "STEP_TIMING.*solver=ML" "${outfile}" 2>/dev/null)
mlsteps=${mlsteps:-0}
[[ "${mlsteps}" =~ ^[0-9]+$ ]] || mlsteps=0

echo "[$(date)] validation job ${VAL_JOB}: state=${state}, ML STEP_TIMING lines=${mlsteps}" >> "${LOG}"

if [[ "${mlsteps}" -lt 1 ]]; then
    echo "[$(date)] Config fix NOT validated (no ML step timings). NOT resubmitting CPU chain." >> "${LOG}"
    tail -40 "${outfile}" >> "${LOG}" 2>/dev/null
    echo "[$(date)] watcher stopping" >> "${LOG}"
    exit 1
fi

echo "[$(date)] Config fix validated. Resubmitting CPU CMI 10-replicate chain..." >> "${LOG}"
( cd "${MINIAPP}" && ./submit_cpu_cmi_10reps.sh ) >> "${LOG}" 2>&1

new_ids=$(awk '{print $4}' "${KEYLB}/cpu_cmi_replicates_jobs.txt" | paste -sd, -)
echo "[$(date)] new CPU chain job IDs: ${new_ids}" >> "${LOG}"

# 2. Wait for the new chain to finish.
while squeue -h -j "${new_ids}" 2>/dev/null | grep -q .; do
    sleep 60
done
sleep 30

echo "[$(date)] CPU chain finished. Running analysis." >> "${LOG}"
cd "${KEYLB}" || exit 1
echo "=================== sacct ===================" >> "${LOG}"
sacct -j "${new_ids}" -o JobID,State,Elapsed,ExitCode -X >> "${LOG}" 2>&1
echo "=================== analyze_replicates.py ===================" >> "${LOG}"
python3 analyze_replicates.py --job-list cpu_cmi_replicates_jobs.txt >> "${LOG}" 2>&1
echo "=================== plot_cmi_comparison.py ===================" >> "${LOG}"
python3 plot_cmi_comparison.py >> "${LOG}" 2>&1
echo "[$(date)] CPU watcher finished" >> "${LOG}"
