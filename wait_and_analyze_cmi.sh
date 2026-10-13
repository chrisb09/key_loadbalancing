#!/usr/bin/env bash
# Watcher: waits for the CPU CMI 10-replicate chain to leave the queue,
# then runs analyze_replicates.py and the CMI comparison plots.
set -u

KEYLB="/rwthfs/rz/cluster/hpcwork/ro092286/smartsim/key_loadbalancing"
MANIFEST="${KEYLB}/cpu_cmi_replicates_jobs.txt"
LOG="${KEYLB}/watch_cmi_analysis.log"

# Job IDs of the chain (submitted 2026-09-30)
JOBIDS="4540835,4540836,4540837,4540838,4540839,4540840,4540841,4540842,4540843,4540844,4540845,4540846,4540847,4540848,4540849,4540850,4540851,4540852,4540853,4540854"

export PATH="${HOME}/opt/texlive/2026/bin/x86_64-linux:${PATH}"
cd "${KEYLB}" || exit 1

echo "[$(date)] watcher started for CPU CMI chain" >> "${LOG}"
echo "[$(date)] manifest: ${MANIFEST}" >> "${LOG}"

while true; do
    remaining=$(squeue -h -j "${JOBIDS}" 2>/dev/null | wc -l)
    echo "[$(date)] ${remaining} job(s) still in queue" >> "${LOG}"
    if [ "${remaining}" -eq 0 ]; then
        # Give the filesystem a moment to flush final outputs.
        sleep 30
        break
    fi
    sleep 60
done

echo "[$(date)] chain left the queue; running analysis" >> "${LOG}"
echo "=================== sacct summary ===================" >> "${LOG}"
sacct -j "${JOBIDS}" -o JobID,State,Elapsed,ExitCode -X >> "${LOG}" 2>&1

echo "=================== analyze_replicates.py ===================" >> "${LOG}"
python3 analyze_replicates.py --job-list cpu_cmi_replicates_jobs.txt >> "${LOG}" 2>&1

echo "=================== plot_cmi_comparison.py ===================" >> "${LOG}"
python3 plot_cmi_comparison.py >> "${LOG}" 2>&1

echo "[$(date)] watcher finished" >> "${LOG}"
