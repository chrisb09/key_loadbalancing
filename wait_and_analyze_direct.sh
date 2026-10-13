#!/usr/bin/env bash
# Waits for the Direct-control chains (GPU + CPU) to finish, then prints the
# per-condition medians for all four campaigns (Direct/CMI x CPU/GPU) so the
# interface-overhead comparison can be assembled.
set -u

KEYLB="/rwthfs/rz/cluster/hpcwork/ro092286/smartsim/key_loadbalancing"
LOG="${KEYLB}/watch_direct_control.log"

GPU_IDS="4679002,4679004,4679006,4679008,4679010,4679012,4679014,4679016,4679018,4679020"
CPU_IDS="4679022,4679023,4679024,4679025,4679026,4679027,4679028,4679029,4679030,4679031"

cd "${KEYLB}" || exit 1
echo "[$(date)] Direct-control watcher started" >> "${LOG}"

wait_for() {
    local ids="$1" label="$2"
    while squeue -h -j "${ids}" 2>/dev/null | grep -q .; do
        sleep 60
    done
    echo "[$(date)] ${label} chain left the queue" >> "${LOG}"
}

wait_for "${GPU_IDS}" "GPU direct"
wait_for "${CPU_IDS}" "CPU direct"
sleep 30

echo "=================== sacct: GPU direct ===================" >> "${LOG}"
sacct -j "${GPU_IDS}" -o JobID,State,Elapsed,ExitCode -X >> "${LOG}" 2>&1
echo "=================== sacct: CPU direct ===================" >> "${LOG}"
sacct -j "${CPU_IDS}" -o JobID,State,Elapsed,ExitCode -X >> "${LOG}" 2>&1

for m in gpu_direct_ctrl_replicates_jobs.txt cpu_direct_ctrl_replicates_jobs.txt \
         gpu_cmi_replicates_jobs.txt cpu_cmi_replicates_jobs.txt; do
    echo "=================== ${m} ===================" >> "${LOG}"
    python3 analyze_replicates.py --job-list "${m}" >> "${LOG}" 2>&1
done

echo "[$(date)] Direct-control watcher finished" >> "${LOG}"
