#!/usr/bin/env bash
# usage: scripts/run_experiment.sh <experiment> [seed]
# Runs one row of scripts/experiments.tsv into runs/<experiment>/seed<seed>/.
# Re-running the same command resumes unfinished shards.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAX_PARALLEL=${MAX_PARALLEL:-6}
exp=${1:?usage: scripts/run_experiment.sh <experiment> [seed]}
seed=${2:-1}

line=$(awk -F'\t' -v e="${exp}" '$1 == e' "${ROOT}/scripts/experiments.tsv")
if [ -z "${line}" ]; then
    echo "unknown experiment: ${exp}" >&2
    exit 1
fi
IFS=$'\t' read -r _ task nshards per_shard env args <<< "${line}"
[ "${env}" != "-" ] && export ${env}

base_args=(
    --num_agents 2 --seed "${seed}"
    --comm_schedule fixed --comm_fuse_window 8 --comm_fusion_mode cosine
    --comm_fusion_mu 0.8642911314964294 --comm_fusion_beta 0.08554711937904358
    --comm_novelty_threshold 0.85 --comm_novelty_beta 0.003
    --comm_redundancy_patience 5 --comm_same_start_post_init_steps 15
    --comm_packet_drop_prob 0.0 --spawn_max_separation_m 2.0
    --pointnav_depth_hw 224 224 --goal_distance_axes xz
    --comm_frontier_coordination appearance --comm_candidate_hold off --gps_origin per_agent
    --max_shard_episodes "${per_shard}"
)

run_split() {  # <task config> <output dir> <experiment args>
    local task_cfg=$1 out=$2 extra=$3 running=0
    mkdir -p "${out}/console"
    for ((i = 0; i < nshards; i++)); do
        local csv="${out}/logs/eval_s${i}/episode_metrics.csv" done_n=0
        [ -s "${csv}" ] && done_n=$(( $(wc -l < "${csv}") - 1 ))
        if [ "${per_shard}" -gt 0 ] && [ "${done_n}" -ge "${per_shard}" ]; then
            continue
        fi
        # shellcheck disable=SC2086
        "${ROOT}/run_eval_headless.sh" --dump_location "${out}" --exp_name "eval_s${i}" \
            --task_config "${task_cfg}" --num_shards "${nshards}" --shard_index "${i}" \
            --resume_episode_index "$(( done_n + 1 ))" "${base_args[@]}" ${extra} \
            >> "${out}/console/eval_s${i}.log" 2>&1 &
        running=$(( running + 1 ))
        if [ "${running}" -ge "${MAX_PARALLEL}" ]; then
            wait -n || failed=1
            running=$(( running - 1 ))
        fi
    done
    while [ "${running}" -gt 0 ]; do
        wait -n || failed=1
        running=$(( running - 1 ))
    done
}

failed=0
out_root="${ROOT}/runs/${exp}/seed${seed}"
if [[ "${task}" == *"{split}"* ]]; then
    for split in mini rest; do
        for k in 2 3 4; do
            t=${task//\{split\}/${split}}; t=${t//\{k\}/${k}}
            a=${args//\{split\}/${split}}; a=${a//\{k\}/${k}}
            run_split "${t}" "${out_root}/${split}_k${k}" "${a}"
        done
    done
else
    run_split "${task}" "${out_root}" "${args}"
fi
if [ "${failed}" -ne 0 ]; then
    echo "some shards failed; see ${out_root}/**/console/" >&2
    exit 1
fi
echo "done: ${out_root}"
