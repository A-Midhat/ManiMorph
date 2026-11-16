#!/bin/bash
# Narval balanced bundles. Capacity still needs a full-workload benchmark.
configure_resources() {
    case "$GRES" in
        gpu:a100:1) bundle_cpus=12; bundle_mem=124; default_mem=48G ;;
        gpu:a100_3g.20gb:1|gpu:a100_4g.20gb:1)
            bundle_cpus=6; bundle_mem=62; default_mem=32G ;;
        gpu:a100_2g.10gb:1) bundle_cpus=3; bundle_mem=31; default_mem=16G ;;
        *) echo "Unsupported Narval GPU profile: $GRES" >&2; return 1 ;;
    esac
    CPUS_PER_TASK=${CPUS_PER_TASK:-$bundle_cpus}
    MEM_REQUEST=${MEM_REQUEST:-$default_mem}
    if ! [[ "$CPUS_PER_TASK" =~ ^[1-9][0-9]*$ ]] ||
        (( CPUS_PER_TASK > bundle_cpus )); then
        echo "$GRES permits at most $bundle_cpus CPUs in this balanced profile" >&2
        return 1
    fi
    if ! [[ "$MEM_REQUEST" =~ ^([1-9][0-9]*)G$ ]] ||
        (( ${BASH_REMATCH[1]:-0} > bundle_mem )); then
        echo "$GRES requires system RAM in integer G, at most ${bundle_mem}G" >&2
        return 1
    fi
}
