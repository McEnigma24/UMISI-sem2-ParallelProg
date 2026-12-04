#!/bin/bash
source config

run_benchmark=0
compile_args=()
for arg in "$@"; do
    case "$arg" in
        -b) run_benchmark=1; compile_args+=("$arg") ;;
        -c|-t|-l) compile_args+=("$arg") ;;
        *)
            echo "run.sh: nieznana flaga '$arg' (dostępne: -b -c -t -l)" >&2
            exit 1
            ;;
    esac
done

# Wariant "na repo": kontener dostaje dokładnie ten sam mount co dev-env i uruchamia
# binarkę, która już leży w repo. input/, output/ i log/ to te prawdziwe katalogi
# z dysku, więc widać efekty od razu, bez wchodzenia do obrazu.
# Wariant izolowany (wszystko wkopiowane do obrazu) -> docker/run_isolated.sh

./docker/compile.sh "${compile_args[@]}" || exit 1

if [ "$run_benchmark" -eq 1 ]; then
    clear
    create_dir "$DIR_BENCH_RESULTS"
    clear_file "$LOG_run"

    if [ ! -x "$DIR_BUILD/bench.bexe" ]; then
        echo "❌ FAILED - brak $DIR_BUILD/bench.bexe (zbuduj: ./docker/compile.sh -b)"
        exit 1
    fi

    DOCKER_DEV="${DOCKER_IMG_PREFIX}dev-env"

    set +euo pipefail
    docker run --rm \
        "${DOCKER_GPU[@]}" \
        "${DOCKER_HOST_USER[@]}" \
        -v "$(pwd):/workspace" \
        -w /workspace \
        --env LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64" \
        --env MPLCONFIGDIR=/tmp/matplotlib \
        "$DOCKER_DEV" \
        bash -lc "
            set -eo pipefail
            bench_json=\"$DIR_BENCH_RESULTS/bench.json\"
            bench_plot=\"$DIR_BENCH_RESULTS/bench.png\"
            ./build/bench.bexe --benchmark_out=\"\$bench_json\" --benchmark_out_format=json
            python3 scripts/bench_plot.py \"\$bench_json\" \"\$bench_plot\"
        " 2>&1 | tee "$LOG_run"
    bench_status=${PIPESTATUS[0]}
    if [ "$bench_status" -ne 0 ]; then
        echo "❌ FAILED - benchmark w kontenerze (kod $bench_status)"
        exit 1
    fi

    echo -e "\n✅ SUCCESS — JSON: $PATH_BENCH_JSON\n         PNG:  $PATH_BENCH_PLOT"
    for plot_path in "$DIR_BENCH_RESULTS"/bench_*.png; do
        [ -f "$plot_path" ] || continue
        base="$(basename "$plot_path")"
        [ "$base" = "bench_smoke.png" ] && continue
        [ "$base" = "bench.png" ] && continue
        echo "         PNG:  $DIR_ROOT/$plot_path"
    done
    exit 0
fi

# Obraz to gołe runtime-base, czyli to samo środowisko co runner, tylko bez COPY.
# Dzięki temu nie trzeba przebudowywać obrazu po każdej zmianie kodu,
# a binarka i tak startuje wyłącznie na bibliotekach runtime (bez toolchainu).
# DOCKER_IMG_PREFIX
DOCKER_TARGET="runtime-base"
DOCKER_FULL_IMG_NAME="${DOCKER_IMG_PREFIX}${DOCKER_TARGET}"



# BUILD #
clear; # all things before (like compile.sh) - no need for allowing to run after errors, there is nothing to clear
docker build --target "$DOCKER_TARGET" -t "$DOCKER_FULL_IMG_NAME" .
docker image prune -f


# RUN #
clear; # clearing docker build logs
clear_dir "$DIR_OUTPUT";
set +euo pipefail # allowing script to run after errors

if ! ls "$DIR_TARGET"/*.exe > /dev/null 2>&1; then
  echo "❌ FAILED - brak binarki w $DIR_TARGET/ (flaga -l buduje bibliotekę, nie ma czego uruchomić)"
  exit 1
fi

container_id="$(docker run -d \
  "${DOCKER_GPU[@]}" \
  "${DOCKER_HOST_USER[@]}" \
  -v "$(pwd):/workspace" \
  -w /workspace \
  --env LD_LIBRARY_PATH="/workspace/$DIR_BUILD" \
  "$DOCKER_FULL_IMG_NAME" \
  bash -lc "exec ./$DIR_TARGET/*.exe")"

stdbuf -oL docker logs -f "$container_id" 2>&1 | tee "$LOG_run" &
logs_pid=$!

run_status="$(docker wait "$container_id")"
wait "$logs_pid" &>/dev/null

docker rm -f "$container_id" &>/dev/null
docker container prune -f &>/dev/null


echo -en "\n\n" | tee -a "$LOG_run"
if [ "$run_status" -eq 0 ]; then
  echo "✅ SUCCESS" | tee -a "$LOG_run"
  exit 0
else
  echo "❌ FAILED" | tee -a "$LOG_run"
  exit 1
fi
