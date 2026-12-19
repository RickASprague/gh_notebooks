# Linear probe on frozen DINOv3 / I-JEPA tokens, distilled from SegFormer-B5 (README.md). Subproject of gh_notebooks.
# Inputs are the embed.cityscape caches (/cache/embed/cityscape: tokens + gtFine; /cache/tmp/segformer: teacher
# logits); in the master CMake (~/workspace) they are built by embed.cityscape's targets, which this depends on.
# python/cache.py stays as this repo's standalone way to make the logits; the build uses embed.cityscape.segformer.
# Standalone: cmake -S . -B ~/tmp/cmake/segformer -G Ninja && ninja -C ~/tmp/cmake/segformer <target>
# Targets (prefix gh_notebooks.distillation.segformer):
#   .instantiate      Julia Pkg.instantiate + uv sync (reruns when Project/Manifest/uv.lock change)
#   .final_dino .final_jepa .final_dino_bf16   20-epoch runs with the Optuna-best hparams -> output/weights/probe_*.jld2,
#                                              output/results/val_iou_*.tsv (scripts/final_runs.sh, one step each)
#   .figure           output/results/frame_042.png (src/visualize.jl png mode)
#   .sweep_dino .sweep_jepa   Optuna, 40 trials x 10 epochs; resumes output/logs/optuna.db, so always runs when named
#   gh_notebooks.distillation.segformer = final heads + figure
# Training and figure steps run only when their output is missing (${WORKSPACE_TOOLS}/if_missing.bash): delete the
# output to redo it. Nothing is ALL. Logs: output/logs/<step>.log.
cmake_minimum_required(VERSION 3.20)
project(gh_notebooks.distillation.segformer NONE)

if(NOT DEFINED WORKSPACE_TOOLS)
    if(NOT DEFINED ENV{WORKSPACE_TOOLS})
        message(FATAL_ERROR "WORKSPACE_TOOLS is not set (export WORKSPACE_TOOLS=$HOME/workspace/tools, in ~/.zshenv)")
    endif()
    set(WORKSPACE_TOOLS $ENV{WORKSPACE_TOOLS})
endif()
set(T ${WORKSPACE_TOOLS})
if(NOT TARGET embed.cityscape)                            # standalone: pull the input caches in
    add_subdirectory(/cache/embed/cityscape ${CMAKE_BINARY_DIR}/embed.cityscape)
endif()

set(D ${CMAKE_CURRENT_SOURCE_DIR})
set(W ${D}/output/weights)
set(R ${D}/output/results)
set(L ${D}/output/logs)
find_program(UV uv HINTS $ENV{HOME}/.local/bin REQUIRED)
find_program(JULIA julia REQUIRED)

# ---- envs ---------------------------------------------------------------------------------------------------
set(STAMP ${CMAKE_CURRENT_BINARY_DIR}/instantiate.stamp)
add_custom_command(OUTPUT ${STAMP}
    COMMAND ${T}/logrun.bash ${L}/instantiate.julia.log ${JULIA} --startup-file=no --project=${D} -e "using Pkg; Pkg.instantiate()"
    COMMAND ${T}/logrun.bash ${L}/instantiate.uv.log ${UV} sync --project ${D}
    COMMAND ${CMAKE_COMMAND} -E touch ${STAMP}
    DEPENDS ${D}/Project.toml ${D}/Manifest.toml ${D}/pyproject.toml ${D}/uv.lock
    WORKING_DIRECTORY ${D} COMMENT "segformer: instantiate Julia + uv envs" VERBATIM)
add_custom_target(${PROJECT_NAME}.instantiate DEPENDS ${STAMP})

# ---- final runs (scripts/final_runs.sh, one step per head) ----------------------------------------------------
# run(<step> <tag> <probe.jl args...>)
macro(run step tag)
    add_custom_command(OUTPUT ${W}/probe_${tag}.jld2 ${R}/val_iou_${tag}.tsv
        COMMAND ${T}/if_missing.bash ${W}/probe_${tag}.jld2 ${T}/logrun.bash ${L}/${step}.log src/probe.jl ${ARGN}
        DEPENDS ${STAMP}
        WORKING_DIRECTORY ${D} COMMENT "segformer ${step} (log ${L}/${step}.log)" VERBATIM)
    add_custom_target(${PROJECT_NAME}.${step} DEPENDS ${W}/probe_${tag}.jld2)
    add_dependencies(${PROJECT_NAME}.${step} embed.cityscape embed.cityscape.segformer)
endmacro()
run(final_dino      dino_norm      feat=dino norm=1 epochs=20 η=1.74e-3 λ=3.56e-3 τ=1.05 α=0.9945)
run(final_jepa      jepa_norm      feat=jepa norm=1 epochs=20 η=3.73e-3 λ=3.86e-4 τ=1.00 α=0.763)
run(final_dino_bf16 dino_norm_bf16 feat=dino norm=1 epochs=20 η=1.74e-3 λ=3.56e-3 τ=1.05 α=0.9945 precision=bf16)

# ---- figure -----------------------------------------------------------------------------------------------------
add_custom_command(OUTPUT ${R}/frame_042.png
    COMMAND ${T}/if_missing.bash ${R}/frame_042.png ${T}/logrun.bash ${L}/figure.log
            src/visualize.jl png=${R}/frame_042.png frame=42
    DEPENDS ${W}/probe_dino_norm.jld2 ${W}/probe_jepa_norm.jld2
    WORKING_DIRECTORY ${D} COMMENT "segformer figure frame 42 (log ${L}/figure.log)" VERBATIM)
add_custom_target(${PROJECT_NAME}.figure DEPENDS ${R}/frame_042.png)

# ---- Optuna sweeps (resumable; no single output file, so they run whenever named) -------------------------------
foreach(f dino jepa)
    add_custom_target(${PROJECT_NAME}.sweep_${f}
        COMMAND ${T}/logrun.bash ${L}/sweep_${f}.cmake.log src/sweep.jl feat=${f} trials=40 epochs=10
        DEPENDS ${STAMP} WORKING_DIRECTORY ${D} COMMENT "segformer Optuna sweep ${f}" VERBATIM)
    add_dependencies(${PROJECT_NAME}.sweep_${f} embed.cityscape embed.cityscape.segformer)
endforeach()

add_custom_target(${PROJECT_NAME})
add_dependencies(${PROJECT_NAME} ${PROJECT_NAME}.final_dino ${PROJECT_NAME}.final_jepa
                 ${PROJECT_NAME}.final_dino_bf16 ${PROJECT_NAME}.figure)
