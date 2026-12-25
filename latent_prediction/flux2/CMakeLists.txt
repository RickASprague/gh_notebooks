# Predict the FLUX.2 VAE latent of an image from frozen DINOv3 / I-JEPA tokens (README.md). Subproject of gh_notebooks.
# Inputs: ImageNet (/data/datasets/imagenet) and the frozen models in the HF cache (/cache/hf).
# Standalone: cmake -S . -B ~/tmp/cmake/flux2 -G Ninja && ninja -C ~/tmp/cmake/flux2 <target>
# Targets (prefix gh_notebooks.latent_prediction.flux2):
#   .instantiate               uv sync + Julia Pkg.instantiate (reruns when Project/Manifest/pyproject/uv.lock change)
#   .train_dino .train_ijepa   20 000 steps x 128 -> output/weights/<encoder>.jls, output/results/r2_<encoder>.txt,
#                              output/logs/<encoder>/ (TensorBoard, log.csv). About 1.2 h and 1.8 h.
#   .figure                    output/results/examples.png
#   .evaluate_dino .evaluate_ijepa   R² of the saved weights on the held-out images (prints; always runs when named)
#   gh_notebooks.latent_prediction.flux2 = both trained predictors + figure
# Training and figure steps run only when their output is missing (${WORKSPACE_TOOLS}/if_missing.bash): delete the
# output to redo it. Nothing is ALL. Logs: output/logs/<step>.log. GPU steps run one at a time.
cmake_minimum_required(VERSION 3.20)
project(gh_notebooks.latent_prediction.flux2 NONE)

if(NOT DEFINED WORKSPACE_TOOLS)
    if(NOT DEFINED ENV{WORKSPACE_TOOLS})
        message(FATAL_ERROR "WORKSPACE_TOOLS is not set (export WORKSPACE_TOOLS=$HOME/workspace/tools, in ~/.zshenv)")
    endif()
    set(WORKSPACE_TOOLS $ENV{WORKSPACE_TOOLS})
endif()
set(T ${WORKSPACE_TOOLS})
set(D ${CMAKE_CURRENT_SOURCE_DIR})
set(W ${D}/output/weights)
set(R ${D}/output/results)
set(L ${D}/output/logs)
find_program(UV uv HINTS $ENV{HOME}/.local/bin REQUIRED)
find_program(JULIA julia REQUIRED)
set_property(GLOBAL APPEND PROPERTY JOB_POOLS latent_flux2_gpu=1)

# ---- envs ---------------------------------------------------------------------------------------------------
# PythonCall precompiles against this project's .venv, so uv runs first.
set(STAMP ${CMAKE_CURRENT_BINARY_DIR}/instantiate.stamp)
add_custom_command(OUTPUT ${STAMP}
    COMMAND ${T}/logrun.bash ${L}/instantiate.uv.log ${UV} sync --project ${D}
    COMMAND ${CMAKE_COMMAND} -E env JULIA_CONDAPKG_BACKEND=Null JULIA_PYTHONCALL_EXE=${D}/.venv/bin/python
            ${T}/logrun.bash ${L}/instantiate.julia.log ${JULIA} --startup-file=no --project=${D} -e "using Pkg; Pkg.instantiate()"
    COMMAND ${CMAKE_COMMAND} -E touch ${STAMP}
    DEPENDS ${D}/Project.toml ${D}/Manifest.toml ${D}/pyproject.toml ${D}/uv.lock
    WORKING_DIRECTORY ${D} COMMENT "flux2: instantiate uv + Julia envs" VERBATIM)
add_custom_target(${PROJECT_NAME}.instantiate DEPENDS ${STAMP})

# ---- training and evaluation ----------------------------------------------------------------------------------
foreach(e dino ijepa)
    add_custom_command(OUTPUT ${W}/${e}.jls
        COMMAND ${T}/if_missing.bash ${W}/${e}.jls ${T}/logrun.bash ${L}/train_${e}.log src/train.jl --encoder ${e}
        DEPENDS ${STAMP} JOB_POOL latent_flux2_gpu
        WORKING_DIRECTORY ${D} COMMENT "flux2 train ${e} (log ${L}/train_${e}.log)" VERBATIM)
    add_custom_target(${PROJECT_NAME}.train_${e} DEPENDS ${W}/${e}.jls)
    add_custom_target(${PROJECT_NAME}.evaluate_${e}
        COMMAND ${T}/logrun.bash ${L}/evaluate_${e}.log src/evaluate.jl --encoder ${e}
        DEPENDS ${W}/${e}.jls JOB_POOL latent_flux2_gpu
        WORKING_DIRECTORY ${D} COMMENT "flux2 evaluate ${e}" VERBATIM)
endforeach()

# ---- figure -----------------------------------------------------------------------------------------------------
add_custom_command(OUTPUT ${R}/examples.png
    COMMAND ${T}/if_missing.bash ${R}/examples.png ${T}/logrun.bash ${L}/figure.log
            src/figure.jl --val 10000,10042,10055,10063,10100,10123 --output ${R}/examples.png
    DEPENDS ${W}/dino.jls ${W}/ijepa.jls JOB_POOL latent_flux2_gpu
    WORKING_DIRECTORY ${D} COMMENT "flux2 figure (log ${L}/figure.log)" VERBATIM)
add_custom_target(${PROJECT_NAME}.figure DEPENDS ${R}/examples.png)

add_custom_target(${PROJECT_NAME})
add_dependencies(${PROJECT_NAME} ${PROJECT_NAME}.train_dino ${PROJECT_NAME}.train_ijepa ${PROJECT_NAME}.figure)
