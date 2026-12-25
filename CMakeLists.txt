# gh_notebooks: one subproject per finished study (see CLAUDE.md), each with its own CMakeLists.txt and
# project(gh_notebooks.<path with dots>). Added by the master CMake in ~/workspace; targets are named
# <subproject project()>.<step>. Subprojects without a CMakeLists.txt yet are not listed.
cmake_minimum_required(VERSION 3.20)
project(gh_notebooks NONE)

add_subdirectory(distillation/segformer)   # gh_notebooks.distillation.segformer
add_subdirectory(latent_prediction/flux2)  # gh_notebooks.latent_prediction.flux2
