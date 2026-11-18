gaffa_add_experiment(gaffa_ffa_sampling_benchmark
  sampling/ffa_sampling_benchmark.cpp
)
gaffa_link_experiment_cuda(gaffa_ffa_sampling_benchmark)

gaffa_add_experiment(gaffa_ffa_graph_benchmark
  graph/ffa_graph_benchmark.cpp
)
gaffa_link_experiment_cuda(gaffa_ffa_graph_benchmark)

gaffa_add_experiment(gaffa_ffa_merge_benchmark merge/ffa_merge_benchmark.cu)
gaffa_link_experiment_cuda(gaffa_ffa_merge_benchmark)
# Only the reference build of this probe needs the actual private kernels.
target_include_directories(gaffa_ffa_merge_benchmark PRIVATE
  "${PROJECT_SOURCE_DIR}/src/gaffa"
)
target_compile_options(gaffa_ffa_merge_benchmark PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)

gaffa_add_experiment(gaffa_ffa_tiling_benchmark tiling/ffa_tiling_benchmark.cpp)
gaffa_link_experiment_cuda(gaffa_ffa_tiling_benchmark)

if(BUILD_TESTING)
  gaffa_add_experiment_test(gaffa_sampling_tests sampling/tests/test_ffa_sampling.cpp)
  target_include_directories(gaffa_sampling_tests PRIVATE sampling)

  gaffa_add_experiment_test(gaffa_graph_tests graph/tests/test_ffa_graph.cpp)
  target_include_directories(gaffa_graph_tests PRIVATE graph)
  gaffa_link_experiment_cuda(gaffa_graph_tests)

  gaffa_add_experiment_test(gaffa_ffa_tiling_tests tiling/test_ffa_tiling.cpp)
  gaffa_link_experiment_cuda(gaffa_ffa_tiling_tests)

  add_test(NAME Experiment.FfaMerge
    COMMAND gaffa_ffa_merge_benchmark --self-test
  )
  set_tests_properties(Experiment.FfaMerge PROPERTIES LABELS experiment)
endif()
