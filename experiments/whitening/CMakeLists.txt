add_library(gaffa_experiment_whitening INTERFACE)
target_include_directories(gaffa_experiment_whitening INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_compile_options(gaffa_experiment_whitening INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
)

add_library(gaffa_experiment_presto_cuda STATIC EXCLUDE_FROM_ALL presto_cuda.cu)
target_link_libraries(gaffa_experiment_presto_cuda PUBLIC gaffa_experiment_whitening
  gaffa_cuda_memory CUDA::cufft)
target_compile_options(gaffa_experiment_presto_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

gaffa_add_experiment(gaffa_presto_cuda_benchmark presto_cuda_benchmark.cu)
gaffa_link_experiment_cuda(gaffa_presto_cuda_benchmark)
target_link_libraries(gaffa_presto_cuda_benchmark PRIVATE gaffa_experiment_presto_cuda)

set(gaffa_cli_dir "${PROJECT_SOURCE_DIR}/cli/gaffa_search")
gaffa_add_experiment(gaffa_presto_search_reference presto_search_reference.cpp
  "${gaffa_cli_dir}/config.cpp" "${gaffa_cli_dir}/config_yaml.cpp"
  "${gaffa_cli_dir}/cuda_worker.cpp" "${gaffa_cli_dir}/report.cpp"
  "${gaffa_cli_dir}/output.cpp")
gaffa_link_experiment_cuda(gaffa_presto_search_reference)
target_include_directories(gaffa_presto_search_reference PRIVATE "${gaffa_cli_dir}")
target_link_libraries(gaffa_presto_search_reference PRIVATE
  gaffa_experiment_whitening CUDA::cufft yaml-cpp::yaml-cpp)

gaffa_add_experiment(gaffa_presto_whitening_benchmark
  presto_whitening_benchmark.cpp
)
gaffa_link_experiment_cuda(gaffa_presto_whitening_benchmark)
target_link_libraries(gaffa_presto_whitening_benchmark PRIVATE
  gaffa_experiment_whitening CUDA::cufft
)

set(random_walk_sources random_walk.cpp trial_score.cpp)
gaffa_add_experiment(gaffa_random_walk_benchmark
  random_walk_benchmark.cpp ${random_walk_sources}
)
gaffa_link_experiment_cuda(gaffa_random_walk_benchmark)
target_link_libraries(gaffa_random_walk_benchmark PRIVATE
  gaffa_experiment_whitening CUDA::cufft
)

if(BUILD_TESTING)
  add_test(NAME Experiment.PrestoCuda COMMAND gaffa_presto_cuda_benchmark --self-test 0)
  set_tests_properties(Experiment.PrestoCuda PROPERTIES LABELS experiment)
  gaffa_add_experiment_test(gaffa_whitening_tests
    tests/test_presto_whitening.cpp
    tests/presto_reference.cpp
  )
  target_link_libraries(gaffa_whitening_tests PRIVATE gaffa_experiment_whitening)

  add_test(NAME Experiment.PrestoWhitening
    COMMAND gaffa_presto_whitening_benchmark --self-test
  )
  set_tests_properties(Experiment.PrestoWhitening PROPERTIES LABELS experiment)

  gaffa_add_experiment_test(gaffa_random_walk_tests
    tests/test_random_walk.cpp ${random_walk_sources}
  )
  gaffa_link_experiment_cuda(gaffa_random_walk_tests)
  target_link_libraries(gaffa_random_walk_tests PRIVATE gaffa_experiment_whitening)
endif()
