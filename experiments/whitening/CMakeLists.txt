add_library(gaffa_experiment_whitening INTERFACE)
target_include_directories(gaffa_experiment_whitening INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_compile_options(gaffa_experiment_whitening INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
)

gaffa_add_experiment(gaffa_presto_whitening_benchmark
  presto_whitening_benchmark.cpp
)
gaffa_link_experiment_cuda(gaffa_presto_whitening_benchmark)
target_link_libraries(gaffa_presto_whitening_benchmark PRIVATE
  gaffa_experiment_whitening CUDA::cufft
)

if(BUILD_TESTING)
  gaffa_add_experiment_test(gaffa_whitening_tests
    tests/test_presto_whitening.cpp
    tests/presto_reference.cpp
  )
  target_link_libraries(gaffa_whitening_tests PRIVATE gaffa_experiment_whitening)

  add_test(NAME Experiment.PrestoWhitening
    COMMAND gaffa_presto_whitening_benchmark --self-test
  )
  set_tests_properties(Experiment.PrestoWhitening PROPERTIES LABELS experiment)
endif()
