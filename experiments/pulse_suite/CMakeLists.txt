gaffa_add_experiment(gaffa_pulse_injection_benchmark
  pulse_injection_benchmark.cpp
)
gaffa_link_experiment_cuda(gaffa_pulse_injection_benchmark)
target_link_libraries(gaffa_pulse_injection_benchmark PRIVATE
  gaffa_experiment_whitening CUDA::cufft
)

gaffa_add_experiment(gaffa_pulse_suite_benchmark
  pulse_suite_benchmark.cpp detection_probe.cu ../whitening/random_walk.cpp ../whitening/trial_score.cpp
)
gaffa_link_experiment_cuda(gaffa_pulse_suite_benchmark)
target_link_libraries(gaffa_pulse_suite_benchmark PRIVATE
  gaffa_experiment_presto_cuda yaml-cpp::yaml-cpp
)

if(BUILD_TESTING)
  gaffa_add_experiment_test(gaffa_injection_tests tests/test_pulse_injection.cpp)
  target_include_directories(gaffa_injection_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
  )

  gaffa_add_experiment_test(gaffa_pulse_suite_tests tests/test_pulse_suite.cpp)
  target_include_directories(gaffa_pulse_suite_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
  )

  add_test(NAME Experiment.PulseInjection
    COMMAND gaffa_pulse_injection_benchmark --self-test
  )
  add_test(NAME Experiment.PulseSuite
    COMMAND gaffa_pulse_suite_benchmark --self-test
  )
  add_test(NAME Experiment.PulseSuitePython
    COMMAND "${Python_EXECUTABLE}" -m pytest -q "${CMAKE_CURRENT_SOURCE_DIR}/tests"
  )
  set_tests_properties(
    Experiment.PulseInjection Experiment.PulseSuite Experiment.PulseSuitePython
    PROPERTIES LABELS experiment
  )
endif()
