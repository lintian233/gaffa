set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_custom_target(gaffa_experiments)

function(gaffa_add_experiment target)
  add_executable(${target} EXCLUDE_FROM_ALL ${ARGN})
  add_dependencies(gaffa_experiments ${target})
endfunction()

function(gaffa_link_experiment_cuda target)
  target_link_libraries(${target} PRIVATE gaffa_core)
  set_target_properties(${target} PROPERTIES
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    LINKER_LANGUAGE CUDA
  )
endfunction()

function(gaffa_add_experiment_test target)
  gaffa_add_experiment(${target} ${ARGN})
  target_link_libraries(${target} PRIVATE GTest::gtest_main)
  gtest_discover_tests(${target} PROPERTIES LABELS experiment)
endfunction()

add_subdirectory(ffa)
add_subdirectory(whitening)
add_subdirectory(pulse_suite)
