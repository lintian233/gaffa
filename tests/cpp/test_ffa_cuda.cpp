#include "gaffa/ffa_cuda.h"

#include "gaffa/cuda_memory.h"
#include "gaffa/ffa.h"
#include "gaffa/ffa_plan.h"
#include "gaffa/preprocessing_cuda.h"
#include "gaffa/time_series.h"
#include "gaffa/vector_add.hpp"

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

gaffa::FfaSearchTask make_task(double downsample_factor,
                               std::size_t prepared_nsamples,
                               std::size_t rows,
                               std::size_t rows_eval,
                               std::size_t bins) {
  return gaffa::FfaSearchTask{
      .downsample_factor = downsample_factor,
      .effective_tsamp = downsample_factor,
      .prepared_nsamples = prepared_nsamples,
      .bins = bins,
      .rows = rows,
      .rows_eval = rows_eval,
      .period_begin = downsample_factor * static_cast<double>(bins),
      .period_end = downsample_factor * static_cast<double>(bins + 1),
  };
}

gaffa::FfaSearchPlan valid_plan() {
  return gaffa::FfaSearchPlan{
      .observation = {.nsamples = 2048, .tsamp_seconds = 1.0},
      .tasks = {
          make_task(1.0, 2048, 16, 16, 64),
          make_task(2.0, 1024, 8, 8, 128),
      },
      .width_trials = {1, 2, 3},
  };
}

gaffa::FfaSearchPlan reduction_boundary_plan() {
  return {
      .observation = {.nsamples = 4096, .tsamp_seconds = 1.0},
      .tasks = {make_task(1.0, 4096, 128, 128, 32)},
      .width_trials = {1},
  };
}

gaffa::FfaSearchPlan grouped_plan() {
  return gaffa::FfaSearchPlan{
      .observation = {.nsamples = 64, .tsamp_seconds = 1.0},
      .tasks = {
          make_task(1.0, 64, 4, 4, 8),
          make_task(2.0, 32, 4, 4, 8),
          make_task(1.0, 64, 8, 8, 8),
      },
      .width_trials = {1, 2, 4},
  };
}

bool has_cuda_device() {
  return gaffa::cuda_device_count() != 0;
}

gaffa::CudaSpan<float> fake_cuda_span(float* data,
                                      std::size_t count,
                                      int device_id = 0) {
  return gaffa::CudaSpan<float>{
      .data = data,
      .count = count,
      .device_id = device_id,
  };
}

std::vector<float> prepare_on_cuda(const std::vector<float>& input,
                                   std::size_t nseries,
                                   std::size_t nsamples,
                                   const gaffa::FfaSearchTask& task,
                                   gaffa::CudaLaunchOptions options = {}) {
  gaffa::CudaDeviceBuffer<float> device_input(input.size());
  cudaMemcpy(device_input.data(), input.data(), input.size() * sizeof(float),
             cudaMemcpyHostToDevice);

  const std::size_t output_size = nseries * task.prepared_nsamples;
  gaffa::CudaDeviceBuffer<float> device_output(output_size);
  gaffa::prepare_ffa_input_cuda(
      gaffa::CudaTimeSeriesBatchView{
          .data = device_input.data(),
          .nseries = nseries,
          .nsamples = nsamples,
          .device_id = options.device_id,
      },
      task, device_output.as_span(options.device_id), options);

  std::vector<float> output(output_size);
  cudaMemcpy(output.data(), device_output.data(), output.size() * sizeof(float),
             cudaMemcpyDeviceToHost);
  return output;
}

std::vector<float> expected_prepared(const std::vector<float>& input,
                                     std::size_t nseries,
                                     std::size_t nsamples,
                                     double factor) {
  std::vector<float> expected;
  const std::size_t prepared_nsamples =
      factor == 1.0 ? nsamples : gaffa::downsampled_size(nsamples, factor);
  expected.reserve(nseries * prepared_nsamples);
  for (std::size_t series = 0; series < nseries; ++series) {
    const auto row = std::span<const float>(input).subspan(
        series * nsamples, nsamples);
    if (factor == 1.0) {
      expected.insert(expected.end(), row.begin(), row.end());
    } else {
      const auto downsampled = gaffa::downsample_weighted_sum_cpu(row, factor);
      expected.insert(expected.end(), downsampled.begin(), downsampled.end());
    }
  }
  return expected;
}

std::vector<float> transform_on_cuda(const std::vector<float>& input,
                                     std::size_t nseries,
                                     gaffa::FfaTransformShape shape,
                                     gaffa::CudaLaunchOptions options = {}) {
  gaffa::CudaDeviceBuffer<float> device_input(input.size());
  cudaMemcpy(device_input.data(), input.data(), input.size() * sizeof(float),
             cudaMemcpyHostToDevice);

  const std::size_t series_elements = shape.rows * shape.bins;
  const std::size_t output_size = nseries * series_elements;
  gaffa::CudaDeviceBuffer<float> device_scratch(output_size);
  gaffa::CudaDeviceBuffer<float> device_output(output_size);
  gaffa::ffa_transform_block_cuda(
      gaffa::CudaFfaInput{
          .data = device_input.data(),
          .nseries = nseries,
          .nsamples = series_elements,
          .stride = series_elements,
          .shape = shape,
          .device_id = options.device_id,
      },
      gaffa::CudaFfaBuffer{
          .data = device_scratch.data(),
          .nseries = nseries,
          .stride = series_elements,
          .shape = shape,
          .device_id = options.device_id,
      },
      gaffa::CudaFfaBuffer{
          .data = device_output.data(),
          .nseries = nseries,
          .stride = series_elements,
          .shape = shape,
          .device_id = options.device_id,
      },
      options);

  std::vector<float> output(output_size);
  cudaMemcpy(output.data(), device_output.data(), output.size() * sizeof(float),
             cudaMemcpyDeviceToHost);
  return output;
}

std::vector<float> transform_with_program_on_cuda(
    const gaffa::CudaFfaProgram& program,
    std::size_t group_index,
    std::size_t task_index,
    const std::vector<float>& input,
    std::size_t nseries,
    gaffa::FfaTransformShape shape,
    gaffa::CudaLaunchOptions options = {}) {
  gaffa::CudaDeviceBuffer<float> device_input(input.size());
  cudaMemcpy(device_input.data(), input.data(), input.size() * sizeof(float),
             cudaMemcpyHostToDevice);

  const std::size_t series_elements = shape.rows * shape.bins;
  const std::size_t output_size = nseries * series_elements;
  gaffa::CudaDeviceBuffer<float> device_scratch(output_size);
  gaffa::CudaDeviceBuffer<float> device_output(output_size);
  gaffa::ffa_transform_block_cuda(
      program, group_index, task_index,
      gaffa::CudaFfaInput{
          .data = device_input.data(),
          .nseries = nseries,
          .nsamples = series_elements,
          .stride = series_elements,
          .shape = shape,
          .device_id = program.device_id(),
      },
      gaffa::CudaFfaBuffer{
          .data = device_scratch.data(),
          .nseries = nseries,
          .stride = series_elements,
          .shape = shape,
          .device_id = program.device_id(),
      },
      gaffa::CudaFfaBuffer{
          .data = device_output.data(),
          .nseries = nseries,
          .stride = series_elements,
          .shape = shape,
          .device_id = program.device_id(),
      },
      options);

  std::vector<float> output(output_size);
  cudaMemcpy(output.data(), device_output.data(), output.size() * sizeof(float),
             cudaMemcpyDeviceToHost);
  return output;
}

std::vector<float> expected_transform(const std::vector<float>& input,
                                      std::size_t nseries,
                                      gaffa::FfaTransformShape shape) {
  const std::size_t series_elements = shape.rows * shape.bins;
  std::vector<float> expected(input.size());
  std::vector<float> scratch(series_elements);
  for (std::size_t series = 0; series < nseries; ++series) {
    const auto input_series = std::span<const float>(input).subspan(
        series * series_elements, series_elements);
    auto output_series =
        std::span<float>(expected).subspan(series * series_elements,
                                           series_elements);
    gaffa::ffa_transform_block_cpu(input_series, shape, scratch, output_series);
  }
  return expected;
}

void expect_transform_matches_cpu(const std::vector<float>& input,
                                  std::size_t nseries,
                                  gaffa::FfaTransformShape shape) {
  const auto output = transform_on_cuda(input, nseries, shape);
  const auto expected = expected_transform(input, nseries, shape);
  ASSERT_EQ(output.size(), expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    EXPECT_FLOAT_EQ(output[index], expected[index]) << "index=" << index;
  }
}

const gaffa::CudaFfaPrepareGroup* find_group(
    const gaffa::CudaFfaExecutionPlan& plan,
    double downsample_factor) {
  const auto group = std::find_if(
      plan.groups().begin(), plan.groups().end(),
      [&](const gaffa::CudaFfaPrepareGroup& candidate) {
        return candidate.prepare_key.downsample_factor == downsample_factor;
      });
  if (group == plan.groups().end()) {
    return nullptr;
  }
  return &*group;
}

}  // namespace

TEST(FfaCuda, CompilesExecutionPlanGroupedByDownsampleFactor) {
  const auto compiled = gaffa::make_ffa_cuda_execution_plan(grouped_plan());

  ASSERT_EQ(compiled.groups().size(), 2);
  ASSERT_NE(find_group(compiled, 1.0), nullptr);
  ASSERT_NE(find_group(compiled, 2.0), nullptr);
  EXPECT_EQ(find_group(compiled, 1.0)->prepare_key.input_nsamples, 64);
  EXPECT_EQ(find_group(compiled, 2.0)->prepare_key.input_nsamples, 64);
  EXPECT_EQ(find_group(compiled, 1.0)->tasks.size(), 2);
  EXPECT_EQ(find_group(compiled, 2.0)->tasks.size(), 1);
}

TEST(FfaCuda, ExecutionPlanTracksPreparedSizes) {
  const auto compiled = gaffa::make_ffa_cuda_execution_plan(grouped_plan());

  ASSERT_NE(find_group(compiled, 1.0), nullptr);
  ASSERT_NE(find_group(compiled, 2.0), nullptr);
  EXPECT_EQ(find_group(compiled, 1.0)->prepared_nsamples, 64);
  EXPECT_EQ(find_group(compiled, 2.0)->prepared_nsamples, 32);
  EXPECT_EQ(compiled.max_prepared_nsamples(), 64);
  EXPECT_EQ(compiled.max_transform_elements(), 64);
}

TEST(FfaCuda, ExecutionPlanTracksTaskShapeAndElements) {
  const auto plan = grouped_plan();
  const auto compiled = gaffa::make_ffa_cuda_execution_plan(plan);

  const auto* group = find_group(compiled, 1.0);
  ASSERT_NE(group, nullptr);
  ASSERT_EQ(group->tasks.size(), 2);
  EXPECT_EQ(group->tasks[0].shape.rows, plan.tasks[0].rows);
  EXPECT_EQ(group->tasks[0].shape.bins, plan.tasks[0].bins);
  EXPECT_EQ(group->tasks[0].transform_elements,
            plan.tasks[0].rows * plan.tasks[0].bins);
  EXPECT_EQ(group->tasks[1].shape.rows, plan.tasks[2].rows);
  EXPECT_EQ(group->tasks[1].shape.bins, plan.tasks[2].bins);
  EXPECT_EQ(group->tasks[1].transform_elements,
            plan.tasks[2].rows * plan.tasks[2].bins);
}

TEST(FfaCuda, ExecutionPlanCountsAllTaskDetectionSlotsInPrepareGroup) {
  const auto compiled = gaffa::make_ffa_cuda_execution_plan(grouped_plan());

  const auto* group = find_group(compiled, 1.0);
  ASSERT_NE(group, nullptr);
  EXPECT_EQ(group->detection_slots_per_series, 4 * 3 + 8 * 3);
  EXPECT_EQ(compiled.max_detection_slots_per_series(), 36);
}

TEST(FfaCuda, CompileExecutionPlanRejectsInvalidPlan) {
  EXPECT_THROW((void)gaffa::make_ffa_cuda_execution_plan(gaffa::FfaSearchPlan{}),
               std::invalid_argument);

  auto plan = grouped_plan();
  plan.width_trials.clear();
  EXPECT_THROW((void)gaffa::make_ffa_cuda_execution_plan(plan),
               std::invalid_argument);

  plan = grouped_plan();
  plan.tasks.front().rows = 0;
  EXPECT_THROW((void)gaffa::make_ffa_cuda_execution_plan(plan),
               std::invalid_argument);

  plan = grouped_plan();
  plan.tasks.front().bins = 1;
  EXPECT_THROW((void)gaffa::make_ffa_cuda_execution_plan(plan),
               std::invalid_argument);

  plan = grouped_plan();
  plan.tasks.front().prepared_nsamples = 0;
  EXPECT_THROW((void)gaffa::make_ffa_cuda_execution_plan(plan),
               std::invalid_argument);

  plan = grouped_plan();
  plan.tasks[1].prepared_nsamples = 31;
  EXPECT_THROW((void)gaffa::make_ffa_cuda_execution_plan(plan),
               std::invalid_argument);

  plan = grouped_plan();
  plan.tasks.front().rows = 9;
  EXPECT_THROW((void)gaffa::make_ffa_cuda_execution_plan(plan),
               std::invalid_argument);

  plan = grouped_plan();
  plan.tasks.front().downsample_factor = 0.0;
  EXPECT_THROW((void)gaffa::make_ffa_cuda_execution_plan(plan),
               std::invalid_argument);

  plan = grouped_plan();
  plan.tasks.front().downsample_factor =
      std::numeric_limits<double>::infinity();
  EXPECT_THROW((void)gaffa::make_ffa_cuda_execution_plan(plan),
               std::invalid_argument);

  plan = grouped_plan();
  plan.tasks.front().downsample_factor =
      std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW((void)gaffa::make_ffa_cuda_execution_plan(plan),
               std::invalid_argument);
}

TEST(FfaCuda, ExecutionPlanRejectsPreparedLengthInconsistentWithObservation) {
  auto plan = grouped_plan();
  plan.tasks.back().prepared_nsamples = 128;
  plan.tasks.back().rows = 16;

  EXPECT_THROW((void)gaffa::make_ffa_cuda_execution_plan(plan),
               std::invalid_argument);
}

TEST(FfaCuda, ExecutionPlanPreservesRiptidePrepareReuseContract) {
  constexpr std::size_t nsamples = 4096;
  const auto logical_plan = gaffa::make_riptide_ffa_plan(
      nsamples, 1.0,
      gaffa::RiptideFfaPlanOptions{
          .period_min = 32.0,
          .period_max = 256.0,
          .bins_min = 8,
          .bins_max = 16,
          .min_periods = 2,
      });
  const auto execution_plan =
      gaffa::make_ffa_cuda_execution_plan(logical_plan);

  ASSERT_FALSE(execution_plan.groups().empty());
  for (const auto& group : execution_plan.groups()) {
    EXPECT_EQ(group.prepare_key.input_nsamples, nsamples);
    ASSERT_FALSE(group.tasks.empty());
    for (const auto& task : group.tasks) {
      EXPECT_EQ(execution_plan.observation().nsamples,
                group.prepare_key.input_nsamples);
      EXPECT_EQ(task.task.downsample_factor,
                group.prepare_key.downsample_factor);
      EXPECT_EQ(task.task.prepared_nsamples, group.prepared_nsamples);
    }
  }
}

TEST(FfaCuda, ProgramRejectsInvalidOptionsBeforeCudaAllocation) {
  const auto execution_plan =
      gaffa::make_ffa_cuda_execution_plan(grouped_plan());

  EXPECT_THROW(
      (void)gaffa::CudaFfaProgram(
          execution_plan, gaffa::CudaFfaProgramOptions{.device_id = -1}),
      std::invalid_argument);
}

TEST(FfaCuda, ProgramExposesExecutionPlan) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const auto plan = grouped_plan();
  const auto expected = gaffa::make_ffa_cuda_execution_plan(plan);
  const gaffa::CudaFfaProgram program(plan);

  EXPECT_EQ(program.device_id(), 0);
  EXPECT_TRUE(program.prepared());
  EXPECT_EQ(program.execution_plan().groups().size(),
            expected.groups().size());
  EXPECT_EQ(program.execution_plan().max_prepared_nsamples(),
            expected.max_prepared_nsamples());
  EXPECT_EQ(program.execution_plan().max_transform_elements(),
            expected.max_transform_elements());
  EXPECT_GT(program.device_metadata_bytes(), 0);
  ASSERT_EQ(program.execution_plan().groups().size(), 2);
  EXPECT_EQ(program.execution_plan().groups()[0].tasks.size(), 2);
  EXPECT_EQ(program.execution_plan().groups()[1].tasks.size(), 1);
}

TEST(FfaCuda, UnpreparedProgramRejectsPlanDependentOperations) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  gaffa::CudaFfaProgram program(
      gaffa::CudaFfaProgramOptions{.device_id = 0});

  EXPECT_FALSE(program.empty());
  EXPECT_FALSE(program.prepared());
  EXPECT_EQ(program.device_id(), 0);
  EXPECT_THROW((void)program.execution_plan(), std::logic_error);
  EXPECT_THROW((void)program.workspace_shape(), std::logic_error);
  EXPECT_THROW((void)program.device_metadata_bytes(), std::logic_error);

  EXPECT_THROW(
      (void)gaffa::search_ffa_raw_batch_cuda(
          program,
          gaffa::CudaTimeSeriesBatchView{
              .data = nullptr,
              .nseries = 1,
              .nsamples = 64,
              .device_id = 0,
          }),
      std::logic_error);
}

TEST(FfaCuda, PrepareMakesProgramSearchableAndClearReleasesPlan) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const auto plan = grouped_plan();
  gaffa::CudaFfaProgram program(
      gaffa::CudaFfaProgramOptions{.device_id = 0},
      gaffa::CudaFfaExecutionOptions{.series_tile_size = 2});

  program.prepare(plan);
  ASSERT_TRUE(program.prepared());
  EXPECT_EQ(program.execution_plan().observation().nsamples,
            plan.observation.nsamples);
  EXPECT_GT(program.device_metadata_bytes(), 0);

  program.clear();
  EXPECT_FALSE(program.prepared());
  EXPECT_THROW((void)program.execution_plan(), std::logic_error);
  EXPECT_THROW((void)program.workspace_shape(), std::logic_error);

  program.prepare(plan);
  EXPECT_TRUE(program.prepared());
  EXPECT_EQ(program.execution_plan().groups().size(), 2);
}

TEST(FfaCuda, PreparingIdenticalPlanReusesProgramShape) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const auto plan = grouped_plan();
  gaffa::CudaFfaProgram program(
      gaffa::CudaFfaProgramOptions{.device_id = 0},
      gaffa::CudaFfaExecutionOptions{.series_tile_size = 2});

  program.prepare(plan);
  const std::size_t metadata_bytes = program.device_metadata_bytes();
  const auto workspace = program.workspace_shape();

  program.prepare(plan);

  EXPECT_TRUE(program.prepared());
  EXPECT_EQ(program.device_metadata_bytes(), metadata_bytes);
  EXPECT_EQ(program.workspace_shape().prepared_bytes, workspace.prepared_bytes);
  EXPECT_EQ(program.workspace_shape().scratch_bytes, workspace.scratch_bytes);
  EXPECT_EQ(program.workspace_shape().output_bytes, workspace.output_bytes);
}

TEST(FfaCuda, PreparingDifferentPlanIsAnExplicitResourceTransition) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  gaffa::CudaFfaProgram program(
      gaffa::CudaFfaProgramOptions{.device_id = 0},
      gaffa::CudaFfaExecutionOptions{.series_tile_size = 1});
  program.prepare(grouped_plan());
  ASSERT_EQ(program.execution_plan().observation().nsamples, 64);

  program.prepare(valid_plan());
  EXPECT_TRUE(program.prepared());
  EXPECT_EQ(program.execution_plan().observation().nsamples, 2048);
  EXPECT_EQ(program.execution_plan().groups().size(), 2);
}

TEST(FfaCuda, SmallerPlanReusesWorkspaceCapacityAndSearchesCorrectly) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const auto larger_plan = valid_plan();
  const auto smaller_plan = grouped_plan();
  gaffa::CudaFfaProgram program(
      gaffa::CudaFfaProgramOptions{.device_id = 0},
      gaffa::CudaFfaExecutionOptions{.series_tile_size = 1});

  program.prepare(larger_plan);
  const auto capacity = program.workspace_shape();

  program.prepare(smaller_plan);

  EXPECT_EQ(program.workspace_shape().prepared_bytes, capacity.prepared_bytes);
  EXPECT_EQ(program.workspace_shape().scratch_bytes, capacity.scratch_bytes);
  EXPECT_EQ(program.workspace_shape().output_bytes, capacity.output_bytes);
  EXPECT_EQ(program.workspace_shape().detection_compact_bytes,
            capacity.detection_compact_bytes);
  EXPECT_EQ(program.execution_plan().observation().nsamples,
            smaller_plan.observation.nsamples);

  std::vector<float> host_input(smaller_plan.observation.nsamples);
  for (std::size_t index = 0; index < host_input.size(); ++index) {
    host_input[index] = static_cast<float>((index * 17 + 3) % 23) - 11.0F;
  }
  gaffa::CudaDeviceBuffer<float> device_input(host_input.size());
  ASSERT_EQ(cudaMemcpy(device_input.data(), host_input.data(),
                       device_input.bytes(), cudaMemcpyHostToDevice),
            cudaSuccess);

  const gaffa::FfaSearchOptions options{.snr_threshold = -1000000.0F};
  const auto actual = gaffa::search_ffa_raw_cuda(
      program,
      static_cast<const gaffa::CudaDeviceBuffer<float>&>(device_input)
          .as_span(0),
      options);
  const auto expected = gaffa::search_ffa_raw_cpu(
      std::span<const float>(host_input), smaller_plan, options);

  ASSERT_EQ(actual.peaks.size(), expected.peaks.size());
  for (std::size_t index = 0; index < expected.peaks.size(); ++index) {
    EXPECT_EQ(actual.peaks[index].shift, expected.peaks[index].shift);
    EXPECT_EQ(actual.peaks[index].phase, expected.peaks[index].phase);
    EXPECT_EQ(actual.peaks[index].width_index,
              expected.peaks[index].width_index);
    EXPECT_FLOAT_EQ(actual.peaks[index].snr, expected.peaks[index].snr);
  }
}

TEST(FfaCuda, InvalidPreparePreservesTheActiveProgram) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  gaffa::CudaFfaProgram program(
      gaffa::CudaFfaProgramOptions{.device_id = 0},
      gaffa::CudaFfaExecutionOptions{.series_tile_size = 1});
  const auto active_plan = valid_plan();
  program.prepare(active_plan);
  const auto active_nsamples =
      program.execution_plan().observation().nsamples;
  const auto active_metadata_bytes = program.device_metadata_bytes();

  auto invalid_plan = active_plan;
  invalid_plan.tasks.front().rows = 0;
  EXPECT_THROW(program.prepare(invalid_plan), std::invalid_argument);

  EXPECT_TRUE(program.prepared());
  EXPECT_EQ(program.execution_plan().observation().nsamples,
            active_nsamples);
  EXPECT_EQ(program.device_metadata_bytes(), active_metadata_bytes);
}

TEST(FfaCuda, PreparedProgramSearchMatchesCpu) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const auto plan = valid_plan();
  std::vector<float> host_input(plan.observation.nsamples);
  for (std::size_t index = 0; index < host_input.size(); ++index) {
    host_input[index] = static_cast<float>((index * 13 + 7) % 31) - 15.0F;
  }

  gaffa::CudaDeviceBuffer<float> device_input(host_input.size());
  ASSERT_EQ(cudaMemcpy(device_input.data(), host_input.data(),
                       device_input.bytes(), cudaMemcpyHostToDevice),
            cudaSuccess);

  gaffa::CudaFfaProgram program(
      gaffa::CudaFfaProgramOptions{.device_id = 0},
      gaffa::CudaFfaExecutionOptions{.series_tile_size = 1});
  program.prepare(plan);

  const gaffa::FfaSearchOptions options{.snr_threshold = -1000000.0F};
  const auto actual = gaffa::search_ffa_raw_cuda(
      program,
      static_cast<const gaffa::CudaDeviceBuffer<float>&>(device_input)
          .as_span(0),
      options);
  const auto expected =
      gaffa::search_ffa_raw_cpu(std::span<const float>(host_input), plan,
                                options);

  ASSERT_EQ(actual.peaks.size(), expected.peaks.size());
  for (std::size_t index = 0; index < expected.peaks.size(); ++index) {
    EXPECT_EQ(actual.peaks[index].shift, expected.peaks[index].shift);
    EXPECT_EQ(actual.peaks[index].phase, expected.peaks[index].phase);
    EXPECT_EQ(actual.peaks[index].width_index,
              expected.peaks[index].width_index);
    EXPECT_FLOAT_EQ(actual.peaks[index].snr, expected.peaks[index].snr);
  }
}

TEST(FfaCuda, ProgramAcceptsExecutionPlanAndSurvivesMove) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  gaffa::CudaFfaProgram source(
      gaffa::make_ffa_cuda_execution_plan(grouped_plan()));
  gaffa::CudaFfaProgram program(std::move(source));

  EXPECT_TRUE(source.empty());
  EXPECT_FALSE(program.empty());
  EXPECT_THROW((void)source.execution_plan(), std::logic_error);
  EXPECT_EQ(program.execution_plan().groups().size(), 2);

  const auto shape = program.execution_plan().groups()[0].tasks[0].shape;
  const std::vector<float> input{
      1, 2, 3, 4, 5, 6, 7, 8,
      8, 7, 6, 5, 4, 3, 2, 1,
      2, 4, 6, 8, 10, 12, 14, 16,
      16, 14, 12, 10, 8, 6, 4, 2,
  };
  const auto output = transform_with_program_on_cuda(program, 0, 0, input, 1,
                                                      shape);
  EXPECT_EQ(output, expected_transform(input, 1, shape));
}

TEST(FfaCuda, ProgramTransformMatchesCpu) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const auto plan = grouped_plan();
  const gaffa::CudaFfaProgram program(plan);
  const auto shape = program.execution_plan().groups()[0].tasks[1].shape;
  const std::size_t nseries = 2;
  std::vector<float> input(nseries * shape.rows * shape.bins);
  for (std::size_t index = 0; index < input.size(); ++index) {
    input[index] = static_cast<float>((index * 11 + 5) % 29) - 14.0F;
  }

  const auto output =
      transform_with_program_on_cuda(program, 0, 1, input, nseries, shape);
  const auto expected = expected_transform(input, nseries, shape);
  ASSERT_EQ(output.size(), expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    EXPECT_FLOAT_EQ(output[index], expected[index]) << "index=" << index;
  }
}

TEST(FfaCuda, ProgramSharedSubtreeTransformMatchesCpuForOddRows) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  constexpr std::size_t rows = 17;
  constexpr std::size_t bins = 180;
  constexpr std::size_t nseries = 2;
  const gaffa::FfaSearchPlan plan{
      .observation = {.nsamples = rows * bins, .tsamp_seconds = 1.0},
      .tasks = {
          make_task(1.0, rows * bins, rows, rows, bins),
      },
      .width_trials = {1, 2, 4, 8},
  };
  const gaffa::CudaFfaProgram program(plan);
  std::vector<float> input(nseries * rows * bins);
  for (std::size_t index = 0; index < input.size(); ++index) {
    input[index] = static_cast<float>((index * 19 + 7) % 43) - 21.0F;
  }

  const auto shape = program.execution_plan().groups()[0].tasks[0].shape;
  const auto output =
      transform_with_program_on_cuda(program, 0, 0, input, nseries, shape);
  const auto expected = expected_transform(input, nseries, shape);
  ASSERT_EQ(output.size(), expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    EXPECT_FLOAT_EQ(output[index], expected[index]) << "index=" << index;
  }
}

TEST(FfaCuda, ProgramSharedSubtreeTransformMatchesCpuForLargeBins) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  constexpr std::size_t rows = 9;
  constexpr std::size_t bins = 512;
  const gaffa::FfaSearchPlan plan{
      .observation = {.nsamples = rows * bins, .tsamp_seconds = 1.0},
      .tasks = {
          make_task(1.0, rows * bins, rows, rows, bins),
      },
      .width_trials = {1, 2, 4, 8},
  };
  const gaffa::CudaFfaProgram program(plan);
  std::vector<float> input(rows * bins);
  for (std::size_t index = 0; index < input.size(); ++index) {
    input[index] = static_cast<float>((index * 23 + 3) % 47) - 23.0F;
  }

  const auto shape = program.execution_plan().groups()[0].tasks[0].shape;
  const auto output = transform_with_program_on_cuda(program, 0, 0, input, 1,
                                                      shape);
  const auto expected = expected_transform(input, 1, shape);
  ASSERT_EQ(output.size(), expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    EXPECT_FLOAT_EQ(output[index], expected[index]) << "index=" << index;
  }
}

TEST(FfaCuda, ProgramAdaptiveSharedSubtreeTransformMatchesCpu) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  constexpr std::size_t rows = 256;
  constexpr std::size_t bins = 256;
  constexpr std::size_t nseries = 2;
  const gaffa::FfaSearchPlan plan{
      .observation = {.nsamples = rows * bins, .tsamp_seconds = 1.0},
      .tasks = {
          make_task(1.0, rows * bins, rows, rows, bins),
      },
      .width_trials = {1, 2, 4, 8},
  };
  const gaffa::CudaFfaProgram program(plan);
  std::vector<float> input(nseries * rows * bins);
  for (std::size_t index = 0; index < input.size(); ++index) {
    input[index] = static_cast<float>((index * 29 + 11) % 61) - 30.0F;
  }

  const auto shape = program.execution_plan().groups()[0].tasks[0].shape;
  const auto output =
      transform_with_program_on_cuda(program, 0, 0, input, nseries, shape);
  const auto expected = expected_transform(input, nseries, shape);
  ASSERT_EQ(output.size(), expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    EXPECT_FLOAT_EQ(output[index], expected[index]) << "index=" << index;
  }
}

TEST(FfaCuda, ProgramTransformAcceptsExplicitStream) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  const auto plan = grouped_plan();
  const gaffa::CudaFfaProgram program(plan);
  const auto shape = program.execution_plan().groups()[1].tasks[0].shape;
  const std::size_t nseries = 2;
  std::vector<float> input(nseries * shape.rows * shape.bins);
  for (std::size_t index = 0; index < input.size(); ++index) {
    input[index] = static_cast<float>((index * 13 + 7) % 31) - 15.0F;
  }

  const auto output = transform_with_program_on_cuda(
      program, 1, 0, input, nseries, shape,
      gaffa::CudaLaunchOptions{
          .stream = stream,
      });
  const auto expected = expected_transform(input, nseries, shape);
  ASSERT_EQ(output.size(), expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    EXPECT_FLOAT_EQ(output[index], expected[index]) << "index=" << index;
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(FfaCuda, ProgramTransformSupportsAsyncReturn) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  const auto plan = grouped_plan();
  const gaffa::CudaFfaProgram program(plan);
  const auto shape = program.execution_plan().groups()[0].tasks[0].shape;
  const std::size_t nseries = 2;
  const std::size_t series_elements = shape.rows * shape.bins;
  std::vector<float> input(nseries * series_elements);
  for (std::size_t index = 0; index < input.size(); ++index) {
    input[index] = static_cast<float>((index * 17 + 3) % 37) - 18.0F;
  }

  gaffa::CudaDeviceBuffer<float> device_input(input.size());
  cudaMemcpy(device_input.data(), input.data(), input.size() * sizeof(float),
             cudaMemcpyHostToDevice);
  gaffa::CudaDeviceBuffer<float> device_scratch(input.size());
  gaffa::CudaDeviceBuffer<float> device_output(input.size());

  gaffa::ffa_transform_block_cuda(
      program, 0, 0,
      gaffa::CudaFfaInput{
          .data = device_input.data(),
          .nseries = nseries,
          .nsamples = series_elements,
          .stride = series_elements,
          .shape = shape,
          .device_id = 0,
      },
      gaffa::CudaFfaBuffer{
          .data = device_scratch.data(),
          .nseries = nseries,
          .stride = series_elements,
          .shape = shape,
          .device_id = 0,
      },
      gaffa::CudaFfaBuffer{
          .data = device_output.data(),
          .nseries = nseries,
          .stride = series_elements,
          .shape = shape,
          .device_id = 0,
      },
      gaffa::CudaLaunchOptions{
          .stream = stream,
          .synchronize_after_call = false,
      });

  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<float> output(input.size());
  cudaMemcpy(output.data(), device_output.data(), output.size() * sizeof(float),
             cudaMemcpyDeviceToHost);
  const auto expected = expected_transform(input, nseries, shape);
  ASSERT_EQ(output.size(), expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    EXPECT_FLOAT_EQ(output[index], expected[index]) << "index=" << index;
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(FfaCuda, ProgramTransformRejectsInvalidArguments) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const gaffa::CudaFfaProgram program(grouped_plan());
  float fake_data = 0.0F;
  float fake_scratch = 0.0F;
  float fake_output = 0.0F;
  const auto shape = program.execution_plan().groups()[0].tasks[0].shape;
  const auto input = gaffa::CudaFfaInput{
      .data = &fake_data,
      .nseries = 1,
      .nsamples = shape.rows * shape.bins,
      .stride = shape.rows * shape.bins,
      .shape = shape,
      .device_id = 0,
  };
  const auto scratch = gaffa::CudaFfaBuffer{
      .data = &fake_scratch,
      .nseries = 1,
      .stride = shape.rows * shape.bins,
      .shape = shape,
      .device_id = 0,
  };
  const auto output = gaffa::CudaFfaBuffer{
      .data = &fake_output,
      .nseries = 1,
      .stride = shape.rows * shape.bins,
      .shape = shape,
      .device_id = 0,
  };

  EXPECT_THROW(gaffa::ffa_transform_block_cuda(program, 2, 0, input, scratch,
                                               output),
               std::out_of_range);
  EXPECT_THROW(gaffa::ffa_transform_block_cuda(program, 0, 2, input, scratch,
                                               output),
               std::out_of_range);
  auto wrong_device = input;
  wrong_device.device_id = 1;
  EXPECT_THROW(gaffa::ffa_transform_block_cuda(program, 0, 0, wrong_device,
                                               scratch, output),
               std::invalid_argument);

  auto wrong_shape = input;
  wrong_shape.shape.bins += 1;
  EXPECT_THROW(gaffa::ffa_transform_block_cuda(program, 0, 0, wrong_shape,
                                               scratch, output),
               std::invalid_argument);

  auto short_input = input;
  short_input.nsamples = input.nsamples - 1;
  short_input.stride = input.stride - 1;
  EXPECT_THROW(gaffa::ffa_transform_block_cuda(program, 0, 0, short_input,
                                               scratch, output),
               std::invalid_argument);
}

TEST(FfaCuda, EstimatesWorkspaceFromPlan) {
  const gaffa::CudaFfaExecutionOptions options{
      .series_tile_size = 4,
  };
  const auto plan = gaffa::make_ffa_cuda_execution_plan(valid_plan());

  const auto shape = gaffa::estimate_ffa_cuda_workspace(plan, options);

  EXPECT_EQ(shape.series_tile_size, 4);
  EXPECT_EQ(shape.max_prepared_nsamples, 2048);
  EXPECT_EQ(shape.max_task_elements, 1024);
  EXPECT_EQ(shape.max_detection_slots_per_series, 48);
  EXPECT_EQ(shape.prepared_bytes, 4 * 2048 * sizeof(float));
  EXPECT_EQ(shape.scratch_bytes, 4 * 1024 * sizeof(float));
  EXPECT_EQ(shape.output_bytes, 4 * 1024 * sizeof(float));
  EXPECT_EQ(shape.detection_compact_bytes, 4 * 48 * 24);
  EXPECT_EQ(shape.total_bytes,
            shape.prepared_bytes + shape.scratch_bytes + shape.output_bytes +
                shape.detection_compact_bytes + sizeof(unsigned long long) +
                sizeof(unsigned int));
}

TEST(FfaCuda, EstimatesWorkspaceFromExecutionPlan) {
  const gaffa::CudaFfaExecutionOptions options{
      .series_tile_size = 4,
  };
  const auto execution_plan =
      gaffa::make_ffa_cuda_execution_plan(valid_plan());

  const auto shape =
      gaffa::estimate_ffa_cuda_workspace(execution_plan, options);

  EXPECT_EQ(shape.series_tile_size, 4);
  EXPECT_EQ(shape.max_prepared_nsamples,
            execution_plan.max_prepared_nsamples());
  EXPECT_EQ(shape.max_task_elements,
            execution_plan.max_transform_elements());
  EXPECT_EQ(shape.max_detection_slots_per_series,
            execution_plan.max_detection_slots_per_series());
  EXPECT_EQ(shape.prepared_bytes,
            4 * execution_plan.max_prepared_nsamples() * sizeof(float));
  EXPECT_EQ(shape.scratch_bytes,
            4 * execution_plan.max_transform_elements() * sizeof(float));
  EXPECT_EQ(shape.output_bytes,
            4 * execution_plan.max_transform_elements() * sizeof(float));
}

TEST(FfaCuda, EstimatesReductionWorkspaceBeforeAllocation) {
  const auto execution_plan =
      gaffa::make_ffa_cuda_execution_plan(valid_plan());
  const auto shape = gaffa::estimate_ffa_cuda_workspace(
      execution_plan,
      gaffa::CudaFfaExecutionOptions{
          .series_tile_size = 2,
          .initial_peak_buffer_bytes = 24 * 64,
          .max_peak_buffer_bytes = 24 * 64,
          .reduction = gaffa::PeakReductionOptions{
              .top_k_per_group = 2,
              .max_groups_per_series = 8,
          },
      });

  EXPECT_GT(shape.reduction_bytes, 0U);
  EXPECT_EQ(
      shape.total_bytes,
      shape.prepared_bytes + shape.scratch_bytes + shape.output_bytes +
          shape.detection_compact_bytes + shape.reduction_bytes +
          sizeof(unsigned long long) + sizeof(unsigned int));
}

TEST(FfaCuda, ReductionWorkspaceMatchesEstimateAndExactBudget) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }
  const auto plan = reduction_boundary_plan();
  gaffa::CudaFfaExecutionOptions options{
      .series_tile_size = 1,
      .initial_peak_buffer_bytes = 24 * 128,
      .max_peak_buffer_bytes = 24 * 128,
      .reduction = {.top_k_per_group = 1, .max_groups_per_series = 1024},
  };
  const auto estimate = gaffa::estimate_ffa_cuda_workspace(
      gaffa::make_ffa_cuda_execution_plan(plan), options);
  options.workspace_bytes_limit = estimate.total_bytes;
  const gaffa::CudaFfaProgram program(plan, {}, options);
  EXPECT_EQ(program.workspace_shape().total_bytes, estimate.total_bytes);
  EXPECT_EQ(program.workspace_shape().reduction_bytes, estimate.reduction_bytes);
}

TEST(FfaCuda, ReductionPeakGrowthIncludesSortWorkspaceInBudget) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }
  const auto plan = reduction_boundary_plan();
  gaffa::CudaFfaExecutionOptions options{
      .series_tile_size = 1,
      .initial_peak_buffer_bytes = 24,
      .max_peak_buffer_bytes = 24 * 128,
      .reduction = {.top_k_per_group = 1, .max_groups_per_series = 1024},
  };
  const auto estimate = gaffa::estimate_ffa_cuda_workspace(
      gaffa::make_ffa_cuda_execution_plan(plan), options);
  options.workspace_bytes_limit = estimate.total_bytes + 24 * 127;
  gaffa::CudaFfaProgram program(plan, {}, options);
  const std::vector<float> input(plan.observation.nsamples, 0.0F);
  gaffa::CudaDeviceBuffer<float> device_input(input.size());
  ASSERT_EQ(cudaMemcpy(device_input.data(), input.data(), device_input.bytes(),
                       cudaMemcpyHostToDevice), cudaSuccess);
  const auto result = gaffa::search_ffa_raw_batch_cuda(
      program, {.data = device_input.data(), .nseries = 1,
                .nsamples = input.size(), .device_id = 0},
      {.snr_threshold = -1000000.0F});
  EXPECT_FALSE(result.complete);
  ASSERT_FALSE(result.warnings.empty());
  EXPECT_NE(result.warnings.front().find("workspace_bytes_limit"),
            std::string::npos);
  EXPECT_EQ(program.workspace_shape().total_bytes, estimate.total_bytes);
}

TEST(FfaCuda, PeakGrowthReserveCountsBothReplacementAndPreviousStorage) {
  if (!has_cuda_device()) GTEST_SKIP();
  const auto plan = reduction_boundary_plan();
  const auto layout = gaffa::make_ffa_cuda_execution_plan(plan);
  gaffa::CudaFfaExecutionOptions options{
      .series_tile_size = 1,
      .initial_peak_buffer_bytes = 24 * 2,
      .max_peak_buffer_bytes = 24 * 128,
      .reduction = {.top_k_per_group = 1, .max_groups_per_series = 1024},
  };
  const gaffa::CudaFfaProgram program(plan, {}, options);
  const auto peak_storage = [&](std::size_t bytes) {
    auto opts = options;
    opts.initial_peak_buffer_bytes = bytes;
    const auto shape = gaffa::estimate_ffa_cuda_workspace(layout, opts);
    EXPECT_EQ(shape.detection_compact_bytes, bytes);
    return shape.detection_compact_bytes + shape.reduction_bytes;
  };
  EXPECT_EQ(program.workspace_growth_reserve_bytes(),
            peak_storage(24 * 128) + peak_storage(24 * 127) -
                peak_storage(24 * 2));
  options.initial_peak_buffer_bytes = options.max_peak_buffer_bytes;
  const gaffa::CudaFfaProgram full(plan, {}, options);
  EXPECT_EQ(full.workspace_growth_reserve_bytes(), 0U);
}

TEST(FfaCuda, ReductionNeedsNoGrowthReserveWhenEachTaskFits) {
  if (!has_cuda_device()) GTEST_SKIP();
  const auto plan = grouped_plan();
  const gaffa::CudaFfaExecutionOptions options{
      .series_tile_size = 1,
      .initial_peak_buffer_bytes = 24 * 24,
      .max_peak_buffer_bytes = 24 * 64,
      .reduction = {.top_k_per_group = 1, .max_groups_per_series = 64},
  };
  gaffa::CudaFfaProgram program(plan, {}, options);
  ASSERT_GT(program.execution_plan().max_detection_slots_per_series(), 24U);
  EXPECT_EQ(program.workspace_growth_reserve_bytes(), 0U);
  const std::vector<float> input(plan.observation.nsamples, 0.0F);
  gaffa::CudaDeviceBuffer<float> device(input.size());
  ASSERT_EQ(cudaMemcpy(device.data(), input.data(), device.bytes(),
                       cudaMemcpyHostToDevice), cudaSuccess);
  const auto result = gaffa::search_ffa_raw_batch_cuda(
      program, {device.data(), 1, input.size(), 0}, {.snr_threshold = -1e6F});
  EXPECT_TRUE(result.complete);
  EXPECT_TRUE(result.warnings.empty());
  EXPECT_FALSE(result.peaks.empty());
  EXPECT_EQ(program.workspace_shape().detection_compact_bytes,
            options.initial_peak_buffer_bytes);
}

TEST(FfaCuda, ReductionReserveIncludesDoublingBeyondSingleTaskSize) {
  if (!has_cuda_device()) GTEST_SKIP();
  auto plan = reduction_boundary_plan();
  const auto task = plan.tasks.front();
  plan.tasks = {task, task, task};
  const auto layout = gaffa::make_ffa_cuda_execution_plan(plan);
  gaffa::CudaFfaExecutionOptions options{
      .series_tile_size = 1,
      .initial_peak_buffer_bytes = 24 * 64,
      .max_peak_buffer_bytes = 24 * 384,
      .reduction = {.top_k_per_group = 1, .max_groups_per_series = 1024},
  };
  const gaffa::CudaFfaProgram program(plan, {}, options);
  const auto storage = [&](std::size_t records) {
    auto opts = options;
    opts.initial_peak_buffer_bytes = 24 * records;
    const auto shape = gaffa::estimate_ffa_cuda_workspace(layout, opts);
    return shape.detection_compact_bytes + shape.reduction_bytes;
  };
  // A task can overflow 127 records and double the capacity to 254,
  // even though the task itself is capped at 128 records.
  EXPECT_EQ(program.workspace_growth_reserve_bytes(),
            storage(254) + storage(127) - storage(64));
}

TEST(FfaCuda, GrowthAfterReprepareUsesActivePlanLimit) {
  if (!has_cuda_device()) GTEST_SKIP();
  const auto large = reduction_boundary_plan();
  auto small = large;
  small.tasks.front().rows_eval = 65;
  gaffa::CudaFfaProgram program(large, {}, {
      .series_tile_size = 1,
      .initial_peak_buffer_bytes = 24 * 64,
      .max_peak_buffer_bytes = 24 * 128,
  });
  program.prepare(small);
  ASSERT_EQ(program.workspace_shape().max_detection_slots_per_series, 128U);
  const auto reserve = program.workspace_growth_reserve_bytes();
  ASSERT_EQ(reserve, 24U * 65);
  const std::vector<float> input(small.observation.nsamples, 0.0F);
  gaffa::CudaDeviceBuffer<float> device(input.size());
  ASSERT_EQ(cudaMemcpy(device.data(), input.data(), device.bytes(),
                       cudaMemcpyHostToDevice), cudaSuccess);
  const auto result = gaffa::search_ffa_raw_batch_cuda(
      program, {device.data(), 1, input.size(), 0}, {.snr_threshold = -1e6F});
  EXPECT_EQ(result.peaks.size(), 65U);
  EXPECT_EQ(program.workspace_shape().detection_compact_bytes, reserve);
}

TEST(FfaCuda, GrowsPeakWorkspaceWithPrestoResident) {
  if (!has_cuda_device()) GTEST_SKIP();
  const auto plan = reduction_boundary_plan();
  const auto nsamples = plan.observation.nsamples;
  std::vector<float> input(nsamples, 0.0F);
  input[nsamples / 3] = 1.0F;
  gaffa::CudaDeviceBuffer<float> device(nsamples);

  for (const bool reduced : {false, true}) {
    SCOPED_TRACE(reduced);
    gaffa::CudaFfaExecutionOptions options{
        .series_tile_size = 1,
        .initial_peak_buffer_bytes = 24 * 8,
        .max_peak_buffer_bytes = 24 * 128,
    };
    if (reduced) {
      options.reduction = {.top_k_per_group = 1, .max_groups_per_series = 1024};
    }
    gaffa::CudaFfaProgram program(plan, {}, options);
    const auto reserve = program.workspace_growth_reserve_bytes();
    gaffa::CudaPreprocessProgram preprocess(
        gaffa::make_presto_preprocess_plan(plan.observation.tsamp_seconds),
        {}, {.series_tile_size = 1, .max_nsamples = nsamples,
             .device_memory_reserve_bytes = reserve});
    const auto initial = program.workspace_shape();
    ASSERT_EQ(cudaMemcpy(device.data(), input.data(), device.bytes(),
                         cudaMemcpyHostToDevice), cudaSuccess);
    gaffa::preprocess_time_series_batch_inplace_cuda(
        preprocess, {device.data(), 1, nsamples, 0});
    ASSERT_NO_THROW(preprocess.synchronize());

    const auto result = gaffa::search_ffa_raw_batch_cuda(
        program, {device.data(), 1, nsamples, 0}, {.snr_threshold = -1e6F});
    ASSERT_TRUE(result.complete);
    EXPECT_TRUE(result.warnings.empty());
    EXPECT_FALSE(result.peaks.empty());
    const auto& grown = program.workspace_shape();
    // One full task at this threshold grows directly to the capacity limit.
    // The entire replacement payload coexists with the initial buffers.
    ASSERT_GT(grown.detection_compact_bytes, initial.detection_compact_bytes);
    ASSERT_EQ(grown.detection_compact_bytes, options.max_peak_buffer_bytes);
    EXPECT_LE(grown.detection_compact_bytes + grown.reduction_bytes, reserve);
    EXPECT_GT(preprocess.workspace_shape().presto_bytes, 0U);
  }
}

TEST(FfaCuda, RejectsInvalidWorkspaceInputs) {
  const auto plan = gaffa::make_ffa_cuda_execution_plan(valid_plan());
  EXPECT_THROW(
      (void)gaffa::estimate_ffa_cuda_workspace(
          plan, gaffa::CudaFfaExecutionOptions{.series_tile_size = 0}),
      std::invalid_argument);
  EXPECT_THROW(
      (void)gaffa::estimate_ffa_cuda_workspace(
          plan, gaffa::CudaFfaExecutionOptions{.threads_per_block = 0}),
      std::invalid_argument);
  EXPECT_THROW(
      (void)gaffa::estimate_ffa_cuda_workspace(
          plan,
          gaffa::CudaFfaExecutionOptions{.initial_peak_buffer_bytes = 1}),
      std::invalid_argument);
  EXPECT_THROW(
      (void)gaffa::estimate_ffa_cuda_workspace(
          plan, gaffa::CudaFfaExecutionOptions{.max_peak_buffer_bytes = 1}),
      std::invalid_argument);
  EXPECT_THROW(
      (void)gaffa::estimate_ffa_cuda_workspace(
          plan, gaffa::CudaFfaExecutionOptions{
                    .initial_peak_buffer_bytes = 2,
                    .max_peak_buffer_bytes = 1,
                }),
      std::invalid_argument);
}

TEST(FfaCuda, EnforcesWorkspaceByteLimit) {
  EXPECT_THROW(
      (void)gaffa::estimate_ffa_cuda_workspace(
          gaffa::make_ffa_cuda_execution_plan(valid_plan()),
          gaffa::CudaFfaExecutionOptions{.workspace_bytes_limit = 1}),
      std::runtime_error);
}

TEST(FfaCuda, SingleSearchRejectsInvalidInputsBeforeCudaAllocation) {
  float fake_data = 0.0F;
  const auto plan = valid_plan();
  EXPECT_THROW((void)gaffa::search_ffa_raw_cuda(
                   gaffa::CudaSpan<const float>{
                       .data = nullptr,
                       .count = 2048,
                       .device_id = 0,
                   },
                   plan),
               std::invalid_argument);
  EXPECT_THROW((void)gaffa::search_ffa_raw_cuda(
                   gaffa::CudaSpan<const float>{
                       .data = &fake_data,
                       .count = 0,
                       .device_id = 0,
                   },
                   plan),
               std::invalid_argument);
  EXPECT_THROW((void)gaffa::search_ffa_raw_cuda(
                   gaffa::CudaSpan<const float>{
                       .data = &fake_data,
                       .count = 2048,
                       .device_id = 1,
                   },
                   plan, {}, gaffa::CudaFfaProgramOptions{.device_id = 0}),
               std::invalid_argument);
}

TEST(FfaCuda, BatchSearchMatchesCpuAndReusesProgram) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  constexpr std::size_t nseries = 2;
  const auto plan = valid_plan();
  std::vector<float> host_input(nseries * 2048);
  for (std::size_t index = 0; index < host_input.size(); ++index) {
    host_input[index] = static_cast<float>((index * 17 + 11) % 41) - 20.0F;
  }
  gaffa::CudaDeviceBuffer<float> device_input(host_input.size());
  ASSERT_EQ(cudaMemcpy(device_input.data(), host_input.data(),
                       host_input.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  const gaffa::FfaSearchOptions search_options{
      .snr_threshold = -1000000.0F,
  };
  gaffa::CudaFfaProgram program(
      plan, {}, gaffa::CudaFfaExecutionOptions{.series_tile_size = nseries});
  const auto batch = gaffa::CudaTimeSeriesBatchView{
      .data = device_input.data(),
      .nseries = nseries,
      .nsamples = 2048,
      .device_id = 0,
  };
  const auto cuda_result =
      gaffa::search_ffa_raw_batch_cuda(program, batch, search_options);
  const auto repeated_result =
      gaffa::search_ffa_raw_batch_cuda(program, batch, search_options);
  EXPECT_EQ(repeated_result.peaks.size(), cuda_result.peaks.size());

  std::vector<gaffa::FfaBatchPeak> expected;
  for (std::size_t series = 0; series < nseries; ++series) {
    const auto cpu_result = gaffa::search_ffa_raw_cpu(
        std::span<const float>(host_input).subspan(series * 2048, 2048),
        plan, search_options);
    for (const auto& peak : cpu_result.peaks) {
      expected.push_back(gaffa::FfaBatchPeak{
          .series_index = series,
          .peak = peak,
      });
    }
  }
  const auto by_location = [](const gaffa::FfaBatchPeak& lhs,
                              const gaffa::FfaBatchPeak& rhs) {
    if (lhs.series_index != rhs.series_index) {
      return lhs.series_index < rhs.series_index;
    }
    if (lhs.peak.shift != rhs.peak.shift) {
      return lhs.peak.shift < rhs.peak.shift;
    }
    if (lhs.peak.width_index != rhs.peak.width_index) {
      return lhs.peak.width_index < rhs.peak.width_index;
    }
    return lhs.peak.phase < rhs.peak.phase;
  };
  auto actual = cuda_result.peaks;
  std::sort(expected.begin(), expected.end(), by_location);
  std::sort(actual.begin(), actual.end(), by_location);

  ASSERT_EQ(actual.size(), expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    EXPECT_EQ(actual[index].series_index, expected[index].series_index);
    EXPECT_EQ(actual[index].peak.shift, expected[index].peak.shift);
    EXPECT_EQ(actual[index].peak.phase, expected[index].peak.phase);
    EXPECT_EQ(actual[index].peak.width_index,
              expected[index].peak.width_index);
    EXPECT_FLOAT_EQ(actual[index].peak.snr, expected[index].peak.snr);
    EXPECT_DOUBLE_EQ(actual[index].peak.period, expected[index].peak.period);
    EXPECT_DOUBLE_EQ(actual[index].peak.frequency,
                     expected[index].peak.frequency);
  }
}

TEST(FfaCuda, BatchSearchReductionBoundsEachFrequencyGroup) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  constexpr std::size_t nseries = 2;
  const auto plan = valid_plan();
  std::vector<float> host_input(nseries * plan.observation.nsamples);
  for (std::size_t index = 0; index < host_input.size(); ++index) {
    host_input[index] = static_cast<float>((index * 19 + 5) % 37) - 18.0F;
  }
  gaffa::CudaDeviceBuffer<float> device_input(host_input.size());
  ASSERT_EQ(cudaMemcpy(device_input.data(), host_input.data(),
                       device_input.bytes(), cudaMemcpyHostToDevice),
            cudaSuccess);

  const gaffa::CudaFfaExecutionOptions execution_options{
      .series_tile_size = nseries,
      .initial_peak_buffer_bytes = 24 * 128,
      .max_peak_buffer_bytes = 24 * 128,
      .reduction = gaffa::PeakReductionOptions{
          .top_k_per_group = 2,
          .max_groups_per_series = 128,
          .frequency_tolerance_hz = 0.0,
      },
  };
  gaffa::CudaFfaProgram program(plan, {}, execution_options);
  const auto result = gaffa::search_ffa_raw_batch_cuda(
      program,
      gaffa::CudaTimeSeriesBatchView{
          .data = device_input.data(),
          .nseries = nseries,
          .nsamples = plan.observation.nsamples,
          .device_id = 0,
      },
      gaffa::FfaSearchOptions{.snr_threshold = -1000000.0F});

  EXPECT_TRUE(result.complete);
  EXPECT_TRUE(result.warnings.empty());
  EXPECT_LE(result.peaks.size(), nseries * 128U * 2U);
  ASSERT_FALSE(result.peaks.empty());
  for (const auto& peak : result.peaks) {
    EXPECT_LT(peak.series_index, nseries);
  }
}

TEST(FfaCuda, ReductionKeepsMaximumFrequencyAndSeparatesSeries) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }
  constexpr std::size_t nseries = 2;
  const auto plan = reduction_boundary_plan();
  std::vector<float> input(nseries * plan.observation.nsamples);
  for (std::size_t index = 0; index < input.size(); ++index) {
    const float scale = index < plan.observation.nsamples ? 1.0F : 4.0F;
    input[index] = scale * (static_cast<float>((index * 19 + 5) % 37) - 18.0F);
  }
  gaffa::CudaDeviceBuffer<float> device_input(input.size());
  ASSERT_EQ(cudaMemcpy(device_input.data(), input.data(), device_input.bytes(),
                       cudaMemcpyHostToDevice), cudaSuccess);
  const gaffa::PeakReductionOptions reduction{
      .top_k_per_group = 1, .max_groups_per_series = 1024};
  gaffa::CudaFfaProgram program(plan, {}, {
      .series_tile_size = nseries,
      .initial_peak_buffer_bytes = 24 * 256,
      .max_peak_buffer_bytes = 24 * 256,
      .reduction = reduction});
  const auto result = gaffa::search_ffa_raw_batch_cuda(
      program, {.data = device_input.data(), .nseries = nseries,
                .nsamples = plan.observation.nsamples, .device_id = 0},
      {.snr_threshold = -1000000.0F});
  EXPECT_TRUE(result.complete);
  EXPECT_TRUE(result.warnings.empty());
  const double tolerance = 1.0 / plan.observation.duration_seconds();
  const auto bucket = [tolerance](double frequency) {
    return static_cast<std::uint64_t>(std::floor(frequency / tolerance));
  };
  std::map<std::pair<std::size_t, std::uint64_t>, float> actual;
  for (const auto& peak : result.peaks) {
    ASSERT_LT(peak.series_index, nseries);
    EXPECT_TRUE(actual.emplace(
        std::make_pair(peak.series_index, bucket(peak.peak.frequency)),
        peak.peak.snr).second);
  }
  for (std::size_t series = 0; series < nseries; ++series) {
    auto raw = gaffa::search_ffa_raw_cpu(
        std::span<const float>(input).subspan(
            series * plan.observation.nsamples, plan.observation.nsamples),
        plan, {.snr_threshold = -1000000.0F});
    const auto expected = gaffa::reduce_ffa_peaks_cpu(
        std::move(raw.peaks), plan.observation, reduction);
    for (const auto& peak : expected.peaks) {
      const auto found = actual.find({series, bucket(peak.frequency)});
      ASSERT_NE(found, actual.end());
      EXPECT_FLOAT_EQ(found->second, peak.snr);
      actual.erase(found);
    }
  }
  EXPECT_TRUE(actual.empty());
}

TEST(FfaCuda, PreparingAnotherProgramDoesNotLowerSharedMemoryLimit) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }
  const auto plan = reduction_boundary_plan();
  gaffa::CudaFfaProgram large(plan, {}, {.series_tile_size = 1});
  const gaffa::FfaSearchPlan small{
      .observation = {.nsamples = 64, .tsamp_seconds = 1.0},
      .tasks = {make_task(1.0, 64, 2, 2, 32)},
      .width_trials = {1}};
  const gaffa::FfaTransformShape shape{.rows = 128, .bins = 32};
  std::vector<float> input(plan.observation.nsamples);
  for (std::size_t index = 0; index < input.size(); ++index) {
    input[index] = static_cast<float>((index * 19 + 7) % 43) - 21.0F;
  }
  const auto expected = expected_transform(input, 1, shape);
  {
    gaffa::CudaFfaProgram other(small, {}, {.series_tile_size = 1});
    EXPECT_EQ(transform_with_program_on_cuda(large, 0, 0, input, 1, shape),
              expected);
    other.prepare(plan);
    other.prepare(small);
    EXPECT_EQ(transform_with_program_on_cuda(large, 0, 0, input, 1, shape),
              expected);
  }
  EXPECT_EQ(transform_with_program_on_cuda(large, 0, 0, input, 1, shape), expected);
}

TEST(FfaCuda, CanonicalSearchPreservesReductionDiagnostics) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }
  const auto plan = reduction_boundary_plan();
  const std::vector<float> input(plan.observation.nsamples, 0.0F);
  gaffa::CudaDeviceBuffer<float> device_input(input.size());
  ASSERT_EQ(cudaMemcpy(device_input.data(), input.data(), device_input.bytes(),
                       cudaMemcpyHostToDevice), cudaSuccess);
  const gaffa::CudaFfaExecutionOptions execution{
      .series_tile_size = 1,
      .initial_peak_buffer_bytes = 24 * 128,
      .max_peak_buffer_bytes = 24 * 128,
      .reduction = {.top_k_per_group = 1, .max_groups_per_series = 1}};
  gaffa::CudaFfaProgram program(plan, {}, execution);
  const gaffa::CudaTimeSeriesBatchView batch{
      .data = device_input.data(), .nseries = 1,
      .nsamples = input.size(), .device_id = 0};
  const auto series = static_cast<const gaffa::CudaDeviceBuffer<float>&>(
      device_input).as_span(0);
  const gaffa::FfaSearchOptions options{.snr_threshold = -1000000.0F};
  gaffa::SearchDiagnostics diagnostics;
  EXPECT_FALSE(gaffa::search_ffa_batch_cuda(program, batch, options,
                                           &diagnostics).empty());
  EXPECT_FALSE(diagnostics.complete);
  EXPECT_FALSE(diagnostics.warnings.empty());
  EXPECT_THROW((void)gaffa::search_ffa_batch_cuda(program, batch, options),
               std::runtime_error);
  EXPECT_FALSE(gaffa::search_ffa_cuda(program, series, options,
                                     &diagnostics).empty());
  EXPECT_FALSE(diagnostics.complete);
  EXPECT_THROW((void)gaffa::search_ffa_cuda(program, series, options),
               std::runtime_error);
  EXPECT_FALSE(gaffa::search_ffa_cuda(input, plan, options, {}, execution,
                                     &diagnostics).empty());
  EXPECT_FALSE(diagnostics.complete);
  EXPECT_TRUE(gaffa::search_ffa_batch_cuda(
      program, batch, {.snr_threshold = 1000000.0F}, &diagnostics).empty());
  EXPECT_TRUE(diagnostics.complete);
  EXPECT_TRUE(diagnostics.warnings.empty());
}

TEST(FfaCuda, BatchSearchReductionSupportsPartialSeriesTile) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  constexpr std::size_t capacity = 4;
  constexpr std::size_t nseries = 3;
  const auto plan = valid_plan();
  std::vector<float> host_input(nseries * plan.observation.nsamples);
  for (std::size_t index = 0; index < host_input.size(); ++index) {
    host_input[index] = static_cast<float>((index * 23 + 11) % 41) - 20.0F;
  }
  gaffa::CudaDeviceBuffer<float> device_input(host_input.size());
  ASSERT_EQ(cudaMemcpy(device_input.data(), host_input.data(),
                       device_input.bytes(), cudaMemcpyHostToDevice),
            cudaSuccess);

  gaffa::CudaFfaProgram program(
      plan, {},
      gaffa::CudaFfaExecutionOptions{
          .series_tile_size = capacity,
          .initial_peak_buffer_bytes = 24 * 1024,
          .max_peak_buffer_bytes = 24 * 1024,
          .reduction = gaffa::PeakReductionOptions{
              .top_k_per_group = 2,
              .max_groups_per_series = 1024,
              .frequency_tolerance_hz = 0.0,
          },
      });

  const auto result = gaffa::search_ffa_raw_batch_cuda(
      program,
      gaffa::CudaTimeSeriesBatchView{
          .data = device_input.data(),
          .nseries = nseries,
          .nsamples = plan.observation.nsamples,
          .device_id = 0,
      },
      gaffa::FfaSearchOptions{.snr_threshold = -1000000.0F});

  EXPECT_TRUE(result.complete);
  EXPECT_TRUE(result.warnings.empty());
  for (const auto& peak : result.peaks) {
    EXPECT_LT(peak.series_index, nseries);
  }
}

TEST(FfaCuda, BatchSearchReductionReportsGroupOverflow) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const auto plan = valid_plan();
  std::vector<float> host_input(plan.observation.nsamples);
  for (std::size_t index = 0; index < host_input.size(); ++index) {
    host_input[index] = static_cast<float>((index * 17 + 3) % 29) - 14.0F;
  }
  gaffa::CudaDeviceBuffer<float> device_input(host_input.size());
  ASSERT_EQ(cudaMemcpy(device_input.data(), host_input.data(),
                       device_input.bytes(), cudaMemcpyHostToDevice),
            cudaSuccess);
  gaffa::CudaFfaProgram program(
      plan, {},
      gaffa::CudaFfaExecutionOptions{
          .series_tile_size = 1,
          .initial_peak_buffer_bytes = 24 * 128,
          .max_peak_buffer_bytes = 24 * 128,
          .reduction = gaffa::PeakReductionOptions{
              .top_k_per_group = 1,
              .max_groups_per_series = 1,
          },
      });
  const auto result = gaffa::search_ffa_raw_batch_cuda(
      program,
      gaffa::CudaTimeSeriesBatchView{
          .data = device_input.data(),
          .nseries = 1,
          .nsamples = plan.observation.nsamples,
          .device_id = 0,
      },
      gaffa::FfaSearchOptions{.snr_threshold = -1000000.0F});

  EXPECT_FALSE(result.complete);
  EXPECT_FALSE(result.warnings.empty());
  EXPECT_LE(result.peaks.size(), 1U);
}

TEST(FfaCuda, BatchSearchReductionPreservesMaxPeaksSafetyContract) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const auto plan = valid_plan();
  std::vector<float> host_input(plan.observation.nsamples);
  for (std::size_t index = 0; index < host_input.size(); ++index) {
    host_input[index] = static_cast<float>((index * 23 + 7) % 31) - 15.0F;
  }
  gaffa::CudaDeviceBuffer<float> device_input(host_input.size());
  ASSERT_EQ(cudaMemcpy(device_input.data(), host_input.data(),
                       device_input.bytes(), cudaMemcpyHostToDevice),
            cudaSuccess);
  gaffa::CudaFfaProgram program(
      plan, {},
      gaffa::CudaFfaExecutionOptions{
          .series_tile_size = 1,
          .initial_peak_buffer_bytes = 24 * 128,
          .max_peak_buffer_bytes = 24 * 128,
          .reduction = gaffa::PeakReductionOptions{
              .top_k_per_group = 2,
              .max_groups_per_series = 128,
          },
      });

  EXPECT_THROW(
      (void)gaffa::search_ffa_raw_batch_cuda(
          program,
          gaffa::CudaTimeSeriesBatchView{
              .data = device_input.data(),
              .nseries = 1,
              .nsamples = plan.observation.nsamples,
              .device_id = 0,
          },
          gaffa::FfaSearchOptions{
              .snr_threshold = -1000000.0F,
              .max_peaks = 1,
          }),
      std::runtime_error);
}

TEST(FfaCuda, BatchSearchGrowsPeakBufferAndRetriesPrepareGroup) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const auto plan = valid_plan();
  std::vector<float> host_input(2048);
  for (std::size_t index = 0; index < host_input.size(); ++index) {
    host_input[index] = static_cast<float>((index * 13 + 5) % 37) - 18.0F;
  }
  gaffa::CudaDeviceBuffer<float> device_input(host_input.size());
  ASSERT_EQ(cudaMemcpy(device_input.data(), host_input.data(),
                       host_input.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  const gaffa::FfaSearchOptions options{.snr_threshold = -1000000.0F};
  constexpr std::size_t initial_bytes = 24;
  gaffa::CudaFfaProgram program(
      plan, {},
      gaffa::CudaFfaExecutionOptions{
          .series_tile_size = 1,
          .initial_peak_buffer_bytes = initial_bytes,
          .max_peak_buffer_bytes = 4096,
      });
  const auto input = gaffa::CudaTimeSeriesBatchView{
      .data = device_input.data(),
      .nseries = 1,
      .nsamples = host_input.size(),
      .device_id = 0,
  };
  const auto actual =
      gaffa::search_ffa_raw_batch_cuda(program, input, options);
  const auto expected =
      gaffa::search_ffa_raw_cpu(std::span<const float>(host_input), plan,
                                options);
  ASSERT_EQ(actual.peaks.size(), expected.peaks.size());
  EXPECT_GT(program.workspace_shape().detection_compact_bytes, initial_bytes);

  const std::size_t grown_bytes =
      program.workspace_shape().detection_compact_bytes;
  const auto repeated =
      gaffa::search_ffa_raw_batch_cuda(program, input, options);
  EXPECT_EQ(repeated.peaks.size(), expected.peaks.size());
  EXPECT_EQ(program.workspace_shape().detection_compact_bytes, grown_bytes);
}

TEST(FfaCuda, BatchSearchRejectsPeakBufferGrowthPastCap) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const auto plan = valid_plan();
  std::vector<float> host_input(2048, 1.0F);
  gaffa::CudaDeviceBuffer<float> device_input(host_input.size());
  ASSERT_EQ(cudaMemcpy(device_input.data(), host_input.data(),
                       host_input.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  gaffa::CudaFfaProgram program(
      plan, {},
      gaffa::CudaFfaExecutionOptions{
          .series_tile_size = 1,
          .initial_peak_buffer_bytes = sizeof(std::uint32_t) * 6,
          .max_peak_buffer_bytes = sizeof(std::uint32_t) * 6,
      });
  const auto input = gaffa::CudaTimeSeriesBatchView{
      .data = device_input.data(),
      .nseries = 1,
      .nsamples = host_input.size(),
      .device_id = 0,
  };
  EXPECT_THROW(
      (void)gaffa::search_ffa_raw_batch_cuda(
          program, input, gaffa::FfaSearchOptions{.snr_threshold = -1000000.0F}),
      std::runtime_error);
}

TEST(FfaCuda, BatchSearchMatchesCpuForNonWarpAlignedBins) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  constexpr std::size_t bins = 257;
  constexpr std::size_t rows = 3;
  constexpr std::size_t nsamples = rows * bins;
  const gaffa::FfaSearchPlan plan{
      .observation = {.nsamples = nsamples, .tsamp_seconds = 1.0},
      .tasks = {make_task(1.0, nsamples, rows, rows, bins)},
      .width_trials = {1, 2, 17, 64, 129, 200},
  };
  std::vector<float> host_input(nsamples);
  for (std::size_t index = 0; index < host_input.size(); ++index) {
    host_input[index] =
        static_cast<float>((index * 29 + 7) % 53) - 26.0F;
  }
  gaffa::CudaDeviceBuffer<float> device_input(host_input.size());
  ASSERT_EQ(cudaMemcpy(device_input.data(), host_input.data(),
                       host_input.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  const gaffa::FfaSearchOptions options{.snr_threshold = -1000000.0F};
  gaffa::CudaFfaProgram program(plan);
  const auto actual = gaffa::search_ffa_raw_cuda(
      program,
      static_cast<const gaffa::CudaDeviceBuffer<float>&>(device_input)
          .as_span(0),
      options);
  const auto expected =
      gaffa::search_ffa_raw_cpu(std::span<const float>(host_input), plan,
                                options);

  ASSERT_EQ(actual.peaks.size(), expected.peaks.size());
  for (std::size_t index = 0; index < expected.peaks.size(); ++index) {
    EXPECT_EQ(actual.peaks[index].shift, expected.peaks[index].shift);
    EXPECT_EQ(actual.peaks[index].phase, expected.peaks[index].phase);
    EXPECT_EQ(actual.peaks[index].width_index,
              expected.peaks[index].width_index);
    EXPECT_FLOAT_EQ(actual.peaks[index].snr, expected.peaks[index].snr);
    EXPECT_DOUBLE_EQ(actual.peaks[index].period, expected.peaks[index].period);
    EXPECT_DOUBLE_EQ(actual.peaks[index].frequency,
                     expected.peaks[index].frequency);
  }
}

TEST(FfaCuda, PeriodicConvenienceUsesProgramObservationMidpoint) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  constexpr std::size_t bins = 8;
  constexpr std::size_t rows = 4;
  constexpr std::size_t nsamples = rows * bins;
  const gaffa::FfaSearchPlan plan{
      .observation = {.nsamples = nsamples, .tsamp_seconds = 0.25},
      .tasks = {gaffa::FfaSearchTask{
          .downsample_factor = 1.0,
          .effective_tsamp = 0.25,
          .prepared_nsamples = nsamples,
          .bins = bins,
          .rows = rows,
          .rows_eval = rows,
          .period_begin = 2.0,
          .period_end = 2.25,
      }},
      .width_trials = {1, 2},
  };
  const std::vector<float> host_input{
      0, 0, 0, 5, 0, 0, 0, 5, 0, 0, 0, 5, 0, 0, 0, 5,
      0, 0, 0, 5, 0, 0, 0, 5, 0, 0, 0, 5, 0, 0, 0, 5,
  };
  gaffa::CudaDeviceBuffer<float> device_input(host_input.size());
  ASSERT_EQ(cudaMemcpy(device_input.data(), host_input.data(),
                       host_input.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  const gaffa::FfaSearchOptions options{.snr_threshold = 0.0F};
  gaffa::CudaFfaProgram program(plan);
  const auto periodic = gaffa::search_ffa_cuda(
      program,
      static_cast<const gaffa::CudaDeviceBuffer<float>&>(device_input)
          .as_span(0),
      options);

  ASSERT_FALSE(periodic.empty());
  EXPECT_DOUBLE_EQ(periodic.front().motion.reference_time_seconds, 4.0);
}

TEST(FfaCuda, BatchSearchTerminalMergeFusionMatchesCpu) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  constexpr std::size_t rows = 17;
  constexpr std::size_t bins = 180;
  constexpr std::size_t nsamples = rows * bins;
  const gaffa::FfaSearchPlan plan{
      .observation = {.nsamples = nsamples, .tsamp_seconds = 1.0},
      .tasks = {make_task(1.0, nsamples, rows, rows, bins)},
      .width_trials = {1, 2, 4, 8, 16},
  };
  std::vector<float> host_input(nsamples);
  for (std::size_t index = 0; index < host_input.size(); ++index) {
    host_input[index] = static_cast<float>((index * 31 + 9) % 61) - 30.0F;
  }
  gaffa::CudaDeviceBuffer<float> device_input(host_input.size());
  ASSERT_EQ(cudaMemcpy(device_input.data(), host_input.data(),
                       host_input.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  const gaffa::FfaSearchOptions options{.snr_threshold = -1000000.0F};
  gaffa::CudaFfaProgram program(plan);
  const auto actual = gaffa::search_ffa_raw_cuda(
      program,
      static_cast<const gaffa::CudaDeviceBuffer<float>&>(device_input)
          .as_span(0),
      options);
  const auto expected =
      gaffa::search_ffa_raw_cpu(std::span<const float>(host_input), plan,
                                options);

  ASSERT_EQ(actual.peaks.size(), expected.peaks.size());
  for (std::size_t index = 0; index < expected.peaks.size(); ++index) {
    EXPECT_EQ(actual.peaks[index].shift, expected.peaks[index].shift);
    EXPECT_EQ(actual.peaks[index].phase, expected.peaks[index].phase);
    EXPECT_EQ(actual.peaks[index].width_index,
              expected.peaks[index].width_index);
    EXPECT_FLOAT_EQ(actual.peaks[index].snr, expected.peaks[index].snr);
  }
}

TEST(FfaCuda, BatchSearchTerminalMergeFusionMatchesCpuAcrossPrefixTiles) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  constexpr std::size_t rows = 17;
  constexpr std::size_t bins = 512;
  constexpr std::size_t nsamples = rows * bins;
  const gaffa::FfaSearchPlan plan{
      .observation = {.nsamples = nsamples, .tsamp_seconds = 1.0},
      .tasks = {make_task(1.0, nsamples, rows, rows, bins)},
      .width_trials = {1, 2, 8, 16, 32},
  };
  std::vector<float> host_input(nsamples);
  for (std::size_t index = 0; index < host_input.size(); ++index) {
    host_input[index] = static_cast<float>((index * 37 + 5) % 67) - 33.0F;
  }
  gaffa::CudaDeviceBuffer<float> device_input(host_input.size());
  ASSERT_EQ(cudaMemcpy(device_input.data(), host_input.data(),
                       host_input.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  const gaffa::FfaSearchOptions options{.snr_threshold = -1000000.0F};
  gaffa::CudaFfaProgram program(plan);
  const auto actual = gaffa::search_ffa_raw_cuda(
      program,
      static_cast<const gaffa::CudaDeviceBuffer<float>&>(device_input)
          .as_span(0),
      options);
  const auto expected =
      gaffa::search_ffa_raw_cpu(std::span<const float>(host_input), plan,
                                options);

  ASSERT_EQ(actual.peaks.size(), expected.peaks.size());
  for (std::size_t index = 0; index < expected.peaks.size(); ++index) {
    EXPECT_EQ(actual.peaks[index].shift, expected.peaks[index].shift);
    EXPECT_EQ(actual.peaks[index].phase, expected.peaks[index].phase);
    EXPECT_EQ(actual.peaks[index].width_index,
              expected.peaks[index].width_index);
    EXPECT_FLOAT_EQ(actual.peaks[index].snr, expected.peaks[index].snr);
  }
}

TEST(FfaCuda, SingleSearchMatchesCpu) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const auto plan = valid_plan();
  std::vector<float> host_input(2048);
  for (std::size_t index = 0; index < host_input.size(); ++index) {
    host_input[index] = static_cast<float>((index * 7 + 3) % 23) - 11.0F;
  }
  gaffa::CudaDeviceBuffer<float> device_input(host_input.size());
  ASSERT_EQ(cudaMemcpy(device_input.data(), host_input.data(),
                       host_input.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  const gaffa::FfaSearchOptions options{.snr_threshold = -1000000.0F};
  gaffa::CudaFfaProgram program(plan);
  const auto device_input_view =
      static_cast<const gaffa::CudaDeviceBuffer<float>&>(device_input)
          .as_span(0);
  const auto cuda_result = gaffa::search_ffa_raw_cuda(
      program, device_input_view, options);
  const auto one_shot_result = gaffa::search_ffa_raw_cuda(
      device_input_view, plan, options);
  const auto cpu_result = gaffa::search_ffa_raw_cpu(host_input, plan, options);
  const auto host_periodic = gaffa::search_ffa_cuda(
      std::span<const float>(host_input), plan, options);
  const auto expected_periodic = gaffa::periodic_peaks_from_ffa(
      cpu_result.peaks, plan.observation);
  ASSERT_EQ(cuda_result.peaks.size(), cpu_result.peaks.size());
  ASSERT_EQ(one_shot_result.peaks.size(), cpu_result.peaks.size());
  ASSERT_EQ(host_periodic.size(), expected_periodic.size());
  for (std::size_t index = 0; index < cpu_result.peaks.size(); ++index) {
    EXPECT_EQ(cuda_result.peaks[index].shift, cpu_result.peaks[index].shift);
    EXPECT_EQ(cuda_result.peaks[index].phase, cpu_result.peaks[index].phase);
    EXPECT_EQ(cuda_result.peaks[index].width_index,
              cpu_result.peaks[index].width_index);
    EXPECT_FLOAT_EQ(cuda_result.peaks[index].snr, cpu_result.peaks[index].snr);
  }
}

TEST(FfaCuda, BatchSearchRejectsTileLargerThanProgramCapacity) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const auto plan = valid_plan();
  gaffa::CudaFfaProgram program(
      plan, {}, gaffa::CudaFfaExecutionOptions{.series_tile_size = 1});
  gaffa::CudaDeviceBuffer<float> device_input(2 * 2048);
  EXPECT_THROW(
      (void)gaffa::search_ffa_raw_batch_cuda(
          program,
          gaffa::CudaTimeSeriesBatchView{
              .data = device_input.data(),
              .nseries = 2,
              .nsamples = 2048,
              .device_id = 0,
          }),
      std::invalid_argument);
}

TEST(FfaCuda, PrepareMatchesCpuWithoutDownsample) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const std::vector<float> input{1, 2, 3, 4, 5, 10, 20, 30, 40, 50};
  const auto task = make_task(1.0, 5, 1, 1, 5);

  const auto output = prepare_on_cuda(input, 2, 5, task);
  EXPECT_EQ(output, expected_prepared(input, 2, 5, 1.0));
}

TEST(FfaCuda, PrepareMatchesCpuIntegerDownsample) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const std::vector<float> input{1, 2, 3, 4, 5, 6,
                                 7, 8, 9, 10, 11, 12};
  const auto task = make_task(2.0, 3, 1, 1, 3);

  const auto output = prepare_on_cuda(input, 2, 6, task);
  EXPECT_EQ(output, expected_prepared(input, 2, 6, 2.0));
}

TEST(FfaCuda, PrepareMatchesCpuFractionalDownsample) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const std::vector<float> input{1, 2, 3, 4, 5, 6, 7,
                                 3, 1, 4, 1, 5, 9, 2};
  const double factor = 2.5;
  const auto task =
      make_task(factor, gaffa::downsampled_size(7, factor), 1, 1, 2);

  const auto output = prepare_on_cuda(input, 2, 7, task);
  const auto expected = expected_prepared(input, 2, 7, factor);
  ASSERT_EQ(output.size(), expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    EXPECT_FLOAT_EQ(output[index], expected[index]);
  }
}

TEST(FfaCuda, PrepareAcceptsExplicitStream) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  const std::vector<float> input{1, 2, 3, 4, 5, 6,
                                 7, 8, 9, 10, 11, 12};
  const auto task = make_task(2.0, 3, 1, 1, 3);
  const auto output = prepare_on_cuda(
      input, 2, 6, task,
      gaffa::CudaLaunchOptions{
          .stream = stream,
      });

  EXPECT_EQ(output, expected_prepared(input, 2, 6, 2.0));
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(FfaCuda, PrepareRejectsInvalidArguments) {
  float fake_data = 0.0F;
  float fake_output = 0.0F;
  const auto output = fake_cuda_span(&fake_output, 4);
  const auto input = gaffa::CudaTimeSeriesBatchView{
      .data = &fake_data,
      .nseries = 1,
      .nsamples = 4,
      .device_id = 0,
  };
  const auto task = make_task(1.0, 4, 1, 1, 4);

  auto null_input = input;
  null_input.data = nullptr;
  EXPECT_THROW(gaffa::prepare_ffa_input_cuda(null_input, task, output),
               std::invalid_argument);

  auto bad_device = input;
  bad_device.device_id = 1;
  EXPECT_THROW(gaffa::prepare_ffa_input_cuda(bad_device, task, output),
               std::invalid_argument);

  EXPECT_THROW(gaffa::prepare_ffa_input_cuda(
                   input, task, fake_cuda_span(&fake_output, 4, 1)),
               std::invalid_argument);

  auto wrong_size_task = task;
  wrong_size_task.prepared_nsamples = 3;
  EXPECT_THROW(gaffa::prepare_ffa_input_cuda(input, wrong_size_task, output),
               std::invalid_argument);

  auto bad_factor = task;
  bad_factor.downsample_factor = 0.5;
  EXPECT_THROW(gaffa::prepare_ffa_input_cuda(input, bad_factor, output),
               std::invalid_argument);
}

TEST(FfaCuda, TransformBaseCasesMatchCpu) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  expect_transform_matches_cpu({1, 2, 3, 4, 5, 6, 7, 8}, 2,
                               gaffa::FfaTransformShape{.rows = 1, .bins = 4});
  expect_transform_matches_cpu({1, 2, 3, 4, 5, 6, 7, 8}, 1,
                               gaffa::FfaTransformShape{.rows = 2, .bins = 4});
}

TEST(FfaCuda, TransformPowerOfTwoRowsMatchesCpu) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  std::vector<float> input(8 * 8);
  for (std::size_t index = 0; index < input.size(); ++index) {
    input[index] = static_cast<float>(static_cast<int>(index % 11) - 5);
  }

  expect_transform_matches_cpu(input, 1,
                               gaffa::FfaTransformShape{.rows = 8, .bins = 8});
}

TEST(FfaCuda, TransformOddRowsMatchesCpu) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  std::vector<float> input(5 * 7);
  for (std::size_t index = 0; index < input.size(); ++index) {
    input[index] = static_cast<float>((index * 3 + 1) % 17) - 8.0F;
  }

  expect_transform_matches_cpu(input, 1,
                               gaffa::FfaTransformShape{.rows = 5, .bins = 7});
}

TEST(FfaCuda, TransformBatchSeriesMatchesCpu) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const auto shape = gaffa::FfaTransformShape{.rows = 7, .bins = 6};
  const std::size_t nseries = 3;
  std::vector<float> input(nseries * shape.rows * shape.bins);
  for (std::size_t index = 0; index < input.size(); ++index) {
    input[index] = static_cast<float>((index * 5 + 2) % 23) - 11.0F;
  }

  expect_transform_matches_cpu(input, nseries, shape);
}

TEST(FfaCuda, TransformAcceptsExplicitStream) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  const auto shape = gaffa::FfaTransformShape{.rows = 5, .bins = 7};
  const std::size_t nseries = 2;
  std::vector<float> input(nseries * shape.rows * shape.bins);
  for (std::size_t index = 0; index < input.size(); ++index) {
    input[index] = static_cast<float>((index * 7 + 3) % 19) - 9.0F;
  }

  const auto output = transform_on_cuda(
      input, nseries, shape,
      gaffa::CudaLaunchOptions{
          .stream = stream,
      });
  const auto expected = expected_transform(input, nseries, shape);
  ASSERT_EQ(output.size(), expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    EXPECT_FLOAT_EQ(output[index], expected[index]) << "index=" << index;
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(FfaCuda, TransformUsesPreparedPrefixAndRespectsStride) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "CUDA device is not visible";
  }

  const auto shape = gaffa::FfaTransformShape{.rows = 3, .bins = 4};
  const std::size_t nseries = 2;
  const std::size_t task_elements = shape.rows * shape.bins;
  const std::size_t prepared_nsamples = task_elements + 3;
  const std::size_t input_stride = prepared_nsamples + 5;
  const std::size_t output_stride = task_elements + 7;

  std::vector<float> input(nseries * input_stride, -999.0F);
  std::vector<float> compact_input(nseries * task_elements);
  for (std::size_t series = 0; series < nseries; ++series) {
    for (std::size_t index = 0; index < task_elements; ++index) {
      const float value =
          static_cast<float>((series + 1) * 100 + static_cast<int>(index));
      input[series * input_stride + index] = value;
      compact_input[series * task_elements + index] = value;
    }
    for (std::size_t index = task_elements; index < prepared_nsamples; ++index) {
      input[series * input_stride + index] = 7777.0F;
    }
  }

  gaffa::CudaDeviceBuffer<float> device_input(input.size());
  cudaMemcpy(device_input.data(), input.data(), input.size() * sizeof(float),
             cudaMemcpyHostToDevice);
  gaffa::CudaDeviceBuffer<float> device_scratch(nseries * output_stride);
  gaffa::CudaDeviceBuffer<float> device_output(nseries * output_stride);

  gaffa::ffa_transform_block_cuda(
      gaffa::CudaFfaInput{
          .data = device_input.data(),
          .nseries = nseries,
          .nsamples = prepared_nsamples,
          .stride = input_stride,
          .shape = shape,
          .device_id = 0,
      },
      gaffa::CudaFfaBuffer{
          .data = device_scratch.data(),
          .nseries = nseries,
          .stride = output_stride,
          .shape = shape,
          .device_id = 0,
      },
      gaffa::CudaFfaBuffer{
          .data = device_output.data(),
          .nseries = nseries,
          .stride = output_stride,
          .shape = shape,
          .device_id = 0,
      });

  std::vector<float> output(nseries * task_elements);
  ASSERT_EQ(cudaMemcpy2D(output.data(), task_elements * sizeof(float),
                         device_output.data(), output_stride * sizeof(float),
                         task_elements * sizeof(float), nseries,
                         cudaMemcpyDeviceToHost),
            cudaSuccess);
  const auto expected = expected_transform(compact_input, nseries, shape);

  for (std::size_t series = 0; series < nseries; ++series) {
    for (std::size_t index = 0; index < task_elements; ++index) {
      EXPECT_FLOAT_EQ(output[series * task_elements + index],
                      expected[series * task_elements + index])
          << "series=" << series << " index=" << index;
    }
  }
}

TEST(FfaCuda, TransformRejectsInvalidArguments) {
  float fake_data = 0.0F;
  float fake_scratch = 0.0F;
  float fake_output = 0.0F;
  const auto shape = gaffa::FfaTransformShape{.rows = 2, .bins = 2};
  const auto input = gaffa::CudaFfaInput{
      .data = &fake_data,
      .nseries = 1,
      .nsamples = 4,
      .stride = 4,
      .shape = shape,
      .device_id = 0,
  };
  const auto scratch = gaffa::CudaFfaBuffer{
      .data = &fake_scratch,
      .nseries = 1,
      .stride = 4,
      .shape = shape,
      .device_id = 0,
  };
  const auto output = gaffa::CudaFfaBuffer{
      .data = &fake_output,
      .nseries = 1,
      .stride = 4,
      .shape = shape,
      .device_id = 0,
  };

  auto null_input = input;
  null_input.data = nullptr;
  EXPECT_THROW(gaffa::ffa_transform_block_cuda(null_input, scratch, output),
               std::invalid_argument);

  auto empty_series = input;
  empty_series.nseries = 0;
  EXPECT_THROW(gaffa::ffa_transform_block_cuda(empty_series, scratch, output),
               std::invalid_argument);

  auto empty_input = input;
  empty_input.nsamples = 0;
  EXPECT_THROW(gaffa::ffa_transform_block_cuda(empty_input, scratch, output),
               std::invalid_argument);

  auto short_input_stride = input;
  short_input_stride.stride = 3;
  EXPECT_THROW(
      gaffa::ffa_transform_block_cuda(short_input_stride, scratch, output),
      std::invalid_argument);

  auto empty_rows = input;
  empty_rows.shape.rows = 0;
  EXPECT_THROW(gaffa::ffa_transform_block_cuda(empty_rows, scratch, output),
               std::invalid_argument);

  auto invalid_bins = input;
  invalid_bins.shape.bins = 1;
  EXPECT_THROW(gaffa::ffa_transform_block_cuda(invalid_bins, scratch, output),
               std::invalid_argument);

  auto bad_device = input;
  bad_device.device_id = 1;
  EXPECT_THROW(gaffa::ffa_transform_block_cuda(bad_device, scratch, output),
               std::invalid_argument);

  auto bad_scratch_device = scratch;
  bad_scratch_device.device_id = 1;
  EXPECT_THROW(
      gaffa::ffa_transform_block_cuda(input, bad_scratch_device, output),
      std::invalid_argument);

  auto bad_output_device = output;
  bad_output_device.device_id = 1;
  EXPECT_THROW(
      gaffa::ffa_transform_block_cuda(input, scratch, bad_output_device),
      std::invalid_argument);

  auto null_scratch = scratch;
  null_scratch.data = nullptr;
  EXPECT_THROW(gaffa::ffa_transform_block_cuda(input, null_scratch, output),
               std::invalid_argument);

  auto null_output = output;
  null_output.data = nullptr;
  EXPECT_THROW(gaffa::ffa_transform_block_cuda(input, scratch, null_output),
               std::invalid_argument);

  auto wrong_scratch_series = scratch;
  wrong_scratch_series.nseries = 2;
  EXPECT_THROW(
      gaffa::ffa_transform_block_cuda(input, wrong_scratch_series, output),
      std::invalid_argument);

  auto wrong_output_shape = output;
  wrong_output_shape.shape.bins = 3;
  EXPECT_THROW(
      gaffa::ffa_transform_block_cuda(input, scratch, wrong_output_shape),
      std::invalid_argument);

  auto short_scratch = scratch;
  short_scratch.stride = 3;
  EXPECT_THROW(gaffa::ffa_transform_block_cuda(input, short_scratch, output),
               std::invalid_argument);

  auto short_output = output;
  short_output.stride = 3;
  EXPECT_THROW(gaffa::ffa_transform_block_cuda(input, scratch, short_output),
               std::invalid_argument);

  auto short_input = input;
  short_input.nsamples = 3;
  short_input.stride = 3;
  EXPECT_THROW(gaffa::ffa_transform_block_cuda(short_input, scratch, output),
               std::invalid_argument);

  auto alias_scratch = scratch;
  alias_scratch.data = &fake_data;
  EXPECT_THROW(gaffa::ffa_transform_block_cuda(input, alias_scratch, output),
               std::invalid_argument);

  EXPECT_THROW(gaffa::ffa_transform_block_cuda(
                   input, scratch, output,
                   gaffa::CudaLaunchOptions{.synchronize_after_call = false}),
               std::invalid_argument);
}
