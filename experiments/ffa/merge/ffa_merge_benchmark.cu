#include "gaffa/cuda_memory.h"
#include "gaffa/ffa_cuda.h"
#include "gaffa/time_series.h"

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Compile the actual production kernels and cached schedules in a separate
// benchmark namespace; do not maintain a simplified reference kernel.
namespace gaffa::merge_reference {
namespace {
#include "ffa_cuda_kernels.cuh"
#include "ffa_cuda_transform.cuh"
#include "ffa_cuda_reduction.cuh"
// This fragment closes its private namespace, as in ffa_cuda.cu.
#include "ffa_cuda_program.cuh"
}  // namespace gaffa::merge_reference

namespace {
namespace ref = gaffa::merge_reference;
using Role = ref::FfaCudaBufferRole;
using Merge = ref::FfaCudaMergeOp;
using Clock = std::chrono::steady_clock;

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Pair {
  std::size_t begin = 0;
  std::size_t rows = 0;
  Role source = Role::Input;
  Role destination = Role::Output;
};

struct Config {
  unsigned int tile = 0;
  unsigned int threads = 256;
};

__device__ __forceinline__ void row_dependencies(
    std::size_t rows, std::size_t bins, std::size_t shift,
    std::size_t& head, std::size_t& tail, std::size_t& roll) {
  const auto head_rows = rows / 2;
  const auto tail_rows = rows - head_rows;
  const float head_scale = static_cast<float>(head_rows - 1) /
                           static_cast<float>(rows - 1);
  const float tail_scale = static_cast<float>(tail_rows - 1) /
                           static_cast<float>(rows - 1);
  head = static_cast<std::size_t>(head_scale * static_cast<float>(shift) + 0.5F);
  tail = static_cast<std::size_t>(tail_scale * static_cast<float>(shift) + 0.5F);
  roll = (shift - tail) % bins;
}

__global__ void fused_pair_kernel(
    const float* input, float* scratch, float* output,
    std::size_t stride, std::size_t bins, const Pair* operations,
    unsigned int tile, unsigned int* invalid) {
  __shared__ Pair pair;
  __shared__ std::size_t head_begin, head_count, tail_begin, tail_count;
  const std::size_t first = static_cast<std::size_t>(blockIdx.x) * tile;
  if (threadIdx.x == 0) {
    pair = operations[blockIdx.y];
    if (first < pair.rows) {
      const auto last = min(first + tile, pair.rows) - 1;
      std::size_t head_last = 0, tail_last = 0, ignored = 0;
      row_dependencies(pair.rows, bins, first, head_begin, tail_begin, ignored);
      row_dependencies(pair.rows, bins, last, head_last, tail_last, ignored);
      head_count = head_last - head_begin + 1;
      tail_count = tail_last - tail_begin + 1;
    }
  }
  __syncthreads();
  if (first >= pair.rows) return;
  if (head_count + tail_count > tile + 4) {
    if (threadIdx.x == 0) atomicExch(invalid, 1U);
    return;
  }
  extern __shared__ float profiles[];
  const auto series_offset = static_cast<std::size_t>(blockIdx.z) * stride;
  const float* source = ref::select_const_buffer(pair.source, input, scratch, output) +
                        series_offset;
  float* destination = ref::select_mutable_buffer(pair.destination, scratch, output) +
                        series_offset;
  const unsigned int lane = threadIdx.x % 32;
  const unsigned int warp = threadIdx.x / 32;
  const unsigned int warps = blockDim.x / 32;
  for (std::size_t row = warp; row < head_count + tail_count; row += warps) {
    const bool is_head = row < head_count;
    const auto rows = is_head ? pair.rows / 2 : pair.rows - pair.rows / 2;
    const auto begin = pair.begin + (is_head ? 0 : pair.rows / 2);
    const auto shift = is_head ? head_begin + row : tail_begin + row - head_count;
    if (rows == 1) {
      for (std::size_t bin = lane; bin < bins; bin += 32) {
        profiles[row * bins + bin] = source[begin * bins + bin];
      }
      continue;
    }
    std::size_t head = 0, tail = 0, roll = 0;
    if (lane == 0) row_dependencies(rows, bins, shift, head, tail, roll);
    head = __shfl_sync(0xffffffffU, head, 0);
    tail = __shfl_sync(0xffffffffU, tail, 0);
    roll = __shfl_sync(0xffffffffU, roll, 0);
    for (std::size_t bin = lane; bin < bins; bin += 32) {
      const auto tail_bin = bin + roll < bins ? bin + roll : bin + roll - bins;
      profiles[row * bins + bin] =
          source[(begin + head) * bins + bin] +
          source[(begin + rows / 2 + tail) * bins + tail_bin];
    }
  }
  __syncthreads();
  for (std::size_t local = warp; local < tile && first + local < pair.rows;
       local += warps) {
    const auto shift = first + local;
    std::size_t head = 0, tail = 0, roll = 0;
    if (lane == 0) row_dependencies(pair.rows, bins, shift, head, tail, roll);
    head = __shfl_sync(0xffffffffU, head, 0);
    tail = __shfl_sync(0xffffffffU, tail, 0);
    roll = __shfl_sync(0xffffffffU, roll, 0);
    for (std::size_t bin = lane; bin < bins; bin += 32) {
      const auto tail_bin = bin + roll < bins ? bin + roll : bin + roll - bins;
      destination[(pair.begin + shift) * bins + bin] =
          profiles[(head - head_begin) * bins + bin] +
          profiles[(head_count + tail - tail_begin) * bins + tail_bin];
    }
  }
}

__global__ void fill_kernel(float* values, std::size_t count) {
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < count; index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    std::uint32_t x = static_cast<std::uint32_t>(index) ^ 0x9e3779b9U;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    values[index] = static_cast<float>(static_cast<int>(x & 0x00ffffffU) - 8388608) /
                    8388608.0F;
  }
}

__global__ void compare_kernel(const float* expected, const float* actual,
                               std::size_t count, unsigned long long* mismatch) {
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < count; index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    if (__float_as_uint(expected[index]) != __float_as_uint(actual[index])) {
      atomicMin(mismatch, static_cast<unsigned long long>(index));
    }
  }
}

template <typename T>
gaffa::CudaDeviceBuffer<T> upload(const std::vector<T>& values) {
  gaffa::CudaDeviceBuffer<T> result(values.size());
  if (!values.empty()) {
    check(cudaMemcpy(result.data(), values.data(), values.size() * sizeof(T),
                      cudaMemcpyHostToDevice));
  }
  return result;
}

struct Buffers {
  gaffa::CudaDeviceBuffer<float> input, scratch, expected, actual;
  gaffa::CudaDeviceBuffer<unsigned int> invalid{1};
  gaffa::CudaDeviceBuffer<unsigned long long> mismatch{1};
  gaffa::CudaFfaInput view;

  Buffers(std::size_t rows, std::size_t bins, std::size_t series)
      : input(ref::checked_multiply(
            ref::checked_multiply(rows, bins, "benchmark extent overflow"),
            series, "benchmark extent overflow")),
        scratch(input.size()), expected(input.size()), actual(input.size()),
        view{.data = input.data(), .nseries = series, .nsamples = rows * bins,
             .stride = rows * bins, .shape = {rows, bins}, .device_id = 0} {
    fill_kernel<<<256, 256>>>(input.data(), input.size());
    check(cudaMemset(invalid.data(), 0, sizeof(unsigned int)));
    check(cudaGetLastError());
  }

  gaffa::CudaFfaBuffer scratch_view(bool swapped = false) {
    return {.data = swapped ? actual.data() : scratch.data(),
            .nseries = view.nseries, .stride = view.stride, .shape = view.shape};
  }
  gaffa::CudaFfaBuffer output_view(bool reference, bool swapped = false) {
    return {.data = reference ? expected.data()
                             : (swapped ? scratch.data() : actual.data()),
            .nseries = view.nseries, .stride = view.stride, .shape = view.shape};
  }

  void validate(const float* result) {
    check(cudaMemset(mismatch.data(), 0xff, sizeof(unsigned long long)));
    compare_kernel<<<256, 256>>>(expected.data(), result, input.size(), mismatch.data());
    unsigned long long first = 0;
    unsigned int invalid_value = 0;
    check(cudaMemcpy(&first, mismatch.data(), sizeof(first), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(&invalid_value, invalid.data(), sizeof(invalid_value), cudaMemcpyDeviceToHost));
    if (invalid_value || first != std::numeric_limits<unsigned long long>::max()) {
      throw std::runtime_error("two-level merge mismatch at element " + std::to_string(first));
    }
  }
};

std::size_t shared_bytes(Config config, std::size_t bins) {
  return (static_cast<std::size_t>(config.tile) + 4) * bins * sizeof(float);
}

std::vector<Config> configurations(std::size_t bins) {
  int limit = 0;
  check(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
  cudaFuncAttributes attributes{};
  check(cudaFuncGetAttributes(&attributes, fused_pair_kernel));
  const auto available = static_cast<std::size_t>(limit) - attributes.sharedSizeBytes;
  check(cudaFuncSetAttribute(fused_pair_kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(available)));
  std::vector<Config> result;
  for (const unsigned int tile : {2, 4, 8, 16, 32, 64}) {
    for (const unsigned int threads : {128, 256}) {
      const Config config{tile, threads};
      if (shared_bytes(config, bins) <= available) result.push_back(config);
    }
  }
  if (result.empty()) throw std::runtime_error("no two-level tile fits shared memory");
  return result;
}

void launch_pairs(const gaffa::CudaDeviceBuffer<Pair>& pairs,
                   std::size_t max_rows, Config config, Buffers& buffers,
                   bool swapped = false) {
  const dim3 grid(ref::checked_grid_dim((max_rows + config.tile - 1) / config.tile,
                                        "merge tile grid overflow"),
                  ref::checked_grid_dim(pairs.size(), "merge op grid overflow"),
                  ref::checked_grid_dim(buffers.view.nseries, "merge series grid overflow"));
  const auto scratch = buffers.scratch_view(swapped);
  const auto output = buffers.output_view(false, swapped);
  fused_pair_kernel<<<grid, config.threads, shared_bytes(config, buffers.view.shape.bins)>>>(
      buffers.input.data(), scratch.data, output.data, buffers.view.stride,
      buffers.view.shape.bins, pairs.data(), config.tile, buffers.invalid.data());
  check(cudaGetLastError());
}

Merge merge_op(std::size_t begin, std::size_t rows, Role source, Role destination) {
  return {.head_role = source, .tail_role = source, .output_role = destination,
          .head_begin_row = begin, .tail_begin_row = begin + rows / 2,
          .output_begin_row = begin, .head_rows = rows / 2,
          .tail_rows = rows - rows / 2, .output_rows = rows};
}

struct PairStage {
  std::vector<ref::FfaCudaTransformLevel> levels{2};
  std::vector<ref::FfaCudaDeviceTransformLevel> device;
  gaffa::CudaDeviceBuffer<Pair> pairs;
  std::size_t max_rows = 0;

  PairStage(gaffa::FfaTransformShape shape, std::size_t operation_rows) {
    std::vector<Pair> host;
    const auto partition = [&](auto&& self, std::size_t begin, std::size_t rows) -> void {
      if (rows > operation_rows) {
        self(self, begin, rows / 2);
        self(self, begin + rows / 2, rows - rows / 2);
        return;
      }
      if (rows < 3) throw std::invalid_argument("two-level stage needs >= 3 rows");
      host.push_back({begin, rows, Role::Input, Role::Output});
      max_rows = std::max(max_rows, rows);
      for (const bool tail : {false, true}) {
        const auto child_begin = begin + (tail ? rows / 2 : 0);
        const auto child_rows = tail ? rows - rows / 2 : rows / 2;
        if (child_rows == 1) {
          levels[0].copy_ops.push_back({Role::Input, Role::Scratch, child_begin,
                                        child_begin, 1});
        } else {
          levels[0].merge_ops.push_back(merge_op(child_begin, child_rows,
                                                 Role::Input, Role::Scratch));
        }
      }
      levels[1].merge_ops.push_back(merge_op(begin, rows, Role::Scratch, Role::Output));
    };
    partition(partition, 0, shape.rows);
    pairs = upload(host);
    device = ref::materialize_device_levels(levels, shape);
  }

  void baseline(Buffers& buffers) {
    ref::launch_transform_levels(levels, device, buffers.view,
        buffers.scratch_view(), buffers.output_view(true),
        {.synchronize_after_call = false});
  }
  void fused(Buffers& buffers, Config config) {
    launch_pairs(pairs, max_rows, config, buffers);
  }
};

bool covers_uniform(std::span<const Merge> ops, std::size_t rows) {
  if (ops.empty()) return false;
  std::size_t begin = 0;
  for (const auto& op : ops) {
    if (op.output_begin_row != begin || op.head_begin_row != begin ||
        op.head_rows != op.output_rows / 2 ||
        op.tail_begin_row != begin + op.head_rows ||
        op.head_rows + op.tail_rows != op.output_rows ||
        op.head_role != ops.front().head_role ||
        op.tail_role != ops.front().head_role ||
        op.output_role != ops.front().output_role) return false;
    begin += op.output_rows;
  }
  return begin == rows;
}

struct FullTransform {
  struct Stage {
    std::size_t level = 0;
    bool swapped = false;
    gaffa::CudaDeviceBuffer<Pair> pairs;
    std::size_t max_rows = 0;
  };
  ref::FfaCudaProgramBuildState host;
  ref::FfaCudaProgramOps device;
  ref::FfaCudaProgramTask task;
  std::vector<Stage> stages;
  bool final_swapped = false;
  std::size_t fused_levels = 0;

  explicit FullTransform(gaffa::FfaTransformShape shape) {
    ref::FfaCudaProgramGroup group;
    ref::append_program_task_layout({.shape = shape}, host, group, 0);
    task = group.tasks.front();
    ref::configure_subtree_dynamic_shared_memory(host.max_subtree_shared_bytes);
    device = ref::materialize_program_ops(host);
    for (std::size_t index = 0; index < host.layout.levels.size();) {
      const auto& first = host.layout.levels[index];
      std::vector<Pair> pairs;
      std::size_t max_rows = 0;
      // Reserve the terminal level so a production executor could retain its
      // existing merge+detection fusion. This benchmark still materializes
      // that level in both paths to compare complete transform outputs.
      if (index + 2 < host.layout.levels.size()) {
        const auto& second = host.layout.levels[index + 1];
        const std::span<const Merge> children(host.merge_ops.data() + first.merge_offset,
                                               first.merge_count);
        const std::span<const Merge> parents(host.merge_ops.data() + second.merge_offset,
                                              second.merge_count);
        if (first.subtree_count == 0 && first.copy_count == 0 &&
            second.subtree_count == 0 && second.copy_count == 0 &&
            covers_uniform(children, shape.rows) && covers_uniform(parents, shape.rows) &&
            children.front().head_role != Role::Input &&
            children.front().head_role != children.front().output_role &&
            parents.front().head_role == children.front().output_role &&
            parents.front().output_role == children.front().head_role &&
            children.size() == parents.size() * 2) {
          bool matched = true;
          for (std::size_t parent = 0; parent < parents.size(); ++parent) {
            const auto& op = parents[parent];
            matched &= children[2 * parent].output_begin_row == op.head_begin_row &&
                       children[2 * parent].output_rows == op.head_rows &&
                       children[2 * parent + 1].output_begin_row == op.tail_begin_row &&
                       children[2 * parent + 1].output_rows == op.tail_rows;
            pairs.push_back({op.output_begin_row, op.output_rows,
                             children.front().head_role, children.front().output_role});
            max_rows = std::max(max_rows, op.output_rows);
          }
          if (!matched) pairs.clear();
        }
      }
      Stage stage{.level = index, .swapped = final_swapped,
                  .pairs = upload(pairs), .max_rows = max_rows};
      const bool fused = !pairs.empty();
      stages.push_back(std::move(stage));
      if (fused) {
        // A fused pair must write the opposite physical buffer. Remap all
        // following logical scratch/output roles, not just this launch.
        final_swapped = !final_swapped;
        fused_levels += 2;
      }
      index += fused ? 2 : 1;
    }
  }

  void baseline(Buffers& buffers) {
    ref::launch_program_transform(task, host.layout, device, buffers.view,
        buffers.scratch_view(), buffers.output_view(true),
        {.synchronize_after_call = false});
  }

  void fused(Buffers& buffers, Config config) {
    for (const auto& stage : stages) {
      if (stage.pairs.size() != 0) {
        launch_pairs(stage.pairs, stage.max_rows, config, buffers, stage.swapped);
      } else {
        const auto& level = host.layout.levels[stage.level];
        const auto scratch = buffers.scratch_view(stage.swapped);
        const auto output = buffers.output_view(false, stage.swapped);
        const gaffa::CudaLaunchOptions options{.synchronize_after_call = false};
        ref::launch_program_subtree_level(level, device, buffers.view, scratch, output, options);
        ref::launch_program_copy_level(level, device, buffers.view, scratch, output, options);
        ref::launch_program_merge_level(level, device, buffers.view, scratch, output, options);
      }
    }
  }

  const float* result(Buffers& buffers) const {
    return buffers.output_view(false, final_swapped).data;
  }
};

class Events {
 public:
  Events() { check(cudaEventCreate(&begin_)); check(cudaEventCreate(&end_)); }
  ~Events() { cudaEventDestroy(begin_); cudaEventDestroy(end_); }
  double measure(const std::function<void()>& run, int repetitions) {
    check(cudaEventRecord(begin_));
    for (int index = 0; index < repetitions; ++index) run();
    check(cudaEventRecord(end_));
    check(cudaEventSynchronize(end_));
    float milliseconds = 0.0F;
    check(cudaEventElapsedTime(&milliseconds, begin_, end_));
    return milliseconds / (1000.0 * repetitions);
  }
 private:
  cudaEvent_t begin_{}, end_{};
};

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

struct Measurement {
  Config config;
  double baseline = 0.0;
  double fused = 0.0;
};

template <typename Schedule, typename Result>
Measurement benchmark(const char* kind, Schedule& schedule, Buffers& buffers,
                        const std::vector<Config>& configs, int rounds,
                        std::ostream& tuning, Result result_pointer) {
  Events events;
  schedule.baseline(buffers);
  const double calibration = events.measure([&] { schedule.baseline(buffers); }, 1);
  const int repetitions = std::clamp(static_cast<int>(0.02 / calibration), 1, 500);
  Config best = configs.front();
  double best_seconds = std::numeric_limits<double>::max();
  for (const auto config : configs) {
    schedule.fused(buffers, config);
    buffers.validate(result_pointer());
    std::vector<double> times;
    for (int round = 0; round < 3; ++round) {
      times.push_back(events.measure([&] { schedule.fused(buffers, config); }, repetitions));
    }
    const double seconds = median(times);
    int active = 0;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, fused_pair_kernel, config.threads,
        shared_bytes(config, buffers.view.shape.bins)));
    tuning << kind << ',' << buffers.view.shape.rows << ',' << buffers.view.shape.bins
           << ',' << buffers.view.nseries << ',' << config.tile << ',' << config.threads
           << ',' << shared_bytes(config, buffers.view.shape.bins) << ',' << active
           << ',' << seconds << '\n';
    if (seconds < best_seconds) { best_seconds = seconds; best = config; }
  }
  // Remeasure the selected configuration against the baseline in alternating
  // order, rather than reporting the minimum noisy tuning observation.
  std::vector<double> baseline, fused;
  for (int round = 0; round < rounds; ++round) {
    const auto measure_base = [&] {
      baseline.push_back(events.measure([&] { schedule.baseline(buffers); }, repetitions));
    };
    const auto measure_fused = [&] {
      fused.push_back(events.measure([&] { schedule.fused(buffers, best); }, repetitions));
    };
    if (round % 2) { measure_fused(); measure_base(); }
    else { measure_base(); measure_fused(); }
  }
  // A baseline run shares the scratch buffer, so regenerate both outputs in
  // dependency order immediately before checking the full result again.
  schedule.baseline(buffers);
  schedule.fused(buffers, best);
  buffers.validate(result_pointer());
  return {best, median(baseline), median(fused)};
}

struct Case {
  std::size_t rows, bins, series;
};

void self_test() {
  std::size_t cases = 0;
  for (const std::size_t rows : {3, 4, 5, 17, 31, 32, 33, 129, 257}) {
    for (const std::size_t bins : {2, 7, 180, 256, 513, 1024, 2049}) {
      Buffers buffers(rows, bins, 3);
      PairStage pair({rows, bins}, std::max<std::size_t>(8, rows));
      FullTransform full({rows, bins});
      const auto configs = configurations(bins);
      for (const unsigned int tile : {4, 16}) {
        const auto found = std::find_if(configs.begin(), configs.end(),
            [&](auto config) { return config.tile == tile && config.threads == 256; });
        if (found == configs.end()) continue;
        pair.baseline(buffers);
        pair.fused(buffers, *found);
        buffers.validate(buffers.actual.data());
        full.baseline(buffers);
        full.fused(buffers, *found);
        buffers.validate(full.result(buffers));
      }
      // Independent native CPU transform check for the complete FFA, not
      // merely agreement between two implementations of the stage formula.
      std::vector<float> input(rows * bins), scratch(input.size()), output(input.size());
      check(cudaMemcpy(input.data(), buffers.input.data(), input.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
      gaffa::ffa_transform_block_cpu(input, {rows, bins}, scratch, output);
      full.baseline(buffers);
      check(cudaMemcpy(input.data(), buffers.expected.data(), input.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
      if (std::memcmp(input.data(), output.data(), input.size() * sizeof(float))) {
        throw std::runtime_error("production CUDA/CPU reference mismatch");
      }
      ++cases;
    }
  }
  std::cout << "self_test_passed cases=" << cases
            << " stage_and_full_transform=bit_exact series=3\n";
}

std::size_t integer(const char* text) {
  const std::string value(text);
  if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
    throw std::invalid_argument("invalid integer: " + value);
  }
  return std::stoull(value);
}

int run(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--self-test") {
    self_test();
    return 0;
  }
  if (argc != 1 && argc != 6 && argc != 7) {
    throw std::invalid_argument(
        "usage: gaffa_ffa_merge_benchmark [rows bins nseries operation_rows rounds [output_dir]] "
        "or --self-test");
  }
  std::vector<Case> cases{{10172, 256, 32}, {73242, 180, 32},
                         {73242, 256, 32}, {65536, 256, 32},
                         {73242, 513, 16}, {73242, 1024, 8}};
  std::size_t operation_rows = 512;
  int rounds = 7;
  std::filesystem::path output_dir = "reports/ffa-merge-fusion";
  if (argc >= 6) {
    cases = {{integer(argv[1]), integer(argv[2]), integer(argv[3])}};
    operation_rows = integer(argv[4]);
    const auto requested_rounds = integer(argv[5]);
    if (requested_rounds > 100) throw std::invalid_argument("rounds must be <= 100");
    rounds = static_cast<int>(requested_rounds);
    if (argc == 7) output_dir = argv[6];
  }
  if (operation_rows < 8 || rounds < 3) throw std::invalid_argument("invalid benchmark schedule");
  std::filesystem::create_directories(output_dir);
  std::ofstream report(output_dir / "summary.csv"), tuning(output_dir / "tuning.csv");
  report.exceptions(std::ios::failbit | std::ios::badbit);
  tuning.exceptions(std::ios::failbit | std::ios::badbit);
  report << std::setprecision(17)
         << "kind,rows,bins,nseries,operation_rows,tile,threads,shared_bytes,baseline_seconds,"
            "fused_seconds,speedup,fused_levels,total_levels,bit_exact,four_buffer_bytes\n";
  tuning << std::setprecision(17)
         << "kind,rows,bins,nseries,tile,threads,shared_bytes,active_blocks_per_sm,seconds\n";
  cudaDeviceProp properties{};
  check(cudaGetDeviceProperties(&properties, 0));
  std::cout << std::setprecision(9) << "device=" << properties.name
            << " registers_and_shared_limits=runtime tuning_and_allocations=excluded"
               " terminal_merge_reserved=1\n";
  const auto start = Clock::now();
  for (const auto item : cases) {
    if (item.rows < 3 || item.rows > (1ULL << 23) || item.bins < 2 ||
        item.bins > 8192 || item.series == 0 || item.series > 65535) {
      throw std::invalid_argument("invalid benchmark shape");
    }
    const auto elements = ref::checked_multiply(
        ref::checked_multiply(item.rows, item.bins, "benchmark extent overflow"),
        item.series, "benchmark extent overflow");
    std::size_t free_bytes = 0, total_bytes = 0;
    check(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (elements > free_bytes / (5 * sizeof(float))) {
      throw std::runtime_error("four-buffer experiment exceeds 80% free device memory");
    }
    Buffers buffers(item.rows, item.bins, item.series);
    const auto configs = configurations(item.bins);
    PairStage pair({item.rows, item.bins}, operation_rows);
    FullTransform full({item.rows, item.bins});
    const auto write = [&](const char* kind, Measurement value, std::size_t fused_levels,
                            std::size_t total_levels) {
      report << kind << ',' << item.rows << ',' << item.bins << ',' << item.series
             << ',' << operation_rows << ',' << value.config.tile << ',' << value.config.threads
             << ',' << shared_bytes(value.config, item.bins) << ',' << value.baseline
             << ',' << value.fused << ',' << value.baseline / value.fused << ','
             << fused_levels << ',' << total_levels << ",1," << elements * 4 * sizeof(float) << '\n';
      report.flush();
      std::cout << "kind=" << kind << " rows=" << item.rows << " bins=" << item.bins
                << " nseries=" << item.series << " tile=" << value.config.tile
                << " threads=" << value.config.threads << " baseline_seconds=" << value.baseline
                << " fused_seconds=" << value.fused << " speedup=" << value.baseline / value.fused
                << " fused_levels=" << fused_levels << '/' << total_levels << " bit_exact=1\n"
                << std::flush;
    };
    write("pair", benchmark("pair", pair, buffers, configs, rounds, tuning,
                              [&] { return buffers.actual.data(); }), 2, 2);
    write("full", benchmark("full", full, buffers, configs, rounds, tuning,
                              [&] { return full.result(buffers); }),
          full.fused_levels, full.host.layout.levels.size());
  }
  std::cout << "reports=" << output_dir << " wall_seconds="
            << std::chrono::duration<double>(Clock::now() - start).count()
            << "\nFull means complete transform, not preprocessing/detection/search.\n";
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  try { return run(argc, argv); }
  catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
