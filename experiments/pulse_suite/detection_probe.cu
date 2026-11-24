#include "detection_probe.h"

#include "../ffa/graph/ffa_graph.h"
// The pulse suite already uses the same CUDA error helper for its FFTs.
#include "whitening_pipeline.h"

#include "gaffa/ffa_cuda.h"

#include <cub/block/block_scan.cuh>

#include <algorithm>
#include <map>

namespace gaffa_benchmark::suite {
namespace {

using whitening_experiment::check;
constexpr int threads = 256;
constexpr int warp_count = threads / 32;
constexpr std::array<int, 2> extra_widths{16, 34};
constexpr float tail_height = 1.0F / 3;

struct Template {
  int width;
  int core;
  float tail;
  float baseline;
  float inverse_norm;
};

Template make_template(int bins, int width, int core, float tail) {
  const double sum = core + double(tail) * (width - core);
  const double squares = core + double(tail) * tail * (width - core);
  return {width, core, tail, static_cast<float>(sum / bins),
          static_cast<float>(1 / std::sqrt(squares - sum * sum / bins))};
}

// One value per trial frequency suffices for the suite's max-per-cell reducer.
__global__ void score_rows(const float* profiles, int bins, int max_width, const Template* bank,
                           int count, float noise, float* scores) {
  using Scan = cub::BlockScan<float, threads>;
  __shared__ Scan::TempStorage scan;
  __shared__ float carry;
  __shared__ float warp_scores[warp_count];
  extern __shared__ float prefix[];
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  const auto* profile = profiles + std::size_t(blockIdx.x) * bins;
  if (tid == 0) prefix[0] = 0;
  __syncthreads();
  for (int first = 0; first < bins; first += threads) {
    const int i = first + tid;
    const float previous = prefix[first];
    float sum;
    Scan(scan).InclusiveSum(i < bins ? profile[i] : 0.0F, sum);
    if (i < bins) prefix[i + 1] = previous + sum;
    __syncthreads();
  }
  if (tid == 0) carry = prefix[bins];
  __syncthreads();
  for (int i = tid + 1; i <= max_width; i += threads) prefix[bins + i] = carry + prefix[i];
  __syncthreads();
  float best = -INFINITY;
  for (int t = warp; t < count; t += warp_count) {
    const auto shape = bank[t];
    const float baseline = shape.baseline * carry;
    for (int i = lane; i < bins; i += 32) {
      const float first = prefix[i];
      const float end = prefix[i + shape.width];
      const float response = shape.core == shape.width ? end - first :
          (prefix[i + shape.core] - first) + shape.tail * (end - prefix[i + shape.core]);
      best = fmaxf(best, (response - baseline) * shape.inverse_norm);
    }
  }
  for (int stride = 16; stride > 0; stride /= 2) best = fmaxf(best, __shfl_down_sync(0xffffffffU, best, stride));
  if (lane == 0) warp_scores[warp] = best;
  __syncthreads();
  if (tid == 0) {
    for (float score : warp_scores) best = fmaxf(best, score);
    scores[blockIdx.x] = best / noise;
  }
}

struct Event {
  cudaEvent_t value{};
  Event() { check(cudaEventCreate(&value)); }
  ~Event() { cudaEventDestroy(value); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
};

struct Task {
  std::size_t group, index, first, rows, offset;
  int bins;
  float noise;
};

struct Bank {
  std::array<int, detection_banks.size()> count{};
  std::array<gaffa::CudaDeviceBuffer<Template>, detection_banks.size()> device{};
  int max_width = 0;
};

Bank make_bank(int bins, std::span<const std::size_t> native) {
  std::vector<Template> shapes;
  Bank result;
  for (auto w : native) {
    shapes.push_back(make_template(bins, static_cast<int>(w), static_cast<int>(w), 0));
    result.max_width = std::max(result.max_width, static_cast<int>(w));
  }
  const auto original = shapes.size();
  for (std::size_t variant = 0; variant < result.device.size(); ++variant) {
    shapes.resize(original);
    if (variant != 0) {
      for (int w : extra_widths) {
        if (w > result.max_width || std::ranges::find(native, std::size_t(w)) != native.end()) {
          throw std::invalid_argument("probe requires two missing widths inside native coverage");
        }
        shapes.push_back(make_template(bins, w, variant == 1 ? w : w / 3, variant == 1 ? 0 : tail_height));
      }
    }
    result.count[variant] = static_cast<int>(shapes.size());
    result.device[variant] = gaffa::CudaDeviceBuffer<Template>(shapes.size());
    check(cudaMemcpy(result.device[variant].data(), shapes.data(), result.device[variant].bytes(), cudaMemcpyHostToDevice));
  }
  return result;
}

}  // namespace

class DetectionProbe::Impl {
 public:
  Impl(const gaffa::FfaSearchPlan& plan, int device)
      : program(plan, {.device_id = device}), input(plan.observation.nsamples), launch{.device_id = device,
        .synchronize_after_call = false} {
    const auto& layout = program.execution_plan();
    prepared = gaffa::CudaDeviceBuffer<float>(layout.max_prepared_nsamples());
    scratch = gaffa::CudaDeviceBuffer<float>(layout.max_transform_elements());
    output = gaffa::CudaDeviceBuffer<float>(layout.max_transform_elements());
    for (std::size_t g = 0; g < layout.groups().size(); ++g) {
      const auto& entries = layout.groups()[g].tasks;
      for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto& task = entries[i].task;
        std::size_t first = 0, end = task.rows_eval;
        if (graph::trial_frequency(task, end - 1) > 0.2 || graph::trial_frequency(task, 0) < 0.05) continue;
        while (first < end && graph::trial_frequency(task, first) > 0.2) ++first;
        while (end > first && graph::trial_frequency(task, end - 1) < 0.05) --end;
        if (first == end) continue;
        const auto bins = static_cast<int>(task.bins);
        if (!banks.contains(bins)) banks.emplace(bins, make_bank(bins, plan.width_trials));
        tasks.push_back({g, i, first, end - first, frequencies.size(), bins,
                         gaffa::ffa_task_stdnoise(plan.observation, task)});
        for (auto row = first; row < end; ++row) frequencies.push_back(graph::trial_frequency(task, row));
      }
    }
    if (tasks.empty()) throw std::invalid_argument("no trial rows in probe period range");
    scores = gaffa::CudaDeviceBuffer<float>(frequencies.size() * detection_banks.size());
    events = std::make_unique<Event[]>(tasks.size() * detection_banks.size() * 2);
  }

  auto run(std::span<const float> series, float floor) {
    check(cudaMemcpy(input.data(), series.data(), series.size_bytes(), cudaMemcpyHostToDevice));
    const auto batch = gaffa::CudaTimeSeriesBatchView{input.data(), 1, series.size(), launch.device_id};
    const auto groups = program.execution_plan().groups();
    std::size_t previous = groups.size();
    for (std::size_t i = 0; i < tasks.size(); ++i) {
      const auto& item = tasks[i];
      const auto& entry = groups[item.group].tasks[item.index];
      if (item.group != previous) {
        const auto count = entry.task.prepared_nsamples;
        gaffa::prepare_ffa_input_cuda(batch, entry.task, {prepared.data(), count, launch.device_id}, launch);
        previous = item.group;
      }
      const auto n = entry.task.prepared_nsamples;
      const auto elements = entry.transform_elements;
      gaffa::ffa_transform_block_cuda(program, item.group, item.index,
          {prepared.data(), 1, n, n, entry.shape, launch.device_id},
          {scratch.data(), 1, elements, entry.shape, launch.device_id},
          {output.data(), 1, elements, entry.shape, launch.device_id}, launch);
      const auto& bank = banks.at(item.bins);
      for (std::size_t offset = 0; offset < detection_banks.size(); ++offset) {
        const auto v = (offset + i + iteration) % detection_banks.size();
        const auto e = (i * detection_banks.size() + v) * 2;
        check(cudaEventRecord(events[e].value));
        score_rows<<<item.rows, threads, sizeof(float) * (item.bins + bank.max_width + 1)>>>(
            output.data() + item.first * item.bins, item.bins, bank.max_width, bank.device[v].data(),
            bank.count[v], item.noise, scores.data() + v * frequencies.size() + item.offset);
        check(cudaGetLastError());
        check(cudaEventRecord(events[e + 1].value));
      }
    }
    ++iteration;
    std::vector<float> readback(scores.size());
    check(cudaMemcpy(readback.data(), scores.data(), scores.bytes(), cudaMemcpyDeviceToHost));
    std::array<DetectionSample, detection_banks.size()> result;
    for (std::size_t v = 0; v < result.size(); ++v) {
      for (std::size_t i = 0; i < tasks.size(); ++i) {
        float ms = 0;
        const auto e = (i * result.size() + v) * 2;
        check(cudaEventElapsedTime(&ms, events[e].value, events[e + 1].value));
        result[v].kernel_ms += ms;
      }
      for (std::size_t i = 0; i < frequencies.size(); ++i) {
        const float value = readback[v * frequencies.size() + i];
        if (value >= floor) result[v].peaks.push_back({frequencies[i], value});
      }
    }
    return result;
  }

  gaffa::CudaFfaProgram program;
  gaffa::CudaDeviceBuffer<float> input, prepared, scratch, output, scores;
  gaffa::CudaLaunchOptions launch;
  std::map<int, Bank> banks;
  std::vector<Task> tasks;
  std::vector<double> frequencies;
  std::unique_ptr<Event[]> events;
  std::size_t iteration = 0;
};

DetectionProbe::DetectionProbe(const gaffa::FfaSearchPlan& plan, int device)
    : impl_(std::make_unique<Impl>(plan, device)) {}
DetectionProbe::~DetectionProbe() = default;
std::array<DetectionSample, detection_banks.size()> DetectionProbe::run(std::span<const float> input, float floor) {
  return impl_->run(input, floor);
}

void test_detection_probe() {
  constexpr int bins = 279;
  constexpr std::array<std::size_t, 10> widths{1, 2, 3, 4, 6, 9, 13, 19, 28, 42};
  const auto bank = make_bank(bins, widths);
  std::vector<float> row(bins);
  for (int i = 0; i < bins; ++i) row[i] = 0.25F * std::cos(1.2 * i) + (i > 265 || i < 4 ? 1 : 0);
  gaffa::CudaDeviceBuffer<float> profiles(bins), score(1);
  check(cudaMemcpy(profiles.data(), row.data(), profiles.bytes(), cudaMemcpyHostToDevice));
  for (std::size_t v = 0; v < bank.device.size(); ++v) {
    std::vector<Template> shapes(bank.count[v]);
    check(cudaMemcpy(shapes.data(), bank.device[v].data(), bank.device[v].bytes(), cudaMemcpyDeviceToHost));
    double reference = 0;
    for (const auto& t : shapes) {
      for (int phase = 0; phase < bins; ++phase) {
        double sum = 0;
        for (int i = 0; i < bins; ++i) {
          const double height = i < t.core ? 1 : i < t.width ? t.tail : 0;
          sum += (height - t.baseline) * row[(phase + i) % bins];
        }
        reference = std::max(reference, sum * t.inverse_norm);
      }
    }
    score_rows<<<1, threads, sizeof(float) * (bins + bank.max_width + 1)>>>(
        profiles.data(), bins, bank.max_width, bank.device[v].data(), bank.count[v], 1, score.data());
    check(cudaGetLastError());
    float actual = 0;
    check(cudaMemcpy(&actual, score.data(), sizeof(actual), cudaMemcpyDeviceToHost));
    if (std::abs(reference - actual) > 2e-5) throw std::runtime_error("detector differs from direct dot product");
  }
}

}  // namespace gaffa_benchmark::suite
