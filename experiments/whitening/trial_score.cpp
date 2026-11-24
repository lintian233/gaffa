#include "trial_score.h"

#include "../ffa/graph/ffa_graph.h"
#include "gaffa/time_series.h"

#include <cmath>
#include <stdexcept>

namespace gaffa_benchmark::random_walk {
namespace {

std::size_t add_mod(std::size_t lhs, std::size_t rhs, std::size_t modulus) {
  return lhs >= modulus - rhs ? lhs - (modulus - rhs) : lhs + rhs;
}

template <typename Sink>
void visit_fold_rows(std::size_t rows, std::size_t bins, std::size_t shift,
                     std::size_t offset, std::size_t roll, const Sink& sink) {
  if (rows == 1) {
    sink(offset, roll);
    return;
  }
  const auto op = graph::dependency(rows, bins, shift);
  const auto head = rows / 2;
  visit_fold_rows(head, bins, op.head, offset, roll, sink);
  visit_fold_rows(rows - head, bins, op.tail, offset + head,
                  add_mod(roll, op.roll, bins), sink);
}

// Successive downsampled bins can share at most one original sample. Hold
// back that sample until both of its coefficients have been accumulated.
template <typename Sink>
class WeightStream {
 public:
  explicit WeightStream(const Sink& sink) : sink_(sink) {}

  void add(std::size_t begin, std::size_t count, double value) {
    if (count == 0) return;
    if (pending_ && begin == pending_index_) {
      pending_value_ += value;
      ++begin;
      if (--count == 0) return;
    }
    flush();
    if (begin < cursor_) {
      throw std::logic_error("unexpected overlap in trial coefficients");
    }
    emit_gap(begin);
    if (count > 1) sink_(begin, count - 1, value);
    pending_index_ = begin + count - 1;
    pending_value_ = value;
    pending_ = true;
  }

  void finish(std::size_t size) {
    flush();
    emit_gap(size);
  }

 private:
  void flush() {
    if (!pending_) return;
    sink_(pending_index_, 1, pending_value_);
    cursor_ = pending_index_ + 1;
    pending_ = false;
  }

  void emit_gap(std::size_t until) {
    if (cursor_ < until) sink_(cursor_, until - cursor_, 0.0);
  }

  const Sink& sink_;
  bool pending_ = false;
  std::size_t cursor_ = 0;
  std::size_t pending_index_ = 0;
  double pending_value_ = 0.0;
};

template <typename Sink>
void visit_weights(std::size_t size, const BoxcarTrial& trial, const Sink& sink) {
  const auto& task = trial.task;
  const auto bins = task.bins;
  const auto factor = task.downsample_factor;
  if (size < 2 || !std::isfinite(factor) || factor < 1.0 || bins < 2 ||
      !task.rows_eval || task.rows_eval > task.rows || trial.shift >= task.rows_eval ||
      !trial.width || trial.width >= bins || trial.phase >= bins) {
    throw std::invalid_argument("invalid random walk boxcar trial");
  }
  const auto prepared = factor == 1.0 ? size : gaffa::downsampled_size(size, factor);
  if (task.prepared_nsamples != prepared || task.rows > prepared / bins) {
    throw std::invalid_argument("random walk boxcar extent exceeds input");
  }

  WeightStream stream(sink);
  const double baseline = -static_cast<double>(trial.width) / bins;
  visit_fold_rows(task.rows, bins, trial.shift, 0, 0,
                  [&](std::size_t row, std::size_t roll) {
    const auto on_begin = add_mod(trial.phase, roll, bins);
    for (std::size_t bin = 0; bin < bins; ++bin) {
      const auto distance = bin >= on_begin ? bin - on_begin : bins - (on_begin - bin);
      const double weight = baseline + (distance < trial.width ? 1.0 : 0.0);
      const auto index = row * bins + bin;
      if (factor == 1.0) {
        stream.add(index, 1, weight);
        continue;
      }
      // Match the linear coefficients (including float endpoint weights) of
      // downsample_weighted_sum_cpu, not an idealized box in folded phase.
      const double start = static_cast<double>(index) * factor;
      const double end = start + factor;
      const auto first = static_cast<std::size_t>(std::floor(start));
      const auto last = static_cast<std::size_t>(
          std::min(std::floor(end), static_cast<double>(size - 1)));
      if (first >= last) {
        throw std::invalid_argument("random walk boxcar downsample interval collapsed");
      }
      stream.add(first, 1, weight * static_cast<float>(first + 1 - start));
      stream.add(first + 1, last - first - 1, weight);
      stream.add(last, 1, weight * static_cast<float>(end - last));
    }
  });
  stream.finish(size);
}

class EdgeEnergy {
 public:
  EdgeEnergy(std::size_t size, double ratio)
      : differences_(size - 1), theta_(2.0 * std::asinh(std::sqrt(ratio) / 2.0)) {}

  void add(std::size_t index, double change) {
    const double left = change * gap(index + 1);
    carry_ *= std::exp(-theta_ * static_cast<double>(index - previous_));
    // For i <= j, A^-1[i,j] is proportional to
    // exp(-theta*(j-i))*gap(i+1)*gap(m-j), where m = N - 1.
    value_ += change * gap(differences_ - index) * (left + 2.0 * carry_);
    carry_ += left;
    previous_ = index;
  }

  double value() const {
    return value_ / (2.0 * std::sinh(theta_) * gap(differences_ + 1));
  }

 private:
  double gap(std::size_t distance) const {
    return -std::expm1(-2.0 * theta_ * static_cast<double>(distance));
  }

  std::size_t differences_;
  double theta_;
  std::size_t previous_ = 0;
  double carry_ = 0.0;
  double value_ = 0.0;
};

}  // namespace

double TrialScore::snr() const { return numerator / std::sqrt(variance); }

std::vector<float> fold_trial_profile(std::span<const float> input,
                                     const gaffa::FfaSearchTask& task, std::size_t shift) {
  std::vector<float> prepared;
  if (task.downsample_factor != 1.0) {
    prepared = gaffa::downsample_weighted_sum_cpu(input, task.downsample_factor);
    input = prepared;
  }
  if (task.bins < 2 || task.prepared_nsamples != input.size() ||
      task.rows > input.size() / task.bins || task.rows_eval > task.rows || shift >= task.rows_eval) {
    throw std::invalid_argument("invalid targeted fold extent");
  }
  std::vector<double> sums(task.bins);
  visit_fold_rows(task.rows, task.bins, shift, 0, 0, [&](std::size_t row, std::size_t roll) {
    for (std::size_t bin = 0; bin < task.bins; ++bin) {
      sums[bin] += input[row * task.bins + add_mod(bin, roll, task.bins)];
    }
  });
  return std::vector<float>(sums.begin(), sums.end());
}

TrialScore score_walk_trial(std::span<const float> weighted,
                           const BoxcarTrial& trial, WalkNoise noise) {
  if (weighted.size() < 2) throw std::invalid_argument("random walk score input is too short");
  const double ratio = noise.step_ratio();
  EdgeEnergy energy(weighted.size(), ratio);
  double numerator = 0.0;
  double sum = 0.0;
  double squares = 0.0;
  double previous = 0.0;
  std::size_t edges = 0;
  visit_weights(weighted.size(), trial,
                [&](std::size_t begin, std::size_t count, double value) {
    if (value != 0.0) {
      double part = 0.0;
      for (const float sample : weighted.subspan(begin, count)) part += sample;
      numerator += value * part;
    }
    if (begin != 0 && value != previous) {
      if (ratio > 0.0) energy.add(begin - 1, value - previous);
      ++edges;
    }
    previous = value;
    sum += count * value;
    squares += count * value * value;
  });
  const double information = ratio == 0.0
      ? squares - sum * sum / weighted.size() : energy.value();
  const double variance = information / noise.white_variance;
  if (!(variance > 0.0) || !std::isfinite(variance) || !std::isfinite(numerator)) {
    throw std::runtime_error("invalid random walk trial statistic");
  }
  return {numerator, variance, edges};
}

void add_trial_boxcar(std::span<float> data, const BoxcarTrial& trial,
                      double amplitude) {
  if (!std::isfinite(amplitude)) {
    throw std::invalid_argument("random walk injection amplitude must be finite");
  }
  visit_weights(data.size(), trial,
                [&](std::size_t begin, std::size_t count, double value) {
    const float shift = static_cast<float>(amplitude * value);
    for (auto& sample : data.subspan(begin, count)) sample += shift;
  });
}

}  // namespace gaffa_benchmark::random_walk
