#pragma once

#include "gaffa/ffa_plan.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gaffa_benchmark::graph {

inline std::size_t multiply(std::size_t a, std::size_t b) {
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
    throw std::overflow_error("FFA graph extent overflow");
  }
  return a * b;
}

inline double trial_frequency(const gaffa::FfaSearchTask& task,
                              std::size_t shift) {
  const double drift = task.rows > 1
                           ? static_cast<double>(shift) / (task.rows - 1)
                           : 0.0;
  const double period = task.effective_tsamp * task.bins * task.bins /
                        (static_cast<double>(task.bins) - drift);
  return 1.0 / period;
}

struct Selection {
  std::size_t stride = 1;
  std::vector<std::size_t> shifts;
  double additional_phase_bins = 0.0;
};

// Budget is the added *frequency-coordinate* phase error at +/- T/2 relative
// to the dense trial grid, in profile bins. It is not an SNR-loss guarantee,
// nor does it include the dense grid's existing error or FFA path rounding.
inline Selection select_shifts(std::size_t rows_eval, double step_phase_bins,
                               double budget_bins) {
  if (rows_eval == 0 || !std::isfinite(step_phase_bins) ||
      step_phase_bins < 0.0 || !std::isfinite(budget_bins) || budget_bins < 0.0) {
    throw std::invalid_argument("invalid FFA graph selection");
  }
  Selection result;
  const auto last = rows_eval - 1;
  const auto error = [&](std::size_t stride) {
    return static_cast<double>(std::min(stride, last) / 2) * step_phase_bins;
  };
  // Nested dyadic grids make increasing budgets comparable. Both original
  // endpoints remain present; no interval is removed from the search range.
  while (result.stride < rows_eval &&
         result.stride <= std::numeric_limits<std::size_t>::max() / 2 &&
         error(result.stride * 2) <= budget_bins) {
    result.stride *= 2;
  }
  for (std::size_t shift = 0;;) {
    result.shifts.push_back(shift);
    if (last - shift < result.stride) break;
    shift += result.stride;
  }
  if (result.shifts.back() != last) result.shifts.push_back(last);
  result.additional_phase_bins = error(result.stride);
  return result;
}

inline Selection select_shifts(const gaffa::FfaSearchTask& task,
                               double observation_seconds,
                               double budget_bins) {
  if (task.rows == 0 || task.rows_eval == 0 || task.rows_eval > task.rows ||
      task.bins <= 1 || !(task.effective_tsamp > 0.0) ||
      !std::isfinite(task.effective_tsamp) ||
      !(observation_seconds > 0.0) || !std::isfinite(observation_seconds)) {
    throw std::invalid_argument("invalid FFA graph task");
  }
  const double step = task.rows > 1
      ? observation_seconds /
            (2.0 * task.effective_tsamp * task.bins * (task.rows - 1))
      : 0.0;
  return select_shifts(task.rows_eval, step, budget_bins);
}

struct Dependency {
  std::size_t head = 0;
  std::size_t tail = 0;
  std::size_t roll = 0;
};

inline Dependency dependency(std::size_t rows, std::size_t bins,
                             std::size_t shift) {
  if (rows < 2 || bins <= 1 || shift >= rows) {
    throw std::invalid_argument("invalid FFA graph dependency");
  }
  const auto head_rows = rows / 2;
  const auto tail_rows = rows - head_rows;
  // Match the production transform's float rounding, including odd shapes.
  const float head_scale = static_cast<float>(head_rows - 1) /
                           static_cast<float>(rows - 1);
  const float tail_scale = static_cast<float>(tail_rows - 1) /
                           static_cast<float>(rows - 1);
  const auto head = static_cast<std::size_t>(head_scale * shift + 0.5F);
  const auto tail = static_cast<std::size_t>(tail_scale * shift + 0.5F);
  return {head, tail, (shift - tail) % bins};
}

inline std::uint64_t dense_merge_nodes(std::size_t rows) {
  if (rows == 0 || rows > std::numeric_limits<std::uint64_t>::max() / 128) {
    throw std::invalid_argument("unsupported FFA graph row count");
  }
  const auto levels = std::bit_width(rows - 1);
  return rows * (levels + 1) - (std::uint64_t{1} << levels);
}

struct Statistics {
  std::uint64_t merge_nodes = 0;
  std::uint64_t leaf_nodes = 0;
  std::vector<std::uint64_t> merges_by_depth;
  std::uint64_t fused_merge_nodes = 0;
  std::uint64_t global_merge_nodes = 0;
  std::uint64_t terminal_merge_nodes = 0;
  std::uint64_t subtree_rows = 0;

  // Dispatch model: preserve today's dense shared subtrees, prune only their
  // consumers, and fuse the terminal merge into detection. This is logical
  // boundary traffic, NOT measured DRAM bytes (cache/occupancy are omitted).
  [[nodiscard]] double boundary_bytes(std::size_t bins) const {
    return static_cast<double>(bins) *
           (8.0 * subtree_rows + 12.0 * global_merge_nodes +
            8.0 * terminal_merge_nodes);
  }
};

class Graph {
 public:
  Graph(std::size_t rows, std::size_t bins,
        std::vector<std::size_t> requested) : bins_(bins), rows_(rows) {
    if (rows == 0 || bins <= 1 || requested.empty() ||
        !std::is_sorted(requested.begin(), requested.end()) ||
        std::adjacent_find(requested.begin(), requested.end()) != requested.end() ||
        requested.back() >= rows) {
      throw std::invalid_argument("invalid FFA graph roots");
    }
    (void)multiply(rows, bins);
    root_ = build(rows, std::move(requested));
  }

  [[nodiscard]] std::size_t output_elements() const {
    return nodes_[root_].shifts.size() * bins_;
  }
  [[nodiscard]] std::size_t workspace_elements() const {
    return nodes_[root_].workspace;
  }
  [[nodiscard]] std::size_t schedule_count() const { return nodes_.size(); }

  [[nodiscard]] Statistics statistics(std::size_t subtree_rows) const {
    if (subtree_rows == 0) {
      throw std::invalid_argument("FFA subtree capacity must be positive");
    }
    Statistics result;
    std::map<std::size_t, std::uint64_t> level{{root_, 1}};
    while (!level.empty()) {
      std::uint64_t merges = 0;
      std::map<std::size_t, std::uint64_t> next;
      for (const auto& [id, count] : level) {
        const auto& node = nodes_[id];
        if (node.rows == 1) {
          result.leaf_nodes += count;
          continue;
        }
        merges += count * node.shifts.size();
        next[node.head] += count;
        next[node.tail] += count;
      }
      result.merge_nodes += merges;
      result.merges_by_depth.push_back(merges);
      level = std::move(next);
    }
    boundary_statistics(root_, 1, subtree_rows, true, result);
    return result;
  }

  void execute(std::span<const float> input, std::span<float> output,
               std::span<float> workspace) const {
    if (input.size() != rows_ * bins_ || output.size() != output_elements() ||
        workspace.size() < workspace_elements()) {
      throw std::invalid_argument("FFA graph buffer size mismatch");
    }
    execute_node(root_, input.data(), output.data(), workspace.data());
  }

 private:
  struct Node {
    std::size_t rows = 0;
    std::vector<std::size_t> shifts;
    std::vector<Dependency> operations;
    std::size_t head = 0;
    std::size_t tail = 0;
    std::size_t workspace = 0;
  };
  using Key = std::pair<std::size_t, std::vector<std::size_t>>;
  std::size_t bins_;
  std::size_t rows_;
  std::size_t root_ = 0;
  std::vector<Node> nodes_;
  std::map<Key, std::size_t> cache_;

  std::size_t build(std::size_t rows, std::vector<std::size_t> shifts) {
    Key key{rows, shifts};
    if (const auto found = cache_.find(key); found != cache_.end()) {
      return found->second;
    }
    Node node{.rows = rows, .shifts = std::move(shifts)};
    if (rows > 1) {
      std::vector<std::size_t> head_shifts, tail_shifts;
      for (const auto shift : node.shifts) {
        const auto op = dependency(rows, bins_, shift);
        node.operations.push_back(op);
        head_shifts.push_back(op.head);
        tail_shifts.push_back(op.tail);
      }
      const auto unique = [](auto& values) {
        values.erase(std::unique(values.begin(), values.end()), values.end());
      };
      unique(head_shifts);
      unique(tail_shifts);
      node.head = build(rows / 2, head_shifts);
      node.tail = build(rows - rows / 2, tail_shifts);
      for (auto& op : node.operations) {
        op.head = std::lower_bound(head_shifts.begin(), head_shifts.end(), op.head) -
                  head_shifts.begin();
        op.tail = std::lower_bound(tail_shifts.begin(), tail_shifts.end(), op.tail) -
                  tail_shifts.begin();
      }
      const auto head_size = multiply(head_shifts.size(), bins_);
      const auto tail_size = multiply(tail_shifts.size(), bins_);
      node.workspace = head_size +
          std::max(nodes_[node.head].workspace,
                   tail_size + nodes_[node.tail].workspace);
    }
    const auto id = nodes_.size();
    nodes_.push_back(std::move(node));
    cache_.emplace(std::move(key), id);
    return id;
  }

  void boundary_statistics(std::size_t id, std::uint64_t count,
                           std::size_t capacity, bool terminal,
                           Statistics& result) const {
    const auto& node = nodes_[id];
    if (node.rows <= capacity) {
      result.subtree_rows += count * node.rows;
      result.fused_merge_nodes += count * dense_merge_nodes(node.rows);
      return;
    }
    result.fused_merge_nodes += count * node.shifts.size();
    if (terminal) result.terminal_merge_nodes += count * node.shifts.size();
    else result.global_merge_nodes += count * node.shifts.size();
    if (node.head == node.tail) {
      boundary_statistics(node.head, count * 2, capacity, false, result);
    } else {
      boundary_statistics(node.head, count, capacity, false, result);
      boundary_statistics(node.tail, count, capacity, false, result);
    }
  }

  void execute_node(std::size_t id, const float* input, float* output,
                    float* workspace) const {
    const auto& node = nodes_[id];
    if (node.rows == 1) {
      std::memcpy(output, input, bins_ * sizeof(float));
      return;
    }
    const auto head_size = nodes_[node.head].shifts.size() * bins_;
    const auto tail_size = nodes_[node.tail].shifts.size() * bins_;
    float* head = workspace;
    float* tail = workspace + head_size;
    execute_node(node.head, input, head, workspace + head_size);
    execute_node(node.tail, input + (node.rows / 2) * bins_, tail,
                 workspace + head_size + tail_size);
    for (std::size_t index = 0; index < node.operations.size(); ++index) {
      const auto& op = node.operations[index];
      const float* lhs = head + op.head * bins_;
      const float* rhs = tail + op.tail * bins_;
      float* destination = output + index * bins_;
      const auto first = bins_ - op.roll;
#pragma omp simd
      for (std::size_t bin = 0; bin < first; ++bin) {
        destination[bin] = lhs[bin] + rhs[bin + op.roll];
      }
#pragma omp simd
      for (std::size_t bin = first; bin < bins_; ++bin) {
        destination[bin] = lhs[bin] + rhs[bin - first];
      }
    }
  }
};

}  // namespace gaffa_benchmark::graph
