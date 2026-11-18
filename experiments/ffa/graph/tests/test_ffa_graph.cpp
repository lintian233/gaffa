#include "ffa_graph.h"

#include "gaffa/ffa.h"

#include <gtest/gtest.h>

#include <numeric>
#include <random>
#include <set>
#include <tuple>

namespace graph = gaffa_benchmark::graph;

TEST(FfaGraph, SelectionPreservesEndpointsCoverageAndNestedGrids) {
  for (const std::size_t rows : {1, 2, 3, 31, 100, 257}) {
    std::vector<std::size_t> previous(rows);
    std::iota(previous.begin(), previous.end(), 0);
    for (const double budget : {0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 1000.0}) {
      const auto selection = graph::select_shifts(rows, 0.501, budget);
      EXPECT_EQ(selection.shifts.front(), 0);
      EXPECT_EQ(selection.shifts.back(), rows - 1);
      EXPECT_LE(selection.additional_phase_bins, budget);
      for (const auto shift : selection.shifts) {
        EXPECT_TRUE(std::binary_search(previous.begin(), previous.end(), shift));
      }
      for (std::size_t shift = 0; shift < rows; ++shift) {
        std::size_t distance = rows;
        for (const auto kept : selection.shifts) {
          distance = std::min(distance, kept > shift ? kept - shift : shift - kept);
        }
        EXPECT_LE(distance * 0.501, selection.additional_phase_bins + 1.0e-12);
      }
      previous = selection.shifts;
    }
  }
}

TEST(FfaGraph, SelectionBoundsPhysicalFrequencyErrorAtObservationMidpoint) {
  const gaffa::FfaSearchTask task{
      .effective_tsamp = 0.000196608, .bins = 256, .rows = 1031, .rows_eval = 1025};
  const double duration = 1031.9 * task.bins * task.effective_tsamp;
  for (const double budget : {0.0, 0.5, 1.0, 4.0, 16.0}) {
    const auto selected = graph::select_shifts(task, duration, budget);
    for (std::size_t row = 0; row < task.rows_eval; ++row) {
      double error = std::numeric_limits<double>::max();
      for (const auto kept : selected.shifts) {
        const double difference = std::abs(graph::trial_frequency(task, row) -
                                            graph::trial_frequency(task, kept));
        error = std::min(error, difference * duration * task.bins / 2.0);
      }
      EXPECT_LE(error, budget + 1.0e-9);
    }
  }
}

TEST(FfaGraph, DenseNodeFormulaMatchesExactGraphForOddAndEvenShapes) {
  for (std::size_t rows = 1; rows < 200; ++rows) {
    std::vector<std::size_t> requested(rows);
    std::iota(requested.begin(), requested.end(), 0);
    const graph::Graph full(rows, 7, requested);
    const auto stats = full.statistics(8);
    EXPECT_EQ(stats.merge_nodes, graph::dense_merge_nodes(rows));
    EXPECT_EQ(stats.leaf_nodes, rows);
    EXPECT_EQ(std::accumulate(stats.merges_by_depth.begin(),
                              stats.merges_by_depth.end(), std::uint64_t{0}),
              stats.merge_nodes);
    EXPECT_LT(full.schedule_count(), rows + 1);
  }
}

TEST(FfaGraph, CountsTimeLocalComputationsNotJustReusableScheduleTemplates) {
  using Key = std::tuple<std::size_t, std::size_t, std::size_t>;
  std::set<Key> merges, leaves;
  const auto visit = [&](auto&& self, std::size_t begin, std::size_t rows,
                         std::size_t shift) -> void {
    if (rows == 1) {
      leaves.emplace(begin, rows, shift);
      return;
    }
    if (!merges.emplace(begin, rows, shift).second) return;
    const auto op = graph::dependency(rows, 13, shift);
    self(self, begin, rows / 2, op.head);
    self(self, begin + rows / 2, rows - rows / 2, op.tail);
  };
  const std::vector<std::size_t> requested{0, 19, 57, 82, 132};
  for (const auto shift : requested) visit(visit, 0, 133, shift);
  const graph::Graph pruned(133, 13, requested);
  const auto stats = pruned.statistics(8);
  EXPECT_EQ(stats.merge_nodes, merges.size());
  EXPECT_EQ(stats.leaf_nodes, leaves.size());
  EXPECT_LT(pruned.schedule_count(), stats.merge_nodes);
}

TEST(FfaGraph, DenseSharedSubtreesLimitTheBenefitOfSparseRootOutputs) {
  const graph::Graph sparse(64, 256, {0});
  const auto stats = sparse.statistics(8);
  EXPECT_EQ(stats.merge_nodes, 63);
  EXPECT_EQ(stats.fused_merge_nodes, 199);
  EXPECT_EQ(stats.subtree_rows, 64);
  EXPECT_EQ(stats.global_merge_nodes, 6);
  EXPECT_EQ(stats.terminal_merge_nodes, 1);
  EXPECT_DOUBLE_EQ(stats.boundary_bytes(256), 592.0 * 256);
}

TEST(FfaGraph, SelectedProfilesAreBitExactAgainstProductionTransform) {
  std::mt19937 random(7741);
  std::uniform_real_distribution<float> value(-3.0F, 3.0F);
  for (const std::size_t rows : {1, 2, 3, 5, 6, 7, 15, 16, 17, 31, 37, 65, 129, 257}) {
    for (const std::size_t bins : {2, 7, 32, 180, 256, 513}) {
      std::vector<float> input(rows * bins), full(input.size()), scratch(input.size());
      std::generate(input.begin(), input.end(), [&] { return value(random); });
      gaffa::ffa_transform_block_cpu(input, {rows, bins}, scratch, full);
      std::uint64_t previous_nodes = std::numeric_limits<std::uint64_t>::max();
      for (const double budget : {0.0, 1.0, 4.0, 16.0}) {
        const auto selection = graph::select_shifts(rows, 0.501, budget);
        const graph::Graph pruned(rows, bins, selection.shifts);
        std::vector<float> output(pruned.output_elements());
        std::vector<float> workspace(pruned.workspace_elements());
        pruned.execute(input, output, workspace);
        for (std::size_t index = 0; index < selection.shifts.size(); ++index) {
          EXPECT_EQ(std::memcmp(output.data() + index * bins,
                                full.data() + selection.shifts[index] * bins,
                                bins * sizeof(float)), 0)
              << "rows=" << rows << " bins=" << bins << " budget=" << budget;
        }
        const auto nodes = pruned.statistics(8).merge_nodes;
        EXPECT_LE(nodes, previous_nodes);
        previous_nodes = nodes;
      }
    }
  }
}

TEST(FfaGraph, RejectsMalformedRootsBudgetsAndBuffers) {
  EXPECT_THROW(graph::Graph(0, 256, {0}), std::invalid_argument);
  EXPECT_THROW(graph::Graph(10, 1, {0}), std::invalid_argument);
  EXPECT_THROW(graph::Graph(10, 7, {}), std::invalid_argument);
  EXPECT_THROW(graph::Graph(10, 7, {1, 0}), std::invalid_argument);
  EXPECT_THROW(graph::Graph(10, 7, {0, 0}), std::invalid_argument);
  EXPECT_THROW(graph::Graph(10, 7, {10}), std::invalid_argument);
  EXPECT_THROW(graph::select_shifts(0, 0.5, 1.0), std::invalid_argument);
  EXPECT_THROW(graph::select_shifts(10, 0.5, -1.0), std::invalid_argument);
  EXPECT_THROW(graph::select_shifts(10, 0.5,
      std::numeric_limits<double>::infinity()), std::invalid_argument);
  EXPECT_THROW(graph::select_shifts(10,
      std::numeric_limits<double>::quiet_NaN(), 1.0), std::invalid_argument);
  const graph::Graph pruned(10, 7, {0});
  EXPECT_THROW(pruned.statistics(0), std::invalid_argument);
  EXPECT_THROW(pruned.execute({}, {}, {}), std::invalid_argument);
  EXPECT_THROW(graph::dense_merge_nodes(0), std::invalid_argument);
}
