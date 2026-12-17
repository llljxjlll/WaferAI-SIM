// Optional exact Pareto index; no scheduling, simulation, or approximation.
#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

extern "C" long long deployment_frontier(
    std::size_t n, const double* time, const double* memory,
    const double* transient, const int* layout, unsigned long long* output) {
  try {
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) {
      if (layout[a] != layout[b]) return layout[a] < layout[b];
      if (time[a] != time[b]) return time[a] < time[b];
      if (memory[a] != memory[b]) return memory[a] < memory[b];
      if (transient[a] != transient[b]) return transient[a] < transient[b];
      return a < b; // Python's stable tie preference.
    });
    std::size_t count = 0;
    for (std::size_t begin = 0; begin < n;) {
      std::size_t end = begin + 1;
      while (end < n && layout[order[end]] == layout[order[begin]]) ++end;
      std::vector<double> memories;
      memories.reserve(end - begin);
      for (auto j = begin; j < end; ++j) memories.push_back(memory[order[j]]);
      std::sort(memories.begin(), memories.end());
      memories.erase(std::unique(memories.begin(), memories.end()), memories.end());
      std::vector<double> tree(memories.size() + 1, std::numeric_limits<double>::infinity());
      for (auto j = begin; j < end; ++j) {
        const auto i = order[j];
        auto index = std::lower_bound(memories.begin(), memories.end(), memory[i]) - memories.begin() + 1;
        double best = std::numeric_limits<double>::infinity();
        for (auto cursor = index; cursor > 0; cursor -= cursor & -cursor)
          best = std::min(best, tree[cursor]);
        if (best <= transient[i]) continue;
        output[count++] = i;
        for (; index < tree.size(); index += index & -index)
          tree[index] = std::min(tree[index], transient[i]);
      }
      begin = end;
    }
    return static_cast<long long>(count);
  } catch (...) {
    return -1;
  }
}
