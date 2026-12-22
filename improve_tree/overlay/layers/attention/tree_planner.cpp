#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {

struct Item {
  int first_row;
  int num_rows;
  int64_t kv_start;
  int length;
  int slot;
};

int64_t cut(int64_t span, int k, int n) { return span * k / n; }

int pieces(int span, int chunk) { return std::max(1, (span + chunk - 1) / chunk); }

}  // namespace

extern "C" int tree_plan(int num_rows, int num_nodes, const int* first, const int* last,
                         const int* start, const int* end, const int* lens,
                         const int64_t* row_start, int tile_rows, int chunk, int max_chunk,
                         int max_items, int max_partial, int* last_kv_tile, int* q_bounds,
                         int* kv_bounds, int* output, int* merge, uint8_t* valid, int* last_item,
                         int* num_partial) {
  std::vector<int> root(num_rows), window(num_rows), used(num_rows, 0), covered(num_rows, 0);
  std::vector<int> tail(num_rows), partials(num_rows, 0);
  std::vector<Item> items;

  std::iota(root.begin(), root.end(), 0);
  for (int i = 0; i < num_nodes; ++i) {
    const int top = root[first[i]];
    for (int q = first[i]; q < last[i]; ++q) root[q] = std::min(root[q], top);
  }
  for (int q = 0; q < num_rows; ++q) {
    window[q] = root[q] + (q - root[q]) / tile_rows * tile_rows;
  }

  auto add_private = [&](int q, int from, int to) {
    const int n = pieces(to - from, chunk);
    for (int k = 0; k < n; ++k) {
      const int a = from + cut(to - from, k, n), b = from + cut(to - from, k + 1, n);
      items.push_back({q, 1, row_start[q] + a, b - a, used[q]++});
    }
  };

  for (int i = 0; i < num_nodes; ++i) {
    for (int q = first[i]; q < last[i]; ++q) {
      if (start[i] > covered[q]) add_private(q, covered[q], start[i]);
      covered[q] = end[i];
    }
    const int span = end[i] - start[i], n = pieces(span, chunk);
    for (int w = first[i]; w < last[i];) {
      const int stop = std::min(last[i], window[w] + tile_rows);
      const int slot = *std::max_element(used.begin() + w, used.begin() + stop);
      for (int k = 0; k < n; ++k) {
        const int a = start[i] + cut(span, k, n), b = start[i] + cut(span, k + 1, n);
        items.push_back({w, stop - w, row_start[w] + a, b - a, slot + k});
      }
      std::fill(used.begin() + w, used.begin() + stop, slot + n);
      w = stop;
    }
  }
  for (int q = 0; q < num_rows; ++q) {
    if (lens[q] > covered[q] || !used[q]) add_private(q, covered[q], lens[q]);
    tail[q] = static_cast<int>(items.size()) - 1;
  }

  const int count = static_cast<int>(items.size());
  if (count > max_items) return -1;

  for (int q = 0; q < num_rows; ++q) {
    partials[window[q]] = std::max(partials[window[q]], used[q]);
  }
  for (int q = 0; q < num_rows; ++q) partials[q] = partials[window[q]];
  merge[0] = *std::max_element(partials.begin(), partials.end());
  for (int q = 0; q < num_rows; ++q) merge[q + 1] = merge[q] + partials[q];
  if (merge[num_rows] > max_partial) return -2;

  std::vector<int> order(count), position(count);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](int a, int b) { return items[a].length > items[b].length; });
  for (int i = 0; i < count; ++i) {
    const Item& item = items[order[i]];
    const int last_tile = partials[item.first_row] - 1;
    position[order[i]] = i;
    last_kv_tile[i] = last_tile;
    valid[i] = 1;
    q_bounds[2 * i] = item.first_row;
    q_bounds[2 * i + 1] = item.first_row + item.num_rows;
    kv_bounds[2 * i] =
        static_cast<int>(static_cast<uint32_t>(item.kv_start - int64_t{last_tile} * max_chunk));
    kv_bounds[2 * i + 1] = static_cast<int>(item.kv_start + item.length);
    output[2 * i] = merge[item.first_row] + item.slot - last_tile;
  }
  std::fill(valid + count, valid + max_items, 0);
  for (int q = 0; q < num_rows; ++q) last_item[q] = position[tail[q]];
  *num_partial = merge[num_rows];
  return count;
}
