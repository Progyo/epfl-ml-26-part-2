// The simulator's two heavy loops: routing a sleep set, and the overload loop of one step.
// Compiled on first use and loaded with ctypes by fast.py; simulator.py has the same model in numpy as a fallback.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <vector>

struct Routing {
    std::vector<int64_t> pair, start{0};   // path q: pair[q], links[start[q] .. start[q + 1]]
    std::vector<double> share;             // share of its pair's traffic that takes path q
    std::vector<int32_t> links;
    std::vector<int32_t> column{0}, row;   // R in CSC form: pair p's links row[column[p] .. column[p + 1]]
    std::vector<double> value;             // ... with the share of p's traffic on each
};

extern "C" {

// Shortest paths by weight over the awake links, traffic split equally between equal-cost next hops at every router.
// Works one destination d at a time, routers in order of distance to d, so a router's paths to d are its next hops
// followed by the next router's paths, which are already done.
Routing* route(int32_t n, int32_t e, const int32_t* src, const int32_t* dst, const double* weight,
               const uint8_t* awake) {
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<std::vector<int32_t>> out(n), into(n);
    for (int32_t k = 0; k < e; ++k)
        if (awake[k]) {
            out[src[k]].push_back(k);
            into[dst[k]].push_back(k);
        }
    auto* r = new Routing();
    std::vector<int64_t> first(n), last(n);  // router u's paths to the current d: first[u] .. last[u]
    std::vector<int64_t> begin((size_t)n * n, 0), end((size_t)n * n, 0);  // pair p: R column rows[begin[p] .. end[p]]
    std::vector<int32_t> rows, order, hops;  // rows, values: R's columns as worked out; pair order at the end
    std::vector<double> values, to(n);
    std::vector<std::pair<int32_t, double>> column;
    using Item = std::pair<double, int32_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
    for (int32_t d = 0; d < n; ++d) {
        std::fill(to.begin(), to.end(), inf);  // to[u]: shortest distance from u to d, by Dijkstra backwards from d
        order.clear();
        to[d] = 0;
        heap.push({0.0, d});
        while (!heap.empty()) {
            auto [du, u] = heap.top();
            heap.pop();
            if (du > to[u]) continue;  // outdated entry
            order.push_back(u);
            for (int32_t k : into[u])
                if (du + weight[k] < to[src[k]]) {
                    to[src[k]] = du + weight[k];
                    heap.push({to[src[k]], src[k]});
                }
        }
        for (size_t i = 1; i < order.size(); ++i) {  // order[0] is d
            int32_t u = order[i];
            hops.clear();  // next hops: links that start a shortest path (the tolerance only absorbs rounding)
            for (int32_t k : out[u])
                if (to[dst[k]] < inf && std::fabs(to[dst[k]] + weight[k] - to[u]) <= 1e-12 * to[u]) hops.push_back(k);
            const double split = hops.size();
            first[u] = (int64_t)r->pair.size();
            column.clear();
            for (int32_t k : hops) {
                const int32_t v = dst[k];
                column.push_back({k, 1 / split});
                if (v == d) {
                    r->pair.push_back((int64_t)u * n + d);
                    r->share.push_back(1 / split);
                    r->links.push_back(k);
                    r->start.push_back((int64_t)r->links.size());
                    continue;
                }
                for (int64_t q = first[v]; q < last[v]; ++q) {
                    r->pair.push_back((int64_t)u * n + d);
                    r->share.push_back(r->share[q] / split);
                    r->links.push_back(k);
                    for (int64_t j = r->start[q]; j < r->start[q + 1]; ++j) {
                        const int32_t link = r->links[j];
                        r->links.push_back(link);
                    }
                    r->start.push_back((int64_t)r->links.size());
                }
                for (int64_t j = begin[(size_t)v * n + d]; j < end[(size_t)v * n + d]; ++j)
                    column.push_back({rows[j], values[j] / split});
            }
            last[u] = (int64_t)r->pair.size();
            std::sort(column.begin(), column.end());  // by link; branches that meet again share links
            const size_t c = (size_t)u * n + d;
            begin[c] = (int64_t)rows.size();
            for (auto [k, x] : column)
                if ((int64_t)rows.size() > begin[c] && rows.back() == k) {
                    values.back() += x;
                } else {
                    rows.push_back(k);
                    values.push_back(x);
                }
            end[c] = (int64_t)rows.size();
        }
    }
    for (size_t c = 0; c < (size_t)n * n; ++c) {  // R's columns in pair order
        r->row.insert(r->row.end(), rows.begin() + begin[c], rows.begin() + end[c]);
        r->value.insert(r->value.end(), values.begin() + begin[c], values.begin() + end[c]);
        r->column.push_back((int32_t)r->row.size());
    }
    return r;
}

void routing_sizes(const Routing* r, int64_t* sizes) {
    sizes[0] = (int64_t)r->pair.size();
    sizes[1] = (int64_t)r->links.size();
    sizes[2] = (int64_t)r->row.size();
}

void routing_copy(const Routing* r, int64_t* pair, double* share, int64_t* start, int32_t* links, int32_t* column,
                  int32_t* row, double* value) {
    std::copy(r->pair.begin(), r->pair.end(), pair);
    std::copy(r->share.begin(), r->share.end(), share);
    std::copy(r->start.begin(), r->start.end(), start);
    std::copy(r->links.begin(), r->links.end(), links);
    std::copy(r->column.begin(), r->column.end(), column);
    std::copy(r->row.begin(), r->row.end(), row);
    std::copy(r->value.begin(), r->value.end(), value);
}

void routing_free(Routing* r) { delete r; }

// One step with a link over capacity. full: the loads if every link passed everything. Each link only sees what got
// through the links before it on each path and passes capacity / load of it, repeated until those shares settle.
// Only links over capacity in `full` can ever drop traffic, so only paths through them are followed.
// Writes the loads and adds each pair's lost traffic to `lost`; returns the rounds used, or -1 if it did not settle.
int32_t overload(int32_t e, int64_t paths, const int64_t* start, const int32_t* links, const int64_t* pair,
                 const double* share, const double* od, const double* capacity, const double* full, double tolerance,
                 int32_t max_rounds, double* load, double* lost) {
    std::vector<char> over(e);
    for (int32_t k = 0; k < e; ++k) over[k] = full[k] > capacity[k];
    std::vector<int64_t> hit;
    std::vector<double> flow, whole(full, full + e);
    for (int64_t q = 0; q < paths; ++q)
        for (int64_t i = start[q]; i < start[q + 1]; ++i)
            if (over[links[i]]) {
                hit.push_back(q);
                flow.push_back(od[pair[q]] * share[q]);
                for (int64_t j = start[q]; j < start[q + 1]; ++j) whole[links[j]] -= flow.back();
                break;
            }
    std::vector<double> ratio(e, 1.0), next(e);
    for (int32_t round = 0; round < max_rounds; ++round) {
        std::copy(whole.begin(), whole.end(), load);
        for (size_t h = 0; h < hit.size(); ++h) {
            double left = flow[h];
            for (int64_t i = start[hit[h]]; i < start[hit[h] + 1]; ++i) {
                load[links[i]] += left;
                left *= ratio[links[i]];
            }
        }
        double change = 0;
        for (int32_t k = 0; k < e; ++k) {
            next[k] = load[k] > capacity[k] ? capacity[k] / load[k] : 1.0;
            change = std::max(change, std::fabs(next[k] - ratio[k]));
        }
        if (change <= tolerance) {
            for (size_t h = 0; h < hit.size(); ++h) {
                double left = flow[h];
                for (int64_t i = start[hit[h]]; i < start[hit[h] + 1]; ++i) left *= next[links[i]];
                lost[pair[hit[h]]] += flow[h] - left;
            }
            return round + 1;
        }
        std::swap(ratio, next);
    }
    return -1;
}

}  // extern "C"
