// The simulator's heavy loops; compiled on first use and loaded with ctypes by fast.py. simulator.py has the same
// model in numpy (by whole paths) as a fallback, and the tests check that both give the same results.
//
// Routing is kept per destination d as a DAG: the routers that can reach d, nearest first (order), and for each of
// them its equal-cost next hops towards d. Traffic is then pushed hop by hop from the farthest router inwards, each
// router splitting what it holds equally between its next hops, as routers do. No path is ever listed.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <system_error>
#include <thread>
#include <vector>

namespace {
struct Dag {
    int32_t n, e;
    const int32_t *order, *reach, *first, *hops, *dst;
    const int32_t* routers(int32_t d) const { return order + (size_t)d * n; }
    const int32_t* starts(int32_t d) const { return first + (size_t)d * (n + 1); }
    const int32_t* links(int32_t d) const { return hops + (size_t)d * e; }
};

// Adds the traffic towards d to load. With ratio, each link passes only that share of what enters it.
void push(const Dag& g, int32_t d, const double* od, const double* ratio, double* load, double* inflow) {
    const int32_t *at = g.routers(d), *f = g.starts(d), *h = g.links(d);
    for (int32_t i = 0; i < g.reach[d]; ++i) inflow[at[i]] = 0;
    for (int32_t i = g.reach[d] - 1; i >= 1; --i) {  // farthest first: all its inflow has arrived
        const int32_t u = at[i];
        const double x = (od[(size_t)u * g.n + d] + inflow[u]) / (f[i + 1] - f[i]);
        for (int32_t j = f[i]; j < f[i + 1]; ++j) {
            load[h[j]] += x;
            inflow[g.dst[h[j]]] += ratio ? x * ratio[h[j]] : x;
        }
    }
}

// Runs work on `threads` threads; each takes items from the shared counter until none are left, so the split is
// even and no item's result depends on the thread count.
void run(int32_t threads, const std::function<void(std::atomic<int32_t>&)>& work) {
    std::atomic<int32_t> next{0};
    std::vector<std::thread> pool;
    for (int32_t t = 1; t < threads; ++t) {
        try {
            pool.emplace_back(work, std::ref(next));
        } catch (const std::system_error&) {
            break;  // no more threads available: the running ones take the remaining items
        }
    }
    work(next);
    for (auto& p : pool) p.join();
}

// y = start (or zeros) + the traffic towards destinations ds, pushed as in push(). The destinations go in blocks of
// BLOCK, each summed from zero (blocks shared out over threads), then added in order: the same sums whatever the
// thread count, so results are identical on every machine.
constexpr size_t BLOCK = 32;
void push_blocks(const Dag& g, const std::vector<int32_t>& ds, const double* od, const double* ratio,
                 int32_t threads, const double* start, double* y) {
    const size_t e = g.e, blocks = (ds.size() + BLOCK - 1) / BLOCK;
    std::vector<double> parts(blocks * e);
    run(std::min<int32_t>(threads, blocks), [&](std::atomic<int32_t>& next) {
        std::vector<double> inflow(g.n);
        for (int32_t b; (size_t)(b = next++) < blocks;)
            for (size_t i = b * BLOCK; i < std::min(ds.size(), (b + 1) * BLOCK); ++i)
                push(g, ds[i], od, ratio, &parts[b * e], inflow.data());
    });
    if (start) std::copy(start, start + e, y);
    else std::fill(y, y + e, 0.0);
    for (size_t b = 0; b < blocks; ++b)
        for (size_t k = 0; k < e; ++k) y[k] += parts[b * e + k];
}
}  // namespace

extern "C" {
// Equal-cost shortest paths towards every router d over the awake links. Each d is written to its own rows:
// order[d, :reach[d]] = routers that reach d, nearest first (d itself first); the next hops of order[d, i] are
// links hops[d, first[d, i]:first[d, i + 1]]; reached[d, u] = 1 if u reaches d.
void route(int32_t n, int32_t e, const int32_t* src, const int32_t* dst, const double* weight, const uint8_t* awake,
           int32_t threads, int32_t* order, int32_t* reach, int32_t* first, int32_t* hops, uint8_t* reached) {
    std::vector<int32_t> out(n + 1), in(n + 1);  // awake links leaving / entering router u: out_link[out[u]:out[u+1]]
    for (int32_t k = 0; k < e; ++k)
        if (awake[k]) ++out[src[k] + 1], ++in[dst[k] + 1];
    for (int32_t u = 0; u < n; ++u) out[u + 1] += out[u], in[u + 1] += in[u];
    std::vector<int32_t> out_link(out[n]), in_link(in[n]), o(out.begin(), out.end() - 1), i(in.begin(), in.end() - 1);
    for (int32_t k = 0; k < e; ++k)
        if (awake[k]) out_link[o[src[k]]++] = k, in_link[i[dst[k]]++] = k;
    run(threads, [&](std::atomic<int32_t>& next) {
        const double inf = std::numeric_limits<double>::infinity();
        std::vector<double> to(n);  // shortest distance to d
        std::priority_queue<std::pair<double, int32_t>, std::vector<std::pair<double, int32_t>>, std::greater<>> heap;
        for (int32_t d; (d = next++) < n;) {
            int32_t *at = order + (size_t)d * n, *f = first + (size_t)d * (n + 1), *h = hops + (size_t)d * e, count = 0;
            uint8_t* r = reached + (size_t)d * n;
            std::fill(r, r + n, 0);
            std::fill(to.begin(), to.end(), inf);
            to[d] = 0;
            heap.emplace(0.0, d);
            while (!heap.empty()) {  // Dijkstra backwards from d
                auto [dv, v] = heap.top();
                heap.pop();
                if (dv > to[v]) continue;  // outdated entry
                at[count++] = v;
                r[v] = 1;
                for (int32_t j = in[v]; j < in[v + 1]; ++j) {
                    const int32_t k = in_link[j], u = src[k];
                    if (dv + weight[k] < to[u]) to[u] = dv + weight[k], heap.emplace(to[u], u);
                }
            }
            reach[d] = count;
            f[0] = f[1] = 0;
            for (int32_t p = 1; p < count; ++p) {
                const int32_t u = at[p];
                f[p + 1] = f[p];
                for (int32_t j = out[u]; j < out[u + 1]; ++j) {  // links that start a shortest path; integer weights
                    const int32_t k = out_link[j];               // tie exactly, the tolerance only absorbs rounding
                    if (std::fabs(to[dst[k]] + weight[k] - to[u]) <= 1e-12 * to[u]) h[f[p + 1]++] = k;
                }
            }
        }
    });
}

// Load per link of each step if every link passes everything: od is (steps, n * n), load (steps, e).
void loads(int32_t n, int32_t e, int32_t steps, int32_t threads, const int32_t* order, const int32_t* reach,
           const int32_t* first, const int32_t* hops, const int32_t* dst, const double* od, double* load) {
    const Dag g{n, e, order, reach, first, hops, dst};
    std::vector<int32_t> all(n);
    std::iota(all.begin(), all.end(), 0);
    if (steps >= threads)  // many steps: a whole step per thread at a time
        run(threads, [&](std::atomic<int32_t>& item) {
            for (int32_t s; (s = item++) < steps;)
                push_blocks(g, all, od + (size_t)s * n * n, nullptr, 1, nullptr, load + (size_t)s * e);
        });
    else  // few steps: each step's blocks are shared out
        for (int32_t s = 0; s < steps; ++s)
            push_blocks(g, all, od + (size_t)s * n * n, nullptr, threads, nullptr, load + (size_t)s * e);
}

// One step with a link over capacity (see Simulator._overloaded). full: the loads if every link passed everything.
// Each link passes capacity / load of what reaches it, repeated until those shares change by at most tolerance.
// Only destinations whose DAG holds a link over capacity in `full` can lose traffic, so only they are re-pushed.
// Writes load and lost (n * n, zeros on entry); returns the rounds used, or minus the rounds used if the shares did
// not settle (load and lost are then those of the last shares).
//
// Deviation from plain repetition (added after a sweep run crashed on a step whose shares never settled, links over
// capacity feeding each other): if max_rounds plain rounds do not settle, up to 4 * max_rounds damped rounds follow,
// each moving the shares only part of the way (alpha, halved every max_rounds / 2 rounds). Settled shares solve the
// same equations; a step that settles within the plain rounds is computed exactly as before.
int32_t overload(int32_t n, int32_t e, int32_t threads, const int32_t* order, const int32_t* reach,
                 const int32_t* first, const int32_t* hops, const int32_t* dst, const double* od,
                 const double* capacity, const double* full, double tolerance, int32_t max_rounds, double* load,
                 double* lost) {
    const Dag g{n, e, order, reach, first, hops, dst};
    std::vector<int32_t> hit, rest;
    for (int32_t d = 0; d < n; ++d) {
        const int32_t *f = g.starts(d), *h = g.links(d);
        bool over = false;
        for (int32_t j = 0; j < f[reach[d]] && !over; ++j) over = full[h[j]] > capacity[h[j]];
        (over ? hit : rest).push_back(d);
    }
    std::vector<double> whole(e), ratio(e, 1.0), next(e);
    push_blocks(g, rest, od, nullptr, threads, nullptr, whole.data());  // arrives whole every round
    // One round: the loads with the current shares, next = the shares they give; returns the largest change.
    auto step = [&]() {
        push_blocks(g, hit, od, ratio.data(), threads, whole.data(), load);
        double change = 0;
        for (int32_t k = 0; k < e; ++k) {
            next[k] = load[k] > capacity[k] ? capacity[k] / load[k] : 1.0;
            change = std::max(change, std::fabs(next[k] - ratio[k]));
        }
        return change;
    };
    // Traffic lost per pair with the shares `next`.
    auto finish = [&]() {
        const size_t blocks = (hit.size() + BLOCK - 1) / BLOCK;  // whole blocks: each thread writes its own columns
        run(std::min<int32_t>(threads, blocks), [&](std::atomic<int32_t>& item) {
            std::vector<double> arrives(n);  // share of a router's traffic to d that arrives, nearest first
            for (int32_t b; (size_t)(b = item++) < blocks;)
                for (size_t i = b * BLOCK; i < std::min(hit.size(), (b + 1) * BLOCK); ++i) {
                    const int32_t d = hit[i], *at = g.routers(d), *f = g.starts(d), *h = g.links(d);
                    arrives[d] = 1;
                    for (int32_t p = 1; p < reach[d]; ++p) {
                        double sum = 0;
                        for (int32_t j = f[p]; j < f[p + 1]; ++j) sum += next[h[j]] * arrives[dst[h[j]]];
                        arrives[at[p]] = sum / (f[p + 1] - f[p]);
                        lost[(size_t)at[p] * n + d] = od[(size_t)at[p] * n + d] * (1 - arrives[at[p]]);
                    }
                }
        });
    };
    for (int32_t round = 0; round < max_rounds; ++round) {
        if (step() <= tolerance) {
            finish();
            return round + 1;
        }
        std::swap(ratio, next);
    }
    const int32_t halve = std::max<int32_t>(1, max_rounds / 2);
    double alpha = 0.5;
    for (int32_t round = 0; round < 4 * max_rounds; ++round) {
        if (round > 0 && round % halve == 0) alpha /= 2;
        if (step() <= tolerance) {
            finish();
            return max_rounds + round + 1;
        }
        for (int32_t k = 0; k < e; ++k) ratio[k] += alpha * (next[k] - ratio[k]);
    }
    finish();
    return -5 * max_rounds;
}
}  // extern "C"
