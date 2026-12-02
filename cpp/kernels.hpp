// C++ port of the FT-Weave runtime kernels (STAR and T-cultivation).
//
// Each function mirrors one Python routine line for line (same iteration order,
// same tie-breaking) so that its output can be checked against the Python
// prototype on recorded inputs. Paper references are given per kernel.
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <utility>
#include <vector>

#include "lsap.hpp"

namespace ftw {

// ---------------------------------------------------------------------------
// Shared data structures (src/ds/device_state_star.py)
// ---------------------------------------------------------------------------
constexpr double kAngleS = M_PI / 2;
constexpr double kAngleT = M_PI / 4;

enum FactoryState { IDLE = 0, TMR_BEFORE_RZ = 1, TMR_AFTER_RZ = 2, WAIT_FOR_RUS = 3, RUS = 4 };

struct Factory {
    int id = 0;
    int state = IDLE;
    int tmr = -1;  // -1 unknown, 0 failed, 1 succeeded
    bool has_angle = false;
    double angle = 0.0;
    int qubit = -1;
    int x = 0, y = 0;
    double success_rate = 0.0;

    void free() {
        has_angle = false;
        qubit = -1;
        tmr = -1;
        state = IDLE;
    }
};

struct Tracker {
    int qubit = 0;
    bool waiting = false;
    double target = 0.0;
    int x = 0, y = 0;                              // logical-qubit location
    std::vector<std::pair<int, double>> factories;  // (factory id, angle)

    void add_factory(int fid, double angle) {
#ifndef NDEBUG
        for (auto& f : factories) assert(f.first != fid);
#endif
        factories.emplace_back(fid, angle);
    }
    void remove_factory(int fid) {
        factories.erase(std::remove_if(factories.begin(), factories.end(),
                                       [fid](const std::pair<int, double>& f) { return f.first == fid; }),
                        factories.end());
    }
};

struct State {
    std::vector<Factory> pool;      // indexed by factory id
    std::vector<Tracker> trackers;  // active rotation requests, insertion order
    std::vector<int> tracker_of;    // qubit id -> index into trackers, or -1

    Tracker* find(int qubit) {
        if (qubit < 0 || qubit >= static_cast<int>(tracker_of.size())) return nullptr;
        const int i = tracker_of[qubit];
        return i < 0 ? nullptr : &trackers[i];
    }
};

// (qubit, x_q, y_q, factory_id, x_f, y_f); return moves reuse the layout as
// (-1, x_dst, y_dst, factory_id, x_src, y_src).
struct Move {
    int q, xq, yq, fid, xf, yf;
    bool operator==(const Move& o) const {
        return q == o.q && xq == o.xq && yq == o.yq && fid == o.fid && xf == o.xf && yf == o.yf;
    }
};
using Batch = std::vector<Move>;
using Batches = std::vector<Batch>;

inline double move_duration(int x1, int y1, int x2, int y2) {
    return (std::abs(x1 - x2) + std::abs(y1 - y2)) / 2.0;
}

inline bool is_zero_angle(double a) { return std::fabs(a) <= 1e-8; }

inline uint64_t angle_key(double a) {
    if (a == 0.0) a = 0.0;  // fold -0.0 onto +0.0, as Python float hashing does
    uint64_t k;
    std::memcpy(&k, &a, sizeof k);
    return k;
}

// QubitAngleTracker.get_angle_level: the angle requested after `level` failed
// RUS teleportations.
inline double angle_level(double a, int level) {
    for (int i = 0; i < level; i++) {
        a *= 2;
        if (std::fabs(a) - kAngleT > 0) a += (a > 0) ? -kAngleS : kAngleS;
    }
    return a;
}

// calculate_success_rate (Appendix B 1 b). For d = 9, 13 the prototype inverts
// the logical<->physical angle map numerically; the inverse has the closed form
// theta_phys = 2 atan(tan(theta/2)^(1/k)), which is used here.
inline double success_rate(double angle, int d) {
    angle = std::fabs(angle);
    if (d == 9 || d == 13) {
        const int k = d / 2;
        const double init = (d == 9) ? 0.7872 : 0.6636;
        const double phys = 2.0 * std::atan(std::pow(std::tan(angle / 2.0), 1.0 / k));
        return init * (std::pow(std::sin(phys / 2.0), 2 * k) + std::pow(std::cos(phys / 2.0), 2 * k));
    }
    double a, c;
    const double b = 0.469195;
    if (d == 3) {
        a = -8.937874e-01, c = 0.931988;
    } else if (d == 5) {
        a = -6.750004e-01, c = 0.703842;
    } else {
        a = -4.743114e-01, c = 0.494559;
    }
    return a * std::pow(angle, b) + c;
}

// ---------------------------------------------------------------------------
// Algorithm 3: dynamic angle collection (src/star/tmr/angle_collection.py)
// ---------------------------------------------------------------------------
struct Request {
    int qubit;
    bool waiting;
    double target;
};
struct LevelCount {
    int level, count;
};

// Open-addressing map from a 64-bit key to an int. It is emptied in O(1) by
// advancing a generation counter and keeps its capacity between calls, so it
// replaces a node-based hash map without allocating.
struct KeyTable {
    std::vector<uint64_t> key;
    std::vector<int> val;
    std::vector<uint32_t> stamp;
    uint32_t gen = 0;
    size_t mask = 0;
    void reset(size_t expected) {
        size_t cap = 64;
        while (cap < 2 * expected + 2) cap <<= 1;
        if (cap > key.size()) {
            key.assign(cap, 0), val.assign(cap, 0), stamp.assign(cap, 0);
            gen = 0;
        }
        gen++;
        mask = key.size() - 1;
    }
    // Value slot of k; `fresh` tells whether the key was just inserted.
    int& slot(uint64_t k, bool& fresh) {
        size_t h = (k * 0x9E3779B97F4A7C15ull >> 20) & mask;
        while (stamp[h] == gen && key[h] != k) h = (h + 1) & mask;
        fresh = stamp[h] != gen;
        if (fresh) stamp[h] = gen, key[h] = k;
        return val[h];
    }
    int find(uint64_t k) const {  // -1 when absent
        size_t h = (k * 0x9E3779B97F4A7C15ull >> 20) & mask;
        while (stamp[h] == gen && key[h] != k) h = (h + 1) & mask;
        return stamp[h] == gen ? val[h] : -1;
    }
};

// Success rate of every angle seen so far. The angles of a workload are known
// when it is compiled (the rotation angles of the circuit and their RUS
// corrections), so a controller fills this table ahead of time; here it is
// filled on first use and kept across calls. The stored value is the one
// success_rate() returns, so results are unchanged.
struct SuccessRateTable {
    int distance = -1;
    std::vector<uint64_t> keys;
    std::vector<double> vals;
    std::vector<char> used;
    size_t count = 0;

    void rebuild(size_t cap) {
        std::vector<uint64_t> k0;
        std::vector<double> v0;
        std::vector<char> u0;
        k0.swap(keys), v0.swap(vals), u0.swap(used);
        keys.assign(cap, 0), vals.assign(cap, 0.0), used.assign(cap, 0);
        count = 0;
        for (size_t i = 0; i < k0.size(); i++)
            if (u0[i]) insert(k0[i], v0[i]);
    }
    void insert(uint64_t key, double v) {
        const size_t mask = keys.size() - 1;
        size_t h = (key * 0x9E3779B97F4A7C15ull >> 20) & mask;
        while (used[h]) h = (h + 1) & mask;
        keys[h] = key, vals[h] = v, used[h] = 1, count++;
    }
    double get(double angle, int d) {
        if (d != distance || keys.empty()) {
            distance = d;
            keys.clear(), vals.clear(), used.clear();
            rebuild(64);
        }
        const uint64_t key = angle_key(angle);
        const size_t mask = keys.size() - 1;
        for (size_t h = (key * 0x9E3779B97F4A7C15ull >> 20) & mask; used[h]; h = (h + 1) & mask)
            if (keys[h] == key) return vals[h];
        const double v = success_rate(angle, d);
        if (2 * (count + 1) > keys.size()) rebuild(2 * keys.size());
        insert(key, v);
        return v;
    }
};

// Largest-remainder rounding of `demand` to integers summing to n. Ties in the
// remainder go to the earlier entry (as the stable sort of the prototype).
inline void integer_allocation(int n, const std::vector<double>& demand, std::vector<int>& alloc,
                               std::vector<int>& order, std::vector<double>& frac) {
    const int m = static_cast<int>(demand.size());
    alloc.resize(m);
    frac.resize(m);
    int total = 0;
    for (int i = 0; i < m; i++) {
        const double fl = std::floor(demand[i]);
        alloc[i] = static_cast<int>(fl);
        frac[i] = demand[i] - fl;
        total += alloc[i];
    }
    const int remaining = n - total;
    if (remaining <= 0 || m == 0) return;
    if (m == 1) {
        alloc[0] += 1;
        return;
    }
    order.resize(m);
    for (int i = 0; i < m; i++) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](int p, int q) { return frac[p] != frac[q] ? frac[p] > frac[q] : p < q; });
    for (int i = 0; i < remaining && i < m; i++) alloc[order[i]] += 1;
}

// Workspace and result of collect_angles. All containers keep their capacity
// between calls, so after the first call of a workload nothing is allocated.
// Result: request k of the output asks for qubit `qubit[k]` and the levels
// `levels[begin[k] .. begin[k + 1])`.
struct AngleCollector {
    SuccessRateTable rate;
    std::vector<int> qubit, begin;
    std::vector<LevelCount> levels;
    // scratch
    std::vector<int> dq, alloc, order, alloc_of, lv, lalloc;
    std::vector<double> dval, ldemand, frac;

    size_t size() const { return qubit.size(); }
};

inline void collect_angles(const std::vector<Request>& reqs, int n_available, int code_distance,
                           bool lookahead, int alloc_lo, int alloc_hi, AngleCollector& ws) {
    FTW_PROF_TIMER;
    const int demand_hi = lookahead ? 2 : 1;
    const int nq = static_cast<int>(reqs.size());

    // Stage 1: coarse demand per request, then split the factory budget.
    std::vector<int>& dq = ws.dq;       // index into reqs
    std::vector<double>& dval = ws.dval;  // coarse demand
    dq.clear();
    dval.clear();
    double sum = 0.0;
    for (int i = 0; i < nq; i++) {
        double level_demand = 1.0;
        double acc = 0.0;
        bool any = false;
        for (int level = 0; level < demand_hi; level++) {
            const double angle = angle_level(reqs[i].target, level);
            if (is_zero_angle(angle)) continue;
            const double demand = level_demand / ws.rate.get(angle, code_distance);
            level_demand /= 2;
            acc += demand;
            sum += demand;
            any = true;
        }
        if (any) {
            dq.push_back(i);
            dval.push_back(acc);
        }
    }
    FTW_LAP(DEMAND);
    for (double& d : dval) d = n_available * d / sum;
    integer_allocation(n_available, dval, ws.alloc, ws.order, ws.frac);
    ws.alloc_of.assign(nq, 0);
    for (size_t k = 0; k < dq.size(); k++) ws.alloc_of[dq[k]] = ws.alloc[k];

    FTW_LAP(GLOBAL_ALLOC);
    // Stage 2: split each request's budget along its RUS correction sequence.
    ws.qubit.clear();
    ws.begin.clear();
    ws.levels.clear();
    std::vector<int>& levels = ws.lv;
    std::vector<double>& ldemand = ws.ldemand;
    for (int i = 0; i < nq; i++) {
        const int budget = ws.alloc_of[i];
        if (budget < 1) continue;
        double level_demand = 1.0;
        double lsum = 0.0;
        levels.clear();
        ldemand.clear();
        for (int level = alloc_lo; level < alloc_hi; level++) {
            const double angle = angle_level(reqs[i].target, level);
            if (is_zero_angle(angle)) continue;
            const double demand = level_demand / ws.rate.get(angle, code_distance);
            if (level > 1 && budget < lsum) break;
            levels.push_back(level);
            ldemand.push_back(demand);
            lsum += demand;
            level_demand /= 2;
        }
        for (double& d : ldemand) d = d / lsum * budget;
        integer_allocation(budget, ldemand, ws.lalloc, ws.order, ws.frac);
        ws.qubit.push_back(reqs[i].qubit);
        ws.begin.push_back(static_cast<int>(ws.levels.size()));
        for (size_t k = 0; k < levels.size(); k++) ws.levels.push_back({levels[k], ws.lalloc[k]});
    }
    ws.begin.push_back(static_cast<int>(ws.levels.size()));
    FTW_LAP(LEVEL_ALLOC);
}

// ---------------------------------------------------------------------------
// Algorithm 4 (Prepare): angle assignment
// (src/star/tmr/tmr_assignment_method/matching_based.py)
// ---------------------------------------------------------------------------
struct FactorySite {
    int id, x, y;
};
struct Demand {
    int qubit;
    double target;
    int x, y;
    std::vector<LevelCount> levels;
};
struct PrepAssignment {
    int fid, qubit;
    double angle, success_rate;
};

// Workspace of assign_angles; the success rates come from the table.
struct PrepScratch {
    struct Slot {
        int qubit, x, y, level;
        double angle;
    };
    std::vector<Slot> slots;
    std::vector<double> cost;
    std::vector<int> a, b;
    SuccessRateTable rates;
};

inline void assign_angles(const std::vector<FactorySite>& factories, const std::vector<Demand>& demands,
                          int code_distance, Lsap& lsap, PrepScratch& ws,
                          std::vector<PrepAssignment>& out) {
    FTW_PROF_TIMER;
    const int nf = static_cast<int>(factories.size());
    ws.slots.clear();
    for (const Demand& d : demands)
        for (const LevelCount& lc : d.levels) {
            const double angle = angle_level(d.target, lc.level);
            for (int c = 0; c < lc.count; c++) ws.slots.push_back({d.qubit, d.x, d.y, lc.level, angle});
        }
    const int ns = static_cast<int>(ws.slots.size());
    assert(ns <= nf);

    FTW_LAP(SETUP);
    ws.cost.assign(static_cast<size_t>(nf) * nf, 0.0);
    for (int i = 0; i < nf; i++) {
        double* row = ws.cost.data() + static_cast<size_t>(i) * nf;
        const int fx = factories[i].x, fy = factories[i].y;
        for (int j = 0; j < ns; j++)
            row[j] = move_duration(fx, fy, ws.slots[j].x, ws.slots[j].y) / (ws.slots[j].level + 1);
    }
    FTW_LAP(COST);
    lsap.solve(nf, nf, ws.cost.data(), ws.a, ws.b);
    FTW_SKIP();

    out.clear();
    for (size_t k = 0; k < ws.a.size(); k++) {
        const PrepScratch::Slot& sl = ws.slots[ws.b[k]];
        out.push_back({factories[ws.a[k]].id, sl.qubit, sl.angle, ws.rates.get(sl.angle, code_distance)});
    }
    FTW_LAP(OUTPUT);
}

// ---------------------------------------------------------------------------
// Routing-aware matching (src/routing_aware_matching.py). The teleportation
// step solves one minimum-weight matching per resource class with the cost
//     w(f, q) = t_move(f, q) + EPSILON * (dx^2 + dy^2)
// and then refines it against a routing-free estimate of the forward AOD time
//     T_est(M) = sum over used (factory row, qubit row) pairs of the longest move.
// ---------------------------------------------------------------------------
constexpr double MATCH_EPSILON = 1e-3;
constexpr int PAIRWISE_PASSES = 3;
constexpr int REFINE_MAX_GROUP = 4;
constexpr int REFINE_SWEEPS = 2;
// MATCH_REFINED: row-pair refinement (Refiner::run, the default);
// MATCH_PAIRWISE: exhaustive pairwise refinement (Refiner::run_pairwise).
enum MatchMethod { MATCH_DISTANCE = 0, MATCH_QUADRATIC = 1, MATCH_REFINED = 2, MATCH_PAIRWISE = 3 };

inline double matching_cost(int xq, int yq, int xf, int yf, int method) {
    double cost = move_duration(xq, yq, xf, yf);
    if (method != MATCH_DISTANCE) {
        const int dx = xq - xf, dy = yq - yf;
        cost += MATCH_EPSILON * (dx * dx + dy * dy);
    }
    return cost;
}

// refine_matching. Qubits and factories are addressed by local index into `Q`
// and `F`; `cur[i]` = (qubit, factory) of match i and `cls[i]` its resource
// class; `spare_q[c]` / `spare_f[c]` are the waiting qubits / ready factories
// of class c left out of the matching. With `use_rank`, a matched qubit is only
// replaced by a spare one whose rank value is not larger.
struct Refiner {
    struct Node {
        int id, x, y;
    };
    struct Change {
        int key;
        double dur;
    };
    std::vector<Node> Q, F;
    std::vector<std::array<int, 2>> cur;
    std::vector<int> cls;
    // spare_q[c] / spare_f[c] for c < n_classes; the lists keep their capacity.
    std::vector<std::vector<int>> spare_q, spare_f;
    int n_classes = 0;
    std::vector<int> rank;
    bool use_rank = false;
    std::vector<char> done;

    // Row pairs are indexed densely: key = factory-row index * n_qrows + qubit-row index.
    std::vector<std::vector<double>> rows;  // latencies of the matches in each row pair
    std::vector<double> row_max;            // their maximum (0 when empty)
    std::vector<int> q_row, f_row, ys;
    int n_qrows = 0;
    std::vector<int> idx, qs, fs;

    void clear() {
        Q.clear(), F.clear(), cur.clear(), cls.clear(), rank.clear();
        n_classes = 0;
        use_rank = false;
    }
    int add_class() {
        if (static_cast<size_t>(n_classes) == spare_q.size()) spare_q.emplace_back(), spare_f.emplace_back();
        spare_q[n_classes].clear(), spare_f[n_classes].clear();
        return n_classes++;
    }
    // Row index of every node: its y coordinate relative to the lowest one.
    // Only the order of the rows matters, so no sorting is needed; a row
    // without nodes is an index that is never used.
    static int index_rows(const std::vector<Node>& nodes, std::vector<int>& row_of, std::vector<int>&) {
        if (nodes.empty()) return 0;
        int lo = nodes[0].y, hi = nodes[0].y;
        for (const Node& n : nodes) lo = std::min(lo, n.y), hi = std::max(hi, n.y);
        row_of.resize(nodes.size());
        for (size_t i = 0; i < nodes.size(); i++) row_of[i] = nodes[i].y - lo;
        return hi - lo + 1;
    }
    int row_pair(int q, int f) const { return f_row[f] * n_qrows + q_row[q]; }
    double dur(int q, int f) const { return move_duration(Q[q].x, Q[q].y, F[f].x, F[f].y); }

    // Longest latency in row pair `key` after removing `rem` and adding `add`.
    double max_after(int key, const Change* rem, int n_rem, const Change* add, int n_add) const {
        bool need_scan = false;
        for (int k = 0; k < n_rem; k++)
            if (rem[k].key == key && rem[k].dur >= row_max[key]) need_scan = true;
        double m = 0.0;
        if (!need_scan) {
            m = row_max[key];
        } else {
            bool skipped[2] = {false, false};
            for (double v : rows[key]) {
                bool skip = false;
                for (int k = 0; k < n_rem && !skip; k++)
                    if (!skipped[k] && rem[k].key == key && rem[k].dur == v) skipped[k] = skip = true;
                if (!skip) m = std::max(m, v);
            }
        }
        for (int k = 0; k < n_add; k++)
            if (add[k].key == key) m = std::max(m, add[k].dur);
        return m;
    }

    bool better(const Change* rem, int n_rem, const Change* add, int n_add) const {
        static const double tol = 1e-9;
        int touched[4];
        int n_touched = 0;
        auto touch = [&](int key) {
            for (int t = 0; t < n_touched; t++)
                if (touched[t] == key) return;
            touched[n_touched++] = key;
        };
        for (int k = 0; k < n_rem; k++) touch(rem[k].key);
        for (int k = 0; k < n_add; k++) touch(add[k].key);
        double d_est = 0.0;
        long d_fill = 0;
        for (int t = 0; t < n_touched; t++) {
            const int key = touched[t];
            const long old_n = static_cast<long>(rows[key].size());
            long new_n = old_n;
            for (int k = 0; k < n_rem; k++) new_n -= rem[k].key == key;
            for (int k = 0; k < n_add; k++) new_n += add[k].key == key;
            d_est += max_after(key, rem, n_rem, add, n_add) - row_max[key];
            d_fill += new_n * new_n - old_n * old_n;
        }
        if (d_est < -tol) return true;
        if (d_est > tol) return false;
        if (d_fill != 0) return d_fill > 0;
        double d_sum = 0.0;
        for (int k = 0; k < n_add; k++) d_sum += add[k].dur;
        for (int k = 0; k < n_rem; k++) d_sum -= rem[k].dur;
        return d_sum < -tol;
    }
    void apply(const Change* rem, int n_rem, const Change* add, int n_add) {
        for (int k = 0; k < n_rem; k++) {
            std::vector<double>& r = rows[rem[k].key];
            r.erase(std::find(r.begin(), r.end(), rem[k].dur));
        }
        for (int k = 0; k < n_add; k++) rows[add[k].key].push_back(add[k].dur);
        auto refresh = [&](int key) {
            double m = 0.0;
            for (double v : rows[key]) m = std::max(m, v);
            row_max[key] = m;
        };
        for (int k = 0; k < n_rem; k++) refresh(rem[k].key);
        for (int k = 0; k < n_add; k++) refresh(add[k].key);
    }

    // refine_matching_pairwise: sweeps over all pairs of matches.
    void run_pairwise(int passes = PAIRWISE_PASSES) {
        const int n = static_cast<int>(cur.size());
        n_qrows = index_rows(Q, q_row, ys);
        const int n_frows = index_rows(F, f_row, ys);
        const size_t n_keys = static_cast<size_t>(n_frows) * n_qrows;
        if (rows.size() < n_keys) rows.resize(n_keys);
        for (size_t k = 0; k < n_keys; k++) rows[k].clear();
        row_max.assign(n_keys, 0.0);
        for (int i = 0; i < n; i++) {
            const int key = row_pair(cur[i][0], cur[i][1]);
            const double d = dur(cur[i][0], cur[i][1]);
            rows[key].push_back(d);
            row_max[key] = std::max(row_max[key], d);
        }
        for (int pass = 0; pass < passes; pass++) {
            bool improved = false;
            for (int i = 0; i < n; i++) {
                const int c = cls[i];
                for (int j = i + 1; j < n; j++) {
                    if (cls[j] != c) continue;
                    const int qi = cur[i][0], fi = cur[i][1], qj = cur[j][0], fj = cur[j][1];
                    // Only exchanges that move a match into a row pair already in
                    // use can save a batch; any other one opens a new row pair.
                    if (rows[row_pair(qi, fj)].empty() && rows[row_pair(qj, fi)].empty()) continue;
                    const Change rem[2] = {{row_pair(qi, fi), dur(qi, fi)}, {row_pair(qj, fj), dur(qj, fj)}};
                    const Change add[2] = {{row_pair(qi, fj), dur(qi, fj)}, {row_pair(qj, fi), dur(qj, fi)}};
                    if (better(rem, 2, add, 2)) {
                        apply(rem, 2, add, 2);
                        cur[i][1] = fj, cur[j][1] = fi;
                        improved = true;
                    }
                }
                std::vector<int>& sq = spare_q[c];
                for (size_t k = 0; k < sq.size(); k++) {
                    const int q = cur[i][0], f = cur[i][1], a = sq[k];
                    if (use_rank && rank[a] > rank[q]) continue;
                    if (rows[row_pair(a, f)].empty()) continue;
                    const Change rem[1] = {{row_pair(q, f), dur(q, f)}};
                    const Change add[1] = {{row_pair(a, f), dur(a, f)}};
                    if (better(rem, 1, add, 1)) {
                        apply(rem, 1, add, 1);
                        sq[k] = q, cur[i][0] = a;
                        improved = true;
                    }
                }
                std::vector<int>& sf = spare_f[c];
                for (size_t k = 0; k < sf.size(); k++) {
                    const int q = cur[i][0], f = cur[i][1], b = sf[k];
                    if (rows[row_pair(q, b)].empty()) continue;
                    const Change rem[1] = {{row_pair(q, f), dur(q, f)}};
                    const Change add[1] = {{row_pair(q, b), dur(q, b)}};
                    if (better(rem, 1, add, 1)) {
                        apply(rem, 1, add, 1);
                        sf[k] = f, cur[i][1] = b;
                        improved = true;
                    }
                }
            }
            if (!improved) break;
        }
        repair();
    }

    // Inside each row pair and class, re-pair in left-to-right order.
    void repair() {
        const int n = static_cast<int>(cur.size());
        done.assign(n, 0);
        for (int i = 0; i < n; i++) {
            if (done[i]) continue;
            const int key = row_pair(cur[i][0], cur[i][1]);
            idx.clear(), qs.clear(), fs.clear();
            for (int j = i; j < n; j++)
                if (!done[j] && cls[j] == cls[i] && row_pair(cur[j][0], cur[j][1]) == key) {
                    done[j] = 1;
                    idx.push_back(j), qs.push_back(cur[j][0]), fs.push_back(cur[j][1]);
                }
            std::sort(qs.begin(), qs.end(), [&](int a, int b) {
                return Q[a].x != Q[b].x ? Q[a].x < Q[b].x : Q[a].id < Q[b].id;
            });
            std::sort(fs.begin(), fs.end(), [&](int a, int b) {
                return F[a].x != F[b].x ? F[a].x < F[b].x : F[a].id < F[b].id;
            });
            for (size_t k = 0; k < idx.size(); k++) cur[idx[k]] = {qs[k], fs[k]};
        }
    }

    // ---- refine_matching -----------------------------------------------------
    // Row-pair-centric refinement: visit the row pairs, fewest longest moves
    // first, and try to move every longest move of a row pair into another row
    // pair in use (factory swap, spare qubit, spare factory); a group is kept
    // when T_est has dropped after its last move and undone otherwise.
    std::vector<std::vector<int>> mem;  // matches of each row pair
    std::vector<int> key_of;
    std::vector<double> d_of;
    std::vector<std::vector<int>> by_class;
    double est = 0.0;
    int n_used = 0;
    struct Undo {
        int kind, i, x;  // 0 swap (x = other match), 1 spare qubit, 2 spare factory (x = slot)
        std::array<int, 2> mi, other;
    };
    std::vector<Undo> undo;
    std::vector<std::pair<int, int>> order;
    std::vector<int> group;
    std::vector<char> in_group;

    void refresh_max(int k) {
        double m = 0.0;
        for (int j : mem[k]) m = std::max(m, d_of[j]);
        est += m - row_max[k];
        row_max[k] = m;
    }
    void set_match(int i, int q, int f) {
        std::vector<int>& old = mem[key_of[i]];
        old.erase(std::find(old.begin(), old.end(), i));
        if (old.empty()) n_used--;
        refresh_max(key_of[i]);
        cur[i] = {q, f};
        key_of[i] = row_pair(q, f);
        d_of[i] = dur(q, f);
        if (mem[key_of[i]].empty()) n_used++;
        mem[key_of[i]].push_back(i);
        refresh_max(key_of[i]);
    }
    // Longest move of row pair k without the matches r1 and r2 (0 when none is left).
    double max_without(int k, int r1, int r2) const {
        const bool hit1 = r1 >= 0 && key_of[r1] == k && d_of[r1] >= row_max[k];
        const bool hit2 = r2 >= 0 && key_of[r2] == k && d_of[r2] >= row_max[k];
        if (!hit1 && !hit2) return row_max[k];
        double m = 0.0;
        for (int j : mem[k])
            if (j != r1 && j != r2) m = std::max(m, d_of[j]);
        return m;
    }
    // Change of T_est outside `target` when matches i (in target) and j (or -1)
    // leave their row pairs and the moves (ka, va), (kb, vb) (kb = -1: none) are
    // made. Returns false when a move opens a row pair or stays in `target`
    // without being shorter than `limit`.
    bool growth(int target, double limit, int i, int j, int ka, double va, int kb, double vb,
                double& delta) const {
        static const double tol = 1e-9;
        if (mem[ka].empty() || (ka == target && va >= limit - tol)) return false;
        if (kb >= 0 && (mem[kb].empty() || (kb == target && vb >= limit - tol))) return false;
        const int keys[3] = {j >= 0 ? key_of[j] : -1, ka, kb};
        delta = 0.0;
        for (int t = 0; t < 3; t++) {
            const int k = keys[t];
            if (k < 0 || k == target) continue;
            bool seen = false;
            for (int u = 0; u < t; u++) seen = seen || keys[u] == k;
            if (seen) continue;
            double m = max_without(k, i, j);
            if (ka == k) m = std::max(m, va);
            if (kb == k) m = std::max(m, vb);
            delta += m - row_max[k];
        }
        return true;
    }
    bool rollback() {
        for (size_t u = undo.size(); u-- > 0;) {
            const Undo& w = undo[u];
            set_match(w.i, w.mi[0], w.mi[1]);
            if (w.kind == 0)
                set_match(w.x, w.other[0], w.other[1]);
            else
                (w.kind == 1 ? spare_q : spare_f)[cls[w.i]][w.x] = w.other[0];
        }
        return false;
    }
    bool dissolve(int target, int max_group) {
        static const double tol = 1e-9;
        const double limit = row_max[target];
        group.clear();
        for (int i : mem[target])
            if (d_of[i] >= limit - tol) group.push_back(i);
        if (static_cast<int>(group.size()) > max_group) return false;
        std::sort(group.begin(), group.end());
        for (int i : group) in_group[i] = 1;
        const double before = est;
        undo.clear();
        bool ok = true;
        for (size_t g = 0; ok && g < group.size(); g++) {
            const int i = group[g];
            const int q = cur[i][0], f = cur[i][1], c = cls[i];
            bool have = false;
            double best_g = 0.0, best_cost = 0.0;
            int best_kind = 0, best_x = 0;
            auto offer = [&](double gr, double cost, int kind, int x) {
                if (!have || gr < best_g - tol || (gr <= best_g + tol && cost < best_cost - tol)) {
                    have = true;
                    best_g = gr, best_cost = cost, best_kind = kind, best_x = x;
                }
            };
            double gr;
            for (int j : by_class[c]) {
                if (j == i || in_group[j]) continue;
                const int qj = cur[j][0], fj = cur[j][1];
                const double d1 = dur(q, fj), d2 = dur(qj, f);
                if (growth(target, limit, i, j, row_pair(q, fj), d1, row_pair(qj, f), d2, gr))
                    offer(gr, d1 + d2 - d_of[i] - d_of[j], 0, j);
            }
            std::vector<int>& sq = spare_q[c];
            for (size_t k = 0; k < sq.size(); k++) {
                const int a = sq[k];
                if (use_rank && rank[a] > rank[q]) continue;
                const double d1 = dur(a, f);
                if (growth(target, limit, i, -1, row_pair(a, f), d1, -1, 0.0, gr))
                    offer(gr, d1 - d_of[i], 1, static_cast<int>(k));
            }
            std::vector<int>& sf = spare_f[c];
            for (size_t k = 0; k < sf.size(); k++) {
                const int b = sf[k];
                const double d1 = dur(q, b);
                if (growth(target, limit, i, -1, row_pair(q, b), d1, -1, 0.0, gr))
                    offer(gr, d1 - d_of[i], 2, static_cast<int>(k));
            }
            if (!have) {
                ok = false;
                break;
            }
            if (best_kind == 0) {
                const int x = best_x, qj = cur[x][0], fj = cur[x][1];
                undo.push_back({0, i, x, {q, f}, {qj, fj}});
                set_match(i, q, fj);
                set_match(x, qj, f);
            } else if (best_kind == 1) {
                const int a = sq[best_x];
                undo.push_back({1, i, best_x, {q, f}, {a, 0}});
                sq[best_x] = q;
                set_match(i, a, f);
            } else {
                const int b = sf[best_x];
                undo.push_back({2, i, best_x, {q, f}, {b, 0}});
                sf[best_x] = f;
                set_match(i, q, b);
            }
        }
        for (int i : group) in_group[i] = 0;
        if (ok && est < before - tol) return true;
        return rollback();
    }
    void run(int max_group = REFINE_MAX_GROUP, int sweeps = REFINE_SWEEPS) {
        FTW_PROF_TIMER;
        static const double tol = 1e-9;
        const int n = static_cast<int>(cur.size());
        n_qrows = index_rows(Q, q_row, ys);
        const int n_frows = index_rows(F, f_row, ys);
        const size_t n_keys = static_cast<size_t>(n_frows) * n_qrows;
        if (mem.size() < n_keys) mem.resize(n_keys);
        for (size_t k = 0; k < n_keys; k++) mem[k].clear();
        row_max.assign(n_keys, 0.0);
        key_of.resize(n), d_of.resize(n);
        in_group.assign(n, 0);
        int n_cls = 0;
        for (int c : cls) n_cls = std::max(n_cls, c + 1);
        if (by_class.size() < static_cast<size_t>(n_cls)) by_class.resize(n_cls);
        for (int c = 0; c < n_cls; c++) by_class[c].clear();
        est = 0.0, n_used = 0;
        for (int i = 0; i < n; i++) {
            key_of[i] = row_pair(cur[i][0], cur[i][1]);
            d_of[i] = dur(cur[i][0], cur[i][1]);
            if (mem[key_of[i]].empty()) n_used++;
            mem[key_of[i]].push_back(i);
            by_class[cls[i]].push_back(i);
            if (d_of[i] > row_max[key_of[i]]) est += d_of[i] - row_max[key_of[i]], row_max[key_of[i]] = d_of[i];
        }
        FTW_LAP(REFINE_SETUP);
        for (int sweep = 0; sweep < sweeps; sweep++) {
            order.clear();
            for (size_t k = 0; k < n_keys; k++) {
                if (mem[k].empty()) continue;
                int top = 0;
                for (int i : mem[k]) top += d_of[i] >= row_max[k] - tol;
                order.emplace_back(top, static_cast<int>(k));
            }
            std::sort(order.begin(), order.end());
            bool improved = false;
            for (const auto& [size, k] : order) {
                if (size > max_group) break;
                if (!mem[k].empty() && n_used > 1 && dissolve(k, max_group)) improved = true;
            }
            if (!improved) break;
        }
        FTW_LAP(REFINE_SWEEP);
        repair();
        FTW_LAP(REFINE_REPAIR);
    }
};

struct MoveCost {
    double makespan = 0, sum = 0;
    size_t n_batches = 0;
    bool operator<(const MoveCost& o) const {
        if (makespan != o.makespan) return makespan < o.makespan;
        if (sum != o.sum) return sum < o.sum;
        return n_batches < o.n_batches;
    }
    bool operator==(const MoveCost& o) const {
        return makespan == o.makespan && sum == o.sum && n_batches == o.n_batches;
    }
};

// forward_move_cost (used by the 'keep' return move to compare the rebatched
// and the replayed return batches): each batch lasts as long as its longest move; batches are
// spread over the AODs longest first. Empty batches are ignored.
inline MoveCost forward_move_cost(const Batches& batches, int n_aods, std::vector<double>& dur,
                                  std::vector<double>& loads) {
    FTW_PROF_TIMER;
    dur.clear();
    for (const Batch& b : batches) {
        if (b.empty()) continue;
        double longest = 0.0;
        for (const Move& m : b) longest = std::max(longest, move_duration(m.xq, m.yq, m.xf, m.yf));
        dur.push_back(longest);
    }
    std::sort(dur.begin(), dur.end(), std::greater<double>());
    loads.assign(std::max(1, n_aods), 0.0);
    MoveCost c;
    for (double d : dur) {
        *std::min_element(loads.begin(), loads.end()) += d;
        c.sum += d;
    }
    c.makespan = *std::max_element(loads.begin(), loads.end());
    c.n_batches = dur.size();
    FTW_LAP(WHOLE);
    return c;
}

// ---------------------------------------------------------------------------
// Algorithm 4 (Teleport): teleportation assignment with factory sharing
// (build_angle_factory_index_from_tmr_results + assign_teleportation_with_sharing)
// ---------------------------------------------------------------------------
// Workspace of the two teleportation assignments.
struct TeleportScratch {
    KeyTable groups;                    // angle -> class, in first-seen order
    std::vector<int> n_q, n_f;          // requests / ready factories of each class
    std::vector<int> q_begin, f_begin;  // offsets into q_list / f_list
    std::vector<int> q_list, f_list;    // tracker indices / factory ids, grouped by class
    std::vector<int> class_q, class_f;  // class of each tracker / pool entry (-1: none)
    std::vector<double> cost;
    std::vector<int> a, b;
    std::vector<char> used_q, used_f;
};

inline void assign_teleportation(const State& st, Lsap& lsap, TeleportScratch& ws,
                                 std::vector<std::pair<int, int>>& pairs, int method = MATCH_REFINED,
                                 Refiner* refiner = nullptr) {
    FTW_PROF_TIMER;
    // Classes: the angles of the requesting qubits, in first-seen order.
    const int nt = static_cast<int>(st.trackers.size()), np = static_cast<int>(st.pool.size());
    ws.groups.reset(nt);
    ws.n_q.clear();
    ws.class_q.assign(nt, -1);
    for (int t = 0; t < nt; t++) {
        if (st.trackers[t].waiting) continue;
        bool fresh;
        int& g = ws.groups.slot(angle_key(st.trackers[t].target), fresh);
        if (fresh) {
            g = static_cast<int>(ws.n_q.size());
            ws.n_q.push_back(0);
        }
        ws.class_q[t] = g;
        ws.n_q[g]++;
    }
    // Factories holding a successfully prepared state of a requested angle.
    const int ng = static_cast<int>(ws.n_q.size());
    ws.n_f.assign(ng, 0);
    ws.class_f.assign(np, -1);
    for (int i = 0; i < np; i++) {
        const Factory& f = st.pool[i];
        if (f.tmr != 1 || f.state != WAIT_FOR_RUS) continue;
        const int g = ws.groups.find(angle_key(f.angle));
        if (g < 0) continue;
        ws.class_f[i] = g;
        ws.n_f[g]++;
    }
    ws.q_begin.assign(ng + 1, 0), ws.f_begin.assign(ng + 1, 0);
    for (int g = 0; g < ng; g++) {
        ws.q_begin[g + 1] = ws.q_begin[g] + ws.n_q[g];
        ws.f_begin[g + 1] = ws.f_begin[g] + ws.n_f[g];
    }
    ws.q_list.resize(ws.q_begin[ng]), ws.f_list.resize(ws.f_begin[ng]);
    std::fill(ws.n_q.begin(), ws.n_q.end(), 0), std::fill(ws.n_f.begin(), ws.n_f.end(), 0);
    for (int t = 0; t < nt; t++)
        if (ws.class_q[t] >= 0) ws.q_list[ws.q_begin[ws.class_q[t]] + ws.n_q[ws.class_q[t]]++] = t;
    for (int i = 0; i < np; i++)
        if (ws.class_f[i] >= 0) ws.f_list[ws.f_begin[ws.class_f[i]] + ws.n_f[ws.class_f[i]]++] = st.pool[i].id;

    FTW_LAP(SETUP);
    pairs.clear();
    const bool refine = (method == MATCH_REFINED || method == MATCH_PAIRWISE) && refiner != nullptr;
    if (refine) {
        refiner->clear();
        for (const Tracker& tr : st.trackers) refiner->Q.push_back({tr.qubit, tr.x, tr.y});
        for (const Factory& f : st.pool) refiner->F.push_back({f.id, f.x, f.y});
    }
    FTW_LAP(REFINE_COPY);
    for (int g = 0; g < ng; g++) {
        const int nq = ws.n_q[g], nf = ws.n_f[g];
        if (nf == 0) continue;
        const int* qs = ws.q_list.data() + ws.q_begin[g];
        const int* fids = ws.f_list.data() + ws.f_begin[g];
        ws.cost.resize(static_cast<size_t>(nq) * nf);
        const bool flipped = nf < nq;  // fill in the orientation the solver works on
        if (flipped) {
            for (int j = 0; j < nf; j++) {
                const Factory& f = st.pool[fids[j]];
                double* col = ws.cost.data() + static_cast<size_t>(j) * nq;
                for (int i = 0; i < nq; i++) {
                    const Tracker& tr = st.trackers[qs[i]];
                    col[i] = matching_cost(tr.x, tr.y, f.x, f.y, method);
                }
            }
        } else {
            for (int i = 0; i < nq; i++) {
                const Tracker& tr = st.trackers[qs[i]];
                double* row = ws.cost.data() + static_cast<size_t>(i) * nf;
                for (int j = 0; j < nf; j++) {
                    const Factory& f = st.pool[fids[j]];
                    row[j] = matching_cost(tr.x, tr.y, f.x, f.y, method);
                }
            }
        }
        FTW_LAP(COST);
        lsap.solve(nq, nf, ws.cost.data(), ws.a, ws.b, flipped);
        FTW_SKIP();
        for (size_t k = 0; k < ws.a.size(); k++)
            pairs.emplace_back(st.trackers[qs[ws.a[k]]].qubit, fids[ws.b[k]]);
        if (refine) {  // local indices: qubit = tracker index, factory = pool index
            const int c = refiner->add_class();
            ws.used_q.assign(nq, 0), ws.used_f.assign(nf, 0);
            for (size_t k = 0; k < ws.a.size(); k++) {
                refiner->cur.push_back({qs[ws.a[k]], fids[ws.b[k]]});
                refiner->cls.push_back(c);
                ws.used_q[ws.a[k]] = 1, ws.used_f[ws.b[k]] = 1;
            }
            for (int i = 0; i < nq; i++)
                if (!ws.used_q[i]) refiner->spare_q[c].push_back(qs[i]);
            for (int j = 0; j < nf; j++)
                if (!ws.used_f[j]) refiner->spare_f[c].push_back(fids[j]);
        }
        FTW_LAP(REFINE_COPY);
    }
    if (refine && !pairs.empty()) {
        method == MATCH_PAIRWISE ? refiner->run_pairwise() : refiner->run();
        FTW_SKIP();
        for (size_t k = 0; k < pairs.size(); k++)
            pairs[k] = {st.trackers[refiner->cur[k][0]].qubit, refiner->cur[k][1]};
    }
    FTW_LAP(OUTPUT);
}

// ---------------------------------------------------------------------------
// Algorithm 5: forward movement optimization
// (src/star/rus/rus_routing/two_layer_routing.py)
// ---------------------------------------------------------------------------

// Minimum chain decomposition of the partial order
//   i < j  <=>  i < j  and  rank2[i] < rank2[j]
// via Dilworth's theorem: maximum bipartite matching computed with
// Edmonds-Karp. Adjacency lists keep insertion order so the augmenting paths,
// and hence the chains, are the ones the Python prototype finds.
struct ChainDecomposer {
    int N = 0;
    std::vector<int> cap;
    std::vector<char> has;
    std::vector<std::vector<int>> adj;
    std::vector<int> parent, queue, next, used;
    std::vector<char> visited, matched_right;

    void add_edge(int u, int v, int c) {
        const size_t e = static_cast<size_t>(u) * N + v;
        if (!has[e]) {
            has[e] = 1;
            adj[u].push_back(v);
        }
        cap[e] += c;
    }

    bool bfs(int source, int sink) {
        std::fill(visited.begin(), visited.end(), 0);
        visited[source] = 1;
        size_t head = 0;
        queue.clear();
        queue.push_back(source);
        while (head < queue.size()) {
            const int u = queue[head++];
            for (int v : adj[u]) {
                if (!visited[v] && cap[static_cast<size_t>(u) * N + v] > 0) {
                    visited[v] = 1;
                    queue.push_back(v);
                    parent[v] = u;
                    if (v == sink) return true;
                }
            }
        }
        return false;
    }

    // rank2[i] = position of element i in the second ordering. Writes the
    // chains into chains[0 .. return value); the vectors of `chains` are reused.
    size_t run(int n, const std::vector<int>& rank2, std::vector<std::vector<int>>& chains) {
        size_t n_chains = 0;
        auto new_chain = [&]() -> std::vector<int>& {
            if (n_chains == chains.size()) chains.emplace_back();
            chains[n_chains].clear();
            return chains[n_chains++];
        };
        const int S = 0, T = 1;
        N = 2 * n + 2;
        cap.assign(static_cast<size_t>(N) * N, 0);
        has.assign(static_cast<size_t>(N) * N, 0);
        if (static_cast<int>(adj.size()) < N) adj.resize(N);
        for (int i = 0; i < N; i++) adj[i].clear();
        parent.assign(N, -1);
        visited.resize(N);

        for (int u = 0; u < n; u++) add_edge(S, 2 + u, 1);
        for (int v = 0; v < n; v++) add_edge(2 + n + v, T, 1);
        for (int u = 0; u < n; u++)
            for (int v = u + 1; v < n; v++)
                if (rank2[u] < rank2[v]) add_edge(2 + u, 2 + n + v, 1);

        while (bfs(S, T)) {
            int flow = 1000000000;
            for (int s = T; s != S; s = parent[s])
                flow = std::min(flow, cap[static_cast<size_t>(parent[s]) * N + s]);
            for (int v = T; v != S; v = parent[v]) {
                const int u = parent[v];
                cap[static_cast<size_t>(u) * N + v] -= flow;
                add_edge(v, u, flow);
            }
        }

        next.assign(n, -1);
        matched_right.assign(n, 0);
        for (int u = 0; u < n; u++)
            for (int v = 0; v < n; v++)
                if (cap[static_cast<size_t>(2 + n + v) * N + (2 + u)] > 0) {
                    next[u] = v;
                    matched_right[v] = 1;
                }
        used.assign(n, 0);
        for (int u = 0; u < n; u++) {
            if (used[u] || matched_right[u]) continue;
            std::vector<int>& chain = new_chain();
            for (int cur = u; cur != -1 && !used[cur]; cur = next[cur]) {
                chain.push_back(cur);
                used[cur] = 1;
            }
        }
        for (int u = 0; u < n; u++)
            if (!used[u]) {
                new_chain().push_back(u);
                used[u] = 1;
            }
        return n_chains;
    }

    // The same minimum chain decomposition by patience sorting
    // (chain_decomposition_patience): element i, in the first ordering, extends
    // the chain whose last element has the largest rank2 below rank2[i], or
    // opens a chain. The number of chains is minimal (it equals the longest
    // decreasing subsequence); the chains can differ from those of run().
    std::vector<int> tails;
    size_t run_patience(int n, const std::vector<int>& rank2, std::vector<std::vector<int>>& chains) {
        size_t n_chains = 0;
        tails.clear();  // decreasing
        for (int i = 0; i < n; i++) {
            const auto it = std::lower_bound(tails.begin(), tails.end(), rank2[i],
                                             [](int t, int v) { return t > v; });
            const size_t c = it - tails.begin();
            if (it == tails.end()) {
                tails.push_back(rank2[i]);
                if (n_chains == chains.size()) chains.emplace_back();
                chains[n_chains++].clear();
            } else {
                *it = rank2[i];
            }
            chains[c].push_back(i);
        }
        return n_chains;
    }
};

// Forward routing with its workspace. All containers keep their capacity
// between calls, so after the first calls of a workload nothing is allocated.
// Result: batches[0 .. n_batches).
struct ForwardRouter {
    ChainDecomposer cd;
    bool patience = true;  // chain decomposition by patience sorting (false: max-flow)
    Batches batches;
    size_t n_batches = 0;

    // scratch
    std::vector<std::vector<Move>> parts;  // moves of each (source row, destination row)
    size_t n_parts = 0;
    std::vector<std::vector<int>> chains;
    std::vector<int> by_f, by_q, rank2, vec;
    // Open-addressing tables, emptied by advancing `gen`.
    std::vector<uint64_t> slot_key;
    std::vector<int> slot_val;
    std::vector<uint32_t> slot_gen;
    uint32_t gen = 0;
    std::vector<int> sig_data, sig_begin;  // displacement pattern of each batch

    void table_reset(size_t expected) {
        size_t cap = 64;
        while (cap < 2 * expected + 2) cap <<= 1;
        if (cap > slot_key.size()) {
            slot_key.assign(cap, 0), slot_val.assign(cap, 0), slot_gen.assign(cap, 0);
            gen = 0;
        }
        gen++;
    }
    static uint64_t mix(uint64_t k) { return k * 0x9E3779B97F4A7C15ull >> 20; }

    // pairs: (qubit, x_q, y_q, factory_id, x_f, y_f) for every teleportation.
    void run(const std::vector<Move>& pairs) {
        FTW_PROF_TIMER;
        // Partition by transfer signature (source row, destination row), in
        // order of first appearance.
        table_reset(pairs.size());
        size_t mask = slot_key.size() - 1;
        n_parts = 0;
        for (const Move& m : pairs) {
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(m.yf)) << 32) |
                                 static_cast<uint32_t>(m.yq);
            size_t h = mix(key) & mask;
            while (slot_gen[h] == gen && slot_key[h] != key) h = (h + 1) & mask;
            if (slot_gen[h] != gen) {
                slot_gen[h] = gen, slot_key[h] = key, slot_val[h] = static_cast<int>(n_parts);
                if (n_parts == parts.size()) parts.emplace_back();
                parts[n_parts++].clear();
            }
            parts[slot_val[h]].push_back(m);
        }

        FTW_LAP(PARTITION);
        // Batches with the same displacement pattern are merged; the pattern of
        // batch b is sig_data[sig_begin[b] .. sig_begin[b + 1]).
        table_reset(pairs.size());
        mask = slot_key.size() - 1;
        n_batches = 0;
        sig_data.clear();
        sig_begin.clear();
        sig_begin.push_back(0);
        for (size_t pi = 0; pi < n_parts; pi++) {
            const std::vector<Move>& part = parts[pi];
            const int n = static_cast<int>(part.size());
            // Element i is the i-th move by factory column; rank2 is its rank by
            // qubit column (ties keep the input order, as a stable sort).
            by_f.resize(n);
            for (int i = 0; i < n; i++) by_f[i] = i;
            std::sort(by_f.begin(), by_f.end(), [&](int a, int b) {
                return part[a].xf != part[b].xf ? part[a].xf < part[b].xf : a < b;
            });
            by_q.resize(n);
            for (int i = 0; i < n; i++) by_q[i] = i;
            std::sort(by_q.begin(), by_q.end(), [&](int a, int b) {
                return part[by_f[a]].xq != part[by_f[b]].xq ? part[by_f[a]].xq < part[by_f[b]].xq : a < b;
            });
            rank2.resize(n);
            for (int i = 0; i < n; i++) rank2[by_q[i]] = i;

            FTW_LAP(RANK);
            const size_t n_chains = patience ? cd.run_patience(n, rank2, chains) : cd.run(n, rank2, chains);
            FTW_LAP(CHAINS);
            for (size_t ci = 0; ci < n_chains; ci++) {
                const std::vector<int>& chain = chains[ci];
                vec.clear();
                uint64_t hash = 1469598103934665603ull;
                for (int idx : chain) {
                    const Move& m = part[by_f[idx]];
                    vec.push_back(m.xf);
                    vec.push_back(m.xq);
                    hash = (hash ^ static_cast<uint32_t>(m.xf)) * 1099511628211ull;
                    hash = (hash ^ static_cast<uint32_t>(m.xq)) * 1099511628211ull;
                }
                // Merge batches from different rows with the same displacement pattern.
                size_t h = mix(hash) & mask;
                int found = -1;
                for (; slot_gen[h] == gen; h = (h + 1) & mask) {
                    if (slot_key[h] != hash) continue;
                    const int b = slot_val[h];
                    const size_t len = static_cast<size_t>(sig_begin[b + 1] - sig_begin[b]);
                    if (len == vec.size() &&
                        std::equal(vec.begin(), vec.end(), sig_data.begin() + sig_begin[b])) {
                        found = b;
                        break;
                    }
                }
                if (found < 0) {
                    found = static_cast<int>(n_batches);
                    slot_gen[h] = gen, slot_key[h] = hash, slot_val[h] = found;
                    if (n_batches == batches.size()) batches.emplace_back();
                    batches[n_batches++].clear();
                    sig_data.insert(sig_data.end(), vec.begin(), vec.end());
                    sig_begin.push_back(static_cast<int>(sig_data.size()));
                }
                Batch& dst = batches[found];
                for (int idx : chain) dst.push_back(part[by_f[idx]]);
            }
            FTW_LAP(MERGE);
        }
    }
};

// ---------------------------------------------------------------------------
// Resource rematerialization for T states
// (hold_ready_states in src/t_cultivation/util.py)
// Returns whether the ready states are held for another cultivation round
// (delay rule with the given weight; a negative weight selects the threshold rule).
// Factory states: 0 idle, 1 stage 1, 2 stage 2, 3 ready (WAIT_FOR_RUS).
// ---------------------------------------------------------------------------
inline bool hold_ready_states(const Batches& batches, int n_aods, int n_pairs, int n_waiting,
                              const std::vector<int>& factory_states, int remaining_demand,
                              double cnot_time, double round_time, double delay_weight,
                              int last_held, std::vector<double>& aod) {
    FTW_PROF_TIMER;
    if (n_pairs >= n_waiting) return false;  // every waiting qubit is served
    bool coming = false, idle = false;
    int ready = 0;
    for (int s : factory_states) {
        coming |= (s == 1 || s == 2);
        idle |= (s == 0);
        ready += (s == 3);
    }
    if (!coming && !(idle && remaining_demand > 0 && ready < remaining_demand)) return false;
    aod.assign(n_aods, 0.0);
    for (const Batch& b : batches) {
        double longest = 0.0;
        for (const Move& m : b) longest = std::max(longest, move_duration(m.xq, m.yq, m.xf, m.yf));
        *std::min_element(aod.begin(), aod.end()) += longest;
    }
    const double round_trip = 2 * *std::max_element(aod.begin(), aod.end()) + cnot_time;
    // Delay rule (delay_weight >= 0): hold when teleporting now delays the unserved
    // qubits by more than holding delays the served ones, and the previous held
    // round has gained a state. Threshold rule (delay_weight < 0) otherwise.
    const bool hold = delay_weight >= 0
        ? n_pairs > last_held &&
              (n_waiting - n_pairs) * round_trip > delay_weight * n_pairs * round_time
        : round_trip > round_time;
    FTW_LAP(WHOLE);
    return hold;
}

// ---------------------------------------------------------------------------
// Algorithm 7: resource rematerialization
// (check_teleportation_worthiness in src/star/rus/util.py)
// Returns the indices of the routing batches that are kept.
// ---------------------------------------------------------------------------
struct RematParams {
    int n_aods, n_pairs, n_tmr_next_run, total_qubits;
    bool partial;
    double cnot_time, tmr_time;
    // Delay rule (REMATERIALIZATION_RULE = "delay"): weight of the delay that
    // declining imposes on the served qubits; negative selects the threshold
    // rule. last_declined is the size of the previously declined round.
    double delay_weight = -1.0;
    int last_declined = 0;
};

struct RematScratch {
    std::vector<double> kept_time, aod;
    std::vector<int> order;
};

// `kept` receives the indices of the routing batches that are kept.
inline void rematerialize(const Batches& batches, RematParams p,
                          const std::vector<std::pair<int, int>>& idle_sites, RematScratch& ws,
                          std::vector<int>& kept) {
    FTW_PROF_TIMER;
    const double threshold_tmr = 0.0;
    const double threshold_rus = 0.1 * p.total_qubits;
    int n_pairs = p.n_pairs;

    auto has_better_idle_factory = [&](const Batch& batch) {
        if (idle_sites.empty()) return false;
        for (const Move& m : batch) {
            const double current = move_duration(m.xq, m.yq, m.xf, m.yf);
            double best = 1e300;
            for (const auto& s : idle_sites)
                best = std::min(best, move_duration(m.xq, m.yq, s.first, s.second));
            if (best >= current) return false;
        }
        return true;
    };

    std::vector<double>& kept_time = ws.kept_time;
    kept.clear();
    kept_time.clear();
    for (size_t i = 0; i < batches.size(); i++) {
        double longest = 0.0;
        for (const Move& m : batches[i]) longest = std::max(longest, move_duration(m.xq, m.yq, m.xf, m.yf));
        const double amortized = std::floor(2 * longest / static_cast<double>(batches[i].size()));
        if (!p.partial || amortized + p.cnot_time < p.tmr_time || n_pairs > threshold_rus ||
            p.n_tmr_next_run < threshold_tmr) {
            kept.push_back(static_cast<int>(i));
            kept_time.push_back(longest);
        } else {
            if (!has_better_idle_factory(batches[i])) {
                kept.resize(batches.size());
                for (size_t k = 0; k < batches.size(); k++) kept[k] = static_cast<int>(k);
                return;
            }
            n_pairs -= static_cast<int>(batches[i].size());
        }
    }

    // Longest-processing-time-first estimate of the movement latency.
    std::vector<int>& order = ws.order;
    order.resize(kept.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = static_cast<int>(i);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (kept_time[a] != kept_time[b]) return kept_time[a] > kept_time[b];
        return kept[a] > kept[b];
    });
    std::vector<double>& aod = ws.aod;
    aod.assign(p.n_aods, 0.0);
    for (int i : order) *std::min_element(aod.begin(), aod.end()) += kept_time[i];
    const double total_move = *std::max_element(aod.begin(), aod.end()) * 2;
    if (p.delay_weight >= 0 && !p.partial) {
        // Decline when the round delays the waiting qubits by more than
        // declining delays the qubits it serves.
        const bool decline = p.n_tmr_next_run > 0 && !idle_sites.empty() &&
                             n_pairs > p.last_declined &&
                             p.n_tmr_next_run * (total_move + p.cnot_time) >
                                 p.delay_weight * n_pairs * p.tmr_time;
        if (decline) kept.clear();
        FTW_LAP(WHOLE);
        return;
    }
    if (total_move + p.cnot_time > p.tmr_time && n_pairs < threshold_rus &&
        p.n_tmr_next_run > threshold_tmr)
        kept.clear();
    FTW_LAP(WHOLE);
}

// ---------------------------------------------------------------------------
// Algorithm 6: return movement optimization
// (src/star/rus/rus_routing/solve_return_move.py)
// ---------------------------------------------------------------------------
struct Grid {
    int w = 0, h = 0;
    std::vector<int> cell;
    void reset(int width, int height, int fill) {
        w = width;
        h = height;
        cell.assign(static_cast<size_t>(w) * h, fill);
    }
    bool inside(int x, int y) const { return x >= 0 && y >= 0 && x < w && y < h; }
    int& at(int x, int y) { return cell[static_cast<size_t>(x) * h + y]; }
};

inline bool compatible_1d(int a_src, int a_dst, int b_src, int b_dst) {
    if (a_src == b_src) return a_dst == b_dst;
    return (a_src < b_src) == (a_dst < b_dst);
}

// Return routing with its workspace: every container keeps its capacity
// between calls. Result: out[0 .. n_out).
struct ReturnRouter {
    Lsap lsap;
    Grid site;
    std::vector<double> cost;
    std::vector<int> a, b;
    Batches out;  // result
    size_t n_out = 0;
    // scratch
    Batches stage;  // rebatched moves before the relay decomposition
    size_t n_stage = 0;
    Batch relayed;
    std::vector<Move> flat, moves;
    std::vector<int> remaining, deferred, ids;
    std::vector<std::pair<int, int>> pos;
    std::vector<char> involved;

    static Batch& next(Batches& pool, size_t& n) {
        if (n == pool.size()) pool.emplace_back();
        pool[n].clear();
        return pool[n++];
    }

    // RelayCriticalMoves: split a same-direction batch into relayed shifts.
    bool try_decompose(const Batch& batch, int dx, int dy, Batch& out) {
        int shift;
        double step_x, step_y;
        if (dx != 0 && dy != 0) {
            shift = std::min(std::abs(dx), std::abs(dy));
            step_x = static_cast<double>(dx) / shift;
            step_y = static_cast<double>(dy) / shift;
        } else if (dx != 0) {
            shift = std::abs(dx);
            step_x = dx > 0 ? 1 : -1;
            step_y = 0;
        } else {
            shift = std::abs(dy);
            step_x = 0;
            step_y = dy > 0 ? 1 : -1;
        }
        if (shift <= 1) return false;

        for (const Move& m : batch) involved[m.fid] = 1;
        bool ok = true;
        out.clear();
        for (const Move& m : batch) {
            ids.assign(1, m.fid);
            pos.assign(1, {m.xf, m.yf});
            for (int s = 1; s < shift; s++) {
                const int mx = static_cast<int>(m.xf + step_x * s);
                const int my = static_cast<int>(m.yf + step_y * s);
                if (site.inside(mx, my) && site.at(mx, my) >= 0) {
                    ids.push_back(site.at(mx, my));
                    pos.emplace_back(mx, my);
                }
            }
            pos.emplace_back(m.xq, m.yq);
            for (size_t i = 0; i < ids.size() && ok; i++) {
                if (!involved[ids[i]] || ids[i] == m.fid)
                    out.push_back({-1, pos[i + 1].first, pos[i + 1].second, ids[i], pos[i].first,
                                   pos[i].second});
                else
                    ok = false;
            }
            if (!ok) break;
        }
        for (const Move& m : batch) involved[m.fid] = 0;
        return ok && !out.empty();
    }

    // forward: the teleportation batches just executed. sites[id] = (x, y) of
    // every factory; updated in place with the reassigned return destinations.
    // reassign = false keeps every factory's own vacated site (the forward
    // matching reversed) and only redoes the batching.
    void run(const Batches& forward, std::vector<std::pair<int, int>>& sites, bool decompose,
             bool reassign = true) {
        FTW_PROF_TIMER;
        // Destination reassignment: min-cost matching of factories to freed sites.
        flat.clear();
        for (const Batch& bt : forward) flat.insert(flat.end(), bt.begin(), bt.end());
        const int n = static_cast<int>(flat.size());
        n_out = n_stage = 0;
        if (n == 0) return;
        FTW_LAP(SETUP);
        if (reassign) {
            cost.resize(static_cast<size_t>(n) * n);
            for (int i = 0; i < n; i++) {
                double* row = cost.data() + static_cast<size_t>(i) * n;
                const int x = flat[i].xq, y = flat[i].yq;
                for (int j = 0; j < n; j++) row[j] = move_duration(x, y, flat[j].xf, flat[j].yf);
            }
            FTW_LAP(COST);
            lsap.solve(n, n, cost.data(), a, b);
            FTW_SKIP();
        } else {
            a.resize(n);
            for (int i = 0; i < n; i++) a[i] = i;
            b = a;
        }

        // (-1, x_dst, y_dst, factory, x_src, y_src)
        moves.resize(n);
        int hi_x = 0, hi_y = 0;
        for (int k = 0; k < n; k++) {
            const Move& src = flat[a[k]];
            const Move& dst = flat[b[k]];
            moves[k] = {-1, dst.xf, dst.yf, src.fid, src.xq, src.yq};
            sites[src.fid] = {dst.xf, dst.yf};
        }

        // Movement rebatching: greedily grow AOD-compatible batches. (The
        // prototype also asserts a pickup condition here that cannot fail,
        // because no move is dropped from a batch once it is added.)
        Batches& grown = decompose ? stage : out;
        size_t& n_grown = decompose ? n_stage : n_out;
        remaining.resize(n);
        for (int i = 0; i < n; i++) remaining[i] = i;
        while (!remaining.empty()) {
            deferred.clear();
            Batch& batch = next(grown, n_grown);
            for (int idx : remaining) {
                const Move& m = moves[idx];
                bool ok = true;
                for (const Move& o : batch)
                    if (!(compatible_1d(m.xf, m.xq, o.xf, o.xq) && compatible_1d(m.yf, m.yq, o.yf, o.yq))) {
                        ok = false;
                        break;
                    }
                if (ok)
                    batch.push_back(m);
                else
                    deferred.push_back(idx);
            }
            remaining.swap(deferred);
        }
        FTW_LAP(REBATCH);
        if (!decompose) return;

        // Relay decomposition.
        for (const auto& s : sites) {
            hi_x = std::max(hi_x, s.first);
            hi_y = std::max(hi_y, s.second);
        }
        for (const Move& m : moves) {
            hi_x = std::max(hi_x, std::max(m.xq, m.xf));
            hi_y = std::max(hi_y, std::max(m.yq, m.yf));
        }
        site.reset(hi_x + 1, hi_y + 1, -1);
        for (size_t id = 0; id < sites.size(); id++) site.at(sites[id].first, sites[id].second) = static_cast<int>(id);
        involved.assign(sites.size(), 0);

        for (size_t bi = 0; bi < n_stage; bi++) {
            Batch& batch = stage[bi];
            if (batch.empty()) continue;
            const int dx = batch[0].xq - batch[0].xf, dy = batch[0].yq - batch[0].yf;
            bool same = true;
            for (size_t i = 1; i < batch.size() && same; i++)
                same = (batch[i].xq - batch[i].xf == dx) && (batch[i].yq - batch[i].yf == dy);
            const bool use_relay = same && (std::abs(dx) > 1 || std::abs(dy) > 1) &&
                                   try_decompose(batch, dx, dy, relayed) && relayed.size() > 1;
            for (const Move& m : batch) {
                site.at(m.xq, m.yq) = m.fid;
                if (site.at(m.xf, m.yf) >= 0) site.at(m.xf, m.yf) = -1;
            }
            Batch& dst = next(out, n_out);
            if (use_relay)
                dst.assign(relayed.begin(), relayed.end());
            else
                dst.swap(batch);
        }
        FTW_LAP(RELAY);
    }
};

// ---------------------------------------------------------------------------
// AOD scheduling of movement batches (execute_movement in
// src/execution_log/util.py): turns batches into timed AOD instructions.
// ---------------------------------------------------------------------------
struct AodInstruction {
    int batch, aod;
    double start, duration;
};

// Workspace of schedule_movement. `done` holds, per site, when the last
// return move touching it ends; a site is valid for the current call when
// its stamp equals `gen`, so the grid is never cleared.
struct ScheduleScratch {
    std::vector<double> longest, done;
    std::vector<int> order;
    std::vector<uint32_t> stamp;
    uint32_t gen = 0;
    int w = 0, h = 0;
    void reset(int width, int height) {
        if (width > w || height > h) {
            w = std::max(w, width), h = std::max(h, height);
            done.assign(static_cast<size_t>(w) * h, 0.0);
            stamp.assign(static_cast<size_t>(w) * h, 0);
            gen = 0;
        }
        gen++;
    }
    double get(int x, int y) const {
        const size_t i = static_cast<size_t>(x) * h + y;
        return stamp[i] == gen ? done[i] : 0.0;
    }
    void raise(int x, int y, double t) {
        const size_t i = static_cast<size_t>(x) * h + y;
        if (stamp[i] != gen) stamp[i] = gen, done[i] = 0.0;
        done[i] = std::max(done[i], t);
    }
};

inline double schedule_movement(const Batches& batches, size_t n_batches, bool is_return, double now,
                                std::vector<double>& aod_free, ScheduleScratch& ws,
                                std::vector<AodInstruction>& out) {
    FTW_PROF_TIMER;
    const int nb = static_cast<int>(n_batches);
    std::vector<double>& longest = ws.longest;
    std::vector<int>& order = ws.order;
    longest.assign(nb, 0.0);
    order.resize(nb);
    int max_x = 0, max_y = 0;
    for (int i = 0; i < nb; i++) {
        for (const Move& m : batches[i]) {
            longest[i] = std::max(longest[i], move_duration(m.xq, m.yq, m.xf, m.yf));
            max_x = std::max(max_x, std::max(m.xq, m.xf));
            max_y = std::max(max_y, std::max(m.yq, m.yf));
        }
        order[i] = i;
    }
    if (!is_return)
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (longest[a] != longest[b]) return longest[a] > longest[b];
            return a > b;
        });
    else
        ws.reset(max_x + 1, max_y + 1);  // return moves sharing a site run one after the other

    FTW_LAP(SCHED_PREP);
    out.clear();
    double end_time = 0.0;
    for (int idx : order) {
        double start = now;
        if (is_return)
            for (const Move& m : batches[idx])
                start = std::max(start, std::max(ws.get(m.xf, m.yf), ws.get(m.xq, m.yq)));
        const int aod = static_cast<int>(std::min_element(aod_free.begin(), aod_free.end()) - aod_free.begin());
        start = std::max(start, aod_free[aod]);
        aod_free[aod] = start + longest[idx];
        end_time = std::max(end_time, aod_free[aod]);
        out.push_back({idx, aod, start, longest[idx]});
        if (is_return)
            for (const Move& m : batches[idx]) {
                const double done = start + move_duration(m.xf, m.yf, m.xq, m.yq);
                ws.raise(m.xf, m.yf, done);
                ws.raise(m.xq, m.yq, done);
            }
    }
    FTW_LAP(SCHED_ASSIGN);
    return end_time;
}

// ---------------------------------------------------------------------------
// ReleaseFactory / factory-assignment update
// (release_useless_factories, reassign_factories in src/star/tmr/tmr_assignment.py)
// ---------------------------------------------------------------------------
struct UpdateScratch {
    std::vector<uint64_t> needed, busy_key;
    std::vector<int> busy, a, b;
    std::vector<double> cost;
    std::vector<char> used;
};

inline void release_useless_factories(State& st, UpdateScratch& ws) {
    FTW_PROF_TIMER;
    std::vector<uint64_t>& needed = ws.needed;
    needed.clear();
    for (const Tracker& tr : st.trackers)
        for (int level = tr.waiting ? 1 : 0; level < 3; level++) {
            const double angle = angle_level(tr.target, level);
            if (!is_zero_angle(angle)) needed.push_back(angle_key(angle));
        }
    std::sort(needed.begin(), needed.end());
    needed.erase(std::unique(needed.begin(), needed.end()), needed.end());

    for (Factory& f : st.pool) {
        if (f.state != WAIT_FOR_RUS) continue;
        if (f.has_angle && std::binary_search(needed.begin(), needed.end(), angle_key(f.angle))) continue;
        if (Tracker* tr = st.find(f.qubit)) tr->remove_factory(f.id);
        if (f.has_angle) f.free();
    }
    FTW_LAP(WHOLE);
}

inline void reassign_factories(State& st, double duration_threshold, Lsap& lsap, UpdateScratch& ws) {
    FTW_PROF_TIMER;
    std::vector<int>& busy = ws.busy;
    busy.clear();
    ws.busy_key.clear();
    for (const Factory& f : st.pool)
        if (f.state == WAIT_FOR_RUS) {
            busy.push_back(f.id);
            ws.busy_key.push_back(angle_key(f.angle));
        }
    const int nb = static_cast<int>(busy.size()), nt = static_cast<int>(st.trackers.size());

    FTW_LAP(SETUP);
    // cost[row][t]: move latency when the factory holds the angle of request t
    // and is closer than the threshold, 0 otherwise.
    std::vector<double>& cost = ws.cost;
    cost.assign(static_cast<size_t>(nb) * nt, 0.0);
    const bool flipped = nt < nb;  // fill in the orientation the solver works on
    for (int t = 0; t < nt; t++) {
        const Tracker& tr = st.trackers[t];
        const uint64_t key = angle_key(tr.target);
        for (int row = 0; row < nb; row++) {
            if (ws.busy_key[row] != key) continue;
            const Factory& f = st.pool[busy[row]];
            const double duration = move_duration(f.x, f.y, tr.x, tr.y);
            if (duration < duration_threshold)
                cost[flipped ? static_cast<size_t>(t) * nb + row : static_cast<size_t>(row) * nt + t] = duration;
        }
    }
    std::vector<int>&a = ws.a, &b = ws.b;
    FTW_LAP(COST);
    lsap.solve(nb, nt, cost.data(), a, b, flipped);
    FTW_SKIP();

    std::vector<char>& used = ws.used;
    used.assign(nb, 0);
    for (size_t k = 0; k < a.size(); k++) {
        Factory& f = st.pool[busy[a[k]]];
        used[a[k]] = 1;
        Tracker& tr = st.trackers[b[k]];
        if (f.qubit != tr.qubit) {
            if (Tracker* old = st.find(f.qubit)) old->remove_factory(f.id);
            f.qubit = tr.qubit;
            tr.add_factory(f.id, tr.target);
        }
    }
    for (int i = 0; i < nb; i++) {
        if (used[i]) continue;
        Factory& f = st.pool[busy[i]];
        if (Tracker* tr = st.find(f.qubit)) tr->remove_factory(f.id);
        if (f.has_angle) f.free();
    }
    FTW_LAP(OUTPUT);
}

// ===========================================================================
// T-cultivation. Forward routing, return routing and AOD scheduling are the
// STAR kernels above; only the two matchings below are specific to it.
// ===========================================================================

// Algorithm 4 for T states: criticality-weighted qubit-factory matching
// (assign_teleportation in src/t_cultivation/rus/rus_teleportaion.py).
// `lp` is the longest path from the qubit's ready T gate to a circuit sink.
struct TRequest {
    int qubit, x, y, lp;
};

inline void assign_teleportation_critical(
    const std::vector<TRequest>& qubits, const std::vector<FactorySite>& factories,
    bool use_critical, double weight, Lsap& lsap, TeleportScratch& ws,
    std::vector<std::pair<int, int>>& pairs, int method = MATCH_REFINED, Refiner* refiner = nullptr) {
    FTW_PROF_TIMER;
    pairs.clear();
    const int nq = static_cast<int>(qubits.size()), nf = static_cast<int>(factories.size());
    if (nq == 0 || nf == 0) return;
    std::vector<double>& cost = ws.cost;
    std::vector<int>&a = ws.a, &b = ws.b;
    std::vector<char>&used_q = ws.used_q, &used_f = ws.used_f;
    int max_lp = 1;
    if (use_critical) {
        max_lp = qubits[0].lp;
        for (const TRequest& q : qubits) max_lp = std::max(max_lp, q.lp);
    }
    cost.resize(static_cast<size_t>(nq) * nf);
    const bool flipped = nf < nq;  // fill in the orientation the solver works on
    if (flipped) {
        for (int j = 0; j < nf; j++) {
            const FactorySite& f = factories[j];
            double* col = cost.data() + static_cast<size_t>(j) * nq;
            for (int i = 0; i < nq; i++) {
                const TRequest& q = qubits[i];
                const double dist = matching_cost(q.x, q.y, f.x, f.y, method);
                col[i] = use_critical ? dist + weight * (max_lp - q.lp) : dist;
            }
        }
    } else {
        for (int i = 0; i < nq; i++) {
            const TRequest& q = qubits[i];
            const double crit = use_critical ? weight * (max_lp - q.lp) : 0.0;
            for (int j = 0; j < nf; j++) {
                const double dist = matching_cost(q.x, q.y, factories[j].x, factories[j].y, method);
                cost[static_cast<size_t>(i) * nf + j] = use_critical ? dist + crit : dist;
            }
        }
    }
    FTW_LAP(COST);
    lsap.solve(nq, nf, cost.data(), a, b, flipped);
    FTW_SKIP();
    for (size_t k = 0; k < a.size(); k++) pairs.emplace_back(qubits[a[k]].qubit, factories[b[k]].id);
    if ((method == MATCH_REFINED || method == MATCH_PAIRWISE) && refiner != nullptr && !pairs.empty()) {
        // One resource class; a matched qubit is only replaced by a waiting
        // one that is at least as critical.
        refiner->clear();
        for (const TRequest& q : qubits) refiner->Q.push_back({q.qubit, q.x, q.y});
        for (const FactorySite& f : factories) refiner->F.push_back({f.id, f.x, f.y});
        used_q.assign(nq, 0), used_f.assign(nf, 0);
        for (size_t k = 0; k < a.size(); k++) {
            refiner->cur.push_back({a[k], b[k]});
            refiner->cls.push_back(0);
            used_q[a[k]] = 1, used_f[b[k]] = 1;
        }
        refiner->add_class();
        for (int i = 0; i < nq; i++)
            if (!used_q[i]) refiner->spare_q[0].push_back(i);
        for (int j = 0; j < nf; j++)
            if (!used_f[j]) refiner->spare_f[0].push_back(j);
        refiner->use_rank = use_critical;
        if (use_critical)
            for (const TRequest& q : qubits) refiner->rank.push_back(max_lp - q.lp);
        FTW_LAP(REFINE_COPY);
        method == MATCH_PAIRWISE ? refiner->run_pairwise() : refiner->run();
        FTW_SKIP();
        for (size_t k = 0; k < pairs.size(); k++)
            pairs[k] = {qubits[refiner->cur[k][0]].qubit, factories[refiner->cur[k][1]].id};
    }
    FTW_LAP(OUTPUT);
}

// Check-stage patch redistribution (redistribute_stage1_successes in
// src/t_cultivation/util.py): factories with spare check-stage successes donate
// one to factories with none, minimising total movement. Updates `count` in
// place and returns (donor, receiver) factory ids.
struct CultFactory {
    int id, count, x, y;
};

struct RedistributeScratch {
    std::vector<int> donors, receivers, a, b;  // indices into fs
    std::vector<double> cost;
};

inline void redistribute_stage1(std::vector<CultFactory>& fs, Lsap& lsap, RedistributeScratch& ws,
                                std::vector<std::pair<int, int>>& transfers) {
    FTW_PROF_TIMER;
    std::vector<int>&donors = ws.donors, &receivers = ws.receivers;
    donors.clear(), receivers.clear(), transfers.clear();
    for (size_t i = 0; i < fs.size(); i++) {
        for (int k = 1; k < fs[i].count; k++) donors.push_back(static_cast<int>(i));
        if (fs[i].count == 0) receivers.push_back(static_cast<int>(i));
    }
    const int nr = static_cast<int>(receivers.size()), nd = static_cast<int>(donors.size());
    FTW_LAP(SETUP);
    if (nr == 0 || nd == 0) return;
    ws.cost.resize(static_cast<size_t>(nr) * nd);
    const bool flipped = nd < nr;  // fill in the orientation the solver works on
    if (flipped) {
        for (int j = 0; j < nd; j++) {
            const CultFactory& d = fs[donors[j]];
            double* col = ws.cost.data() + static_cast<size_t>(j) * nr;
            for (int i = 0; i < nr; i++) col[i] = move_duration(fs[receivers[i]].x, fs[receivers[i]].y, d.x, d.y);
        }
    } else {
        for (int i = 0; i < nr; i++) {
            const CultFactory& r = fs[receivers[i]];
            double* row = ws.cost.data() + static_cast<size_t>(i) * nd;
            for (int j = 0; j < nd; j++) {
                const CultFactory& d = fs[donors[j]];
                row[j] = move_duration(r.x, r.y, d.x, d.y);
            }
        }
    }
    FTW_LAP(COST);
    lsap.solve(nr, nd, ws.cost.data(), ws.a, ws.b, flipped);
    FTW_SKIP();
    for (size_t k = 0; k < ws.a.size(); k++) {
        CultFactory& r = fs[receivers[ws.a[k]]];
        CultFactory& d = fs[donors[ws.b[k]]];
        r.count++;
        d.count--;
        transfers.emplace_back(d.id, r.id);
    }
    FTW_LAP(OUTPUT);
}

}  // namespace ftw
