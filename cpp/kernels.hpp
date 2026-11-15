// C++ port of the FT-Weave runtime kernels (STAR and T-cultivation).
//
// Each function mirrors one Python routine line for line (same iteration order,
// same tie-breaking) so that its output can be checked against the Python
// prototype on recorded inputs. Paper references are given per kernel.
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <unordered_map>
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
        return init * (std::pow(std::sin(phys), 2 * k) + std::pow(std::cos(phys), 2 * k));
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
struct AngleAllocation {
    int qubit;
    std::vector<LevelCount> levels;
};

// Largest-remainder rounding of `demand` (keys in `key`) to integers summing to n.
template <class Key>
inline void integer_allocation(int n, const std::vector<Key>& key, const std::vector<double>& demand,
                               std::vector<int>& alloc, std::vector<int>& order) {
    const int m = static_cast<int>(demand.size());
    alloc.resize(m);
    int total = 0;
    for (int i = 0; i < m; i++) {
        alloc[i] = static_cast<int>(std::floor(demand[i]));
        total += alloc[i];
    }
    const int remaining = n - total;
    order.resize(m);
    for (int i = 0; i < m; i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int p, int q) {
        return demand[p] - std::floor(demand[p]) > demand[q] - std::floor(demand[q]);
    });
    for (int i = 0; i < remaining && i < m; i++) alloc[order[i]] += 1;
    (void)key;
}

inline std::vector<AngleAllocation> collect_angles(const std::vector<Request>& reqs, int n_available,
                                                   int code_distance, bool lookahead, int alloc_lo,
                                                   int alloc_hi) {
    const int demand_hi = lookahead ? 2 : 1;
    const int nq = static_cast<int>(reqs.size());

    // Stage 1: coarse demand per request, then split the factory budget.
    std::vector<int> dq;       // index into reqs
    std::vector<double> dval;  // coarse demand
    dq.reserve(nq);
    dval.reserve(nq);
    double sum = 0.0;
    for (int i = 0; i < nq; i++) {
        double level_demand = reqs[i].waiting ? 2.0 : 1.0;
        double acc = 0.0;
        bool any = false;
        for (int level = 0; level < demand_hi; level++) {
            const double angle = angle_level(reqs[i].target, level);
            if (is_zero_angle(angle)) continue;
            const double demand = level_demand / success_rate(angle, code_distance);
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
    for (double& d : dval) d = n_available * d / sum;
    std::vector<int> alloc, order;
    integer_allocation(n_available, dq, dval, alloc, order);
    std::vector<int> alloc_of(nq, 0);
    for (size_t k = 0; k < dq.size(); k++) alloc_of[dq[k]] = alloc[k];

    // Stage 2: split each request's budget along its RUS correction sequence.
    std::vector<AngleAllocation> out;
    out.reserve(dq.size());
    std::vector<int> levels, lalloc, lorder;
    std::vector<double> ldemand;
    for (int i = 0; i < nq; i++) {
        const int budget = alloc_of[i];
        if (budget < 1) continue;
        double level_demand = 1.0;
        double lsum = 0.0;
        levels.clear();
        ldemand.clear();
        for (int level = alloc_lo; level < alloc_hi; level++) {
            const double angle = angle_level(reqs[i].target, level);
            if (is_zero_angle(angle)) continue;
            const double demand = level_demand / success_rate(angle, code_distance);
            if (level > 1 && budget < lsum) break;
            levels.push_back(level);
            ldemand.push_back(demand);
            lsum += demand;
            level_demand /= 2;
        }
        for (double& d : ldemand) d = d / lsum * budget;
        integer_allocation(budget, levels, ldemand, lalloc, lorder);
        AngleAllocation a;
        a.qubit = reqs[i].qubit;
        a.levels.reserve(levels.size());
        for (size_t k = 0; k < levels.size(); k++) a.levels.push_back({levels[k], lalloc[k]});
        out.push_back(std::move(a));
    }
    return out;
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

inline std::vector<PrepAssignment> assign_angles(const std::vector<FactorySite>& factories,
                                                 const std::vector<Demand>& demands,
                                                 int code_distance, Lsap& lsap) {
    const int nf = static_cast<int>(factories.size());
    struct Slot {
        int qubit, x, y, level;
        double angle;
    };
    std::vector<Slot> slots;
    slots.reserve(nf);
    for (const Demand& d : demands)
        for (const LevelCount& lc : d.levels) {
            const double angle = angle_level(d.target, lc.level);
            for (int c = 0; c < lc.count; c++) slots.push_back({d.qubit, d.x, d.y, lc.level, angle});
        }
    const int ns = static_cast<int>(slots.size());
    assert(ns <= nf);

    std::vector<double> cost(static_cast<size_t>(nf) * nf, 0.0);
    for (int i = 0; i < nf; i++) {
        double* row = cost.data() + static_cast<size_t>(i) * nf;
        for (int j = 0; j < ns; j++)
            row[j] = move_duration(factories[i].x, factories[i].y, slots[j].x, slots[j].y) /
                     (slots[j].level + 1);
    }
    std::vector<int> a, b;
    lsap.solve(nf, nf, cost.data(), a, b);

    std::vector<PrepAssignment> out;
    out.reserve(a.size());
    for (size_t k = 0; k < a.size(); k++) {
        const Slot& s = slots[b[k]];
        out.push_back({factories[a[k]].id, s.qubit, s.angle, success_rate(s.angle, code_distance)});
    }
    return out;
}

// ---------------------------------------------------------------------------
// Algorithm 4 (Teleport): teleportation assignment with factory sharing
// (build_angle_factory_index_from_tmr_results + assign_teleportation_with_sharing)
// ---------------------------------------------------------------------------
inline std::vector<std::pair<int, int>> assign_teleportation(const State& st, Lsap& lsap) {
    // angle -> factories holding a successfully prepared state of that angle
    std::unordered_map<uint64_t, std::vector<int>> index;
    for (const Factory& f : st.pool)
        if (f.tmr == 1 && f.state == WAIT_FOR_RUS) index[angle_key(f.angle)].push_back(f.id);

    // angle -> requesting qubits, in first-seen order
    std::unordered_map<uint64_t, int> group_of;
    std::vector<uint64_t> group_key;
    std::vector<std::vector<int>> group_qubits;  // tracker indices
    for (size_t t = 0; t < st.trackers.size(); t++) {
        if (st.trackers[t].waiting) continue;
        const uint64_t key = angle_key(st.trackers[t].target);
        auto it = group_of.find(key);
        if (it == group_of.end()) {
            it = group_of.emplace(key, static_cast<int>(group_key.size())).first;
            group_key.push_back(key);
            group_qubits.emplace_back();
        }
        group_qubits[it->second].push_back(static_cast<int>(t));
    }

    std::vector<std::pair<int, int>> pairs;
    std::vector<double> cost;
    std::vector<int> a, b;
    for (size_t g = 0; g < group_key.size(); g++) {
        auto it = index.find(group_key[g]);
        if (it == index.end() || it->second.empty()) continue;
        const std::vector<int>& fids = it->second;
        const std::vector<int>& qs = group_qubits[g];
        const int nq = static_cast<int>(qs.size()), nf = static_cast<int>(fids.size());
        cost.resize(static_cast<size_t>(nq) * nf);
        for (int i = 0; i < nq; i++) {
            const Tracker& tr = st.trackers[qs[i]];
            for (int j = 0; j < nf; j++) {
                const Factory& f = st.pool[fids[j]];
                cost[static_cast<size_t>(i) * nf + j] = move_duration(tr.x, tr.y, f.x, f.y);
            }
        }
        lsap.solve(nq, nf, cost.data(), a, b);
        for (size_t k = 0; k < a.size(); k++)
            pairs.emplace_back(st.trackers[qs[a[k]]].qubit, fids[b[k]]);
    }
    return pairs;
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

    // rank2[i] = position of element i in the second ordering.
    void run(int n, const std::vector<int>& rank2, std::vector<std::vector<int>>& chains) {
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
        chains.clear();
        for (int u = 0; u < n; u++) {
            if (used[u] || matched_right[u]) continue;
            chains.emplace_back();
            for (int cur = u; cur != -1 && !used[cur]; cur = next[cur]) {
                chains.back().push_back(cur);
                used[cur] = 1;
            }
        }
        for (int u = 0; u < n; u++)
            if (!used[u]) {
                chains.push_back({u});
                used[u] = 1;
            }
    }
};

// pairs: (qubit, x_q, y_q, factory_id, x_f, y_f) for every teleportation.
inline Batches forward_routing(const std::vector<Move>& pairs, ChainDecomposer& cd) {
    // Partition by transfer signature (source row, destination row).
    std::map<std::pair<int, int>, int> part_of;
    std::vector<std::vector<Move>> parts;
    for (const Move& m : pairs) {
        auto it = part_of.find({m.yf, m.yq});
        if (it == part_of.end()) {
            it = part_of.emplace(std::make_pair(m.yf, m.yq), static_cast<int>(parts.size())).first;
            parts.emplace_back();
        }
        parts[it->second].push_back(m);
    }

    Batches batches;
    std::map<std::vector<int>, int> signature;  // displacement pattern -> batch
    std::vector<int> by_q, rank2, vec;
    std::vector<std::vector<int>> chains;
    for (std::vector<Move>& part : parts) {
        const int n = static_cast<int>(part.size());
        std::stable_sort(part.begin(), part.end(),
                         [](const Move& a, const Move& b) { return a.xf < b.xf; });
        by_q.resize(n);
        for (int i = 0; i < n; i++) by_q[i] = i;
        std::stable_sort(by_q.begin(), by_q.end(),
                         [&](int a, int b) { return part[a].xq < part[b].xq; });
        rank2.resize(n);
        for (int i = 0; i < n; i++) rank2[by_q[i]] = i;

        cd.run(n, rank2, chains);
        for (const std::vector<int>& chain : chains) {
            Batch batch;
            vec.clear();
            for (int idx : chain) {
                batch.push_back(part[idx]);
                vec.push_back(part[idx].xf);
                vec.push_back(part[idx].xq);
            }
            // Merge batches from different rows with the same displacement pattern.
            auto it = signature.find(vec);
            if (it != signature.end()) {
                Batch& dst = batches[it->second];
                dst.insert(dst.end(), batch.begin(), batch.end());
            } else {
                signature.emplace(vec, static_cast<int>(batches.size()));
                batches.push_back(std::move(batch));
            }
        }
    }
    return batches;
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
};

inline std::vector<int> rematerialize(const Batches& batches, RematParams p,
                                      const std::vector<std::pair<int, int>>& idle_sites) {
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

    std::vector<int> kept;
    std::vector<double> kept_time;
    kept.reserve(batches.size());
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
                return kept;
            }
            n_pairs -= static_cast<int>(batches[i].size());
        }
    }

    // Longest-processing-time-first estimate of the movement latency.
    std::vector<int> order(kept.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = static_cast<int>(i);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (kept_time[a] != kept_time[b]) return kept_time[a] > kept_time[b];
        return kept[a] > kept[b];
    });
    std::vector<double> aod(p.n_aods, 0.0);
    for (int i : order) *std::min_element(aod.begin(), aod.end()) += kept_time[i];
    const double total_move = *std::max_element(aod.begin(), aod.end()) * 2;
    if (total_move + p.cnot_time > p.tmr_time && n_pairs < threshold_rus &&
        p.n_tmr_next_run > threshold_tmr)
        return {};
    return kept;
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

struct ReturnRouter {
    Lsap lsap;
    Grid occupied, index_of, site;
    std::vector<double> cost;
    std::vector<int> a, b;

    // RelayCriticalMoves: split a same-direction batch into relayed shifts.
    bool try_decompose(const Batch& batch, int dx, int dy, std::vector<char>& involved, Batch& out) {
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
        std::vector<int> ids;
        std::vector<std::pair<int, int>> pos;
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
    Batches run(const Batches& forward, std::vector<std::pair<int, int>>& sites, bool decompose) {
        // Destination reassignment: min-cost matching of factories to freed sites.
        std::vector<Move> flat;
        for (const Batch& bt : forward) flat.insert(flat.end(), bt.begin(), bt.end());
        const int n = static_cast<int>(flat.size());
        Batches batches;
        if (n == 0) return batches;
        cost.resize(static_cast<size_t>(n) * n);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                cost[static_cast<size_t>(i) * n + j] =
                    move_duration(flat[i].xq, flat[i].yq, flat[j].xf, flat[j].yf);
        lsap.solve(n, n, cost.data(), a, b);

        // (-1, x_dst, y_dst, factory, x_src, y_src)
        std::vector<Move> moves(n);
        int max_x = 0, max_y = 0, hi_x = 0, hi_y = 0;
        for (int k = 0; k < n; k++) {
            const Move& src = flat[a[k]];
            const Move& dst = flat[b[k]];
            moves[k] = {-1, dst.xf, dst.yf, src.fid, src.xq, src.yq};
            sites[src.fid] = {dst.xf, dst.yf};
            max_x = std::max(max_x, src.xq);
            max_y = std::max(max_y, src.yq);
        }

        // Movement rebatching: greedily grow AOD-compatible batches.
        occupied.reset(max_x + 1, max_y + 1, 0);
        index_of.reset(max_x + 1, max_y + 1, -1);
        for (const Move& m : moves) occupied.at(m.xf, m.yf) = 1;
        std::vector<int> remaining(n), deferred;
        for (int i = 0; i < n; i++) remaining[i] = i;
        std::vector<char> removed;
        while (!remaining.empty()) {
            deferred.clear();
            Batch batch;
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
            // Pickup check over the Cartesian product of activated tones
            // (compatible_transfer): a crossing site must not hold an atom that
            // was dropped from the batch.
            const int bn = static_cast<int>(batch.size());
            for (int i = 0; i < bn; i++) index_of.at(batch[i].xf, batch[i].yf) = i;
            removed.assign(bn, 0);
            bool conflict = false;
            for (int i = 0; i < bn; i++)
                for (int j = i + 1; j < bn; j++) {
                    const int x0 = batch[i].xf, y0 = batch[i].yf, x1 = batch[j].xf, y1 = batch[j].yf;
                    if (occupied.at(x0, y1)) {
                        const int c = index_of.at(x0, y1);
                        if (c >= 0 && removed[c]) conflict = true;
                    }
                    if (occupied.at(x1, y0)) {
                        const int c = index_of.at(x1, y0);
                        if (c >= 0 && removed[c]) conflict = true;
                    }
                }
            assert(!conflict);
            (void)conflict;
            for (int i = 0; i < bn; i++) index_of.at(batch[i].xf, batch[i].yf) = -1;
            batches.push_back(std::move(batch));
            remaining.swap(deferred);
        }
        if (!decompose) return batches;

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
        std::vector<char> involved(sites.size(), 0);

        Batches result;
        Batch relayed;
        for (Batch& batch : batches) {
            if (batch.empty()) continue;
            const int dx = batch[0].xq - batch[0].xf, dy = batch[0].yq - batch[0].yf;
            bool same = true;
            for (size_t i = 1; i < batch.size() && same; i++)
                same = (batch[i].xq - batch[i].xf == dx) && (batch[i].yq - batch[i].yf == dy);
            const bool use_relay = same && (std::abs(dx) > 1 || std::abs(dy) > 1) &&
                                   try_decompose(batch, dx, dy, involved, relayed) && relayed.size() > 1;
            for (const Move& m : batch) {
                site.at(m.xq, m.yq) = m.fid;
                if (site.at(m.xf, m.yf) >= 0) site.at(m.xf, m.yf) = -1;
            }
            if (use_relay)
                result.push_back(relayed);
            else
                result.push_back(std::move(batch));
        }
        return result;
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

inline double schedule_movement(const Batches& batches, bool is_return, double now,
                                std::vector<double>& aod_free, std::vector<AodInstruction>& out) {
    const int nb = static_cast<int>(batches.size());
    std::vector<double> longest(nb, 0.0);
    std::vector<int> order(nb);
    for (int i = 0; i < nb; i++) {
        for (const Move& m : batches[i]) longest[i] = std::max(longest[i], move_duration(m.xq, m.yq, m.xf, m.yf));
        order[i] = i;
    }
    if (!is_return)
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (longest[a] != longest[b]) return longest[a] > longest[b];
            return a > b;
        });

    // Return moves sharing a site must run one after the other.
    std::unordered_map<uint64_t, double> cell_done;
    auto key = [](int x, int y) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(x)) << 32) | static_cast<uint32_t>(y);
    };
    out.clear();
    out.reserve(nb);
    double end_time = 0.0;
    for (int idx : order) {
        double start = now;
        if (is_return)
            for (const Move& m : batches[idx]) {
                auto it = cell_done.find(key(m.xf, m.yf));
                if (it != cell_done.end()) start = std::max(start, it->second);
                it = cell_done.find(key(m.xq, m.yq));
                if (it != cell_done.end()) start = std::max(start, it->second);
            }
        const int aod = static_cast<int>(std::min_element(aod_free.begin(), aod_free.end()) - aod_free.begin());
        start = std::max(start, aod_free[aod]);
        aod_free[aod] = start + longest[idx];
        end_time = std::max(end_time, aod_free[aod]);
        out.push_back({idx, aod, start, longest[idx]});
        if (is_return)
            for (const Move& m : batches[idx]) {
                const double done = start + move_duration(m.xf, m.yf, m.xq, m.yq);
                double& c1 = cell_done[key(m.xf, m.yf)];
                c1 = std::max(c1, done);
                double& c2 = cell_done[key(m.xq, m.yq)];
                c2 = std::max(c2, done);
            }
    }
    return end_time;
}

// ---------------------------------------------------------------------------
// ReleaseFactory / factory-assignment update
// (release_useless_factories, reassign_factories in src/star/tmr/tmr_assignment.py)
// ---------------------------------------------------------------------------
inline void release_useless_factories(State& st) {
    std::vector<uint64_t> needed;
    needed.reserve(st.trackers.size() * 3);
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
}

inline void reassign_factories(State& st, double duration_threshold, Lsap& lsap) {
    std::vector<int> busy;
    for (const Factory& f : st.pool)
        if (f.state == WAIT_FOR_RUS) busy.push_back(f.id);
    const int nb = static_cast<int>(busy.size()), nt = static_cast<int>(st.trackers.size());

    std::unordered_map<uint64_t, std::vector<int>> by_angle;  // angle -> rows
    for (int i = 0; i < nb; i++) by_angle[angle_key(st.pool[busy[i]].angle)].push_back(i);

    std::vector<double> cost(static_cast<size_t>(nb) * nt, 0.0);
    for (int t = 0; t < nt; t++) {
        const Tracker& tr = st.trackers[t];
        auto it = by_angle.find(angle_key(tr.target));
        if (it == by_angle.end()) continue;
        for (int row : it->second) {
            const Factory& f = st.pool[busy[row]];
            const double duration = move_duration(f.x, f.y, tr.x, tr.y);
            if (duration < duration_threshold) cost[static_cast<size_t>(row) * nt + t] = duration;
        }
    }
    std::vector<int> a, b;
    lsap.solve(nb, nt, cost.data(), a, b);

    std::vector<char> used(nb, 0);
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

inline std::vector<std::pair<int, int>> assign_teleportation_critical(
    const std::vector<TRequest>& qubits, const std::vector<FactorySite>& factories,
    bool use_critical, double weight, Lsap& lsap) {
    std::vector<std::pair<int, int>> pairs;
    const int nq = static_cast<int>(qubits.size()), nf = static_cast<int>(factories.size());
    if (nq == 0 || nf == 0) return pairs;
    int max_lp = 1;
    if (use_critical) {
        max_lp = qubits[0].lp;
        for (const TRequest& q : qubits) max_lp = std::max(max_lp, q.lp);
    }
    std::vector<double> cost(static_cast<size_t>(nq) * nf);
    for (int i = 0; i < nq; i++) {
        const TRequest& q = qubits[i];
        const double crit = use_critical ? weight * (max_lp - q.lp) : 0.0;
        for (int j = 0; j < nf; j++) {
            const double dist = move_duration(q.x, q.y, factories[j].x, factories[j].y);
            cost[static_cast<size_t>(i) * nf + j] = use_critical ? dist + crit : dist;
        }
    }
    std::vector<int> a, b;
    lsap.solve(nq, nf, cost.data(), a, b);
    pairs.reserve(a.size());
    for (size_t k = 0; k < a.size(); k++) pairs.emplace_back(qubits[a[k]].qubit, factories[b[k]].id);
    return pairs;
}

// Check-stage patch redistribution (redistribute_stage1_successes in
// src/t_cultivation/util.py): factories with spare check-stage successes donate
// one to factories with none, minimising total movement. Updates `count` in
// place and returns (donor, receiver) factory ids.
struct CultFactory {
    int id, count, x, y;
};

inline std::vector<std::pair<int, int>> redistribute_stage1(std::vector<CultFactory>& fs, Lsap& lsap) {
    std::vector<int> donors, receivers;  // indices into fs
    for (size_t i = 0; i < fs.size(); i++) {
        for (int k = 1; k < fs[i].count; k++) donors.push_back(static_cast<int>(i));
        if (fs[i].count == 0) receivers.push_back(static_cast<int>(i));
    }
    std::vector<std::pair<int, int>> transfers;
    const int nr = static_cast<int>(receivers.size()), nd = static_cast<int>(donors.size());
    if (nr == 0 || nd == 0) return transfers;
    std::vector<double> cost(static_cast<size_t>(nr) * nd);
    for (int i = 0; i < nr; i++) {
        const CultFactory& r = fs[receivers[i]];
        for (int j = 0; j < nd; j++) {
            const CultFactory& d = fs[donors[j]];
            cost[static_cast<size_t>(i) * nd + j] = move_duration(r.x, r.y, d.x, d.y);
        }
    }
    std::vector<int> a, b;
    lsap.solve(nr, nd, cost.data(), a, b);
    transfers.reserve(a.size());
    for (size_t k = 0; k < a.size(); k++) {
        CultFactory& r = fs[receivers[a[k]]];
        CultFactory& d = fs[donors[b[k]]];
        r.count++;
        d.count--;
        transfers.emplace_back(d.id, r.id);
    }
    return transfers;
}

}  // namespace ftw
