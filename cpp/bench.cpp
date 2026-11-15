// Replay recorded FT-Weave kernel calls through the C++ port.
//
//   ftweave_bench <trace>... > per_call.csv
//
// For every recorded call the kernel input is rebuilt in memory, the C++ kernel
// is run and timed (input parsing and state copies are outside the timed
// region), and its output is compared with the output the Python prototype
// produced on the same input. One CSV row is written per call.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "kernels.hpp"

using namespace ftw;
using Clock = std::chrono::steady_clock;

// --------------------------------------------------------------------------
// Token reader
// --------------------------------------------------------------------------
struct Reader {
    std::vector<char> buf;
    char* p = nullptr;
    char* end = nullptr;

    bool open(const char* path) {
        FILE* f = std::fopen(path, "rb");
        if (!f) return false;
        std::fseek(f, 0, SEEK_END);
        const long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        buf.resize(n + 1);
        const size_t got = std::fread(buf.data(), 1, n, f);
        std::fclose(f);
        buf[got] = 0;
        p = buf.data();
        end = p + got;
        return true;
    }
    void skip() {
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
    }
    bool eof() {
        skip();
        return p >= end;
    }
    std::string word() {
        skip();
        char* s = p;
        while (p < end && !(*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
        return std::string(s, p);
    }
    long integer() {
        skip();
        return std::strtol(p, &p, 10);
    }
    double real() {
        skip();
        return std::strtod(p, &p);
    }
    void expect(const char* tag) {
        const std::string w = word();
        if (w != tag) {
            std::fprintf(stderr, "trace format error: expected %s, got %s\n", tag, w.c_str());
            std::exit(2);
        }
    }
};

static void read_pool(Reader& r, State& st) {
    r.expect("F");
    const int n = r.integer();
    st.pool.resize(n);
    for (Factory& f : st.pool) {
        f.id = r.integer();
        f.state = r.integer();
        f.tmr = r.integer();
        f.has_angle = r.integer();
        f.angle = r.real();
        f.qubit = r.integer();
        f.x = r.integer();
        f.y = r.integer();
    }
}

static void read_trackers(Reader& r, State& st) {
    r.expect("T");
    const int n = r.integer();
    st.trackers.resize(n);
    int max_q = -1;
    for (Tracker& t : st.trackers) {
        t.qubit = r.integer();
        t.waiting = r.integer();
        t.target = r.real();
        t.x = r.integer();
        t.y = r.integer();
        const int nf = r.integer();
        t.factories.resize(nf);
        for (auto& f : t.factories) {
            f.first = r.integer();
            f.second = r.real();
        }
        max_q = std::max(max_q, t.qubit);
    }
    st.tracker_of.assign(max_q + 1, -1);
    for (int i = 0; i < n; i++) st.tracker_of[st.trackers[i].qubit] = i;
}

static Batches read_batches(Reader& r) {
    r.expect("B");
    Batches bs(r.integer());
    for (Batch& b : bs) {
        b.resize(r.integer());
        for (Move& m : b) {
            m.q = r.integer();
            m.xq = r.integer();
            m.yq = r.integer();
            m.fid = r.integer();
            m.xf = r.integer();
            m.yf = r.integer();
        }
    }
    return bs;
}

static std::vector<std::pair<int, int>> read_pool_state(Reader& r) {
    r.expect("S");
    std::vector<std::pair<int, int>> s(r.integer());
    for (auto& e : s) {
        e.first = r.integer();
        e.second = r.integer();
    }
    return s;
}

static bool same_pool_state(const State& st, const std::vector<std::pair<int, int>>& want) {
    if (st.pool.size() != want.size()) return false;
    for (size_t i = 0; i < want.size(); i++)
        if (st.pool[i].state != want[i].first || st.pool[i].qubit != want[i].second) return false;
    return true;
}

// --------------------------------------------------------------------------
// Timing
// --------------------------------------------------------------------------
struct Timing {
    double median_ns, min_ns;
};

// `prepare(k)` builds k fresh inputs (untimed); `run(i)` executes the kernel on
// input i. The repeat count adapts so that each timed block lasts >= ~20 us,
// which keeps timer granularity (42 ns on Apple silicon) below 1%.
template <class Prepare, class Run>
static Timing measure(Prepare prepare, Run run) {
    prepare(1);
    auto t0 = Clock::now();
    run(0);
    const double first = std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
    int inner = 1;
    if (first < 20000.0) inner = std::min(64, static_cast<int>(20000.0 / std::max(first, 50.0)) + 1);
    const int blocks = first < 1e6 ? 7 : 3;
    std::vector<double> samples;
    for (int b = 0; b < blocks; b++) {
        prepare(inner);
        t0 = Clock::now();
        for (int i = 0; i < inner; i++) run(i);
        samples.push_back(std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / inner);
    }
    std::sort(samples.begin(), samples.end());
    return {samples[samples.size() / 2], samples.front()};
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <trace>... > per_call.csv\n", argv[0]);
        return 1;
    }
    std::printf("n_qubits,policy,n_aods,seed,run,decision,decision_kind,kernel,size_a,size_b,"
                "cpp_ns,cpp_min_ns,py_ns,match\n");
    Lsap lsap;
    ChainDecomposer chain;
    ReturnRouter router;
    long n_calls = 0, n_mismatch = 0;
    int run_id = -1;

    for (int arg = 1; arg < argc; arg++) {
        Reader r;
        if (!r.open(argv[arg])) {
            std::fprintf(stderr, "cannot open %s\n", argv[arg]);
            return 1;
        }
        int n_qubits = 0, n_aods = 0, seed = 0;
        std::string policy;
        while (!r.eof()) {
            const std::string tag = r.word();
            if (tag == "RUN") {
                n_qubits = r.integer();
                r.integer();
                r.integer();
                policy = r.word();
                n_aods = r.integer();
                seed = r.integer();
                r.integer();
                run_id++;
                continue;
            }
            if (tag != "CALL") {
                std::fprintf(stderr, "trace format error near '%s'\n", tag.c_str());
                return 2;
            }
            const std::string kernel = r.word();
            const long decision = r.integer();
            std::string kind = r.word();
            std::string kernel_out = kernel;  // name written to the CSV
            long size_a = 0, size_b = 0;
            Timing t{0, 0};
            bool match = false;

            if (kernel == "angle_collection") {
                const int n_avail = r.integer(), d = r.integer();
                const bool lookahead = r.integer();
                const int lo = r.integer(), hi = r.integer(), nq = r.integer();
                std::vector<Request> reqs(nq);
                for (Request& q : reqs) {
                    q.qubit = r.integer();
                    q.waiting = r.integer();
                    q.target = r.real();
                }
                r.expect("OUT");
                std::vector<AngleAllocation> want(r.integer());
                for (AngleAllocation& a : want) {
                    a.qubit = r.integer();
                    a.levels.resize(r.integer());
                    for (LevelCount& lc : a.levels) {
                        lc.level = r.integer();
                        lc.count = r.integer();
                    }
                }
                std::vector<AngleAllocation> got;
                t = measure([](int) {}, [&](int) { got = collect_angles(reqs, n_avail, d, lookahead, lo, hi); });
                match = got.size() == want.size();
                for (size_t i = 0; match && i < got.size(); i++) {
                    match = got[i].qubit == want[i].qubit && got[i].levels.size() == want[i].levels.size();
                    for (size_t k = 0; match && k < got[i].levels.size(); k++)
                        match = got[i].levels[k].level == want[i].levels[k].level &&
                                got[i].levels[k].count == want[i].levels[k].count;
                }
                size_a = nq;
                size_b = n_avail;
            } else if (kernel == "angle_assignment") {
                const int d = r.integer(), nf = r.integer(), nd = r.integer();
                std::vector<FactorySite> fs(nf);
                for (FactorySite& f : fs) {
                    f.id = r.integer();
                    f.x = r.integer();
                    f.y = r.integer();
                }
                std::vector<Demand> ds(nd);
                for (Demand& dm : ds) {
                    dm.qubit = r.integer();
                    dm.target = r.real();
                    dm.x = r.integer();
                    dm.y = r.integer();
                    dm.levels.resize(r.integer());
                    for (LevelCount& lc : dm.levels) {
                        lc.level = r.integer();
                        lc.count = r.integer();
                    }
                }
                r.expect("OUT");
                const int nout = r.integer();
                std::vector<PrepAssignment> want(nout);
                for (PrepAssignment& a : want) {
                    a.fid = r.integer();
                    a.qubit = r.integer();
                    a.angle = r.real();
                }
                std::vector<PrepAssignment> got;
                t = measure([](int) {}, [&](int) { got = assign_angles(fs, ds, d, lsap); });
                match = got.size() == want.size();
                for (size_t i = 0; match && i < got.size(); i++)
                    match = got[i].fid == want[i].fid && got[i].qubit == want[i].qubit &&
                            got[i].angle == want[i].angle;
                size_a = nf;
                size_b = nf;
            } else if (kernel == "teleport_assignment") {
                State st;
                read_pool(r, st);
                read_trackers(r, st);
                r.expect("OUT");
                std::vector<std::pair<int, int>> want(r.integer());
                for (auto& p : want) {
                    p.first = r.integer();
                    p.second = r.integer();
                }
                std::vector<std::pair<int, int>> got;
                t = measure([](int) {}, [&](int) { got = assign_teleportation(st, lsap); });
                match = got == want;
                for (const Tracker& tr : st.trackers) size_a += !tr.waiting;
                for (const Factory& f : st.pool) size_b += (f.tmr == 1 && f.state == WAIT_FOR_RUS);
            } else if (kernel == "forward_routing") {
                std::vector<Move> pairs(r.integer());
                for (Move& m : pairs) {
                    m.q = r.integer();
                    m.xq = r.integer();
                    m.yq = r.integer();
                    m.fid = r.integer();
                    m.xf = r.integer();
                    m.yf = r.integer();
                }
                r.expect("OUT");
                const Batches want = read_batches(r);
                Batches got;
                t = measure([](int) {}, [&](int) { got = forward_routing(pairs, chain); });
                match = got == want;
                size_a = pairs.size();
                size_b = got.size();
            } else if (kernel == "rematerialization") {
                RematParams p;
                p.n_aods = r.integer();
                p.n_pairs = r.integer();
                p.n_tmr_next_run = r.integer();
                p.total_qubits = r.integer();
                p.partial = r.integer();
                p.cnot_time = r.real();
                p.tmr_time = r.real();
                const Batches in = read_batches(r);
                r.expect("I");
                std::vector<std::pair<int, int>> idle(r.integer());
                for (auto& s : idle) {
                    s.first = r.integer();
                    s.second = r.integer();
                }
                r.expect("OUT");
                const Batches want = read_batches(r);
                std::vector<int> got;
                t = measure([](int) {}, [&](int) { got = rematerialize(in, p, idle); });
                match = got.size() == want.size();
                for (size_t i = 0; match && i < got.size(); i++) match = in[got[i]] == want[i];
                size_a = in.size();
                size_b = p.n_pairs;
            } else if (kernel == "return_routing") {
                const bool decompose = r.integer();
                const Batches in = read_batches(r);
                r.expect("L");
                std::vector<std::pair<int, int>> sites(r.integer());
                for (size_t i = 0; i < sites.size(); i++) {
                    const int id = r.integer();
                    sites[id].first = r.integer();
                    sites[id].second = r.integer();
                }
                r.expect("OUT");
                const Batches want = read_batches(r);
                std::vector<std::vector<std::pair<int, int>>> work;
                Batches got;
                t = measure([&](int k) { work.assign(k, sites); },
                            [&](int i) { got = router.run(in, work[i], decompose); });
                match = got == want;
                for (const Batch& b : in) size_a += b.size();
                size_b = got.size();
                kind = "return";
            } else if (kernel == "movement_scheduling") {
                const bool is_return = r.integer();
                const double now = r.real();
                std::vector<double> aod(r.integer());
                for (double& a : aod) a = r.real();
                const Batches in = read_batches(r);
                r.expect("OUT");
                const double want_end = r.real();
                std::vector<double> want_aod(aod.size());
                for (double& a : want_aod) a = r.real();
                std::vector<std::vector<double>> work;
                std::vector<AodInstruction> instr;
                double got_end = 0;
                int last = 0;
                t = measure([&](int k) { work.assign(k, aod); }, [&](int i) {
                    got_end = schedule_movement(in, is_return, now, work[i], instr);
                    last = i;
                });
                match = got_end == want_end && work[last] == want_aod;
                size_a = in.size();
                size_b = aod.size();
                // Return planning is reported as its own decision: it is only
                // needed once the teleportation gate has finished.
                if (is_return) {
                    kind = "return";
                    kernel_out = "return_scheduling";
                }
            } else if (kernel == "release" || kernel == "reassign") {
                const bool is_reassign = kernel == "reassign";
                const double threshold = is_reassign ? r.real() : 0.0;
                State st;
                read_pool(r, st);
                read_trackers(r, st);
                r.expect("OUT");
                const auto want = read_pool_state(r);
                std::vector<State> work;
                int last = 0;
                t = measure([&](int k) { work.assign(k, st); }, [&](int i) {
                    if (is_reassign)
                        reassign_factories(work[i], threshold, lsap);
                    else
                        release_useless_factories(work[i]);
                    last = i;
                });
                match = same_pool_state(work[last], want);
                for (const Factory& f : st.pool) size_a += f.state == WAIT_FOR_RUS;
                size_b = st.trackers.size();
            } else if (kernel == "cult_teleport_assignment") {
                const int nq = r.integer(), nf = r.integer();
                const bool use_critical = r.integer();
                const double weight = r.real();
                std::vector<TRequest> qs(nq);
                for (TRequest& q : qs) {
                    q.qubit = r.integer();
                    q.x = r.integer();
                    q.y = r.integer();
                    q.lp = r.integer();
                }
                std::vector<FactorySite> fs(nf);
                for (FactorySite& f : fs) {
                    f.id = r.integer();
                    f.x = r.integer();
                    f.y = r.integer();
                }
                r.expect("OUT");
                std::vector<std::pair<int, int>> want(r.integer());
                for (auto& p : want) {
                    p.first = r.integer();
                    p.second = r.integer();
                }
                std::vector<std::pair<int, int>> got;
                t = measure([](int) {}, [&](int) {
                    got = assign_teleportation_critical(qs, fs, use_critical, weight, lsap);
                });
                match = got == want;
                size_a = nq;
                size_b = nf;
            } else if (kernel == "cult_redistribution") {
                std::vector<CultFactory> fs(r.integer());
                for (CultFactory& f : fs) {
                    f.id = r.integer();
                    f.count = r.integer();
                    f.x = r.integer();
                    f.y = r.integer();
                }
                r.expect("OUT");
                std::vector<std::pair<int, int>> want(r.integer());
                for (auto& p : want) {
                    p.first = r.integer();
                    p.second = r.integer();
                }
                std::vector<std::vector<CultFactory>> work;
                std::vector<std::pair<int, int>> got;
                t = measure([&](int k) { work.assign(k, fs); },
                            [&](int i) { got = redistribute_stage1(work[i], lsap); });
                match = got == want;
                for (const CultFactory& f : fs) {
                    size_a += f.count == 0;
                    size_b += std::max(0, f.count - 1);
                }
            } else {
                std::fprintf(stderr, "unknown kernel %s\n", kernel.c_str());
                return 2;
            }

            r.expect("END");
            const long py_ns = r.integer();
            n_calls++;
            n_mismatch += !match;
            std::printf("%d,%s,%d,%d,%d,%ld,%s,%s,%ld,%ld,%.0f,%.0f,%ld,%d\n", n_qubits, policy.c_str(),
                        n_aods, seed, run_id, decision, kind.c_str(), kernel_out.c_str(), size_a, size_b,
                        t.median_ns, t.min_ns, py_ns, match ? 1 : 0);
        }
        std::fprintf(stderr, "%s: %ld calls so far, %ld output mismatches\n", argv[arg], n_calls, n_mismatch);
    }
    return 0;
}
