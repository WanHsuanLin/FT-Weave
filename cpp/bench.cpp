// Replay recorded FT-Weave kernel calls through the C++ port.
//
//   ftweave_bench [--min-ghz F] [--cpu N] <trace>... > per_call.csv
//
// All timings are taken on one class of cores. macOS has no call that pins a
// thread to a core on Apple silicon, so the process asks for user-interactive
// quality of service, which the scheduler places on the super cores, and every
// timed block reads the number of the core it runs on before and after: a
// block that touched a core of the other class is discarded and repeated. On
// Linux the process is pinned to core N with --cpu. The clock rate of the core
// is measured before and after every trace and printed with the number of
// repeated blocks; with --min-ghz F the run stops if a measurement is below
// F GHz.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "kernels.hpp"

#if defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sched.h>
#endif

using namespace ftw;
using Clock = std::chrono::steady_clock;

// --------------------------------------------------------------------------
// Core selection and clock-rate check
// --------------------------------------------------------------------------
// Cores numbered from g_first_fast_cpu on form the fastest class (macOS numbers
// the slower class first); 0 where the process is pinned or the classes are
// unknown, so that every core counts as the intended one.
static std::size_t g_first_fast_cpu = 0;
static long g_blocks_timed = 0, g_blocks_repeated = 0;

[[maybe_unused]] static bool on_intended_core() {
#if defined(__APPLE__)
    std::size_t cpu = 0;
    pthread_cpu_number_np(&cpu);
    return cpu >= g_first_fast_cpu;
#else
    return true;
#endif
}

// Returns a description of what was requested.
static const char* select_core(int cpu) {
#if defined(__APPLE__)
    (void)cpu;
    int levels = 0, slower = 0;
    std::size_t len = sizeof(int);
    if (sysctlbyname("hw.nperflevels", &levels, &len, nullptr, 0) == 0 && levels == 2 &&
        sysctlbyname("hw.perflevel1.logicalcpu", &slower, &len, nullptr, 0) == 0)
        g_first_fast_cpu = static_cast<std::size_t>(slower);
    return pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) == 0
               ? "user-interactive quality of service (fastest core class)"
               : "default scheduling (could not raise the quality of service)";
#elif defined(__linux__)
    if (cpu < 0) return "default scheduling (no --cpu given)";
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0 ? "pinned with --cpu" : "default scheduling (pinning failed)";
#else
    (void)cpu;
    return "default scheduling";
#endif
}

// Clock rate of the core this thread runs on, in GHz: a chain of dependent
// register additions executes one addition per clock cycle. Best of three
// runs of about 15 ms each. Returns 0 on other instruction sets.
static double core_ghz() {
#if defined(__aarch64__)
    const std::uint64_t iterations = 4000000;
    double best = 0.0;
    for (int rep = 0; rep < 3; rep++) {
        std::uint64_t n = iterations, x = 0, y = 1;
        const auto t0 = Clock::now();
        __asm__ volatile(
            "1:\n"
            "add %[x], %[x], %[y]\n add %[x], %[x], %[y]\n add %[x], %[x], %[y]\n add %[x], %[x], %[y]\n"
            "add %[x], %[x], %[y]\n add %[x], %[x], %[y]\n add %[x], %[x], %[y]\n add %[x], %[x], %[y]\n"
            "add %[x], %[x], %[y]\n add %[x], %[x], %[y]\n add %[x], %[x], %[y]\n add %[x], %[x], %[y]\n"
            "add %[x], %[x], %[y]\n add %[x], %[x], %[y]\n add %[x], %[x], %[y]\n add %[x], %[x], %[y]\n"
            "subs %[n], %[n], #1\n"
            "b.ne 1b\n"
            : [x] "+r"(x), [n] "+r"(n)
            : [y] "r"(y)
            : "cc");
        const double ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
        best = std::max(best, 16.0 * iterations / ns);
    }
    return best;
#else
    return 0.0;
#endif
}

// Prints the clock rate; false if it is below the required minimum.
static bool check_core(const char* when, double min_ghz) {
    const double ghz = core_ghz();
    std::fprintf(stderr, "core clock %s: %.2f GHz; %ld timed blocks on one class of cores (numbers >= %zu), "
                         "%ld discarded and repeated\n", when, ghz, g_blocks_timed, g_first_fast_cpu,
                 g_blocks_repeated);
    if (min_ghz > 0.0 && ghz < min_ghz) {
        std::fprintf(stderr, "error: below --min-ghz %.2f; the process is not on the intended core\n", min_ghz);
        return false;
    }
    return true;
}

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
#ifdef FTW_PROFILE
// Profiling build: the first measure() of a recorded call (the kernel as the
// controller runs it) executes a fixed number of times with the section timers
// on; its elapsed time and the section times are added to the kernel's record.
static bool g_profile_armed = false;
static double g_profile_elapsed = 0.0;
static long g_profile_runs = 0;
template <class Prepare, class Run>
static Timing measure(Prepare prepare, Run run) {
    const bool armed = g_profile_armed;
    g_profile_armed = false;
    const int runs = armed ? 8 : 1;
    prepare(runs + 1);
    run(0);  // warm the buffers
    ftw::prof::on = armed;
    const auto t0 = Clock::now();
    for (int i = 1; i <= runs; i++) run(i);
    const double elapsed = std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
    ftw::prof::on = false;
    if (armed) g_profile_elapsed += elapsed, g_profile_runs += runs;
    return {elapsed / runs, elapsed / runs};
}
#else
template <class Prepare, class Run>
static Timing measure(Prepare prepare, Run run) {
    prepare(1);
    auto t0 = Clock::now();
    run(0);
    const double first = std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
    int inner = 1;
    if (first < 20000.0) inner = std::min(64, static_cast<int>(20000.0 / std::max(first, 50.0)) + 1);
    const int blocks = 7;  // every call is the median of seven timed blocks
    std::vector<double> samples;
    for (int b = 0; b < blocks; b++) {
        // Repeat the block until it ran on the intended class of cores.
        for (int attempt = 0;; attempt++) {
            prepare(inner);
            const bool before = on_intended_core();
            t0 = Clock::now();
            for (int i = 0; i < inner; i++) run(i);
            const double ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / inner;
            if (before && on_intended_core()) {
                samples.push_back(ns);
                g_blocks_timed++;
                break;
            }
            g_blocks_repeated++;
            // The scheduler has moved the thread to the other class: wait for
            // it to come back (at most about 20 s) instead of timing there.
            for (int wait = 0; !on_intended_core(); wait++) {
                if (wait == 100000) {
                    std::fprintf(stderr, "error: the process does not return to the intended class of cores\n");
                    std::exit(3);
                }
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            (void)attempt;
        }
    }
    std::sort(samples.begin(), samples.end());
    return {samples[samples.size() / 2], samples.front()};
}
#endif

int main(int argc, char** argv) {
    const char* program = argv[0];
    double min_ghz = 0.0;
    int cpu = -1;
    while (argc >= 3 && (!std::strcmp(argv[1], "--min-ghz") || !std::strcmp(argv[1], "--cpu"))) {
        if (!std::strcmp(argv[1], "--min-ghz")) min_ghz = std::atof(argv[2]);
        else cpu = std::atoi(argv[2]);
        argv += 2, argc -= 2;
    }
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s [--min-ghz F] [--cpu N] <trace>... > per_call.csv\n", program);
        return 1;
    }
    std::fprintf(stderr, "core selection: %s\n", select_core(cpu));
    // Let the core reach its full clock rate before anything is measured.
    for (double last = 0.0, now = core_ghz(); std::fabs(now - last) > 0.01 * now; last = now, now = core_ghz()) {}
    if (!check_core("at start", min_ghz)) return 2;
#ifdef FTW_PROFILE
    struct Record {
        double section[ftw::prof::N_SECTIONS] = {};
        long laps[ftw::prof::N_SECTIONS] = {};
        double elapsed = 0.0;
        long runs = 0, calls = 0;
    };
    std::map<std::tuple<int, std::string, std::string>, Record> profile;
    // Cost of one lap of the section timer, subtracted below.
    double lap_ns = 0.0;
    {
        ftw::prof::Timer timer;
        ftw::prof::on = true;
        const auto t0 = Clock::now();
        for (int i = 0; i < 2000000; i++) timer.lap(ftw::prof::WHOLE);
        lap_ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / 2000000;
        ftw::prof::on = false;
        std::fprintf(stderr, "section timer: %.1f ns per lap\n", lap_ns);
    }
#else
    std::printf("n_qubits,policy,n_aods,seed,run,decision,decision_kind,kernel,size_a,size_b,"
                "cpp_ns,cpp_min_ns,py_ns,match\n");
#endif
    Lsap lsap;
    AngleCollector collector;
    ForwardRouter forward;
    // FTWEAVE_CHAINS=flow replays traces recorded with --chain-decomposition flow.
    forward.patience = !(std::getenv("FTWEAVE_CHAINS") && std::string(std::getenv("FTWEAVE_CHAINS")) == "flow");
    ReturnRouter router;
    Refiner refiner;
    // Workspaces: one per kernel, kept for the whole run like in a controller.
    PrepScratch prep_ws;
    TeleportScratch teleport_ws;
    RematScratch remat_ws;
    ScheduleScratch schedule_ws;
    UpdateScratch update_ws;
    RedistributeScratch redistribute_ws;
    // Kernels that solve an assignment problem are timed with the fast variant
    // of the solver (lsap_fast), which returns a matching of the same cost that
    // may differ from the prototype's among equal-cost optima. Each such call is
    // checked twice, untimed: with the reference solver (lsap) the output must
    // equal the prototype's, and the two solvers must reach the same cost.
    Lsap lsap_fast;
    lsap_fast.fast = true;
    ReturnRouter router_fast;
    router_fast.lsap.fast = true;
    long n_fast = 0, n_fast_mismatch = 0;
    auto same_cost = [&](Lsap& exact, Lsap& quick) {
        n_fast++;
        const double tol = 1e-9 * std::max(1.0, std::fabs(exact.objective));
        const bool same = std::fabs(exact.objective - quick.objective) <= tol;
        if (!same) n_fast_mismatch++;
        exact.track = quick.track = false;
        return same;
    };
    auto track = [](Lsap& exact, Lsap& quick) {
        exact.track = quick.track = true;
        exact.objective = quick.objective = 0.0;
    };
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
            // Optional extra row: the time of a part of this kernel, reported
            // for the breakdown only (decision kind "info", never summed).
            Timing info{0, 0};
            const char* info_name = nullptr;
#ifdef FTW_PROFILE
            g_profile_armed = true;
            g_profile_elapsed = 0.0, g_profile_runs = 0;
            for (int k = 0; k < ftw::prof::N_SECTIONS; k++) ftw::prof::ns[k] = 0.0, ftw::prof::laps[k] = 0;
#endif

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
                struct WantAllocation {
                    int qubit;
                    std::vector<LevelCount> levels;
                };
                std::vector<WantAllocation> want(r.integer());
                for (WantAllocation& a : want) {
                    a.qubit = r.integer();
                    a.levels.resize(r.integer());
                    for (LevelCount& lc : a.levels) {
                        lc.level = r.integer();
                        lc.count = r.integer();
                    }
                }
                t = measure([](int) {}, [&](int) { collect_angles(reqs, n_avail, d, lookahead, lo, hi, collector); });
                match = collector.size() == want.size();
                for (size_t i = 0; match && i < want.size(); i++) {
                    const int b = collector.begin[i], e = collector.begin[i + 1];
                    match = collector.qubit[i] == want[i].qubit &&
                            static_cast<size_t>(e - b) == want[i].levels.size();
                    for (size_t k = 0; match && k < want[i].levels.size(); k++)
                        match = collector.levels[b + k].level == want[i].levels[k].level &&
                                collector.levels[b + k].count == want[i].levels[k].count;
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
                std::vector<PrepAssignment> got, tmp;
                t = measure([](int) {}, [&](int) { assign_angles(fs, ds, d, lsap_fast, prep_ws, tmp); });
                track(lsap, lsap_fast);
                assign_angles(fs, ds, d, lsap_fast, prep_ws, tmp);
                assign_angles(fs, ds, d, lsap, prep_ws, got);
                match = same_cost(lsap, lsap_fast) && got.size() == want.size();
                for (size_t i = 0; match && i < got.size(); i++)
                    match = got[i].fid == want[i].fid && got[i].qubit == want[i].qubit &&
                            got[i].angle == want[i].angle;
                size_a = nf;
                size_b = nf;
            } else if (kernel == "teleport_assignment") {
                const int method = r.integer();  // 0 distance, 1 quadratic, 2 refined, 3 pairwise
                State st;
                read_pool(r, st);
                read_trackers(r, st);
                r.expect("OUT");
                std::vector<std::pair<int, int>> want(r.integer());
                for (auto& p : want) {
                    p.first = r.integer();
                    p.second = r.integer();
                }
                std::vector<std::pair<int, int>> got, tmp;
                t = measure([](int) {}, [&](int) {
                    assign_teleportation(st, lsap_fast, teleport_ws, tmp, method, &refiner);
                });
                assign_teleportation(st, lsap, teleport_ws, got, method, &refiner);
                track(lsap, lsap_fast);
                assign_teleportation(st, lsap, teleport_ws, tmp, MATCH_QUADRATIC);
                assign_teleportation(st, lsap_fast, teleport_ws, tmp, MATCH_QUADRATIC);
                match = same_cost(lsap, lsap_fast) && got == want;
                if (method >= MATCH_REFINED) {  // share of the matching alone (not a decision step)
                    info = measure([](int) {}, [&](int) {
                        assign_teleportation(st, lsap_fast, teleport_ws, tmp, MATCH_QUADRATIC);
                    });
                    info_name = "teleport_matching";
                }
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
                t = measure([](int) {}, [&](int) { forward.run(pairs); });
                match = forward.n_batches == want.size() &&
                        std::equal(want.begin(), want.end(), forward.batches.begin());
                size_a = pairs.size();
                size_b = forward.n_batches;
            } else if (kernel == "rematerialization") {
                RematParams p;
                p.n_aods = r.integer();
                p.n_pairs = r.integer();
                p.n_tmr_next_run = r.integer();
                p.total_qubits = r.integer();
                p.partial = r.integer();
                p.cnot_time = r.real();
                p.tmr_time = r.real();
                p.delay_weight = r.real();
                p.last_declined = r.integer();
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
                t = measure([](int) {}, [&](int) { rematerialize(in, p, idle, remat_ws, got); });
                match = got.size() == want.size();
                for (size_t i = 0; match && i < got.size(); i++) match = in[got[i]] == want[i];
                size_a = in.size();
                size_b = p.n_pairs;
            } else if (kernel == "return_routing") {
                const bool decompose = r.integer();
                const bool reassign = r.integer();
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
                t = measure([&](int k) { work.assign(k, sites); },
                            [&](int i) { router_fast.run(in, work[i], decompose, reassign); });
                track(router.lsap, router_fast.lsap);
                work.assign(2, sites);
                router_fast.run(in, work[1], decompose, reassign);
                router.run(in, work[0], decompose, reassign);
                match = router.n_out == want.size() &&
                        std::equal(want.begin(), want.end(), router.out.begin());
                if (reassign)
                    match = same_cost(router.lsap, router_fast.lsap) && match;
                else
                    router.lsap.track = router_fast.lsap.track = false;
                for (const Batch& b : in) size_a += b.size();
                size_b = router.n_out;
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
                    got_end = schedule_movement(in, in.size(), is_return, now, work[i], schedule_ws, instr);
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
                        reassign_factories(work[i], threshold, lsap_fast, update_ws);
                    else
                        release_useless_factories(work[i], update_ws);
                    last = i;
                });
                if (is_reassign) {
                    track(lsap, lsap_fast);
                    work.assign(2, st);
                    reassign_factories(work[1], threshold, lsap_fast, update_ws);
                    reassign_factories(work[0], threshold, lsap, update_ws);
                    match = same_cost(lsap, lsap_fast) && same_pool_state(work[0], want);
                } else {
                    match = same_pool_state(work[last], want);
                }
                for (const Factory& f : st.pool) size_a += f.state == WAIT_FOR_RUS;
                size_b = st.trackers.size();
            } else if (kernel == "cult_teleport_assignment") {
                const int method = r.integer();  // 0 distance, 1 quadratic, 2 refined, 3 pairwise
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
                std::vector<std::pair<int, int>> got, tmp;
                t = measure([](int) {}, [&](int) {
                    assign_teleportation_critical(qs, fs, use_critical, weight, lsap_fast, teleport_ws, tmp,
                                                  method, &refiner);
                });
                assign_teleportation_critical(qs, fs, use_critical, weight, lsap, teleport_ws, got, method,
                                              &refiner);
                track(lsap, lsap_fast);
                assign_teleportation_critical(qs, fs, use_critical, weight, lsap, teleport_ws, tmp,
                                              MATCH_QUADRATIC);
                assign_teleportation_critical(qs, fs, use_critical, weight, lsap_fast, teleport_ws, tmp,
                                              MATCH_QUADRATIC);
                match = same_cost(lsap, lsap_fast) && got == want;
                if (method >= MATCH_REFINED) {
                    info = measure([](int) {}, [&](int) {
                        assign_teleportation_critical(qs, fs, use_critical, weight, lsap_fast, teleport_ws, tmp,
                                                      MATCH_QUADRATIC);
                    });
                    info_name = "cult_teleport_matching";
                }
                size_a = nq;
                size_b = nf;
            } else if (kernel == "return_selection") {
                // "keep" return move: cost of one candidate set of return batches.
                const int n_aods_in = r.integer();
                const Batches in = read_batches(r);
                r.expect("OUT");
                MoveCost want;
                want.makespan = r.real();
                want.sum = r.real();
                want.n_batches = r.integer();
                MoveCost got;
                std::vector<double> dur, loads;
                t = measure([](int) {}, [&](int) { got = forward_move_cost(in, n_aods_in, dur, loads); });
                match = got == want;
                size_a = in.size();
                size_b = n_aods_in;
                kind = "return";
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
                std::vector<std::pair<int, int>> got, tmp;
                t = measure([&](int k) { work.assign(k, fs); },
                            [&](int i) { redistribute_stage1(work[i], lsap_fast, redistribute_ws, tmp); });
                track(lsap, lsap_fast);
                work.assign(2, fs);
                redistribute_stage1(work[1], lsap_fast, redistribute_ws, tmp);
                redistribute_stage1(work[0], lsap, redistribute_ws, got);
                match = same_cost(lsap, lsap_fast) && got == want;
                for (const CultFactory& f : fs) {
                    size_a += f.count == 0;
                    size_b += std::max(0, f.count - 1);
                }
            } else if (kernel == "cult_rematerialization") {
                const int n_aods_in = r.integer();
                const int n_pairs = r.integer();
                const int n_waiting = r.integer();
                const int demand = r.integer();
                const double cnot_time = r.real();
                const double round_time = r.real();
                const double delay_weight = r.real();
                const int last_held = r.integer();
                const Batches in = read_batches(r);
                r.expect("S");
                std::vector<int> states(r.integer());
                for (int& s : states) s = r.integer();
                r.expect("OUT");
                const bool want = r.integer();
                bool got = false;
                std::vector<double> aod;
                t = measure([](int) {}, [&](int) {
                    got = hold_ready_states(in, n_aods_in, n_pairs, n_waiting, states, demand,
                                            cnot_time, round_time, delay_weight, last_held, aod);
                });
                match = got == want;
                size_a = in.size();
                size_b = n_pairs;
            } else {
                std::fprintf(stderr, "unknown kernel %s\n", kernel.c_str());
                return 2;
            }

            r.expect("END");
            const long py_ns = r.integer();
            n_calls++;
            n_mismatch += !match;
#ifdef FTW_PROFILE
            {
                Record& rec = profile[{n_qubits, policy, kernel_out}];
                rec.calls++;
                rec.elapsed += g_profile_elapsed;
                rec.runs += g_profile_runs;
                for (int k = 0; k < ftw::prof::N_SECTIONS; k++)
                    rec.section[k] += ftw::prof::ns[k], rec.laps[k] += ftw::prof::laps[k];
            }
            (void)py_ns, (void)decision, (void)seed, (void)n_aods, (void)size_a, (void)size_b;
            (void)info, (void)info_name, (void)t;
            continue;
#endif
            std::printf("%d,%s,%d,%d,%d,%ld,%s,%s,%ld,%ld,%.0f,%.0f,%ld,%d\n", n_qubits, policy.c_str(),
                        n_aods, seed, run_id, decision, kind.c_str(), kernel_out.c_str(), size_a, size_b,
                        t.median_ns, t.min_ns, py_ns, match ? 1 : 0);
            if (info_name)
                std::printf("%d,%s,%d,%d,%d,%ld,info,%s,%ld,%ld,%.0f,%.0f,0,1\n", n_qubits, policy.c_str(),
                            n_aods, seed, run_id, decision, info_name, size_a, size_b, info.median_ns,
                            info.min_ns);
        }
        std::fprintf(stderr, "%s: %ld calls so far, %ld mismatches (output with the reference solver, or cost "
                             "with the fast solver; %ld matchings compared, %ld of a different cost)\n",
                     argv[arg], n_calls, n_mismatch, n_fast, n_fast_mismatch);
        if (!check_core("after this trace", min_ghz)) return 2;
    }
#ifdef FTW_PROFILE
    // One row per (size, policy, kernel, section): mean time per call with the
    // cost of the section timer removed, and the share of the kernel.
    std::printf("n_qubits,policy,kernel,section,calls,section_ns_per_call,share_pct,kernel_ns_per_call\n");
    for (const auto& [key, rec] : profile) {
        if (rec.runs == 0) continue;
        double total_laps = 0;
        for (int k = 0; k < ftw::prof::N_SECTIONS; k++) total_laps += rec.laps[k];
        const double kernel_ns = std::max(0.0, rec.elapsed - total_laps * lap_ns) / rec.runs;
        double attributed = 0.0;
        for (int k = 0; k < ftw::prof::N_SECTIONS; k++) {
            if (rec.laps[k] == 0) continue;
            const double section_ns = std::max(0.0, rec.section[k] - rec.laps[k] * lap_ns) / rec.runs;
            attributed += section_ns;
            std::printf("%d,%s,%s,%s,%ld,%.1f,%.1f,%.1f\n", std::get<0>(key), std::get<1>(key).c_str(),
                        std::get<2>(key).c_str(), ftw::prof::section_name(k), rec.calls, section_ns,
                        kernel_ns > 0 ? 100.0 * section_ns / kernel_ns : 0.0, kernel_ns);
        }
        const double rest = std::max(0.0, kernel_ns - attributed);
        std::printf("%d,%s,%s,%s,%ld,%.1f,%.1f,%.1f\n", std::get<0>(key), std::get<1>(key).c_str(),
                    std::get<2>(key).c_str(), "not attributed", rec.calls, rest,
                    kernel_ns > 0 ? 100.0 * rest / kernel_ns : 0.0, kernel_ns);
    }
#endif
    return 0;
}
