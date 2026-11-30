// Section timers for the profiling build (make ftweave_profile).
//
// A kernel creates one lap timer and calls FTW_LAP(section) after each of its
// phases; the time since the previous lap is added to that section. A kernel
// that calls another instrumented routine (the assignment solver, the
// refinement) calls FTW_SKIP() afterwards, so that the time of the callee is
// counted once, in the sections of the callee. Without FTW_PROFILE the macros
// expand to nothing and the timing build is unchanged.
#pragma once

#ifdef FTW_PROFILE
#include <chrono>
#include <cstdint>

namespace ftw {
namespace prof {

#define FTW_SECTIONS(X)                                         \
    X(WHOLE, "whole kernel")                                    \
    X(SETUP, "input grouping / expansion")                      \
    X(COST, "cost matrix fill")                                 \
    X(LSAP_TRANSPOSE, "solver: transpose")                      \
    X(LSAP_INIT, "solver: reset buffers")                       \
    X(LSAP_START, "solver: greedy start")                       \
    X(LSAP_SEARCH, "solver: augmenting-path search")            \
    X(LSAP_UPDATE, "solver: dual update and augmentation")      \
    X(LSAP_OUT, "solver: write matching")                       \
    X(OUTPUT, "apply / write result")                           \
    X(REFINE_COPY, "refinement: copy matching and coordinates") \
    X(REFINE_SETUP, "refinement: index row pairs")              \
    X(REFINE_SWEEP, "refinement: sweeps over row pairs")        \
    X(REFINE_REPAIR, "refinement: left-to-right re-pairing")    \
    X(DEMAND, "demand estimate (success-rate lookups)")         \
    X(GLOBAL_ALLOC, "split factories among requests")           \
    X(LEVEL_ALLOC, "split each budget among levels")            \
    X(PARTITION, "partition moves by row pair")                 \
    X(RANK, "sort and rank moves of a row pair")                \
    X(CHAINS, "chain decomposition")                            \
    X(MERGE, "build and merge batches")                         \
    X(REBATCH, "greedy rebatching")                             \
    X(RELAY, "relay decomposition")                             \
    X(SCHED_PREP, "batch durations and order")                  \
    X(SCHED_ASSIGN, "assign batches to AODs")

enum Section {
#define X(id, label) id,
    FTW_SECTIONS(X)
#undef X
        N_SECTIONS
};
inline const char* section_name(int s) {
    static const char* names[] = {
#define X(id, label) label,
        FTW_SECTIONS(X)
#undef X
    };
    return names[s];
}

inline bool on = false;
inline double ns[N_SECTIONS];
inline long laps[N_SECTIONS];

// Nanoseconds from a monotonic counter. On AArch64 the virtual counter is read
// directly (a few nanoseconds per read; it ticks at CNTFRQ_EL0, 24 MHz on Apple
// silicon, so a single reading is coarse but the sum over many laps is not).
#if defined(__aarch64__)
inline double tick_ns() {
    static const double ns = 1e9 / static_cast<double>(__builtin_arm_rsr64("CNTFRQ_EL0"));
    return ns;
}
inline double now() { return static_cast<double>(__builtin_arm_rsr64("CNTVCT_EL0")) * tick_ns(); }
#else
inline double now() {
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#endif
struct Timer {
    double t = now();
    void lap(int section) {
        const double n = now();
        if (on) ns[section] += n - t, laps[section]++;
        t = n;
    }
    void skip() { t = now(); }
};

}  // namespace prof
}  // namespace ftw

#define FTW_PROF_TIMER ftw::prof::Timer ftw_prof_timer
#define FTW_LAP(section) ftw_prof_timer.lap(ftw::prof::section)
#define FTW_SKIP() ftw_prof_timer.skip()
#else
#define FTW_PROF_TIMER
#define FTW_LAP(section)
#define FTW_SKIP()
#endif
