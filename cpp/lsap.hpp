// Rectangular linear sum assignment (minimum-cost maximum-cardinality matching).
//
// Shortest-augmenting-path algorithm of Crouse, "On implementing 2D rectangular
// assignment algorithms" (IEEE TAES 2016), i.e. the modified Jonker-Volgenant
// algorithm that scipy.optimize.linear_sum_assignment implements. The control
// flow and tie-breaking follow SciPy's rectangular_lsap.cpp so that, on the same
// cost matrix, this routine returns the same assignment as the Python prototype.
//
// With `fast` set, the same algorithm starts from a non-empty matching instead
// of an empty one (the initialisation of Jonker and Volgenant, restricted to
// the steps that are valid for a rectangular problem): every row is priced at
// its cheapest column and takes it if it is free. Only the rows left unmatched
// are augmented. (Augmenting row reduction on top of this halves the number of
// such rows on the recorded inputs but does not shorten the solve: the rows
// that remain are the ones that need a nearly complete search.) The result is
// a minimum-cost matching of the same cost, but among equal-cost optima it need
// not be the one SciPy returns.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "prof.hpp"

namespace ftw {

struct Lsap {
    // Scratch buffers are kept between calls so a long-running controller does
    // not allocate on the hot path once warmed up.
    std::vector<double> u, v, shortest, temp;
    std::vector<int> path, col4row, row4col, remaining, order;
    std::vector<char> SR, SC;
    bool fast = false;
    // With `track` set, `objective` accumulates the cost of every matching.
    bool track = false;
    double objective = 0.0;
    // rows solved / rows that needed an augmenting path / rows scanned by the searches
    long n_rows = 0, n_augmented = 0, n_scanned = 0;

    // cost is row-major nr x nc. On return (a[k], b[k]) are the matched
    // (row, column) pairs, sorted by row, with min(nr, nc) entries.
    // The solver works on the orientation with fewer rows. When nc < nr a
    // caller can fill the matrix in that orientation itself (`flipped`: entry
    // (i, j) at cost[j * nr + i]) and so avoid the copy made here otherwise.
    void solve(int nr, int nc, const double* cost, std::vector<int>& a, std::vector<int>& b,
               bool flipped = false) {
        a.clear();
        b.clear();
        if (nr == 0 || nc == 0) return;
        FTW_PROF_TIMER;

        const bool transpose = nc < nr;
        if (transpose && flipped) {
            std::swap(nr, nc);
        } else if (transpose) {
            temp.resize(static_cast<size_t>(nr) * nc);
            for (int i = 0; i < nr; i++)
                for (int j = 0; j < nc; j++)
                    temp[static_cast<size_t>(j) * nr + i] = cost[static_cast<size_t>(i) * nc + j];
            std::swap(nr, nc);
            cost = temp.data();
        }

        FTW_LAP(LSAP_TRANSPOSE);
        const double INF = std::numeric_limits<double>::infinity();
        u.assign(nr, 0.0);
        v.assign(nc, 0.0);
        shortest.resize(nc);
        path.assign(nc, -1);
        col4row.assign(nr, -1);
        row4col.assign(nc, -1);
        SR.resize(nr);
        SC.resize(nc);
        remaining.resize(nc);
        FTW_LAP(LSAP_INIT);

        if (fast) {
            // Price every row at its cheapest column; take a free one if any.
            for (int i = 0; i < nr; i++) {
                const double* row = cost + static_cast<size_t>(i) * nc;
                double best = row[0];
                for (int j = 1; j < nc; j++) best = row[j] < best ? row[j] : best;
                u[i] = best;
                for (int j = 0; j < nc; j++)
                    if (row[j] == best && row4col[j] == -1) {
                        row4col[j] = i;
                        col4row[i] = j;
                        break;
                    }
            }
        }
        n_rows += nr;
        FTW_LAP(LSAP_START);

        for (int cur = 0; cur < nr; cur++) {
            if (col4row[cur] != -1) continue;  // matched by the initialisation
            n_augmented++;
            FTW_SKIP();
            // --- shortest augmenting path from row `cur` -------------------
            double min_val = 0.0;
            int i = cur;
            int num_remaining = nc;
            for (int it = 0; it < nc; it++) remaining[it] = nc - it - 1;
            std::fill(SR.begin(), SR.end(), 0);
            std::fill(SC.begin(), SC.end(), 0);
            std::fill(shortest.begin(), shortest.end(), INF);

            int sink = -1;
            while (sink == -1) {
                int index = -1;
                double lowest = INF;
                SR[i] = 1;
                n_scanned++;
                const double* row = cost + static_cast<size_t>(i) * nc;
                const double ui = u[i];
                for (int it = 0; it < num_remaining; it++) {
                    const int j = remaining[it];
                    const double r = min_val + row[j] - ui - v[j];
                    if (r < shortest[j]) {
                        path[j] = i;
                        shortest[j] = r;
                    }
                    if (shortest[j] < lowest || (shortest[j] == lowest && row4col[j] == -1)) {
                        lowest = shortest[j];
                        index = it;
                    }
                }
                min_val = lowest;
                const int j = remaining[index];
                if (row4col[j] == -1)
                    sink = j;
                else
                    i = row4col[j];
                SC[j] = 1;
                remaining[index] = remaining[--num_remaining];
            }

            FTW_LAP(LSAP_SEARCH);
            // --- dual update -------------------------------------------------
            u[cur] += min_val;
            for (int r = 0; r < nr; r++)
                if (SR[r] && r != cur) u[r] += min_val - shortest[col4row[r]];
            for (int j = 0; j < nc; j++)
                if (SC[j]) v[j] -= min_val - shortest[j];

            // --- augment -----------------------------------------------------
            int j = sink;
            while (true) {
                const int r = path[j];
                row4col[j] = r;
                std::swap(col4row[r], j);
                if (r == cur) break;
            }
            FTW_LAP(LSAP_UPDATE);
        }
        FTW_SKIP();

        if (track)
            for (int r = 0; r < nr; r++) objective += cost[static_cast<size_t>(r) * nc + col4row[r]];

        a.resize(nr);
        b.resize(nr);
        if (transpose) {
            order.resize(nr);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(),
                      [&](int x, int y) { return col4row[x] < col4row[y]; });
            for (int k = 0; k < nr; k++) {
                a[k] = col4row[order[k]];
                b[k] = order[k];
            }
        } else {
            for (int k = 0; k < nr; k++) {
                a[k] = k;
                b[k] = col4row[k];
            }
        }
        FTW_LAP(LSAP_OUT);
    }
};

}  // namespace ftw
