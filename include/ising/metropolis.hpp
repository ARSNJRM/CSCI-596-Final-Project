// metropolis.hpp — Step 2: checkerboard Metropolis with lazy proposal.
//
// Update rule (frozen interface):
//   * For each color in {0, 1}, for each site of that color:
//       - propose a flip with probability q = 0.5 (LAZY proposal);
//       - if proposed, accept with Metropolis prob min(1, exp(-dE/T)).
//     So P_flip = q * min(1, exp(-dE/T)); "don't propose" leaves the state put,
//     which keeps the chain aperiodic and preserves the target distribution.
//   * One SWEEP = one update OPPORTUNITY per site (not N successful flips).
//   * Updating color 0 fully before color 1 means same-color sites never share
//     an edge, so Step 4 can flip them in parallel with no data race.
//
// dE is always in {-8,-4,0,4,8} (J=1). We precompute exp(-dE/T) for dE>0 only;
// dE<=0 is always accepted, so no RNG draw is spent on it.
#pragma once
#include <cmath>
#include "ising/lattice.hpp"
#include "ising/rng.hpp"

namespace ising {

class Metropolis {
public:
    // q defaults to 0.5 and MUST be identical across every serial/parallel/
    // strategy comparison, per the outline.
    explicit Metropolis(double T, double q = 0.5) : T_(T), q_(q) {
        // Only dE = 4 and dE = 8 are > 0.
        acc4_ = std::exp(-4.0 / T_);
        acc8_ = std::exp(-8.0 / T_);
    }

    double T() const { return T_; }
    double q() const { return q_; }

    // One full sweep over the lattice in fixed color order 0 then 1.
    void sweep(Lattice& lat, Rng& rng) const {
        update_color(lat, rng, 0);
        update_color(lat, rng, 1);
    }

    // Called by the OpenMP runner for distinct same-color sites. Each caller
    // owns its RNG; neighbor spins belong to the other, stable color.
    void attempt_update(Lattice& lat, Rng& rng, int idx) const {
        if (rng.uniform() >= q_) return;
        int dE = 2 * lat.spin(idx) * lat.neighbor_sum(idx);
        if (dE <= 0 || rng.uniform() < ((dE == 4) ? acc4_ : acc8_))
            lat.flip(idx);
    }

private:
    void update_color(Lattice& lat, Rng& rng, int color) const {
        const std::vector<int>& sites = lat.color_sites(color);
        for (int idx : sites) attempt_update(lat, rng, idx);
    }

    double T_, q_;
    double acc4_, acc8_;
};

}  // namespace ising
