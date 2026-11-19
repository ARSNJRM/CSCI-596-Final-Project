// lattice.hpp — Step 1: the 2D Ising lattice, periodic boundaries, observables.
//
// Conventions (fixed by the project outline — DO NOT change without telling the
// whole team, these are part of the frozen interface):
//   * J = k_B = 1, zero external field.
//   * idx = y * L + x, spins in {-1, +1} stored as int8_t.
//   * Energy counts each undirected edge once:
//        H = -sum_{x,y} s(x,y) * ( s(x+1,y) + s(x,y+1) )   with PBC.
//     => fully-aligned state has H = -2*N  (sanity check used in tests).
//   * L must be EVEN (checkerboard coloring needs it under PBC).
#pragma once
#include <cstdint>
#include <vector>
#include <cassert>
#include "ising/rng.hpp"

namespace ising {

class Lattice {
public:
    explicit Lattice(int L) : L_(L), N_(L * L), spin_(L * L, 1) {
        assert(L % 2 == 0 && "L must be even for checkerboard under PBC");
        precompute_neighbors();
        precompute_colors();
    }

    int L() const { return L_; }
    int N() const { return N_; }

    // --- initialization ---------------------------------------------------
    void init_up() {  // cold start: all +1
        for (auto& s : spin_) s = 1;
    }
    void init_random(Rng& rng) {  // hot start: each site +/-1 with prob 1/2
        for (auto& s : spin_) s = (rng.uniform() < 0.5) ? -1 : 1;
    }

    // --- single-site helpers ---------------------------------------------
    int8_t spin(int i) const { return spin_[i]; }
    void flip(int i) { spin_[i] = -spin_[i]; }

    // Sum of the four nearest-neighbor spins of site i (uses PBC tables).
    int neighbor_sum(int i) const {
        return spin_[up_[i]] + spin_[down_[i]] + spin_[left_[i]] + spin_[right_[i]];
    }

    // --- observables ------------------------------------------------------
    // Total energy from scratch, counting each edge once (right + down only).
    long long total_energy() const {
        long long e = 0;
        for (int i = 0; i < N_; ++i)
            e += energy_term(i);
        return e;
    }
    // One site's right/down bonds. Summing these terms counts each bond once
    // and is safe to use in an OpenMP 64-bit reduction.
    long long energy_term(int i) const {
        return -static_cast<long long>(spin_[i]) * (spin_[right_[i]] + spin_[down_[i]]);
    }
    // Signed magnetization M = sum_i s_i (int64 to avoid overflow for big L).
    long long magnetization() const {
        long long m = 0;
        for (int i = 0; i < N_; ++i) m += spin_[i];
        return m;
    }

    // Sites of each checkerboard color, c(x,y) = (x + y) % 2. Precomputed so the
    // OpenMP step (Step 4) can parallelize a flat loop over one color's sites.
    const std::vector<int>& color_sites(int c) const { return color_[c]; }

private:
    void precompute_neighbors() {
        up_.resize(N_); down_.resize(N_); left_.resize(N_); right_.resize(N_);
        for (int y = 0; y < L_; ++y) {
            for (int x = 0; x < L_; ++x) {
                int i = y * L_ + x;
                int xm = (x - 1 + L_) % L_, xp = (x + 1) % L_;
                int ym = (y - 1 + L_) % L_, yp = (y + 1) % L_;
                left_[i]  = y  * L_ + xm;
                right_[i] = y  * L_ + xp;
                up_[i]    = ym * L_ + x;
                down_[i]  = yp * L_ + x;
            }
        }
    }
    void precompute_colors() {
        color_[0].clear(); color_[1].clear();
        for (int y = 0; y < L_; ++y)
            for (int x = 0; x < L_; ++x)
                color_[(x + y) & 1].push_back(y * L_ + x);
    }

    int L_, N_;
    std::vector<int8_t> spin_;
    std::vector<int> up_, down_, left_, right_;
    std::vector<int> color_[2];
};

}  // namespace ising
