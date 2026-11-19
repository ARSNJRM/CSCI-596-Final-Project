#pragma once

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "ising/lattice.hpp"
#include "ising/metropolis.hpp"
#include "ising/rng.hpp"

namespace ising {

struct Sample {
    int sweep;
    double abs_m;
    double e;
};

// A whole chain stays on one rank. The OpenMP region persists across burn-in
// and production; the implicit omp-for barrier separates the two colors.
inline std::vector<Sample> run_parallel_chain(int L, double T, double q,
        int burnin, int sweeps, uint64_t master_seed, uint32_t task_id,
        bool random_init) {
    if (L < 2 || L % 2 || T <= 0 || q <= 0 || q > 1 || burnin < 0 || sweeps < 0)
        throw std::invalid_argument("invalid chain parameters");
    Lattice lat(L);
    Rng init_rng(master_seed, task_id, 0);
    if (random_init) lat.init_random(init_rng); else lat.init_up();
    Metropolis mc(T, q);
    std::vector<Sample> output(static_cast<size_t>(sweeps));
    const auto& color0 = lat.color_sites(0);
    const auto& color1 = lat.color_sites(1);
    long long magnetization = 0, energy = 0;

#pragma omp parallel
    {
        unsigned thread_id = 0;
#ifdef _OPENMP
        thread_id = static_cast<unsigned>(omp_get_thread_num());
#endif
        // Thread 0 continues the stream used for initialisation. Other threads
        // have independent, reproducible streams derived from their IDs.
        Rng rng(master_seed, task_id, thread_id);
        if (thread_id == 0 && random_init) rng = init_rng;
        for (int s = 0; s < burnin + sweeps; ++s) {
#pragma omp for schedule(static)
            for (size_t k = 0; k < color0.size(); ++k)
                mc.attempt_update(lat, rng, color0[k]);
#pragma omp for schedule(static)
            for (size_t k = 0; k < color1.size(); ++k)
                mc.attempt_update(lat, rng, color1[k]);

            if (s >= burnin) {
                // A reduction on the enclosing persistent region would only
                // complete at its end. Per-sweep reductions use omp for so the
                // values are available before the single writer runs.
#pragma omp single
                { magnetization = 0; energy = 0; }
#pragma omp for reduction(+:magnetization,energy) schedule(static)
                for (int i = 0; i < lat.N(); ++i) {
                    magnetization += lat.spin(i);
                    energy += lat.energy_term(i);
                }
#pragma omp single
                {
                    output[static_cast<size_t>(s - burnin)] = {
                        s - burnin, std::llabs(magnetization) / double(lat.N()),
                        energy / double(lat.N())};
                }
            }
        }
    }
    return output;
}

}  // namespace ising
