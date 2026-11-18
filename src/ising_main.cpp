// ising_main.cpp — Step 3: a single-temperature serial runner.
//
// Runs burn-in (discarded) then production, recording |m| and e once per sweep
// to a CSV. This is the "C++ Ising runner" box in the Step-11 module table; for
// now it takes CLI flags. The JSON --config / --plan interface (Steps 5+) will
// wrap this same core later — the sampler and observables below do not change.
//
// CSV columns (frozen): T,chain_id,sweep,abs_m,e
//   abs_m = |M| / N   (primary observable; |.| handles +/- symmetry at finite L)
//   e     = H   / N
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "ising/lattice.hpp"
#include "ising/metropolis.hpp"
#include "ising/rng.hpp"

using namespace ising;

static void usage(const char* prog) {
    std::fprintf(stderr,
        "usage: %s --L <even int> --T <double> [options]\n"
        "  --burnin <int>    burn-in sweeps (default 20000)\n"
        "  --sweeps <int>    production sweeps (default 100000)\n"
        "  --seed <uint64>   master seed (default 12345)\n"
        "  --task-id <int>   temperature/task id for seed derivation (default 0)\n"
        "  --chain-id <int>  chain/replicate id, recorded in output (default 0)\n"
        "  --init <up|rand>  initial state (default rand)\n"
        "  --out <path>      CSV output path (default stdout)\n",
        prog);
}

int main(int argc, char** argv) {
    int L = -1, burnin = 20000, sweeps = 100000, task_id = 0, chain_id = 0;
    double T = -1.0;
    uint64_t seed = 12345ULL;
    std::string init = "rand", out = "";

    for (int i = 1; i < argc; ++i) {
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", name); std::exit(2); }
            return argv[++i];
        };
        if      (!std::strcmp(argv[i], "--L"))       L = std::atoi(need("--L"));
        else if (!std::strcmp(argv[i], "--T"))       T = std::atof(need("--T"));
        else if (!std::strcmp(argv[i], "--burnin"))  burnin = std::atoi(need("--burnin"));
        else if (!std::strcmp(argv[i], "--sweeps"))  sweeps = std::atoi(need("--sweeps"));
        else if (!std::strcmp(argv[i], "--seed"))    seed = std::strtoull(need("--seed"), nullptr, 10);
        else if (!std::strcmp(argv[i], "--task-id")) task_id = std::atoi(need("--task-id"));
        else if (!std::strcmp(argv[i], "--chain-id"))chain_id = std::atoi(need("--chain-id"));
        else if (!std::strcmp(argv[i], "--init"))    init = need("--init");
        else if (!std::strcmp(argv[i], "--out"))     out = need("--out");
        else { usage(argv[0]); return 2; }
    }
    if (L <= 0 || T <= 0.0) { usage(argv[0]); return 2; }
    if (L % 2 != 0) { std::fprintf(stderr, "L must be even\n"); return 2; }

    // Serial baseline => thread_id = 0. task_id separates temperatures/tasks.
    Rng rng(seed, static_cast<uint32_t>(task_id), /*thread_id=*/0);
    Lattice lat(L);
    if (init == "up") lat.init_up(); else lat.init_random(rng);
    Metropolis mc(T);

    std::FILE* f = out.empty() ? stdout : std::fopen(out.c_str(), "w");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", out.c_str()); return 1; }
    std::fprintf(f, "T,chain_id,sweep,abs_m,e\n");

    for (int s = 0; s < burnin; ++s) mc.sweep(lat, rng);  // discarded

    const double invN = 1.0 / lat.N();
    for (int s = 0; s < sweeps; ++s) {
        mc.sweep(lat, rng);
        double abs_m = std::llabs(lat.magnetization()) * invN;
        double e     = lat.total_energy() * invN;
        std::fprintf(f, "%.6f,%d,%d,%.8f,%.8f\n", T, chain_id, s, abs_m, e);
    }
    if (f != stdout) std::fclose(f);
    return 0;
}
