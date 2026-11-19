#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef ISING_USE_MPI
#include <mpi.h>
#endif
#include "ising/config.hpp"
#include "ising/parallel_runner.hpp"

using namespace ising;

struct Summary {
    int temperature_id, rank, sweeps;
    double T, abs_m, e, seconds;
};

static void write_samples(const std::string& path, double T, int chain_id,
                          const std::vector<Sample>& samples) {
    std::FILE* f = path.empty() ? stdout : std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("cannot open output: " + path);
    std::fprintf(f, "T,chain_id,sweep,abs_m,e\n");
    for (const auto& s : samples)
        std::fprintf(f, "%.6f,%d,%d,%.8f,%.8f\n", T, chain_id, s.sweep, s.abs_m, s.e);
    if (f != stdout) std::fclose(f);
}

static Summary summarize(int id, int rank, double T, double seconds,
                         const std::vector<Sample>& samples) {
    double m = 0, e = 0;
    for (const auto& s : samples) { m += s.abs_m; e += s.e; }
    double n = static_cast<double>(samples.size());
    return {id, rank, static_cast<int>(samples.size()), T, m/n, e/n, seconds};
}

static double clock_now() {
#ifdef ISING_USE_MPI
    return MPI_Wtime();
#else
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
#endif
}

static void usage(const char* program) {
    std::fprintf(stderr,
      "usage: %s --config pilot.json | --plan production.json\n"
      "       %s --L even --T temperature [--burnin N --sweeps N --seed N\n"
      "          --task-id N --chain-id N --init up|rand --out file]\n"
      "Set OMP_NUM_THREADS for intra-lattice threads. Config output: one CSV\n"
      "per temperature plus summary.csv with MPI max-rank wall time.\n",
      program, program);
}

int main(int argc, char** argv) {
    int rank = 0, rank_count = 1;
#ifdef ISING_USE_MPI
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        std::fprintf(stderr, "MPI does not provide MPI_THREAD_FUNNELED\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &rank_count);
#endif
#ifdef _OPENMP
    omp_set_dynamic(0);  // Honor the fixed OMP_NUM_THREADS experiment setting.
#endif
    try {
        double overall_start = clock_now();
        std::string config_path, plan_path, out, init = "rand";
        bool build_info = false;
        int L = -1, burnin = 20000, sweeps = 100000, task_id = 0, chain_id = 0;
        double T = -1;
        uint64_t seed = 12345;
        for (int i = 1; i < argc; ++i) {
            auto need = [&](const char* flag) {
                if (++i >= argc) throw std::runtime_error(std::string("missing value for ") + flag);
                return std::string(argv[i]);
            };
            std::string a = argv[i];
            if (a == "--build-info") build_info = true;
            else if (a == "--config") config_path = need("--config");
            else if (a == "--plan") plan_path = need("--plan");
            else if (a == "--L") L = std::stoi(need("--L"));
            else if (a == "--T") T = std::stod(need("--T"));
            else if (a == "--burnin") burnin = std::stoi(need("--burnin"));
            else if (a == "--sweeps") sweeps = std::stoi(need("--sweeps"));
            else if (a == "--seed") seed = std::stoull(need("--seed"));
            else if (a == "--task-id") task_id = std::stoi(need("--task-id"));
            else if (a == "--chain-id") chain_id = std::stoi(need("--chain-id"));
            else if (a == "--init") init = need("--init");
            else if (a == "--out") out = need("--out");
            else { usage(argv[0]); throw std::runtime_error("unknown argument: " + a); }
        }
        if (build_info) {
            if (rank == 0) {
#ifdef _OPENMP
                std::printf("openmp=1 ");
#else
                std::printf("openmp=0 ");
#endif
#ifdef ISING_USE_MPI
                std::printf("mpi=1\n");
#else
                std::printf("mpi=0\n");
#endif
            }
#ifdef ISING_USE_MPI
            MPI_Finalize();
#endif
            return 0;
        }
        if (!config_path.empty() && !plan_path.empty())
            throw std::runtime_error("choose only one of --config and --plan");
        if (config_path.empty() && plan_path.empty()) {
            if (rank_count != 1) throw std::runtime_error("single-temperature CLI requires one MPI rank");
            if (L < 2 || L % 2 || T <= 0 || burnin < 0 || sweeps <= 0 || task_id < 0 || chain_id < 0 || (init != "up" && init != "rand")) {
                usage(argv[0]); throw std::runtime_error("invalid single-temperature arguments");
            }
            auto samples = run_parallel_chain(L, T, 0.5, burnin, sweeps, seed,
                static_cast<uint32_t>(task_id), init == "rand");
            write_samples(out, T, chain_id, samples);
        } else {
            RunConfig c = load_config(config_path.empty() ? plan_path : config_path,
                                      !plan_path.empty());
            if (rank == 0) std::filesystem::create_directories(c.output_dir);
#ifdef ISING_USE_MPI
            MPI_Barrier(MPI_COMM_WORLD);
#endif
            std::vector<Summary> local;
            for (const auto& task : c.tasks) {
                if (task.id % rank_count != rank) continue;
                double start = clock_now();
                auto samples = run_parallel_chain(c.L, task.T, c.q, c.burnin,
                    task.sweeps, c.seed, static_cast<uint32_t>(task.id), c.random_init);
                std::string path = c.output_dir + "/T_id_" + std::to_string(task.id) + ".csv";
                write_samples(path, task.T, 0, samples);
                local.push_back(summarize(task.id, rank, task.T, clock_now() - start, samples));
            }
            double wall = 0;
            std::vector<Summary> gathered;
#ifdef ISING_USE_MPI
            int bytes = static_cast<int>(local.size() * sizeof(Summary));
            std::vector<int> counts(rank_count), displacements(rank_count);
            MPI_Gather(&bytes, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
            if (rank == 0) {
                int total = 0;
                for (int i = 0; i < rank_count; ++i) { displacements[i] = total; total += counts[i]; }
                gathered.resize(static_cast<size_t>(total) / sizeof(Summary));
            }
            MPI_Gatherv(local.data(), bytes, MPI_BYTE, gathered.data(), counts.data(),
                        displacements.data(), MPI_BYTE, 0, MPI_COMM_WORLD);
            double local_wall = clock_now() - overall_start;
            MPI_Reduce(&local_wall, &wall, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
#else
            gathered = local;
            wall = clock_now() - overall_start;
#endif
            if (rank == 0) {
                std::sort(gathered.begin(), gathered.end(),
                    [](const Summary& a, const Summary& b) { return a.temperature_id < b.temperature_id; });
                if (gathered.size() != c.tasks.size()) throw std::runtime_error("MPI summary count mismatch");
                std::string path = c.output_dir + "/summary.csv";
                std::FILE* f = std::fopen(path.c_str(), "w");
                if (!f) throw std::runtime_error("cannot open summary: " + path);
                std::fprintf(f, "temperature_id,T,rank,sweeps,abs_m,e,task_seconds,max_rank_seconds\n");
                for (const auto& x : gathered)
                    std::fprintf(f, "%d,%.6f,%d,%d,%.8f,%.8f,%.6f,%.6f\n",
                        x.temperature_id, x.T, x.rank, x.sweeps, x.abs_m, x.e, x.seconds, wall);
                std::fclose(f);
                std::string metadata = c.output_dir + "/run_metadata.txt";
                f = std::fopen(metadata.c_str(), "w");
                if (!f) throw std::runtime_error("cannot open metadata: " + metadata);
                int threads = 1;
#ifdef _OPENMP
                threads = omp_get_max_threads();
#endif
                std::fprintf(f, "input=%s\nmaster_seed=%llu\nrng=mt19937_64\nseed_derivation=splitmix64(master_seed,temperature_id,thread_id)\nq=%.6f\nranks=%d\nthreads_per_rank=%d\nmax_rank_seconds=%.6f\n",
                    (config_path.empty() ? plan_path : config_path).c_str(),
                    static_cast<unsigned long long>(c.seed), c.q, rank_count, threads, wall);
                std::fclose(f);
                std::fprintf(stderr, "wrote %s (%zu temperatures; max rank %.3f s)\n",
                             path.c_str(), gathered.size(), wall);
            }
        }
#ifdef ISING_USE_MPI
        MPI_Finalize();
#endif
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rank %d: %s\n", rank, e.what());
#ifdef ISING_USE_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        return 1;
    }
}
