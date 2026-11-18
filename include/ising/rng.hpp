// rng.hpp — reproducible per-stream RNG for the Ising sampler.
//
// Why this exists: Step 4 (OpenMP) and Step 5 (MPI) require each thread/task to
// own an INDEPENDENT, reproducible random stream. We settle that now, in the
// serial version, so parallelization doesn't change the seeding contract.
//
// A stream is identified by (master_seed, task_id, thread_id). We mix those
// three integers with splitmix64 to derive the actual 64-bit seed, then drive
// a std::mt19937_64. Recording {master_seed, task_id, thread_id, "mt19937_64"}
// is enough to reproduce any run exactly.
#pragma once
#include <cstdint>
#include <random>

namespace ising {

// splitmix64: a well-tested finalizer that turns a counter-like input into a
// well-distributed 64-bit value. Used only for SEED DERIVATION, not sampling.
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Derive a stream seed from (master_seed, task_id, thread_id). Chaining the mix
// makes the three coordinates interact, so nearby ids give far-apart seeds.
inline uint64_t derive_seed(uint64_t master_seed, uint32_t task_id,
                            uint32_t thread_id) {
    uint64_t s = splitmix64(master_seed);
    s = splitmix64(s ^ (static_cast<uint64_t>(task_id) + 0x1111111111111111ULL));
    s = splitmix64(s ^ (static_cast<uint64_t>(thread_id) + 0x2222222222222222ULL));
    return s;
}

// A thin wrapper so the sampler only ever calls uniform() in [0, 1).
class Rng {
public:
    Rng(uint64_t master_seed, uint32_t task_id, uint32_t thread_id)
        : engine_(derive_seed(master_seed, task_id, thread_id)) {}

    // Uniform double in [0, 1). generate_canonical would be more correct but is
    // slow on some libstdc++ versions; this is the standard fast idiom.
    double uniform() {
        return (engine_() >> 11) * (1.0 / 9007199254740992.0);  // 53-bit mantissa
    }

private:
    std::mt19937_64 engine_;
};

}  // namespace ising
