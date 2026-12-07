// Portable C++17 multi-threaded STREAM Triad microbenchmark.
// Measures effective CPU -> RAM memory bandwidth in GB/s (decimal 1e9 bytes/s).

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    unsigned int num_threads = std::thread::hardware_concurrency();
    if (argc > 1) {
        int requested = std::atoi(argv[1]);
        if (requested > 0) {
            num_threads = static_cast<unsigned int>(requested);
        }
    }
    if (num_threads == 0) {
        num_threads = 1;
    }

    // 16M doubles per array = 128 MiB each, 384 MiB total (exceeds typical desktop L3 cache).
    constexpr std::size_t N = 16ULL * 1024ULL * 1024ULL;
    constexpr int ITERS = 6;
    constexpr double SCALAR = 3.0;

    std::vector<double> a(N, 1.0);
    std::vector<double> b(N, 2.0);
    std::vector<double> c(N, 0.5);

    auto run_triad = [&]() {
        std::vector<std::thread> workers;
        workers.reserve(num_threads);
        std::size_t chunk = (N + num_threads - 1) / num_threads;
        for (unsigned int t = 0; t < num_threads; ++t) {
            std::size_t start = t * chunk;
            std::size_t end = std::min(N, start + chunk);
            workers.emplace_back([&, start, end]() {
                double* __restrict pa = a.data();
                const double* __restrict pb = b.data();
                const double* __restrict pc = c.data();
                for (std::size_t i = start; i < end; ++i) {
                    pa[i] = pb[i] + SCALAR * pc[i];
                }
            });
        }
        for (auto& w : workers) {
            w.join();
        }
    };

    // Warmup
    run_triad();

    double best_sec = 1e9;
    for (int iter = 0; iter < ITERS; ++iter) {
        auto t0 = std::chrono::steady_clock::now();
        run_triad();
        auto t1 = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(t1 - t0).count();
        if (elapsed < best_sec) {
            best_sec = elapsed;
        }
    }

    // Triad moves 3 arrays (2 reads + 1 write) = 3 * N * sizeof(double) bytes.
    double bytes = 3.0 * static_cast<double>(N) * static_cast<double>(sizeof(double));
    double gbps = (bytes / best_sec) / 1e9;

    // Prevent dead-code elimination
    volatile double sink = a[N / 2];
    (void)sink;

    std::cout << std::fixed << std::setprecision(2)
              << "{\"memory_bandwidth_gbps\": " << gbps
              << ", \"threads\": " << num_threads << "}" << std::endl;
    return 0;
}
