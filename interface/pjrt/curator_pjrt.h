#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace curator {

// One compiled program for one fixed graph capacity and precision. All pointers
// supplied to run() are contiguous host arrays and need only live until return.
class PjrtRunner {
 public:
  // A nonnegative MPI device selects the rank-local CUDA ordinal and enables
  // the typed FFI calls used by the distributed executable.
  PjrtRunner(const std::string &model_path, int max_atoms, int max_edges, bool fp64,
             int mpi_device = -1);
  ~PjrtRunner();
  static const char *transfer_mode();

  PjrtRunner(const PjrtRunner &) = delete;
  PjrtRunner &operator=(const PjrtRunner &) = delete;

  // graph = [n, m, z[N], (i,j)[M]], dr = [M,3],
  // result = [atomic_energy[N], dE/ddr[M,3]]. Indices are zero-based.
  void run(const std::int32_t *graph, const void *dr, void *result);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace curator
