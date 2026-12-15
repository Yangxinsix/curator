#pragma once

#include <cuda_runtime_api.h>
#include <mpi.h>

#include <array>
#include <stdexcept>
#include <vector>

namespace curator {

// Select from the process-visible devices for PJRT. Kokkos already selected
// its device, so its caller supplies that ordinal for the same ownership check.
inline int mpi_device(MPI_Comm world, int rank, int ordinal = -1)
{
#if defined(MPI_VERSION) && MPI_VERSION >= 3
  MPI_Comm node = MPI_COMM_NULL;
  if (MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node) != MPI_SUCCESS ||
      node == MPI_COMM_NULL)
    throw std::runtime_error("Could not determine the Curator MPI shared-memory domain");
  int local = 0, size = 0;
  if (MPI_Comm_rank(node, &local) != MPI_SUCCESS || MPI_Comm_size(node, &size) != MPI_SUCCESS) {
    MPI_Comm_free(&node);
    throw std::runtime_error("Could not determine the Curator MPI local rank");
  }

  // A launcher may mask all but one GPU independently for each rank.
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) count = 0;
  if (ordinal < 0) ordinal = count == 1 ? 0 : local;
  using Pci = std::array<char, 32>;
  Pci pci{};
  if (ordinal >= count || cudaDeviceGetPCIBusId(pci.data(), pci.size(), ordinal) != cudaSuccess)
    pci[0] = '\0';
  std::vector<Pci> devices(size);
  const int status = MPI_Allgather(pci.data(), pci.size(), MPI_CHAR, devices.data(),
                                   pci.size(), MPI_CHAR, node);
  if (MPI_Comm_free(&node) != MPI_SUCCESS || status != MPI_SUCCESS)
    throw std::runtime_error("Could not gather Curator MPI device mappings");
  for (int i = 0; i < size; ++i) {
    if (!devices[i][0]) throw std::runtime_error("Missing CUDA device for a local Curator MPI rank");
    for (int j = 0; j < i; ++j)
      if (devices[i] == devices[j])
        throw std::runtime_error("Curator MPI requires one physical GPU per local rank");
  }
  return ordinal;
#else
  throw std::runtime_error("Curator multi-GPU execution requires MPI 3 or newer");
#endif
}

}  // namespace curator
