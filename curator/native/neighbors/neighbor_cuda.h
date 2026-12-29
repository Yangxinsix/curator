#pragma once

#include <cuda_runtime_api.h>
#include <stddef.h>

// One record per requested view of the same geometry.  The records are host
// values.  All buffer fields point to contiguous storage on the stream's GPU.
// The workspace query reads only the scalar fields, never the output pointers.
typedef struct CuratorNeighborRequest {
    double cutoff;
    int capacity;
    int directed;
    int group_images;      // Canonically oriented half lists only.
    int csr;
    int max_neighbors;     // Zero means no cap. Positive only for directed lists.
    int return_distances;
    int include_coincident;
    int strict_cutoff;     // squared distance strictly smaller than cutoff squared
    int *edges;            // [capacity, 2]
    int *shifts;           // [capacity, 3], relative to the input coordinates
    int *pair_id;          // [capacity], only with group_images
    int *unique;           // [capacity, 2], only with group_images
    int *row_ptr;          // [n + 1], only with csr
    double *distances;     // [capacity], only with return_distances
    int *counts;           // [3]: required edges, unique pairs (or 0), status bits
} CuratorNeighborRequest;

enum CuratorNeighborStatus {
    CURATOR_NEIGHBOR_OVERFLOW = 1,  // Grow the output to counts[0] and retry.
    CURATOR_NEIGHBOR_GEOMETRY = 2,  // Nonfinite geometry or degenerate periodic axes.
    CURATOR_NEIGHBOR_RANGE = 4,     // Unsupported image, coordinate or count range.
};

#ifdef __cplusplus
extern "C" {
#endif

// Returns SIZE_MAX for invalid configurations or unrepresentable sizes.
size_t curator_neighbors_workspace(int n, int nrequests, const CuratorNeighborRequest *requests);

// Enqueues a single-geometry search. dtype and cell_dtype are 32 or 64 bits for
// positions [n, 3] and cell [3, 3] respectively. Cell rows are lattice vectors.
// pbc bits 1,2,4 select periodic axes. Missing nonperiodic rows may contain zeros.
// The caller owns the workspace until stream execution finishes. The return value
// reports launch errors only. Read counts[2] before consuming a graph. No
// graph with nonzero status is valid. Only counts[0] rows are meaningful.
cudaError_t curator_neighbors_cuda(cudaStream_t stream, int n, int dtype, int cell_dtype,
                                  const void *positions, const void *cell, int pbc,
                                  int nrequests, const CuratorNeighborRequest *requests,
                                  void *scratch, size_t scratch_bytes);

// Fold an external list by exact ordered endpoint pairs. All buffers are
// contiguous device int32. edges and unique are 8-byte aligned [num_edges,2],
// pair_ids has num_edges entries, unique_count one entry and the caller's
// hash table workspace 2*num_edges+1 entries. Only unique[:unique_count] is valid.
cudaError_t curator_image_groups_cuda(cudaStream_t stream, int num_edges, const int *edges,
                                     int *pair_ids, int *unique, int *unique_count, int *table);
#ifdef __cplusplus
}
#endif
