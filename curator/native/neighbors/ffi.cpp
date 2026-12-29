// JAX XLA FFI entry point. XLA owns all buffers, including stream-ordered
// scratch (the first result). Never synchronize or read positions on the host.
#include "neighbor_cuda.h"

#include <xla/ffi/api/ffi.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <exception>
#include <vector>

namespace {
namespace ffi = xla::ffi;
using Type = ffi::DataType;

ffi::Error search(cudaStream_t stream, ffi::AnyBuffer xyz, ffi::AnyBuffer lattice,
                  ffi::Span<const double> cutoffs, ffi::Span<const int32_t> options,
                  int32_t pbc, ffi::RemainingRets outputs) {
    // Columns are capacity, directed, group_images, csr, max_neighbors,
    // return_distances, include_coincident and strict_cutoff.
    constexpr size_t columns = 8;
    const auto dim = xyz.dimensions(), cell = lattice.dimensions();
    const auto dtype = xyz.element_type(), cell_dtype = lattice.element_type();
    const size_t count = cutoffs.size();
    if (dim.size() != 2 || dim[1] != 3 || dim[0] < 0 || dim[0] > INT_MAX ||
        cell.size() != 2 || cell[0] != 3 || cell[1] != 3 ||
        (cell_dtype != Type::F32 && cell_dtype != Type::F64) ||
        (dtype != Type::F32 && dtype != Type::F64) || (dim[0] && !xyz.untyped_data()) ||
        !lattice.untyped_data() || count == 0 || count > INT_MAX ||
        options.size() != columns * count || pbc < 0 || pbc > 7) {
        return ffi::Error::InvalidArgument("Invalid native neighbor geometry or request layout");
    }
    size_t index = 0;
    auto take = [&](Type type, size_t size) -> void* {
        auto out = outputs.get<ffi::AnyBuffer>(index++);
        if (!out || (*out)->element_type() != type || (*out)->element_count() != size) {
            return nullptr;
        }
        return (*out)->untyped_data();
    };
    const int n = static_cast<int>(dim[0]);
    try {
        std::vector<CuratorNeighborRequest> requests(count);
        for (size_t k = 0; k < count; ++k) {
            auto &r = requests[k];
            const auto *config = &options[k * columns];
            r.cutoff = cutoffs[k];
            r.capacity = config[0];
            r.directed = config[1];
            r.group_images = config[2];
            r.csr = config[3];
            r.max_neighbors = config[4];
            r.return_distances = config[5];
            r.include_coincident = config[6];
            r.strict_cutoff = config[7];
            if (r.capacity <= 0 || !(r.cutoff > 0) || !std::isfinite(r.cutoff) ||
                r.max_neighbors < 0 || (r.max_neighbors && !r.directed) ||
                (r.directed && r.group_images)) {
                return ffi::Error::InvalidArgument("Invalid native neighbor request");
            }
        }
        const int nr = static_cast<int>(count);
        const size_t bytes = curator_neighbors_workspace(n, nr, requests.data());
        if (bytes == SIZE_MAX) {
            return ffi::Error::InvalidArgument("Invalid native neighbor workspace size");
        }
        auto *scratch = take(Type::U8, bytes ? bytes : 1);
        auto *counts = static_cast<int*>(take(Type::S32, count * 3));
        if (!scratch || !counts) {
            return ffi::Error::InvalidArgument("Invalid native neighbor scratch or status buffer");
        }
        for (auto &r : requests) {
            const size_t capacity = r.capacity;
            r.counts = counts;
            counts += 3;
            r.edges = static_cast<int*>(take(Type::S32, capacity * 2));
            r.shifts = static_cast<int*>(take(Type::S32, capacity * 3));
            if (r.group_images) {
                r.pair_id = static_cast<int*>(take(Type::S32, capacity));
                r.unique = static_cast<int*>(take(Type::S32, capacity * 2));
            }
            if (r.csr) r.row_ptr = static_cast<int*>(take(Type::S32, static_cast<size_t>(n) + 1));
            if (r.return_distances) {
                r.distances = static_cast<double*>(take(Type::F64, capacity));
            }
            if (!r.edges || !r.shifts || (r.group_images && (!r.pair_id || !r.unique)) ||
                (r.csr && !r.row_ptr) || (r.return_distances && !r.distances)) {
                return ffi::Error::InvalidArgument("Invalid native neighbor output size or dtype");
            }
        }
        if (index != outputs.size()) {
            return ffi::Error::InvalidArgument("Unexpected native neighbor outputs");
        }
        const auto status = curator_neighbors_cuda(
            stream, n, dtype == Type::F64 ? 64 : 32, cell_dtype == Type::F64 ? 64 : 32,
            xyz.untyped_data(), lattice.untyped_data(), pbc, nr, requests.data(), scratch, bytes);
        if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
        return ffi::Error::Success();
    } catch (const std::exception &e) {
        return ffi::Error::Internal(e.what());
    }
}
}  // namespace

extern "C" XLA_FFI_Error *curator_neighbors_ffi(XLA_FFI_CallFrame *frame) {
    // For fixed shapes and attributes every call enqueues the same sequence
    // on XLA's stream. All geometry-dependent work and status stay on device,
    // and XLA owns scratch, so this sequence can be captured and replayed.
    static const auto handler = ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
        .Attr<ffi::Span<const double>>("cutoffs")
        .Attr<ffi::Span<const int32_t>>("options")
        .Attr<int32_t>("pbc").RemainingRets()
        .To(search, {ffi::Traits::kCmdBufferCompatible});
    return handler->Call(frame);
}
