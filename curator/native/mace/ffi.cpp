#include "compact.h"
#include <climits>
#include <xla/ffi/api/ffi.h>

namespace {
namespace ffi = xla::ffi;
using Vector = ffi::BufferR1<ffi::S32>;
using Flag = ffi::BufferR0<ffi::PRED>;

ffi::Error compact(cudaStream_t stream, ffi::AnyBuffer rows, ffi::Result<Vector> representatives,
                   ffi::Result<Vector> indices, ffi::Result<Flag> fits, ffi::Result<Vector> scratch) {
    const auto shape = rows.dimensions();
    const auto type = rows.element_type();
    const int words = type == ffi::F32 ? 1 : type == ffi::F64 ? 2 : 0;
    const int64_t capacity = representatives->dimensions()[0];
    if (!words || shape.size() != 2 || shape[0] < 0 || shape[0] > INT_MAX ||
        shape[1] <= 0 || shape[1] > INT_MAX/words || indices->dimensions()[0] != shape[0] ||
        capacity < 0 || capacity > INT_MAX)
        return ffi::Error::InvalidArgument("Invalid row compaction buffers");
    const auto status = curator_mace_compact(
        stream, shape[0], words*shape[1], capacity, rows.untyped_data(), representatives->typed_data(),
        indices->typed_data(), fits->typed_data(), scratch->typed_data(), scratch->dimensions()[0]);
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}
}  // namespace

extern "C" XLA_FFI_Error* curator_mace_ffi(XLA_FFI_CallFrame* frame) {
    static const auto handler = ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<ffi::AnyBuffer>()
        .Ret<Vector>().Ret<Vector>().Ret<Flag>().Ret<Vector>()
        .To(compact, {ffi::Traits::kCmdBufferCompatible});
    return handler->Call(frame);
}
