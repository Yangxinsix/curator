#include "messages.h"
#include <climits>
#include <xla/ffi/api/ffi.h>

namespace {
namespace ffi = xla::ffi;
using Type = ffi::DataType;
using Buffer = ffi::AnyBuffer;

bool matrix(Buffer b, int64_t rows, int64_t cols) {
    auto shape = b.dimensions();
    return b.element_type() == Type::F32 && shape.size() == 2 && shape[0] == rows && shape[1] == cols;
}

ffi::Error call(cudaStream_t stream, int32_t mask, Buffer s, Buffer v, Buffer w, Buffer u, Buffer ij,
                ffi::RemainingArgs extra, ffi::RemainingRets results) {
    const auto error = [] { return ffi::Error::InvalidArgument("Invalid PaiNN message buffers"); };
    if (mask < 0 || mask >= 16 || s.dimensions().size() != 2 || ij.dimensions().size() != 2) return error();
    const int64_t n = s.dimensions()[0], e = ij.dimensions()[0], f = s.dimensions()[1] / 3;
    const int bytes = ij.element_type() == Type::S32 ? 4 : ij.element_type() == Type::S64 ? 8 : 0;
    if (!bytes || f <= 0 || f > 256 || n < 1 || n > INT_MAX / (4*f) || e < 1 || e > INT_MAX / (3*f)
        || ij.dimensions()[1] != 2 || !matrix(s,n,3*f) || !matrix(v,n,3*f)
        || !matrix(w,e,3*f) || !matrix(u,e,3) || extra.size() != (mask ? 1 : 0)) return error();
    auto data = [](Buffer b) { return static_cast<float*>(b.untyped_data()); };
    float *out = nullptr, *bar = nullptr, *grad[4]{};
    if (!mask) {
        if (results.size() != 1) return error();
        auto y = results.get<Buffer>(0);
        if (!y || !matrix(**y,n,4*f)) return error();
        out = data(**y);
    } else {
        auto dy = extra.get<Buffer>(0);
        if (!dy || !matrix(*dy,n,4*f)) return error();
        bar = data(*dy);
        size_t next = 0;
        for (int k = 0; k < 4; ++k) {
            if (!(mask & (1<<k))) continue;
            if (next == results.size()) return error();
            auto g = results.get<Buffer>(next++);
            if (!g || !matrix(**g, k < 2 ? n : e, k < 3 ? 3*f : 3)) return error();
            grad[k] = data(**g);
        }
        if (next != results.size()) return error();
    }
    auto status = curator_painn_cuda(stream, n,e,f,bytes,data(s),data(v),data(w),data(u),
                                    ij.untyped_data(),out,bar,grad[0],grad[1],grad[2],grad[3]);
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}
}  // namespace

extern "C" XLA_FFI_Error* curator_painn_ffi(XLA_FFI_CallFrame* frame) {
    static const auto handler = ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>().Attr<int32_t>("mask")
        .Arg<Buffer>().Arg<Buffer>().Arg<Buffer>().Arg<Buffer>().Arg<Buffer>()
        .RemainingArgs().RemainingRets().To(call, {ffi::Traits::kCmdBufferCompatible});
    return handler->Call(frame);
}
