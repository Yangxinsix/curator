#pragma once

#include "pjrt_c_api.h"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

namespace curator::pjrt {

// PJRT defines explicit ABI sizes which can exclude trailing C++ struct padding.
#define PJRT_ARGS(T) ::curator::pjrt::make_args<T>(T##_STRUCT_SIZE)
template <class T>
T make_args(std::size_t size) {
  T args{};
  args.struct_size = size;
  return args;
}

inline void discard(const PJRT_Api *api, PJRT_Error *error) noexcept {
  if (!error) return;
  auto args = PJRT_ARGS(PJRT_Error_Destroy_Args);
  args.error = error;
  api->PJRT_Error_Destroy(&args);
}

inline void check(const PJRT_Api *api, PJRT_Error *error, const char *operation) {
  if (!error) return;
  auto release = [api](PJRT_Error *e) { discard(api, e); };
  std::unique_ptr<PJRT_Error, decltype(release)> owner(error, release);
  auto args = PJRT_ARGS(PJRT_Error_Message_Args);
  args.error = error;
  api->PJRT_Error_Message(&args);
  throw std::runtime_error(std::string(operation) + ": " +
                           (args.message ? std::string(args.message, args.message_size)
                                         : "unknown PJRT error"));
}

struct Release {
  const PJRT_Api *api;

  void operator()(PJRT_Client *client) const noexcept {
    auto args = PJRT_ARGS(PJRT_Client_Destroy_Args);
    args.client = client;
    discard(api, api->PJRT_Client_Destroy(&args));
  }

  void operator()(PJRT_LoadedExecutable *executable) const noexcept {
    auto args = PJRT_ARGS(PJRT_LoadedExecutable_Destroy_Args);
    args.executable = executable;
    discard(api, api->PJRT_LoadedExecutable_Destroy(&args));
  }

  void operator()(PJRT_Executable *executable) const noexcept {
    auto args = PJRT_ARGS(PJRT_Executable_Destroy_Args);
    args.executable = executable;
    discard(api, api->PJRT_Executable_Destroy(&args));
  }

  void operator()(PJRT_Buffer *buffer) const noexcept {
    auto args = PJRT_ARGS(PJRT_Buffer_Destroy_Args);
    args.buffer = buffer;
    discard(api, api->PJRT_Buffer_Destroy(&args));
  }

  void operator()(PJRT_Event *event) const noexcept {
    auto args = PJRT_ARGS(PJRT_Event_Destroy_Args);
    args.event = event;
    discard(api, api->PJRT_Event_Destroy(&args));
  }
};

template <class T>
using Handle = std::unique_ptr<T, Release>;

}  // namespace curator::pjrt
