#pragma once

#include "atom.h"
#include "curator_halo.h"
#include "curator_pjrt_halo.h"

#include <algorithm>
#include <climits>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace curator {

// XLA can execute an FFI call on any of its threads. LAMMPS initializes MPI
// on the timestep thread, so that thread services every CommBrick operation.
// A single persistent worker drives PJRT, including its completion event.
class PjrtHalo final : public HaloExchange {
 public:
  PjrtHalo(LAMMPS_NS::Pair *pair, LAMMPS_NS::Comm *comm, LAMMPS_NS::Atom *atom, int capacity,
           int max_width)
      : pair_(pair), comm_(comm), atom_(atom), capacity_(capacity), max_width_(max_width),
        worker_([this] { execute(); }) {}

  ~PjrtHalo() override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    ready_.notify_all();
    worker_.join();
  }

  void run(std::function<void()> task) {
    HaloScope scope(*this, true);
    std::unique_lock<std::mutex> lock(mutex_);
    failure_ = nullptr;
    task_ = std::move(task);
    ready_.notify_all();
    while (task_) {
      ready_.wait(lock, [this] { return request_ || !task_; });
      if (!request_) break;
      try {
        service(*request_);
      } catch (...) {
        request_->error = std::current_exception();
      }
      request_ = nullptr;
      ready_.notify_all();
    }
    if (failure_) std::rethrow_exception(failure_);
  }

  double memory_usage() const { return rows_.capacity() * sizeof(double); }

 private:
  struct Request {
    bool reverse;
    const void *src;
    void *dst;
    int width;
    bool fp64;
    std::exception_ptr error;
  };

  void execute() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      ready_.wait(lock, [this] { return stop_ || task_; });
      if (stop_) return;
      lock.unlock();
      std::exception_ptr error;
      try {
        task_();
      } catch (...) {
        error = std::current_exception();
      }
      lock.lock();
      failure_ = error;
      task_ = nullptr;
      ready_.notify_all();
    }
  }

  // HaloScope serializes FFI calls. Hold the caller here until MPI has
  // consumed the borrowed input and written the complete output buffer.
  void exchange(bool reverse, const void *src, void *dst,
                int capacity, int width, bool fp64) override {
    if (capacity != capacity_ || width <= 0 || width > max_width_ || capacity > INT_MAX / width)
      throw std::runtime_error("Invalid PJRT halo dimensions");
    Request request{reverse, src, dst, width, fp64, {}};
    std::unique_lock<std::mutex> lock(mutex_);
    if (!task_ || request_) throw std::runtime_error("Unexpected PJRT halo exchange");
    request_ = &request;
    ready_.notify_all();
    ready_.wait(lock, [this] { return !request_; });
    if (request.error) std::rethrow_exception(request.error);
  }

  void service(const Request &request) {
    const int owned = atom_->nlocal;
    const int total = owned + atom_->nghost;
    if (total > capacity_) throw std::runtime_error("PJRT halo exceeds max_atoms");
    const int width = request.width;
    const int input = (request.reverse ? total : owned) * width;
    const int output = (request.reverse ? owned : total) * width;
    // LAMMPS host communication uses doubles. Reuse the FFI result itself
    // for FP64 and keep one conversion buffer for FP32 across timesteps.
    auto *rows = static_cast<double *>(request.dst);
    if (request.fp64) {
      std::copy_n(static_cast<const double *>(request.src), input, rows);
    } else {
      rows_.resize(static_cast<std::size_t>(total) * width);
      rows = rows_.data();
      std::copy_n(static_cast<const float *>(request.src), input, rows);
    }
    if (!halo::exchange(pair_, comm_, rows, total, width, request.reverse))
      throw std::runtime_error("Curator PJRT requires brick halo communication");
    if (request.fp64) {
      std::fill(rows + output, rows + capacity_ * width, 0.0);
    } else {
      auto *dst = static_cast<float *>(request.dst);
      std::copy_n(rows, output, dst);
      std::fill(dst + output, dst + capacity_ * width, 0.0f);
    }
  }

  LAMMPS_NS::Pair *pair_;
  LAMMPS_NS::Comm *comm_;
  LAMMPS_NS::Atom *atom_;
  const int capacity_, max_width_;
  std::vector<double> rows_;
  std::mutex mutex_;
  std::condition_variable ready_;
  bool stop_ = false;
  std::function<void()> task_;
  std::exception_ptr failure_;
  Request *request_ = nullptr;
  std::thread worker_;  // Construct last, once all state is ready.
};

}  // namespace curator
