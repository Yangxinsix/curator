#pragma once

#include "comm.h"

#include <algorithm>
#include <climits>

namespace curator {
namespace halo {
namespace detail {

struct HostRows {
  LAMMPS_NS::Pair *owner;
  double *values;
  int width;
};

// Share one active exchange per thread across pair styles and translation
// units. Never put a borrowed host buffer on a pair copied by Kokkos.
inline HostRows &active()
{
  static thread_local HostRows rows{};
  return rows;
}

}  // namespace detail

// CommBrick may forward ghosts received in earlier swaps. Reverse swaps
// accumulate their adjoints in the opposite order using the same rows.
// Empty ranks still participate. Leave error reporting to the pair style.
inline bool exchange(LAMMPS_NS::Pair *pair, LAMMPS_NS::Comm *comm, double *rows,
                     int ntotal, int width, bool reverse)
{
  auto &active = detail::active();
  if (!pair || !comm || comm->style != LAMMPS_NS::Comm::BRICK || active.owner ||
      ntotal < 0 || (ntotal && !rows) || width <= 0 || ntotal > INT_MAX / width)
    return false;

  struct Reset {
    detail::HostRows &state;
    ~Reset() { state = {}; }
  } reset{active};
  active = {pair, rows, width};
  if (reverse) comm->reverse_comm(pair, width);
  else comm->forward_comm(pair, width);
  return true;
}

inline int pack_forward(LAMMPS_NS::Pair *pair, int n, const int *indices, double *buf)
{
  const auto &rows = detail::active();
  if (rows.owner != pair || !n) return 0;
  const int width = rows.width;
  for (int i = 0; i < n; ++i)
    std::copy_n(rows.values + indices[i] * width, width, buf + i * width);
  return n * width;
}

inline void unpack_forward(LAMMPS_NS::Pair *pair, int n, int first, const double *buf)
{
  const auto &rows = detail::active();
  if (rows.owner != pair || !n) return;
  std::copy_n(buf, n * rows.width, rows.values + first * rows.width);
}

inline int pack_reverse(LAMMPS_NS::Pair *pair, int n, int first, double *buf)
{
  const auto &rows = detail::active();
  if (rows.owner != pair || !n) return 0;
  std::copy_n(rows.values + first * rows.width, n * rows.width, buf);
  return n * rows.width;
}

inline void unpack_reverse(LAMMPS_NS::Pair *pair, int n, const int *indices, const double *buf)
{
  const auto &rows = detail::active();
  if (rows.owner != pair || !n) return;
  for (int i = 0; i < n; ++i) {
    double *target = rows.values + indices[i] * rows.width;
    for (int j = 0; j < rows.width; ++j) target[j] += *buf++;
  }
}

}  // namespace halo
}  // namespace curator
