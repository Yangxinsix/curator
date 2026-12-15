#pragma once

#include "atom.h"
#include "neigh_list.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace curator {

// Single-rank, full directed lists. Fold periodic images only for message
// passing. The original image coordinates determine both dr and the virial.
class PjrtGraph {
 public:
  PjrtGraph(int max_atoms, int max_edges, bool fp64, double cutoff,
            std::vector<std::int32_t> type_z)
      : max_atoms_(max_atoms), max_edges_(max_edges), fp64_(fp64),
        cutsq_(cutoff * cutoff), type_z_(std::move(type_z))
  {
    // Keep the LAMMPS index and both flattened buffer lengths within the ABI.
    if (max_atoms < 1 || max_atoms > NEIGHMASK)
      throw std::runtime_error("Invalid PJRT max_atoms");
    constexpr auto limit = std::numeric_limits<std::int32_t>::max();
    if (max_edges < 1 || 2LL + max_atoms + 2LL * max_edges > limit ||
        max_atoms + 3LL * max_edges > limit)
      throw std::runtime_error("Invalid PJRT max_edges");
    if (!(cutoff > 0.0 && cutsq_ > 0.0 && std::isfinite(cutsq_)))
      throw std::runtime_error("Invalid PJRT cutoff");
    if (type_z_.size() < 2 || type_z_[0] != 0 ||
        std::any_of(type_z_.begin() + 1, type_z_.end(), [](int z) { return z < 1 || z > 118; }))
      throw std::runtime_error("Invalid PJRT type-to-atomic-number mapping");

    graph_.resize(2 + max_atoms + 2 * max_edges);
    images_.resize(max_edges);
    seen_.resize(max_atoms);
    force_.resize(max_atoms);
    if (fp64_) {
      dr64_.resize(3 * max_edges);
      out64_.resize(max_atoms + 3 * max_edges);
    } else {
      dr32_.resize(3 * max_edges);
      out32_.resize(max_atoms + 3 * max_edges);
    }
  }

  const std::int32_t *graph() const { return graph_.data(); }
  const void *dr() const
  {
    return fp64_ ? static_cast<const void *>(dr64_.data()) : dr32_.data();
  }
  void *result() { return fp64_ ? static_cast<void *>(out64_.data()) : out32_.data(); }

  double memory_usage() const
  {
    return bytes(graph_) + bytes(type_z_) + bytes(images_) + bytes(seen_) + bytes(force_) +
        bytes(atom_virial_) + bytes(tags_) + bytes(lookup_) + bytes(owners_) +
        bytes(dr32_) + bytes(dr64_) + bytes(out32_) + bytes(out64_);
  }

  void pack(LAMMPS_NS::Atom *atom, LAMMPS_NS::NeighList *list, bool rebuild)
  {
    packed_ = false;
    const int n = atom->nlocal;
    if (n < 0 || n > max_atoms_) throw std::runtime_error("PJRT max_atoms exceeded. Export with a larger --max-atoms.");
    if (atom->nghost < 0 || atom->nghost > NEIGHMASK - n || n + atom->nghost > atom->nmax)
      throw std::runtime_error("Invalid PJRT ghost count");
    if (!list || list->inum != n || list->gnum != 0 ||
        (n && (!list->ilist || !list->numneigh || !list->firstneigh)))
      throw std::runtime_error("PJRT requires one full neighbor row per owned atom");
    const int total = n + atom->nghost;
    if (total && (!atom->tag_enable || !atom->tag || !atom->type || !atom->x))
      throw std::runtime_error("PJRT requires atom IDs, species and positions");
    refresh_owners(atom, n, total, rebuild);
    for (int i = 0; i < total; ++i) {
      const int type = atom->type[i];
      if (type < 1 || static_cast<std::size_t>(type) >= type_z_.size() ||
          (i >= n && type != atom->type[owners_[i]]))
        throw std::runtime_error("Invalid PJRT atom type");
      const auto *x = atom->x[i];
      if (!x || !std::isfinite(x[0]) || !std::isfinite(x[1]) || !std::isfinite(x[2]))
        throw std::runtime_error("Nonfinite PJRT atom position");
      if (i < n) graph_[2 + i] = type_z_[type];
    }
    if (n < graph_[0]) std::fill_n(graph_.data() + 2 + n, graph_[0] - n, 0);
    if (fp64_) pack_edges(atom, list, n, total, dr64_.data());
    else pack_edges(atom, list, n, total, dr32_.data());
    graph_[0] = n;
    packed_ = true;
  }

  // All destinations are additive. A null tally pointer means unrequested.
  void scatter(LAMMPS_NS::Atom *atom, double *energy, double *atomic_energies,
               double *virial, double **atomic_virials)
  {
    if (!packed_ || atom->nlocal != graph_[0] ||
        atom->nghost != static_cast<int>(owners_.size()) - graph_[0] || (atom->nlocal && !atom->f))
      throw std::runtime_error("PJRT scatter requires a matching packed graph");
    if (fp64_) scatter_impl(atom, energy, atomic_energies, virial, atomic_virials, out64_.data());
    else scatter_impl(atom, energy, atomic_energies, virial, atomic_virials, out32_.data());
  }

 private:
  using Tag = LAMMPS_NS::tagint;
  using Force = std::array<double, 3>;
  using Virial = std::array<double, 6>;

  template <typename T> static double bytes(const std::vector<T> &v)
  {
    return static_cast<double>(v.capacity()) * sizeof(T);
  }

  void refresh_owners(LAMMPS_NS::Atom *atom, int n, int total, bool rebuild)
  {
    // An atom sort can change the meaning of every slot at constant capacity.
    // The usual step needs only a contiguous comparison, no lookup or hashing.
    if (!rebuild && cached_n_ == n && tags_.size() == static_cast<std::size_t>(total) &&
        (!total || std::equal(tags_.begin(), tags_.end(), atom->tag))) return;
    cached_n_ = -1;
    owners_.resize(total);
    lookup_.resize(n);
    for (int i = 0; i < n; ++i) {
      owners_[i] = i;
      lookup_[i] = {atom->tag[i], i};
    }
    std::sort(lookup_.begin(), lookup_.end());
    for (int i = 0; i < n; ++i)
      if (lookup_[i].first <= 0 || (i && lookup_[i-1].first == lookup_[i].first))
        throw std::runtime_error("PJRT requires unique positive owned atom IDs");
    for (int i = n; i < total; ++i) {
      const auto id = atom->tag[i];
      const auto it = std::lower_bound(lookup_.begin(), lookup_.end(), id,
                                      [](const auto &row, Tag tag) { return row.first < tag; });
      if (it == lookup_.end() || it->first != id)
        throw std::runtime_error("PJRT ghost atom has no local owner");
      owners_[i] = it->second;
    }
    tags_.resize(total);
    if (total) std::copy_n(atom->tag, total, tags_.data());
    cached_n_ = n;
  }

  template <typename T>
  void pack_edges(LAMMPS_NS::Atom *atom, LAMMPS_NS::NeighList *list, int n, int total, T *dr)
  {
    auto *edge = graph_.data() + 2 + max_atoms_;
    std::fill_n(seen_.begin(), n, 0);
    int m = 0;
    for (int row = 0; row < n; ++row) {
      const int i = list->ilist[row];
      if (i < 0 || i >= n || seen_[i])
        throw std::runtime_error("Invalid or duplicate PJRT neighbor center");
      seen_[i] = 1;
      const auto *xi = atom->x[i];
      const int count = list->numneigh[i];
      const auto *neighbors = list->firstneigh[i];
      if (count < 0 || (count && !neighbors)) throw std::runtime_error("Invalid PJRT neighbor row");
      for (int k = 0; k < count; ++k) {
        const int j = neighbors[k];
        if ((j & NEIGHMASK) != j || j >= total)
          throw std::runtime_error("Invalid PJRT neighbor index or unsupported special bond");
        const auto *xj = atom->x[j];
        const double x = xj[0] - xi[0], y = xj[1] - xi[1], z = xj[2] - xi[2];
        const double rsq = x*x + y*y + z*z;
        if (!std::isfinite(rsq)) throw std::runtime_error("Nonfinite PJRT neighbor distance");
        if (rsq >= cutsq_) continue;
        if (rsq < std::numeric_limits<T>::min() || rsq > std::numeric_limits<T>::max())
          throw std::runtime_error("Zero or unrepresentable PJRT neighbor distance");
        if (m == max_edges_)
          throw std::runtime_error("PJRT max_edges exceeded. Export with a larger --max-edges.");
        edge[2*m] = i;
        edge[2*m+1] = owners_[j];
        images_[m] = j;
        dr[3*m] = static_cast<T>(x);
        dr[3*m+1] = static_cast<T>(y);
        dr[3*m+2] = static_cast<T>(z);
        ++m;
      }
    }
    if (m < graph_[1]) {
      std::fill(edge + 2*m, edge + 2*graph_[1], 0);
      std::fill(dr + 3*m, dr + 3*graph_[1], T{});
    }
    graph_[1] = m;
  }

  static void finite(double value)
  {
    if (!std::isfinite(value)) throw std::runtime_error("Nonfinite PJRT result or tally overflow");
  }

  template <typename T>
  void scatter_impl(LAMMPS_NS::Atom *atom, double *energy, double *eatom, double *virial,
                    double **vatom, const T *output)
  {
    const int n = graph_[0], m = graph_[1];
    const auto *edge = graph_.data() + 2 + max_atoms_;
    const T *gradient = output + max_atoms_;
    std::fill_n(force_.begin(), n, Force{});
    if (vatom) atom_virial_.assign(n, Virial{});
    Virial sum{};
    for (int e = 0; e < m; ++e) {
      const int i = edge[2*e], j = edge[2*e+1];
      const double fx = gradient[3*e], fy = gradient[3*e+1], fz = gradient[3*e+2];
      if (i != j) {
        force_[i][0] += fx; force_[i][1] += fy; force_[i][2] += fz;
        force_[j][0] -= fx; force_[j][1] -= fy; force_[j][2] -= fz;
      } else {
        // Equal and opposite forces on a periodic self-image cancel exactly.
        finite(fx); finite(fy); finite(fz);
      }
      if (!virial && !vatom) continue;
      // Match the double precision LAMMPS tally even with an FP32 network.
      const auto *a = atom->x[i], *b = atom->x[images_[e]];
      const double x = b[0] - a[0], y = b[1] - a[1], z = b[2] - a[2];
      const Virial value = {-x*fx, -y*fy, -z*fz, -x*fy, -x*fz, -y*fz};
      for (int k = 0; k < 6; ++k) {
        if (virial) sum[k] += value[k];
        if (vatom) {
          atom_virial_[i][k] += 0.5 * value[k];
          atom_virial_[j][k] += 0.5 * value[k];
        }
      }
    }

    // Validate every live value and the additive destination before committing
    // anything, so a failed inference cannot partially update a LAMMPS step.
    double total = 0.0;
    for (int i = 0; i < n; ++i) {
      if (!atom->f[i] || (vatom && !vatom[i]))
        throw std::runtime_error("Invalid PJRT force or virial array");
      finite(output[i]);
      if (energy) total += output[i];
      if (eatom) finite(eatom[i] + output[i]);
      for (int k = 0; k < 3; ++k) finite(atom->f[i][k] + force_[i][k]);
      if (vatom)
        for (int k = 0; k < 6; ++k) finite(vatom[i][k] + atom_virial_[i][k]);
    }
    if (energy) finite(*energy + total);
    if (virial)
      for (int k = 0; k < 6; ++k) finite(virial[k] + sum[k]);

    if (energy) *energy += total;
    if (virial)
      for (int k = 0; k < 6; ++k) virial[k] += sum[k];
    for (int i = 0; i < n; ++i) {
      if (eatom) eatom[i] += output[i];
      for (int k = 0; k < 3; ++k) atom->f[i][k] += force_[i][k];
      if (vatom)
        for (int k = 0; k < 6; ++k) vatom[i][k] += atom_virial_[i][k];
    }
  }

  int max_atoms_, max_edges_;
  bool fp64_, packed_ = false;
  double cutsq_;
  std::vector<std::int32_t> type_z_, graph_;
  std::vector<int> images_, owners_;
  std::vector<unsigned char> seen_;
  std::vector<Force> force_;
  std::vector<Virial> atom_virial_;
  int cached_n_ = -1;
  std::vector<Tag> tags_;
  std::vector<std::pair<Tag, int>> lookup_;
  std::vector<float> dr32_, out32_;
  std::vector<double> dr64_, out64_;
};

}  // namespace curator
