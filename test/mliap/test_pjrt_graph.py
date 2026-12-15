"""CPU checks of the PJRT graph ABI and LAMMPS tallies without a PJRT plugin."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_pjrt_graph(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++17 compiler required")
    # Supply only the fields touched by the helper. No LAMMPS or MPI install
    # is needed to test malformed lists, sparse tags and failed inference.
    (tmp_path / "atom.h").write_text("""
        #include <cstdint>
        #define NEIGHMASK 0x1FFFFFFF
        namespace LAMMPS_NS {
        using tagint = std::int64_t;
        struct Atom {
          int nlocal, nghost, nmax, tag_enable;
          tagint *tag;
          int *type;
          double **x, **f;
        };
        }
    """)
    (tmp_path / "neigh_list.h").write_text("""
        namespace LAMMPS_NS {
        struct NeighList {
          int inum, gnum, *ilist, *numneigh, **firstneigh;
        };
        }
    """)
    include = Path(__file__).resolve().parents[2] / "interface" / "pjrt"
    exe = tmp_path / "graph"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
         "-I", tmp_path, "-I", include, "-x", "c++", "-", "-o", exe],
        input=_PROBE, text=True, check=True,
    )
    subprocess.run([exe], cwd=tmp_path, check=True)


_PROBE = r"""
#include "curator_pjrt_graph.h"
#include <cassert>
#include <climits>
#include <string>
#include <type_traits>

using curator::PjrtGraph;

template <typename F>
void rejects(const char *match, F operation) {
  try {
    operation();
    assert(false);
  } catch (const std::runtime_error &e) {
    assert(std::string(e.what()).find(match) != std::string::npos);
  }
}

template <typename T>
void check() {
  constexpr bool fp64 = std::is_same_v<T, double>;
  constexpr int N = 4, M = 5;
  constexpr auto big = (1LL << 42) + 7;
  LAMMPS_NS::tagint tags[] = {big, 7, 7, big, big, big};
  int types[] = {1, 2, 2, 1, 1, 1};
  double pos[][3] = {{}, {5,0,0}, {1,2,3}, {4,-2,-3}, {0,1,0}, {0,-1,0}};
  double *x[] = {pos[0], pos[1], pos[2], pos[3], pos[4], pos[5]};
  double f0[] = {1,2,3}, f1[] = {4,5,6}, *f[] = {f0,f1};
  LAMMPS_NS::Atom atom{2,4,6,1,tags,types,x,f};
  int order[] = {1,0}, count[] = {4,2}, r0[] = {1,2,4,5}, r1[] = {0,3};
  int *rows[] = {r0,r1};
  LAMMPS_NS::NeighList list{2,0,order,count,rows};
  PjrtGraph graph(N, M, fp64, 5, {0,8,1});
  auto pack = [&] { graph.pack(&atom, &list, false); };

  // Two periodic images of atom 0 are self edges. The direct pair lies
  // exactly on the cutoff and must be absent in both directions.
  graph.pack(&atom, &list, true);
  const auto *ids = graph.graph();
  const auto *dr = static_cast<const T *>(graph.dr());
  auto *out = static_cast<T *>(graph.result());
  const int expected[] = {2,4, 8,1,0,0, 1,0, 0,1, 0,0, 0,0, 0,0};
  const T disp[] = {-1,-2,-3, 1,2,3, 0,1,0, 0,-1,0, 0,0,0};
  assert(std::equal(ids, ids + 2+N+2*M, expected));
  assert(std::equal(dr, dr + 3*M, disp));

  // Padded rows may contain arbitrary data. Never apply an energy or
  // gradient for one of these rows. Tallies must preserve existing values.
  std::fill_n(out, N+3*M, std::numeric_limits<T>::quiet_NaN());
  out[0] = 1.5;
  out[1] = -0.5;
  const T grad[] = {1,2,3, 4,6,8, 7,8,9, 12,-1,11};
  std::copy_n(grad, 12, out+N);
  double energy = 3, eatom[] = {2,2}, virial[6] = {1};
  double v0[6] = {1}, v1[6] = {}, *vatom[] = {v0,v1};
  auto scatter = [&] { graph.scatter(&atom, &energy, eatom, virial, vatom); };
  scatter();
  assert(energy == 4 && eatom[0] == 3.5 && eatom[1] == 1.5);
  const double normal[] = {-3,-8,-15,-4,-5,-10}, self[] = {0,-9,0,0,0,2};
  for (int k = 0; k < 3; ++k) {
    assert(f0[k] == 4 + 2*k && f1[k] == 1);
  }
  for (int k = 0; k < 6; ++k) {
    assert(v0[k] == (k == 0) + 0.5*normal[k] + self[k]);
    assert(v1[k] == 0.5*normal[k]);
    assert(virial[k] == v0[k] + v1[k]);
  }
  const auto bytes = graph.memory_usage();
  pack();
  graph.scatter(&atom, nullptr, nullptr, nullptr, nullptr);
  assert(energy == 4 && f0[0] == 7 && f1[0] == -2);
  assert(graph.memory_usage() == bytes && graph.dr() == dr && graph.graph() == ids && graph.result() == out);

  for (int bad : {1, N, N+11}) {
    const T saved = out[bad];
    out[bad] = std::numeric_limits<T>::infinity();
    rejects("Nonfinite", scatter);
    assert(energy == 4 && eatom[0] == 3.5 && f0[0] == 7 && f1[0] == -2);
    assert(virial[0] == -2 && v0[0] == -0.5);
    out[bad] = saved;
  }
  if (fp64) {
    out[0] = out[1] = std::numeric_limits<T>::max();
    rejects("overflow", scatter);
    assert(energy == 4 && f0[0] == 7);
    out[0] = 1.5;
    out[1] = -0.5;
  }

  // Same slot counts and no neighbor rebuild, but the owned order changed.
  std::swap(tags[0], tags[1]);
  std::swap(types[0], types[1]);
  pack();
  const int reordered[] = {2,4, 1,8,0,0, 1,1, 0,0, 0,1, 0,1, 0,0};
  assert(std::equal(ids, ids + 2+N+2*M, reordered));
  std::swap(tags[0], tags[1]);
  std::swap(types[0], types[1]);

  // A pair just inside cutoff may round to cutoff in FP32. The list mask
  // and the LAMMPS virial must use the original double displacement.
  count[0] = count[1] = 1;
  pos[1][0] = std::nextafter(5., 0.);
  pack();
  assert(ids[1] == 2);
  double v[6] = {};
  graph.scatter(&atom, nullptr, nullptr, v, nullptr);
  assert(v[0] == pos[1][0] - 4*pos[1][0]);
  pos[1][0] = 5;
  pack();
  assert(ids[0] == 2 && ids[1] == 0);
  for (int k = 0; k < 2*M; ++k) assert(ids[2+N+k] == 0);
  for (int k = 0; k < 3*M; ++k) assert(dr[k] == 0);
  std::fill_n(out+N, 3*M, std::numeric_limits<T>::quiet_NaN());
  const auto prior = f0[0];
  scatter();
  assert(energy == 5 && f0[0] == prior);

  count[0] = 4;
  count[1] = 2;
  rejects("max_atoms", [&] { PjrtGraph(1,M,fp64,5,{0,8,1}).pack(&atom,&list,true); });
  rejects("max_edges", [&] { PjrtGraph(N,3,fp64,5,{0,8,1}).pack(&atom,&list,true); });
  auto invalid = [&](auto &field, auto value, const char *message) {
    const auto old = field;
    field = value;
    rejects(message, pack);
    rejects("matching", scatter);
    field = old;
  };
  invalid(tags[0], 7, "unique");
  invalid(tags[3], 11, "owner");
  invalid(types[2], 1, "type");
  invalid(atom.nghost, 5, "ghost count");
  invalid(order[0], 0, "center");
  invalid(r0[0], 1<<30, "special bond");
  invalid(r0[0], 6, "index");
  invalid(r0[0], -1, "index");
  invalid(r0[0], 0, "Zero");
  invalid(pos[0][0], std::numeric_limits<double>::infinity(), "position");
  invalid(pos[0][0], std::numeric_limits<double>::max(), "distance");

  atom.nlocal = atom.nghost = list.inum = 0;
  pack();
  scatter();
  assert(energy == 5 && ids[0] == 0 && ids[1] == 0 && ids[2] == 0 && ids[3] == 0);
}

template <typename T>
void check_distributed() {
  constexpr bool fp64 = std::is_same_v<T, double>;
  constexpr int N = 4, M = 2;
  int types[] = {1,2,1}, order[] = {0}, count[] = {2}, row[] = {1,2}, *rows[] = {row};
  double a[3] = {}, b[] = {1,2,3}, skin[] = {5,0,0}, *x[] = {a,b,skin};
  double fa[3] = {}, fb[3] = {}, fs[3] = {}, *f[] = {fa,fb,fs};
  double va[6] = {}, vb[6] = {}, vs[6] = {}, *vatom[] = {va,vb,vs};
  // Rank A owns one atom, has no ID map, and sees two remote ghosts.
  LAMMPS_NS::Atom atom{1,2,3,0,nullptr,types,x,f};
  LAMMPS_NS::NeighList list{1,0,order,count,rows};
  PjrtGraph graph(N,M,fp64,5,{0,8,1},true);
  rejects("max_atoms", [&] { PjrtGraph(2,M,fp64,5,{0,8,1},true).pack(&atom,&list,true); });
  auto pack = [&] { graph.pack(&atom,&list,false); };
  pack();
  const auto *ids = graph.graph();
  const auto *dr = static_cast<const T *>(graph.dr());
  auto *out = static_cast<T *>(graph.result());
  const int first[] = {1,1, 8,1,8,0, 0,1, 0,0};
  assert(std::equal(ids, ids + 2+N+2*M, first));
  assert(dr[0] == 1 && dr[1] == 2 && dr[2] == 3);

  // Ghost rows are graph inputs, never extra site energies.
  std::fill_n(out, N+3*M, std::numeric_limits<T>::quiet_NaN());
  out[0] = 1.5;
  out[N] = 4; out[N+1] = 6; out[N+2] = 8;
  double energy = 3, eatom[] = {2,2,7}, v[6] = {};
  auto scatter = [&] { graph.scatter(&atom,&energy,eatom,v,vatom); };
  scatter();
  assert(energy == 4.5 && eatom[0] == 3.5 && eatom[1] == 2 && eatom[2] == 7);
  const double first_v[] = {-4,-12,-24,-6,-8,-16};
  for (int k=0; k<3; ++k) assert(fa[k] == out[N+k] && fb[k] == -fa[k] && fs[k] == 0);
  for (int k=0; k<6; ++k)
    assert(v[k] == first_v[k] && va[k] == v[k]/2 && vb[k] == va[k] && vs[k] == 0);

  // A bad ghost destination must not commit any of the local tallies.
  vb[5] = std::numeric_limits<double>::infinity();
  rejects("Nonfinite", scatter);
  vb[5] = first_v[5]/2;
  if (fp64) {
    out[N] = std::numeric_limits<T>::max();
    fb[0] = -std::numeric_limits<double>::max();
    rejects("overflow", scatter);
    out[N] = 4; fb[0] = -4;
  }
  assert(energy == 4.5 && eatom[0] == 3.5 && fa[0] == 4 && v[0] == -4 && va[0] == -2);

  // Ghost reordering at constant capacity changes both species and j.
  std::swap(x[1],x[2]); std::swap(types[1],types[2]);
  pack();
  assert(ids[3] == 8 && ids[4] == 1 && ids[3+N] == 2);
  std::swap(x[1],x[2]); std::swap(types[1],types[2]);

  // Rank B emits the reverse edge. Swapping force and virial destinations
  // simulates adding ghost contributions back to their physical owners.
  atom.nghost = 1;
  rejects("matching", scatter);
  count[0] = 1;
  std::swap(x[0],x[1]); std::swap(types[0],types[1]);
  std::swap(f[0],f[1]); std::swap(vatom[0],vatom[1]);
  pack();
  const int second[] = {1,1, 1,8,0,0, 0,1, 0,0};
  assert(std::equal(ids, ids + 2+N+2*M, second));
  assert(dr[0] == -1 && dr[1] == -2 && dr[2] == -3);
  out[0] = -0.5;
  out[N] = 1; out[N+1] = 2; out[N+2] = 3;
  graph.scatter(&atom,&energy,eatom+1,v,vatom);
  assert(energy == 4 && eatom[0] == 3.5 && eatom[1] == 1.5 && eatom[2] == 7);
  const double total_v[] = {-3,-8,-15,-4,-5,-10};
  for (int k=0; k<3; ++k) assert(fa[k] == 3+k && fb[k] == -fa[k]);
  for (int k=0; k<6; ++k)
    assert(v[k] == total_v[k] && va[k] == v[k]/2 && vb[k] == va[k]);

  // A rank may retain ghost rows after its last owned atom migrates.
  atom.nlocal = list.inum = 0;
  atom.nghost = 2;
  atom.f = nullptr;
  std::fill_n(out, N+3*M, std::numeric_limits<T>::quiet_NaN());
  pack();
  scatter();
  assert(ids[0] == 0 && ids[1] == 0 && ids[2] == 1 && ids[3] == 8 && energy == 4);
  for (int k=0; k<3*M; ++k) assert(dr[k] == 0);
  atom.nghost = 0;
  pack();
  scatter();
  for (int k=0; k<2+N+2*M; ++k) assert(ids[k] == 0);

  // Recovery after a partial pack must not expose stale species or edges.
  atom.nlocal = list.inum = 1;
  atom.nghost = 2;
  count[0] = 2; row[1] = 3;
  rejects("index", pack);
  rejects("matching", scatter);
  atom.nlocal = list.inum = atom.nghost = 0;
  pack();
  for (int k=0; k<2+N+2*M; ++k) assert(ids[k] == 0);
  for (int k=0; k<3*M; ++k) assert(dr[k] == 0);
}

int main() {
  rejects("max_atoms", [] { PjrtGraph(NEIGHMASK+1, 1, false, 1, {0,1}); });
  rejects("max_edges", [] { PjrtGraph(1, INT_MAX/3+1, true, 1, {0,1}); });
  check<float>();
  check<double>();
  check_distributed<float>();
  check_distributed<double>();
}
"""
