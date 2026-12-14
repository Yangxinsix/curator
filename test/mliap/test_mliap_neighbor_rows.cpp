/* Standalone CPU regression, SRC=<lammps>/src and BUILD=<shared CPU build>.
   mpicxx -std=c++17 -DOMPI_SKIP_MPICXX -DLAMMPS_SMALLBIG -fvisibility=hidden \
     -Iinterface/ML-IAP -I"$SRC" -I"$SRC/ML-IAP" interface/ML-IAP/mliap_data.cpp \
     test/mliap/test_mliap_neighbor_rows.cpp -L"$BUILD" -Wl,-rpath,"$BUILD" -llammps -o /tmp/rows
   CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /tmp/rows
*/

#include "atom.h"
#include "input.h"
#include "memory.h"
#include "mliap_data.h"
#include "mliap_descriptor.h"
#include "mliap_model_linear.h"
#include "neigh_list.h"

#include <array>
#include <cassert>
#include <initializer_list>
#include <string>

using namespace LAMMPS_NS;

struct Descriptor : MLIAPDescriptor {
  explicit Descriptor(LAMMPS *lmp) : Pointers(lmp), MLIAPDescriptor(lmp)
  {
    nelements = ndescriptors = 1;
    memory->create(cutsq, 1, 1, "test:cutsq");
    cutsq[0][0] = 16.0;
  }
  void compute_descriptors(MLIAPData *) override {}
  void compute_forces(MLIAPData *) override {}
  void compute_force_gradients(MLIAPData *) override {}
  void compute_descriptor_gradients(MLIAPData *) override {}
  void init() override {}
};

static void test_rows()
{
  LAMMPS::argv args{"rows", "-log", "none", "-screen", "none"};
  LAMMPS lmp(args, MPI_COMM_SELF);
  lmp.input->one("region cell block 0 10 0 10 0 10");
  lmp.input->one("create_box 1 cell");
  for (int x : {1, 2, 3, 9, 4})
    lmp.input->one("create_atoms 1 single " + std::to_string(x) + " 1 1 units box");

  Descriptor descriptor(&lmp);
  MLIAPModelLinear model(&lmp);
  model.set_ndescriptors(1);
  int map[] = {-1, 0};
  MLIAPData data(&lmp, -1, map, &model, &descriptor);
  NeighList list(&lmp);
  constexpr int flag = 1 << SBBITS;
  int order[] = {2, 0, 3, 1, 4};
  int raw[][4] = {{flag | 2, 4, 1}, {4, 2}, {3, flag | 1, 0, 4}, {0}, {1, 2}};
  int *neighbors[] = {raw[0], raw[1], raw[2], raw[3], raw[4]};
  list.copy = 1;  // borrowed arrays
  list.ilist = order;
  list.firstneigh = neighbors;

  using Rows = std::initializer_list<std::initializer_list<int>>;
  auto check = [&](std::array<int, 5> counts, Rows expected) {
    lmp.atom->nlocal = list.inum ? 4 : 0;
    lmp.atom->nghost = list.inum ? 1 : 0;
    list.numneigh = counts.data();
    data.generate_neighdata(&list);
    assert(data.natomneigh == static_cast<int>(expected.size()));
    int ii = 0, ij = 0;
    for (auto row : expected) {
      assert(data.numneighs[ii] == static_cast<int>(row.size()));
      if (data.npairs) assert(data.lmp_firstneigh[ii] == data.lmp_firstneigh[0] + ij);
      int jj = 0;
      for (int j : row) {
        assert(data.lmp_firstneigh[ii][jj] == j);
        assert(data.jatoms[ij] == (j & NEIGHMASK));
        assert(data.pair_i[ij] == order[ii]);
        ++ij;
        ++jj;
      }
      ++ii;
    }
    assert(data.npairs == ij);
  };

  check({}, {});
  list.inum = 4;
  check({}, {{}, {}, {}, {}});
  const double before = data.memory_usage();
  check({1, 0, 1}, {{}, {flag | 2}, {}, {}});  // atom 3 lies outside the cutoff
  assert(data.memory_usage() - before == 4 * sizeof(int) + 3 * sizeof(double));

  // Grow the pair count while shrinking the row count, then reuse both capacities.
  list.inum = 2;
  check({3, 0, 4}, {{flag | 1, 0, 4}, {flag | 2, 4, 1}});
  list.inum = 4;
  check({1, 2, 2, 1}, {{flag | 1}, {flag | 2}, {}, {4, 2}});
  check({2, 1, 2, 1}, {{flag | 1}, {flag | 2, 4}, {}, {4}});
  list.ghost = list.gnum = 1;
  check({2, 1, 2, 1, 2}, {{flag | 1}, {flag | 2, 4}, {}, {4}, {1, 2}});
  list.inum = list.gnum = 0;
  check({}, {});
  lmp.atom->nlocal = 5;
}

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  test_rows();
  MPI_Finalize();
}
