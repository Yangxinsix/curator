/* Curator single-rank TorchScript pair style.
   References: https://github.com/mir-group/pair_nequip and LAMMPS. */
#ifndef LMP_PAIR_CURATOR_TORCH_H
#define LMP_PAIR_CURATOR_TORCH_H

#include "pair.h"
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace LAMMPS_NS {

class PairCuratorTorch : public Pair {
 public:
  explicit PairCuratorTorch(class LAMMPS *);
  ~PairCuratorTorch() override;
  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  double init_one(int, int) override { return cutoff; }
  void init_style() override;
  void *extract(const char *, int &) override;
  void *extract_peratom(const char *, int &) override;

 private:
  double cutoff = 0.0;
  struct Module;
  std::unique_ptr<Module> state;
  std::vector<int> type_mapper;
  std::unordered_map<std::string, double> uncertainties;
  std::unordered_map<std::string, std::vector<double>> atomic_uncertainties;
  auto graph();
};
}
#endif
