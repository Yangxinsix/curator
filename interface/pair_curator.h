/* Curator single-rank TorchScript pair style.
   References: https://github.com/mir-group/pair_nequip and LAMMPS. */
#ifdef PAIR_CLASS
PairStyle(curator,PairCurator)
#else
#ifndef LMP_PAIR_CURATOR_H
#define LMP_PAIR_CURATOR_H

#include "pair.h"
#include <torch/script.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace LAMMPS_NS {

class PairCurator : public Pair {
 public:
  explicit PairCurator(class LAMMPS *);
  ~PairCurator() override;
  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  double init_one(int, int) override { return cutoff; }
  void init_style() override;
  void *extract(const char *, int &) override;
  double get_uncertainty(const std::string &) const;

 private:
  double cutoff = 0.0;
  torch::jit::Module model;
  torch::Device device = torch::kCPU;
  c10::ScalarType precision = torch::kFloat32;
  std::vector<int> type_mapper;
  std::unordered_map<std::string, double> uncertainties;
  c10::Dict<std::string, torch::Tensor> graph();
};
}
#endif
#endif
