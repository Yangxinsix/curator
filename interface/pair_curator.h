#ifdef PAIR_CLASS
PairStyle(curator,PairCurator);
#else
#ifndef LMP_PAIR_CURATOR_H
#define LMP_PAIR_CURATOR_H
#include "pair.h"
#include <memory>
#include <string>
#include <vector>
#include "curator_model_manifest.h"
namespace LAMMPS_NS {
// Executors retain their neighbor requests and optimized kernels.
class PairCurator : public Pair {
 public:
  explicit PairCurator(class LAMMPS *, bool = false);
  ~PairCurator() override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  void init_list(int, NeighList *) override;
  double init_one(int, int) override;
  void compute(int, int) override;
  void *extract(const char *, int &) override;
  void *extract_peratom(const char *, int &) override;
  double memory_usage() override;
  Pair *executor() const { return executor_.get(); }
  bool ordered_self_reverse() const { return ordered_self_reverse_; }
 private:
  bool use_kokkos_ = false;
  bool legacy_ = false;
  bool ordered_self_reverse_ = false;
  curator::Deployment model_;
  std::vector<std::string> settings_;
  std::unique_ptr<Pair> executor_;
  void check_load_error(std::string) const;
  std::unique_ptr<Pair> create_executor(const curator::Deployment &, bool, std::vector<std::string> &);
  void copy_contract();
};
}
#endif
#endif
