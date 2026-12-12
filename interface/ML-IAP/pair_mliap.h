/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(mliap,PairMLIAP);
// clang-format on
#else

#ifndef LMP_PAIR_MLIAP_H
#define LMP_PAIR_MLIAP_H

#include "pair.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace LAMMPS_NS {

class PairMLIAP : public Pair {
 public:
  PairMLIAP(class LAMMPS *);
  ~PairMLIAP() override;
  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void e_tally(class MLIAPData *);
  void v_tally(int, int, double *, double *);
  void init_style() override;
  double init_one(int, int) override;
  double memory_usage() override;
  void *extract(const char *, int &) override;
  void *extract_peratom(const char *, int &) override;

  void exchange_host_rows(double *, int, bool);
  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;
  int pack_reverse_comm(int, int, double *) override;
  void unpack_reverse_comm(int, int *, double *) override;

  void clear_uncertainties();
  void clear_uncertainty_arrays();
  void set_uncertainty(const std::string &, double);
  void set_uncertainty_array(const std::string &, const double *, int);
  double *ensure_uncertainty_ptr(const std::string &);
  double *get_uncertainty_ptr(const std::string &);
  double *get_uncertainty_array_ptr(const std::string &, int &);

 protected:
  virtual void allocate();

  class MLIAPModel *model;
  class MLIAPDescriptor *descriptor;
  class MLIAPData *data;
  bool is_child;
  std::unordered_map<std::string, double> uncertainty_scalars;
  std::unordered_map<std::string, std::vector<double>> uncertainty_arrays;
};

}    // namespace LAMMPS_NS

#endif
#endif
