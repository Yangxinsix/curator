# cython: language_level=3
# distutils: language = c++

import os
import numpy as np
cimport numpy as np
import lammps.mliap

cimport cython
from cpython.ref cimport PyObject
from libcpp.string cimport string
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy


cdef extern from "lammps.h" namespace "LAMMPS_NS":
    cdef cppclass LAMMPS:
        pass


cdef extern from "pair.h" namespace "LAMMPS_NS":
    cdef cppclass Pair:
        pass


cdef extern from "pair_mliap.h" namespace "LAMMPS_NS":
    cdef cppclass PairMLIAP(Pair):
        void exchange_host_rows(double *, int, bint) except +
        void clear_uncertainties()
        void clear_uncertainty_arrays()
        void set_uncertainty(const string &, double)
        void set_uncertainty_array(const string &, const double *, int)


cdef extern from "lmptype.h" namespace "LAMMPS_NS":
    ctypedef int tagint

cdef extern from "mliap_data.h" namespace "LAMMPS_NS":
    cdef cppclass MLIAPData:
        int mpi_ranks() except +
        # ----- may not need -----
        int size_array_rows
        int size_array_cols
        int natoms
        int yoffset
        int zoffset
        int ndims_force
        int ndims_virial
        # -END- may not need -END-
        int size_gradforce
        # ----- write only -----
        double ** f
        double ** gradforce
        double ** betas         # betas for all atoms in list
        double ** descriptors   # descriptors for all atoms in list
        double * eatoms         # energies for all atoms in list
        double energy
        # -END- write only -END-
        int ndescriptors        # number of descriptors
        int nparams             # number of model parameters per element
        int nelements           # number of elements

        # data structures for grad-grad list (gamma)

        # ----- ignore for now -----
        int gamma_nnz           # number of non-zero entries in gamma
        double ** gamma         # gamma element
        int ** gamma_row_index  # row (parameter) index
        int ** gamma_col_index  # column (descriptor) index
        double * egradient      # energy gradient w.r.t. parameters
        # -END- ignore for now -END-

        # data structures for mliap neighbor list
        # only neighbors strictly inside descriptor cutoff

        int ntotal              # total number of owned and ghost atoms on this proc
        int nlistatoms          # current number of non-NULL atoms in local atom lists
        int nlocal              # current number of NULL and normal atoms in local atom lists
        int natomneigh          # current number of atoms and ghosts in atom neighbor arrays
        int * numneighs         # neighbors count for each atom
        int * iatoms            # index of each atom
        int * pair_i            # index of each i atom for each ij pair
        int * ielems            # element of each atom
        int * itypes            # LAMMPS type of each atom
        tagint * tags              # atom tags for owned and ghost atoms
        int nneigh_max          # number of ij neighbors allocated
        int npairs              # number of ij neighbor pairs
        int * jatoms            # index of each neighbor
        int * jelems            # element of each neighbor
        int * elems             # element of each atom in or not in the neighborlist
        double ** rij           # distance vector of each neighbor
        # ----- write only -----
        double *** graddesc     # descriptor gradient w.r.t. each neighbor
        # -END- write only -END-
        int eflag               # indicates if energy is needed
        int vflag               # indicates if virial is needed
        PairMLIAP * pairmliap


cdef extern from "mliap_unified.h" namespace "LAMMPS_NS":
    cdef cppclass MLIAPDummyDescriptor:
        MLIAPDummyDescriptor(PyObject *, LAMMPS *) except +
        int ndescriptors    # number of descriptors
        int nelements       # # of unique elements
        char **elements     # names of unique elements
        double cutmax       # maximum cutoff needed
        double rcutfac
        double *radelem     # element radii

        void compute_descriptors(MLIAPData *)
        void compute_forces(MLIAPData *)
        void set_elements(char **, int)

    cdef cppclass MLIAPDummyModel:
        MLIAPDummyModel(PyObject *, LAMMPS *, char * = NULL) except +
        int ndescriptors    # number of descriptors
        int nparams         # number of parameters per element
        int nelements;      # # of unique elements

        void compute_gradients(MLIAPData *)

    cdef void update_pair_energy(MLIAPData *, double *) except +
    cdef void update_pair_forces(MLIAPData *, double *) except +


LOADED_MODEL = None


# @property sans getter
def write_only_property(fset):
    return property(fget=None, fset=fset)


# Cython implementation of MLIAPData
# Automatically converts between C arrays and numpy when needed
cdef class MLIAPDataPy:
    cdef MLIAPData * data

    def __cinit__(self):
        self.data = NULL

    @property
    def nprocs(self):
        return self.data.mpi_ranks()

    @property
    def zero_based_types(self):
        return True

    @property
    def host_exchange(self):
        return True

    def forward_exchange(self, copy_from, copy_to, vec_len):
        self._exchange(copy_from, copy_to, vec_len, False)

    def reverse_exchange(self, copy_from, copy_to, vec_len):
        self._exchange(copy_from, copy_to, vec_len, True)

    cdef void _exchange(self, src, dst, int width, bint reverse) except *:
        cdef int owned = self.data.nlocal
        cdef int total = self.data.ntotal
        cdef np.ndarray[np.float64_t, ndim=2, mode="c"] rows
        if self.data.pairmliap is NULL:
            raise ValueError("ML-IAP host exchange requires a pair style")
        if not isinstance(src, np.ndarray) or not isinstance(dst, np.ndarray):
            # Never stage or dereference CUDA tensors in a host callback.
            if (getattr(getattr(src, "device", None), "type", None) != "cpu" or
                    getattr(getattr(dst, "device", None), "type", None) != "cpu"):
                raise TypeError("ML-IAP host exchange requires CPU tensors or NumPy arrays")
            src = src.detach().numpy()
            dst = dst.detach().numpy()
        if src.dtype != dst.dtype or src.dtype not in (np.float32, np.float64):
            raise TypeError("ML-IAP host exchange requires matching float32 or float64 arrays")
        if width <= 0 or dst.shape != (total, width) or not dst.flags.writeable:
            raise ValueError("Expected a writable (ntotal, vec_len) destination")
        if src.shape != (total, width) and (reverse or src.shape != (owned, width)):
            raise ValueError("Invalid ML-IAP host exchange source shape")

        # CommBrick communicates doubles. Preserve the input and convert the
        # result back to the original dtype, including non-contiguous gradients.
        # Empty ranks still enter every swap with a valid pointer.
        rows = np.zeros((max(total, 1), width), dtype=np.float64)
        if reverse:
            rows[:total] = src
        else:
            rows[:owned] = src[:owned]
        self.data.pairmliap.exchange_host_rows(<double *>rows.data, width, reverse)
        if reverse:
            rows[owned:] = 0.0
        dst[...] = rows[:total]

    def update_pair_energy(self, eij):
        if self.npairs == 0:
            return
        cdef double[::1] eij_arr = eij
        if eij_arr.shape[0] != self.npairs:
            raise ValueError("Expected one energy per pair")
        update_pair_energy(self.data, &eij_arr[0])

    def update_pair_forces(self, fij):
        if self.npairs == 0:
            return
        cdef double[:, ::1] fij_arr = fij
        if fij_arr.shape[0] != self.npairs or fij_arr.shape[1] != 3:
            raise ValueError("Expected forces of shape (npairs, 3)")
        update_pair_forces(self.data, &fij_arr[0][0])

    def clear_uncertainties(self):
        if self.data.pairmliap is NULL:
            return
        self.data.pairmliap.clear_uncertainties()

    def clear_uncertainty_arrays(self):
        if self.data.pairmliap is NULL:
            return
        self.data.pairmliap.clear_uncertainty_arrays()

    def set_uncertainty(self, key, value):
        cdef string c_key
        if self.data.pairmliap is NULL:
            return
        c_key = key.encode("utf-8")
        self.data.pairmliap.set_uncertainty(c_key, <double>value)

    def set_uncertainty_array(self, key, values):
        cdef string c_key
        cdef np.ndarray[np.float64_t, ndim=1, mode="c"] values_arr
        if self.data.pairmliap is NULL:
            return
        values_arr = np.ascontiguousarray(values, dtype=np.float64).reshape(-1)
        if values_arr.size == 0:
            return
        c_key = key.encode("utf-8")
        self.data.pairmliap.set_uncertainty_array(
            c_key,
            <const double *> values_arr.data,
            <int> values_arr.shape[0],
        )

    @property
    def f(self):
        if self.data.f is NULL:
            return None
        return np.asarray(<double[:self.ntotal, :3]> &self.data.f[0][0])

    @property
    def size_gradforce(self):
        return self.data.size_gradforce

    @write_only_property
    def gradforce(self, value):
        if self.data.gradforce is NULL:
            raise ValueError("attempt to set NULL gradforce")
        cdef double[:, :] gradforce_view = <double[:self.ntotal, :self.size_gradforce]> &self.data.gradforce[0][0]
        cdef double[:, :] value_view = value
        gradforce_view[:] = value_view

    @write_only_property
    def betas(self, value):
        if self.data.betas is NULL:
            raise ValueError("attempt to set NULL betas")
        cdef double[:, :] betas_view = <double[:self.nlistatoms, :self.ndescriptors]> &self.data.betas[0][0]
        cdef double[:, :] value_view = value
        betas_view[:] = value_view

    @write_only_property
    def descriptors(self, value):
        if self.data.descriptors is NULL:
            raise ValueError("attempt to set NULL descriptors")
        cdef double[:, :] descriptors_view = <double[:self.nlistatoms, :self.ndescriptors]> &self.data.descriptors[0][0]
        cdef double[:, :] value_view = value
        descriptors_view[:] = value_view

    @write_only_property
    def eatoms(self, value):
        if self.nlistatoms == 0:
            return
        if self.data.eatoms is NULL:
            raise ValueError("attempt to set NULL eatoms")
        cdef double[:] eatoms_view = <double[:self.nlistatoms]> &self.data.eatoms[0]
        cdef double[:] value_view = value
        eatoms_view[:] = value_view

    @write_only_property
    def energy(self, value):
        self.data.energy = <double>value

    @property
    def ndescriptors(self):
        return self.data.ndescriptors

    @property
    def nparams(self):
        return self.data.nparams

    @property
    def nelements(self):
        return self.data.nelements

    # data structures for grad-grad list (gamma)

    @property
    def gamma_nnz(self):
        return self.data.gamma_nnz

    @property
    def gamma(self):
        if self.data.gamma is NULL:
            return None
        return np.asarray(<double[:self.nlistatoms, :self.gama_nnz]> &self.data.gamma[0][0])

    @property
    def gamma_row_index(self):
        if self.data.gamma_row_index is NULL:
            return None
        return np.asarray(<int[:self.nlistatoms, :self.gamma_nnz]> &self.data.gamma_row_index[0][0])

    @property
    def gamma_col_index(self):
        if self.data.gamma_col_index is NULL:
            return None
        return np.asarray(<int[:self.nlistatoms, :self.gamma_nnz]> &self.data.gamma_col_index[0][0])

    @property
    def egradient(self):
        if self.data.egradient is NULL:
            return None
        return np.asarray(<double[:self.nelements*self.nparams]> &self.data.egradient[0])

    # data structures for mliap neighbor list
    # only neighbors strictly inside descriptor cutoff

    @property
    def ntotal(self):
        return self.data.ntotal

    @property
    def elems(self):
        if self.ntotal == 0:
            return np.empty(0, dtype=np.int32)
        if self.data.elems is NULL:
            return None
        return np.asarray(<int[:self.ntotal]> &self.data.elems[0])

    @property
    def nlistatoms(self):
        return self.data.nlistatoms

    @property
    def nlocal(self):
        return self.data.nlocal

    @property
    def natomneigh(self):
        return self.data.natomneigh

    @property
    def numneighs(self):
        if self.data.numneighs is NULL:
            return None
        return np.asarray(<int[:self.natomneigh]> &self.data.numneighs[0])

    @property
    def iatoms(self):
        if self.natomneigh == 0:
            return np.empty(0, dtype=np.int32)
        if self.data.iatoms is NULL:
            return None
        return np.asarray(<int[:self.natomneigh]> &self.data.iatoms[0])

    @property
    def ielems(self):
        if self.data.ielems is NULL:
            return None
        return np.asarray(<int[:self.natomneigh]> &self.data.ielems[0])

    @property
    def itypes(self):
        if self.data.itypes is NULL:
            return None
        return np.asarray(<int[:self.natomneigh]> &self.data.itypes[0])

    @property
    def tags(self):
        if self.ntotal == 0:
            return np.empty(0, dtype=np.int32)
        if self.data.tags is NULL:
            return None
        if sizeof(tagint) == 8:
            return np.asarray(<long long[:self.ntotal]> <void*>self.data.tags)
        return np.asarray(<int[:self.ntotal]> <void*>self.data.tags)

    @property
    def npairs(self):
        return self.data.npairs

    @property
    def pair_i(self):
        if self.npairs == 0:
            return np.empty(0, dtype=np.int32)
        if self.data.pair_i is NULL:
            return None
        return np.asarray(<int[:self.npairs]> &self.data.pair_i[0])

    @property
    def pair_j(self):
        return self.jatoms

    @property
    def jatoms(self):
        if self.npairs == 0:
            return np.empty(0, dtype=np.int32)
        if self.data.jatoms is NULL:
            return None
        return np.asarray(<int[:self.npairs]> &self.data.jatoms[0])

    @property
    def jelems(self):
        if self.npairs == 0:
            return np.empty(0, dtype=np.int32)
        if self.data.jelems is NULL:
            return None
        return np.asarray(<int[:self.npairs]> &self.data.jelems[0])

    @property
    def rij(self):
        if self.npairs == 0:
            return np.empty((0, 3), dtype=np.float64)
        if self.data.rij is NULL:
            return None
        return np.asarray(<double[:self.npairs, :3]> &self.data.rij[0][0])

    @property
    def rij_max(self):
        if self.data.rij is NULL:
            return None
        return np.asarray(<double[:self.nneigh_max, :3]> &self.data.rij[0][0])

    @property
    def nneigh_max(self):
        return self.data.nneigh_max

    @write_only_property
    def graddesc(self, value):
        if self.data.graddesc is NULL:
            raise ValueError("attempt to set NULL graddesc")
        cdef double[:, :, :] graddesc_view = <double[:self.npairs, :self.ndescriptors, :3]> &self.data.graddesc[0][0][0]
        cdef double[:, :, :] value_view = value
        graddesc_view[:] = value_view

    @property
    def eflag(self):
        return self.data.eflag

    @property
    def vflag(self):
        return self.data.vflag


# Interface between C and Python compute functions
cdef class MLIAPUnifiedInterface:
    cdef MLIAPDummyModel * model
    cdef MLIAPDummyDescriptor * descriptor
    cdef unified_impl

    def __init__(self, unified_impl):
        self.model = NULL
        self.descriptor = NULL
        self.unified_impl = unified_impl

    def compute_gradients(self, data):
        self.unified_impl.compute_gradients(data)

    def compute_descriptors(self, data):
        self.unified_impl.compute_descriptors(data)

    def compute_forces(self, data):
        self.unified_impl.compute_forces(data)


cdef public void compute_gradients_python(unified_int, MLIAPData *data) except * with gil:
    pydata = MLIAPDataPy()
    pydata.data = data
    unified_int.compute_gradients(pydata)


cdef public void compute_descriptors_python(unified_int, MLIAPData *data) except * with gil:
    pydata = MLIAPDataPy()
    pydata.data = data
    unified_int.compute_descriptors(pydata)


cdef public void compute_forces_python(unified_int, MLIAPData *data) except * with gil:
    pydata = MLIAPDataPy()
    pydata.data = data
    unified_int.compute_forces(pydata)


# Create a MLIAPUnifiedInterface and connect it to the dummy model, descriptor
cdef public object mliap_unified_connect(char *fname, MLIAPDummyModel * model,
                                         MLIAPDummyDescriptor * descriptor) with gil:
    str_fname = fname.decode('utf-8')
    is_jax = str_fname.endswith(".npz")
    if str_fname == 'EXISTS':
        if LOADED_MODEL is None:
            raise ValueError("No unified model loaded")
        unified = LOADED_MODEL
    elif str_fname.lower().endswith(".npz") or os.path.realpath(str_fname).lower().endswith(".npz"):
        if not (is_jax and os.path.realpath(str_fname).endswith(".npz")):
            raise ValueError("Curator JAX payloads require the lowercase .npz suffix")
        from curator.backends.jax.lammps import load_unified
        unified = load_unified(str_fname)
    elif str_fname.endswith(".pt") or str_fname.endswith('.pth'):
        import torch
        unified = torch.load(str_fname,weights_only=False)
    else:
        import pickle
        with open(str_fname, 'rb') as pfile:
            unified = pickle.load(pfile)

    unified_int = MLIAPUnifiedInterface(unified)
    unified_int.model = model
    unified_int.descriptor = descriptor

    # Keep the legacy callback API. JAX has no use for a cycle that
    # would retain parameters and outstanding device buffers until GC.
    if not is_jax:
        unified.interface = unified_int

    if unified.ndescriptors is None:
        raise ValueError("no descriptors set")

    unified_int.descriptor.ndescriptors = <int>unified.ndescriptors
    unified_int.descriptor.rcutfac = <double>unified.rcutfac
    unified_int.model.ndescriptors = <int>unified.ndescriptors
    unified_int.model.nparams = <int>unified.nparams

    if unified.element_types is None:
        raise ValueError("no element type set")

    cdef int nelements = <int>len(unified.element_types)
    cdef char **elements = <char**>malloc(nelements * sizeof(char*))
    cdef char * c_str
    cdef char * s
    cdef ssize_t slen

    if not elements:
        raise MemoryError("failed to allocate memory for element names")

    for i, elem in enumerate(unified.element_types):
        py_str = elem.encode('UTF-8')

        s = py_str
        slen = len(py_str)
        c_str = <char *>malloc((slen+1)*sizeof(char))
        if not c_str:
            raise MemoryError("failed to allocate memory for element names")
        memcpy(c_str, s, slen)
        c_str[slen] = 0
        
        elements[i] = c_str
    
    unified_int.descriptor.set_elements(elements, nelements)
    unified_int.model.nelements = nelements

    for i, elem in enumerate(unified.element_types):
        free(elements[i])
    free(elements)
    return unified_int


# For pre-loading a Python model
def load_from_python(unified):
    global LOADED_MODEL
    LOADED_MODEL = unified
