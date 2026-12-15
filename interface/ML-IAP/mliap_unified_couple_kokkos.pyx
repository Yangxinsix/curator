# cython: language_level=3
# distutils: language = c++

import os
import numpy as np
import lammps.mliap
try:
    import cupy
except ImportError:
    cupy = None
from libc.stdint cimport uintptr_t, uint64_t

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
        void clear_uncertainties()
        void clear_uncertainty_arrays()
        void set_uncertainty(const string &, double)
        void set_uncertainty_array(const string &, const double *, int)


cdef extern from "mliap_data_kokkos.h" namespace "LAMMPS_NS":
    cdef cppclass MLIAPDataKokkosDevice:
        int mpi_ranks() except +
        int *get_single_rank_owner_map() except +
        uint64_t get_owner_map_epoch() except +
        uintptr_t get_kokkos_cuda_stream()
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
        double * f
        double * gradforce
        double * betas         # betas for all atoms in list
        double * descriptors   # descriptors for all atoms in list
        double * eatoms         # energies for all atoms in list
        double * energy
        # -END- write only -END-
        int ndescriptors        # number of descriptors
        int nparams             # number of model parameters per element
        int nelements           # number of elements

        # data structures for grad-grad list (gamma)

        # ----- ignore for now -----
        int gamma_nnz           # number of non-zero entries in gamma
        double * gamma         # gamma element
        int * gamma_row_index  # row (parameter) index
        int * gamma_col_index  # column (descriptor) index
        double * egradient      # energy gradient w.r.t. parameters
        # -END- ignore for now -END-

        # data structures for mliap neighbor list
        # only neighbors strictly inside descriptor cutoff

        int ntotal              # total number of owned and ghost atoms on this proc
        int nlistatoms          # current number of atoms in local atom lists
        int nlocal
        int natomneigh          # current number of atoms and ghosts in atom neighbor arrays
        int * numneighs         # neighbors count for each atom
        int * iatoms            # index of each atom
        int * pair_i            # index of each i atom for each ij pair
        int * ielems            # element of each atom
        int nneigh_max          # number of ij neighbors allocated
        int npairs              # number of ij neighbor pairs
        int * jatoms            # index of each neighbor
        int * jelems            # element of each neighbor
        int * elems             # element of each atom in or not in the neighborlist
        double * rij           # distance vector of each neighbor
        # ----- write only -----
        double * graddesc     # descriptor gradient w.r.t. each neighbor
        # -END- write only -END-
        int eflag               # indicates if energy is needed
        int vflag               # indicates if virial is needed
        void * pairmliap        # pointer to base class
        int dev

        void forward_exchange[CommType]  (CommType * copy_from, CommType * copy_to, int vec_len) except +
        void reverse_exchange[CommType] (CommType * copy_from, CommType * copy_to, int vec_len) except +

cdef extern from "mliap_unified_kokkos.h" namespace "LAMMPS_NS":
    cdef cppclass MLIAPDummyDescriptor:
        MLIAPDummyDescriptor(PyObject *, LAMMPS *) except +
        int ndescriptors    # number of descriptors
        int nelements       # # of unique elements
        char *elements     # names of unique elements
        double cutmax       # maximum cutoff needed
        double rcutfac
        double *radelem     # element radii

        void compute_descriptors(MLIAPDataKokkosDevice *)
        void compute_forces(MLIAPDataKokkosDevice *)
        void set_elements(char **, int)

    cdef cppclass MLIAPDummyModel:
        MLIAPDummyModel(PyObject *, LAMMPS *, char * = NULL) except +
        int ndescriptors    # number of descriptors
        int nparams         # number of parameters per element
        int nelements;      # # of unique elements

        void compute_gradients(MLIAPDataKokkosDevice *)

    cdef void update_pair_energy(MLIAPDataKokkosDevice *, double *) except +
    cdef void update_pair_forces(MLIAPDataKokkosDevice *, double *) except +
    cdef void curator_update_pair_forces_float32(MLIAPDataKokkosDevice *, const float *) except +


LOADED_MODEL = None


# @property sans getter
def write_only_property(fset):
    return property(fget=None, fset=fset)

class _CudaPointerView:
    """Borrowed CUDA array, valid only during the LAMMPS callback."""
    def __init__(self, owner, pointer, shape, is_int):
        self.owner = owner
        self.__cuda_array_interface__ = {
            "shape": tuple(shape), "typestr": "<i4" if is_int else "<f8",
            "data": (pointer, False), "version": 3,
        }


cdef create_array(owner, void *pointer, shape, bint is_int):
    dtype = np.int32 if is_int else np.float64
    size = 1
    for n in shape:
        size *= n
    if size == 0:
        if owner.is_cuda and cupy is None:
            import torch
            return torch.empty(shape, dtype=torch.int32 if is_int else torch.float64, device="cuda")
        return (cupy if owner.is_cuda else np).empty(shape, dtype=dtype)
    if pointer == NULL:
        raise ValueError("Cannot expose a NULL ML-IAP buffer")
    if owner.is_cuda:
        address = int(<uintptr_t>pointer)
        if cupy is None:
            import torch
            # Let Torch infer the allocation's device. An implicit transfer
            # would silently redirect writes away from the native storage.
            result = torch.as_tensor(_CudaPointerView(owner, address, shape, is_int))
            if not result.is_cuda or result.data_ptr() != address:
                raise RuntimeError("Torch did not alias the ML-IAP CUDA buffer")
            return result
        mem = cupy.cuda.UnownedMemory(
            ptr=address, owner=owner, size=size * np.dtype(dtype).itemsize,
        )
        return cupy.ndarray(shape, dtype, memptr=cupy.cuda.MemoryPointer(mem, 0))

    if is_int:
        return np.asarray(<int[:size]>pointer).reshape(shape)
    return np.asarray(<double[:size]>pointer).reshape(shape)


# Cython implementation of MLIAPData
# Automatically converts between C arrays and numpy when needed
cdef class MLIAPDataPy:
    cdef MLIAPDataKokkosDevice * data

    def __cinit__(self):
        self.data = NULL

    @property
    def is_cuda(self):
        return self.data.dev == 1

    @property
    def nprocs(self):
        return self.data.mpi_ranks()

    @property
    def zero_based_types(self):
        return True

    @property
    def single_rank_owner_map(self):
        cdef int *pointer = self.data.get_single_rank_owner_map()
        if pointer is NULL:
            return None
        return create_array(self, pointer, (self.ntotal,), True)

    @property
    def owner_map_epoch(self):
        return self.data.get_owner_map_epoch()

    @property
    def kokkos_cuda_stream(self):
        return int(self.data.get_kokkos_cuda_stream())

    cdef uintptr_t _device_pointer(self, values, shape, bint fp32=False) except *:
        if not self.is_cuda:
            raise ValueError("Device writeback requested for host ML-IAP data")
        if tuple(values.shape) != shape:
            raise ValueError(f"Expected ML-IAP CUDA buffer shape {shape}")
        if hasattr(values, "data_ptr"):
            import torch
            dtype = torch.float32 if fp32 else torch.float64
            if not values.is_cuda or values.dtype != dtype or not values.is_contiguous():
                raise ValueError(f"Expected contiguous {dtype} CUDA tensor")
            return values.data_ptr()
        dtype = np.float32 if fp32 else np.float64
        if cupy is None or not isinstance(values, cupy.ndarray) or values.dtype != dtype or not values.flags.c_contiguous:
            raise ValueError(f"Expected contiguous {dtype} CUDA array")
        return values.data.ptr

    def update_pair_energy_cpu(self, eij):
        cdef double[::1] eij_arr
        if self.npairs == 0:
            return
        if self.is_cuda:
            raise ValueError("Host writeback requested for device ML-IAP data")
        eij_arr = eij.detach().double().contiguous().numpy() if hasattr(eij, "detach") else eij
        if eij_arr.shape[0] != self.npairs:
            raise ValueError("Expected one energy per pair")
        update_pair_energy(self.data, &eij_arr[0])

    def update_pair_energy_gpu(self, eij):
        cdef uintptr_t ptr
        if self.npairs == 0:
            return
        ptr = self._device_pointer(eij, (self.npairs,))
        update_pair_energy(self.data, <double*>ptr)

    def update_pair_energy(self, eij):
        if self.is_cuda:
            self.update_pair_energy_gpu(eij)
        else:
            self.update_pair_energy_cpu(eij)

    def update_pair_forces_cpu(self, fij):
        cdef double[:, ::1] fij_arr
        if self.npairs == 0:
            return
        if self.is_cuda:
            raise ValueError("Host writeback requested for device ML-IAP data")
        fij_arr = fij.detach().double().contiguous().numpy() if hasattr(fij, "detach") else fij
        if fij_arr.shape[0] != self.npairs or fij_arr.shape[1] != 3:
            raise ValueError("Expected forces of shape (npairs, 3)")
        update_pair_forces(self.data, &fij_arr[0][0])

    def update_pair_forces_gpu(self, fij):
        cdef uintptr_t ptr
        if self.npairs == 0:
            return
        ptr = self._device_pointer(fij, (self.npairs, 3))
        update_pair_forces(self.data, <double*>ptr)

    def update_pair_forces_float32(self, fij):
        cdef uintptr_t ptr
        if self.npairs == 0:
            return
        ptr = self._device_pointer(fij, (self.npairs, 3), True)
        curator_update_pair_forces_float32(self.data, <const float*>ptr)

    def update_pair_forces(self, fij):
        if self.is_cuda:
            self.update_pair_forces_gpu(fij)
        else:
            self.update_pair_forces_cpu(fij)

    def clear_uncertainties(self):
        cdef PairMLIAP * pairmliap
        if self.data.pairmliap is NULL:
            return
        pairmliap = <PairMLIAP *> self.data.pairmliap
        pairmliap.clear_uncertainties()

    def clear_uncertainty_arrays(self):
        cdef PairMLIAP * pairmliap
        if self.data.pairmliap is NULL:
            return
        pairmliap = <PairMLIAP *> self.data.pairmliap
        pairmliap.clear_uncertainty_arrays()

    def set_uncertainty(self, key, value):
        cdef string c_key
        cdef PairMLIAP * pairmliap
        if self.data.pairmliap is NULL:
            return
        c_key = key.encode("utf-8")
        pairmliap = <PairMLIAP *> self.data.pairmliap
        pairmliap.set_uncertainty(c_key, <double> value)

    def set_uncertainty_array(self, key, values):
        cdef string c_key
        cdef object values_arr
        cdef uintptr_t values_ptr
        cdef PairMLIAP * pairmliap
        if self.data.pairmliap is NULL:
            return
        values_arr = np.ascontiguousarray(values, dtype=np.float64).reshape(-1)
        if values_arr.size == 0:
            return
        values_ptr = <uintptr_t> values_arr.ctypes.data
        c_key = key.encode("utf-8")
        pairmliap = <PairMLIAP *> self.data.pairmliap
        pairmliap.set_uncertainty_array(
            c_key,
            <const double *> values_ptr,
            <int> values_arr.shape[0],
        )

    def forward_exchange(self, copy_from, copy_to, vec_len):
        self._exchange(copy_from, copy_to, vec_len, False)

    def reverse_exchange(self, copy_from, copy_to, vec_len):
        self._exchange(copy_from, copy_to, vec_len, True)

    cdef void _exchange(self, src, dst, int width, bint reverse) except *:
        cdef uintptr_t src_ptr, dst_ptr
        cdef bint single
        if width < 1 or tuple(src.shape) != (self.ntotal, width) or src.shape != dst.shape:
            raise ValueError("Expected ML-IAP communication buffers of shape (ntotal, vec_len)")
        if src.dtype != dst.dtype:
            raise TypeError("ML-IAP communication buffers must have the same dtype")

        # Even an empty rank must participate. Give the native callback valid
        # pointers without taking the address of a zero-length allocation.
        if hasattr(src, "data_ptr"):
            import torch
            if src.is_cuda != self.is_cuda or src.device != dst.device:
                raise ValueError("ML-IAP and communication tensors need the same backend")
            if src.dtype not in (torch.float32, torch.float64):
                raise TypeError("Expected float32 or float64 communication tensors")
            single = src.dtype == torch.float32
            if self.ntotal == 0:
                src, dst = src.new_empty((1, width)), dst.new_empty((1, width))
            src = src.contiguous()
            if not dst.is_contiguous():
                raise ValueError("Expected a contiguous ML-IAP communication destination")
            src_ptr, dst_ptr = src.data_ptr(), dst.data_ptr()
        else:
            xp = cupy if self.is_cuda else np
            if not isinstance(src, xp.ndarray) or not isinstance(dst, xp.ndarray):
                raise ValueError("ML-IAP and communication arrays need the same backend")
            if src.dtype not in (np.float32, np.float64):
                raise TypeError("Expected float32 or float64 communication arrays")
            single = src.dtype == np.float32
            if self.ntotal == 0:
                src, dst = xp.empty((1, width), src.dtype), xp.empty((1, width), dst.dtype)
            src = xp.ascontiguousarray(src)
            if not dst.flags.c_contiguous:
                raise ValueError("Expected a contiguous ML-IAP communication destination")
            if self.is_cuda:
                src_ptr, dst_ptr = src.data.ptr, dst.data.ptr
            else:
                src_ptr, dst_ptr = src.ctypes.data, dst.ctypes.data

        if reverse:
            if single:
                self.data.reverse_exchange(<float*>src_ptr, <float*>dst_ptr, width)
            else:
                self.data.reverse_exchange(<double*>src_ptr, <double*>dst_ptr, width)
        elif single:
            self.data.forward_exchange(<float*>src_ptr, <float*>dst_ptr, width)
        else:
            self.data.forward_exchange(<double*>src_ptr, <double*>dst_ptr, width)

    @property
    def f(self):
        if self.data.f is NULL:
            return None
        return create_array(self, self.data.f, [self.ntotal, 3],False)


    @property
    def size_gradforce(self):
        return self.data.size_gradforce

    @write_only_property
    def gradforce(self, value):
        if self.data.gradforce is NULL:
            raise ValueError("attempt to set NULL gradforce")
        cdef double[:, :] gradforce_view = <double[:self.ntotal, :self.size_gradforce]> &self.data.gradforce[0]
        cdef double[:, :] value_view = value
        gradforce_view[:] = value_view
        print("This code has not been tested or optimized for the GPU, if you are getting this warning optimize gradforce")

    @write_only_property
    def betas(self, value):
        if self.data.betas is NULL:
            raise ValueError("attempt to set NULL betas")
        cdef double[:, :] betas_view = <double[:self.nlistatoms, :self.ndescriptors]> &self.data.betas[0]
        cdef double[:, :] value_view = value
        betas_view[:] = value_view
        print("This code has not been tested or optimized for the GPU, if you are getting this warning optimize ")

    @write_only_property
    def descriptors(self, value):
        if self.data.descriptors is NULL:
            raise ValueError("attempt to set NULL descriptors")
        cdef double[:, :] descriptors_view = <double[:self.nlistatoms, :self.ndescriptors]> &self.data.descriptors[0]
        cdef double[:, :] value_view = value
        descriptors_view[:] = value_view
        print("This code has not been tested or optimized for the GPU, if you are getting this warning optimize descriptors")

    @property
    def eatoms(self):
        if self.data.eatoms is NULL:
            raise ValueError("attempt to set NULL eatoms")
        return create_array(self, self.data.eatoms, [self.nlistatoms],False)


    @write_only_property
    def energy(self, value):
        if self.data.energy is NULL:
            raise ValueError("Missing ML-IAP energy storage")
        self.data.energy[0] = <double>value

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
        return create_array(self, self.data.gamma, [self.nlistatoms, self.gama_nnz],False)

    @property
    def gamma_row_index(self):
        if self.data.gamma_row_index is NULL:
            return None
        return create_array(self, self.data.gamma_row_index, [self.nlistatoms, self.gamma_nnz],True)

    @property
    def gamma_col_index(self):
        if self.data.gamma_col_index is NULL:
            return None
        return create_array(self, self.data.gamma_col_index, [self.nlistatoms, self.gamma_nnz],True)

    @property
    def egradient(self):
        if self.data.egradient is NULL:
            return None
        return create_array(self, self.data.egradient, [self.nelements*self.nparams],False)

    # data structures for mliap neighbor list
    # only neighbors strictly inside descriptor cutoff

    @property
    def ntotal(self):
        return self.data.ntotal

    @property
    def elems(self):
        if self.data.elems is NULL:
            return None
        return create_array(self, self.data.elems, [self.ntotal],True)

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
        return create_array(self, self.data.numneighs, [self.natomneigh], True)

    @property
    def iatoms(self):
        if self.data.iatoms is NULL:
            return None
        return create_array(self, self.data.iatoms, [self.natomneigh],True)

    @property
    def ielems(self):
        if self.data.ielems is NULL:
            return None
        return create_array(self, self.data.ielems, [self.natomneigh],True)

    @property
    def npairs(self):
        return self.data.npairs

    @property
    def pair_i(self):
        if self.data.pair_i is NULL:
            return None
        return create_array(self, self.data.pair_i, [self.npairs],True)

    @property
    def pair_j(self):
        return self.jatoms

    @property
    def jatoms(self):
        if self.data.jatoms is NULL:
            return None
        return create_array(self, self.data.jatoms, [self.npairs],True)

    @property
    def jelems(self):
        if self.data.jelems is NULL:
            return None
        return create_array(self, self.data.jelems, [self.npairs],True)


    @property
    def rij(self):
        if self.data.rij is NULL:
            return None
        return create_array(self, self.data.rij, [self.npairs,3],False)

    @property
    def rij_max(self):
        if self.data.rij is NULL:
            return None
        return create_array(self, self.data.rij, [self.nneigh_max,3], False)

    @property
    def nneigh_max(self):
        return self.data.nneigh_max

    @write_only_property
    def graddesc(self, value):
        if self.data.graddesc is NULL:
            raise ValueError("attempt to set NULL graddesc")
        cdef double[:, :, :] graddesc_view = <double[:self.npairs, :self.ndescriptors, :3]> &self.data.graddesc[0]
        cdef double[:, :, :] value_view = value
        graddesc_view[:] = value_view

    @property
    def eflag(self):
        return self.data.eflag

    @property
    def vflag(self):
        return self.data.vflag


# Interface between C and Python compute functions
cdef class MLIAPUnifiedInterfaceKokkos:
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


cdef public void compute_gradients_python_kokkos(unified_int, MLIAPDataKokkosDevice *data) except * with gil:
    pydata = MLIAPDataPy()
    pydata.data = data
    unified_int.compute_gradients(pydata)


cdef public void compute_descriptors_python_kokkos(unified_int, MLIAPDataKokkosDevice *data) except * with gil:
    pydata = MLIAPDataPy()
    pydata.data = data
    unified_int.compute_descriptors(pydata)


cdef public void compute_forces_python_kokkos(unified_int, MLIAPDataKokkosDevice *data) except * with gil:
    pydata = MLIAPDataPy()
    pydata.data = data
    unified_int.compute_forces(pydata)


# Create a MLIAPUnifiedInterface and connect it to the dummy model, descriptor
cdef public object mliap_unified_connect_kokkos(char *fname, MLIAPDummyModel * model,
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

    unified_int = MLIAPUnifiedInterfaceKokkos(unified)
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
