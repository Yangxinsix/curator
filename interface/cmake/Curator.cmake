# Included after the upstream package and Kokkos setup, before style generation.
if(NOT PKG_CURATOR)
  return()
endif()
target_compile_features(lammps PUBLIC cxx_std_17)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
target_link_libraries(lammps PRIVATE OpenSSL::Crypto)

option(CURATOR_PJRT_ONLY "Build only the standalone curator/pjrt style" OFF)
option(CURATOR_PJRT "Add curator/pjrt to the traditional Curator styles" OFF)
option(CURATOR_PJRT_CUDA "Enable CUDA stream transfers in curator/pjrt" OFF)
option(CURATOR_PJRT_HALO "Enable MPI halo exchange through XLA FFI in curator/pjrt" OFF)
if(CURATOR_PJRT_HALO AND NOT (CURATOR_PJRT_CUDA AND BUILD_MPI))
  message(FATAL_ERROR "CURATOR_PJRT_HALO requires CURATOR_PJRT_CUDA and BUILD_MPI")
endif()
if(CURATOR_PJRT_CUDA)
  if(NOT (CURATOR_PJRT_ONLY OR CURATOR_PJRT))
    message(FATAL_ERROR "CURATOR_PJRT_CUDA requires CURATOR_PJRT or CURATOR_PJRT_ONLY")
  endif()
  find_package(CUDAToolkit REQUIRED)
  set(_curator_cuda_sources ${LAMMPS_SOURCE_DIR}/CURATOR/pjrt/curator_pjrt.cpp)
  if(CURATOR_PJRT_HALO)
    set(CURATOR_XLA_INCLUDE_DIR "" CACHE PATH "JAX include directory containing xla/ffi/api/ffi.h")
    if(NOT CURATOR_XLA_INCLUDE_DIR OR NOT EXISTS "${CURATOR_XLA_INCLUDE_DIR}/xla/ffi/api/ffi.h")
      message(FATAL_ERROR "Set CURATOR_XLA_INCLUDE_DIR to the JAX include directory containing xla/ffi/api/ffi.h")
    endif()
    find_package(Threads REQUIRED)
    target_link_libraries(lammps PRIVATE Threads::Threads)
    # Both sources must see the same inline CUDA FFI handlers in curator_pjrt_halo.h.
    list(APPEND _curator_cuda_sources ${LAMMPS_SOURCE_DIR}/CURATOR/pjrt/pair_curator_pjrt.cpp)
    set_property(SOURCE ${_curator_cuda_sources} APPEND PROPERTY COMPILE_DEFINITIONS CURATOR_PJRT_HALO)
    set_property(SOURCE ${_curator_cuda_sources} APPEND PROPERTY INCLUDE_DIRECTORIES
      "${LAMMPS_SOURCE_DIR}/CURATOR/distributed")
    set_property(SOURCE ${_curator_cuda_sources} APPEND PROPERTY COMPILE_OPTIONS
      -isystem "${CURATOR_XLA_INCLUDE_DIR}")
  endif()
  set_property(SOURCE ${_curator_cuda_sources} APPEND PROPERTY COMPILE_DEFINITIONS CURATOR_PJRT_CUDA)
  unset(_curator_cuda_sources)
  target_link_libraries(lammps PRIVATE CUDA::cudart)
endif()
if(CURATOR_PJRT_ONLY OR CURATOR_PJRT)
  target_include_directories(lammps PRIVATE ${LAMMPS_SOURCE_DIR}/CURATOR/pjrt)
  target_sources(lammps PRIVATE
    ${LAMMPS_SOURCE_DIR}/CURATOR/pjrt/curator_pjrt.cpp
    ${LAMMPS_SOURCE_DIR}/CURATOR/pjrt/pair_curator_pjrt.cpp)
  target_link_libraries(lammps PRIVATE ${CMAKE_DL_LIBS})
  AddStyleHeader(${LAMMPS_SOURCE_DIR}/CURATOR/pjrt/pair_curator_pjrt.h PAIR)
  get_filename_component(_curator_pjrt_license "${LAMMPS_SOURCE_DIR}/CURATOR/pjrt/LICENSE.openxla" REALPATH)
  install(FILES "${_curator_pjrt_license}" DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/curator")
  unset(_curator_pjrt_license)
endif()
if(CURATOR_PJRT_ONLY)
  # Upstream skipped the CURATOR glob. Only the manifest is shared with
  # the ordinary pair styles, and PJRT loads the runtime plugin via dlopen.
  target_include_directories(lammps PRIVATE ${LAMMPS_SOURCE_DIR}/CURATOR)
  target_sources(lammps PRIVATE ${LAMMPS_SOURCE_DIR}/CURATOR/curator_model_manifest.cpp)
  return()
elseif(NOT EXISTS "${LAMMPS_SOURCE_DIR}/CURATOR/pair_curator.cpp")
  message(FATAL_ERROR "Configure this PJRT-only installation with -DCURATOR_PJRT_ONLY=ON")
endif()

target_include_directories(lammps PRIVATE ${LAMMPS_SOURCE_DIR}/CURATOR/optional)
option(CURATOR_NATIVE_CUDA "Build native descriptor CUDA executors" ${Kokkos_ENABLE_CUDA})
# Upstream's bundled f2c BLAS/LAPACK is host code. Compiling it through nvcc
# injects CUDA math declarations that conflict with its C-linkage prototypes.
# nvcc_wrapper supports dispatching individual targets to the host compiler.
if(TARGET linalg AND PKG_KOKKOS AND Kokkos_ENABLE_CUDA AND
   LAMMPS_CXX_COMPILER_NAME STREQUAL "nvcc_wrapper")
  target_compile_options(linalg PRIVATE --host-only)
endif()
find_package(Torch REQUIRED)
# Some CPU wheels bundle MKL. Caffe2 still asks LAMMPS FindMKL for the
# optional SDK and publishes CMake's missing-header sentinel as a directory.
if(TARGET caffe2::mkl AND NOT MKL_INCLUDE_DIR)
  get_target_property(_curator_mkl_paths caffe2::mkl INTERFACE_INCLUDE_DIRECTORIES)
  if(_curator_mkl_paths MATCHES "MKL_INCLUDE_DIR-NOTFOUND")
    list(FILTER _curator_mkl_paths EXCLUDE REGEX "(^|/)MKL_INCLUDE_DIR-NOTFOUND$")
    set_property(TARGET caffe2::mkl PROPERTY INTERFACE_INCLUDE_DIRECTORIES "${_curator_mkl_paths}")
  endif()
  unset(_curator_mkl_paths)
endif()
if(TORCH_CUDA_LIBRARIES)
  set_property(SOURCE ${LAMMPS_SOURCE_DIR}/CURATOR/pair_curator_torch.cpp
    APPEND PROPERTY COMPILE_DEFINITIONS CURATOR_TORCH_CUDA)
elseif(CURATOR_NATIVE_CUDA)
  message(FATAL_ERROR "CURATOR_NATIVE_CUDA requires a CUDA build of LibTorch")
endif()
if(TORCH_CXX_FLAGS)
  separate_arguments(CURATOR_TORCH_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
  target_compile_options(lammps PUBLIC ${CURATOR_TORCH_FLAGS})
endif()
if(TARGET Torch::Torch)
  target_link_libraries(lammps PUBLIC Torch::Torch)
else()
  target_include_directories(lammps PUBLIC ${TORCH_INCLUDE_DIRS})
  target_link_libraries(lammps PUBLIC ${TORCH_LIBRARIES})
endif()
if(PKG_ML-IAP AND MLIAP_ENABLE_PYTHON)
  target_compile_definitions(lammps PRIVATE CURATOR_HAS_MLIAP)
  target_link_libraries(lammps PRIVATE Python::NumPy)
endif()
if(PKG_KOKKOS)
  target_compile_definitions(lammps PRIVATE CURATOR_HAS_KOKKOS)
  AddStyleHeader(${LAMMPS_SOURCE_DIR}/CURATOR/optional/pair_curator_kokkos.h PAIR)
endif()
if(CURATOR_NATIVE_CUDA)
  if(NOT PKG_KOKKOS OR NOT Kokkos_ENABLE_CUDA)
    message(FATAL_ERROR "CURATOR_NATIVE_CUDA requires Kokkos CUDA")
  endif()
  target_compile_definitions(lammps PRIVATE CURATOR_NATIVE_CUDA)
  target_include_directories(lammps PRIVATE ${LAMMPS_SOURCE_DIR}/CURATOR/native)
  AddStyleHeader(${LAMMPS_SOURCE_DIR}/CURATOR/native/compute_curator_pressure_kokkos.h COMPUTE)
  target_sources(lammps PRIVATE
    ${LAMMPS_SOURCE_DIR}/CURATOR/native/compute_curator_pressure_kokkos.cpp
    ${LAMMPS_SOURCE_DIR}/CURATOR/native/pair_curator_desc_kokkos.cpp
    ${LAMMPS_SOURCE_DIR}/CURATOR/native/descriptor_model.cpp
    ${LAMMPS_SOURCE_DIR}/CURATOR/native/descriptor_neighbors.cpp
    ${LAMMPS_SOURCE_DIR}/CURATOR/native/curator_cdesc.cpp
    ${LAMMPS_SOURCE_DIR}/CURATOR/native/ace/ace_cuda.cpp
    ${LAMMPS_SOURCE_DIR}/CURATOR/native/cace/cace_cuda.cpp
    ${LAMMPS_SOURCE_DIR}/CURATOR/native/dpa4c/dpa4c_cuda.cpp
    ${LAMMPS_SOURCE_DIR}/CURATOR/native/mtp/mtp_cuda.cpp
    ${LAMMPS_SOURCE_DIR}/CURATOR/native/nep/nep_cuda.cpp)
endif()
