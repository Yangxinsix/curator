# Shared native runtime for the CPU, SM80 and SM86 Environment Modules.
proc ModulesHelp {} {
    puts stderr "Curator LAMMPS native runtime (glibc >= 2.34). Run lmp or python directly."
    puts stderr "Single GPU: lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in INPUT"
}
proc setting {key fallback} {
    global env
    if {[info exists env($key)] && $env($key) ne ""} {return $env($key)}
    return $fallback
}
module-whatis "Curator LAMMPS, native $profile runtime"
conflict lammps

set root [setting CURATOR_LAMMPS_ROOT $env(HOME)/curator-lammps]
set runtime [setting CURATOR_NATIVE_ROOT $env(HOME)/curator-lammps-native-runtime]
set build $root/build/$profile
set site $runtime/runtime-site
set python_paths [list $root/curator $root/python $root/lammps-source/python $site]
set libraries [list $runtime/lib]
set required [list $build/lmp $build/liblammps.so $runtime/bin/python]
set mpi [setting CURATOR_MPI_PREFIX ""]
if {$mpi ne ""} {
    lappend required $mpi/bin/mpiexec
    lappend libraries $mpi/lib
    prepend-path PATH $mpi/bin
}
set plumed [setting CURATOR_PLUMED_PREFIX ""]
if {$plumed ne ""} {
    set kernel [setting PLUMED_KERNEL $plumed/lib/libplumedKernel.so]
    lappend required $kernel
    pushenv PLUMED_KERNEL $kernel
}
if {$profile eq "cpu"} {
    set version [setting CURATOR_PYTHON_VERSION 3.11]
    set site $root/cpu-env/lib/python$version/site-packages
    set python_paths [linsert $python_paths 0 $site]
    pushenv CUDA_VISIBLE_DEVICES ""
    pushenv CURATOR_FORCE_CPU 1
} else {
    set cuda [setting CURATOR_CUDA_ROOT $root/toolchain/cuda-12.8.1]
    lappend libraries $cuda/lib $cuda/lib64
    foreach dir [lsort [glob -nocomplain -type d $site/nvidia/*/lib]] {
        lappend libraries $dir
    }
}
if {[module-info mode load]} {
    if {[catch {exec getconf GNU_LIBC_VERSION} libc] ||
        ![regexp {^glibc ([0-9]+\.[0-9]+)} $libc -> version] ||
        [package vcompare $version 2.34] < 0} {
        error "The HHU native runtime requires glibc >= 2.34. Use the SIF launcher on older hosts."
    }
    lappend required $site/torch/lib
    foreach path $required {
        if {![file exists $path]} {error "Missing Curator runtime dependency: $path"}
    }
}

# Use path commands for colon-separated lists so module unload restores them.
pushenv PYTHONHOME $runtime
pushenv PYTHONNOUSERSITE 1
foreach dir [lreverse $python_paths] {prepend-path PYTHONPATH $dir}
foreach dir [lreverse [linsert $libraries 0 $build $site/torch/lib]] {prepend-path LD_LIBRARY_PATH $dir}
pushenv LAMMPS_PYTHON_LIBRARY $build/liblammps.so
pushenv CURATOR_LAMMPS_ROOT $root
pushenv CURATOR_NATIVE_ROOT $runtime
pushenv CURATOR_LAMMPS_PROFILE $profile
prepend-path PATH $runtime/bin
prepend-path PATH $build
set threads [setting OMP_NUM_THREADS [setting SLURM_CPUS_PER_TASK 1]]
set cache [setting XDG_CACHE_HOME $env(HOME)/.cache]/curator
pushenv OMP_NUM_THREADS $threads
pushenv MKL_NUM_THREADS [setting MKL_NUM_THREADS $threads]
pushenv TORCHINDUCTOR_COMPILE_THREADS [setting TORCHINDUCTOR_COMPILE_THREADS 1]
pushenv TORCHINDUCTOR_CACHE_DIR [setting TORCHINDUCTOR_CACHE_DIR $cache/inductor]
pushenv TRITON_CACHE_DIR [setting TRITON_CACHE_DIR $cache/triton]
