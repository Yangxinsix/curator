# Shared settings for the HHU build and launch scripts. Both use Bash.
check_profile() {
  case "$profile" in
    cpu|cuda-sm80|cuda-sm86) ;;
    *) echo "Expected cpu, cuda-sm80 or cuda-sm86. Got '$profile'." >&2; exit 2 ;;
  esac
}

# The caller supplies an absolute build root. Extra site dependencies may
# require another bind via the runtime's SINGULARITY_BIND or APPTAINER_BIND.
prepare_container() {
  local runtime=${CURATOR_CONTAINER_RUNTIME:-singularity}
  image=${CURATOR_CONTAINER_IMAGE:-$HOME/images/curator-dev.sif}
  env_prefix=SINGULARITYENV_
  if [[ ${runtime##*/} == apptainer ]]; then env_prefix=APPTAINERENV_; fi
  container=("$runtime" exec --cleanenv --bind "$root")
  if [[ -n ${CURATOR_CONTAINER_DNS:-} ]]; then
    container+=(--dns "$CURATOR_CONTAINER_DNS")
  fi
}

forward_env() {
  local name
  for name in "$@"; do
    [[ -n $name && -v $name ]] || continue
    export "${env_prefix}${name}=${!name}"
  done
}
