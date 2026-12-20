# B4 (#125): the Kokkos canary's follow-up. The first L4 canary died in Verlet setup with
#   cudaDeviceSynchronize() error( cudaErrorIllegalAddress): an illegal memory access was encountered
# inside AtomKokkos::map_set_device, after "Kokkos::Cuda::initialize WARNING: running kernels compiled for
# compute capability 5.0 on device with compute capability 8.9". Its deck was lammps-real's run-0 deck, which
# adds `atom_modify map hash` to upstream's physics. This asks whether that is Kokkos on this card at all or
# that deck: four KOKKOS runs on the same card and binary, nothing else changed, each reported, none asserted.
#   1. bench/in.lj (LJ melt, 32,000 atoms, atomic: no molecular map, no PPPM), 100 steps
#   2. the recipe's deck verbatim (no atom_modify line), run 0
#   3. the run-0 deck with `atom_modify map array` instead of hash
#   4. the canary's deck again (map hash), with CUDA_LAUNCH_BLOCKING=1 so the fault is reported at its kernel
# Sourced after the env twin installs, with b2_in_lib.sh.
D=/tmp/out/lmp-$L_TAG; mkdir -p "$D"; cd "$D" || exit 1
. /tmp/b2_in_lib.sh
: > "$D/checks.txt"
export CUDA_CACHE_PATH=/tmp/nvcache-$L_TAG CUDA_CACHE_MAXSIZE=4294967296 OMP_NUM_THREADS=1
M1="mpiexec -n 1 --bind-to none"
KK="-k on g 1 -sf kk"
printf '9b14e259b99b8a28ebbfd86715524c415f82cd5912c164c3827991ac32f23863  /tmp/data.rhodo\n' | sha256sum -c --quiet
chk data_pinned $? "data.rhodo 9b14e259..."
ln -sf /tmp/data.rhodo data.rhodo
ls /var/tmp/env/conda-meta/ | grep -E '^(lammps|cuda-cudart)-[0-9]' > build.txt
gpu_capture
cat > in.lj <<'DECK'
variable        x index 1
variable        y index 1
variable        z index 1
variable        xx equal 20*$x
variable        yy equal 20*$y
variable        zz equal 20*$z
units           lj
atom_style      atomic
lattice         fcc 0.8442
region          box block 0 ${xx} 0 ${yy} 0 ${zz}
create_box      1 box
create_atoms    1 box
mass            1 1.0
velocity        all create 1.44 87287 loop geom
pair_style      lj/cut 2.5
pair_coeff      1 1 1.0 1.0 2.5
neighbor        0.3 bin
neigh_modify    delay 0 every 20 check no
fix             1 all nve
run             100
DECK
# the recipe's deck (recipes/lammps/01-rhodo.task.json), verbatim except run 1000 -> run 0
cat > in.rhodo-run0 <<'DECK'
units           real
neigh_modify    delay 5 every 1

atom_style      full
bond_style      harmonic
angle_style     charmm
dihedral_style  charmm
improper_style  harmonic
pair_style      lj/charmm/coul/long 8.0 10.0
pair_modify     mix arithmetic
kspace_style    pppm 1e-4

read_data       data.rhodo

replicate       2 2 1

fix             1 all shake 0.0001 5 0 m 1.0 a 232
fix             2 all npt temp 300.0 300.0 100.0 &
                z 0.0 0.0 1000.0 mtk no pchain 0 tchain 1

special_bonds   charmm

thermo          100
thermo_style    multi
timestep        2.0

run             0
DECK
mkdeck() {  # MAP_STYLE
cat <<DECK
units           real
neigh_modify    delay 5 every 1
atom_style      full
atom_modify     map $1
bond_style      harmonic
angle_style     charmm
dihedral_style  charmm
improper_style  harmonic
pair_style      lj/charmm/coul/long 8.0 10.0
pair_modify     mix arithmetic
kspace_style    pppm 1e-4
read_data       /tmp/data.rhodo
replicate       1 1 1
fix             1 all shake 0.0001 5 0 m 1.0 a 232
fix             2 all npt temp 300.0 300.0 100.0 z 0.0 0.0 1000.0 mtk no pchain 0 tchain 1
special_bonds   charmm
thermo_style    custom step ke pe ebond eangle edihed eimp evdwl ecoul elong press vol
thermo_modify   format float %.17g
timestep        2.0
run             0
DECK
}
mkdeck array > in.s0-base-maparray
mkdeck hash > in.s0-base-maphash
one() {  # TAG DECK [ENV=VAL]
  local tag=$1 deck=$2 t0 rc; shift 2
  : > "/tmp/tach-mark/$B2_NAME-$tag.start" 2>/dev/null
  smp_start "$tag"
  t0=$(date +%s.%N)
  env "$@" timeout 900 $M1 lmp $KK -in "$deck" -log "$tag.log" > "$tag.out" 2>&1; rc=$?
  smp_stop
  : > "/tmp/tach-mark/$B2_NAME-$tag.end" 2>/dev/null
  local wall; wall=$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')
  local done=no; grep -q 'Total wall time' "$tag.log" 2>/dev/null && done=yes
  rep "$tag" "rc $rc, completed $done, ${wall}s; $(grep -hE 'cudaError|illegal|ERROR|Loop time' "$tag.out" "$tag.log" 2>/dev/null | head -2 | tr -s ' ' | tr '\n' ' ' | cut -c1-300)"
  grep -n -E 'Kokkos_Cuda|cudaError|map_set|_kokkos|Kokkos::Impl' "$tag.out" 2>/dev/null | head -12 > "$tag.trace.txt"
  echo "$tag rc=$rc completed=$done wall_s=$wall" >> invocations.txt
}
one lj in.lj
one rhodo-recipe-run0 in.rhodo-run0
one s0-maparray in.s0-base-maparray
one s0-maphash-blocking in.s0-base-maphash CUDA_LAUNCH_BLOCKING=1
nvidia-smi -L > gpus-end.txt 2>&1
{
  echo "status: DIAG (reported, not asserted)"
  echo "task: B4 LAMMPS Kokkos canary follow-up, $L_TAG: which KOKKOS runs survive on this card"
  echo "gpu: $GPUNAME  driver: $DRIVER  driver_cuda_ceiling: $DRV_CEIL  hbm_total_mib: $HBM_TOTAL"
  echo "--- invocations ---"; cat invocations.txt
  echo "--- checks ---"; cat checks.txt
} > smoke-check.txt
cat smoke-check.txt
