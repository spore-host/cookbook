# B2 step 1 (#125): the GROMACS step-0 fixed point, re-checked on the STAGED tpr. B1's GPU half ran on a
# tpr its task rebuilt, which differs from the staged one in 4 bytes (grompp's LD seed); its CPU half
# (C1, c8a.4xlarge, 16 threads) read the staged tpr by pin. Here the GPU half reads the same staged bytes,
# so the comparison is like for like. The bound is the plan's, pre-registered and unchanged:
# |dE|/|E| < 1e-5 on the step-0 potential energy, both mixed precision, against C1's -178904.578125.
# Its control (fourier-spacing 0.12 -> 0.16 on the GPU) must exceed the bound.
#
# Diagnostics alongside, reported and never asserted, so a decision can be made from one run if the
# gap persists: a repeat (is GPU step 0 deterministic?), the same binary CPU-only on this box at 16 and 8
# threads (is C1's value host-independent? how much does reduction order alone move it?), per-term
# energies at full precision, the GPU with PME on the CPU, and the GPU nonbonded kernel forced to its
# tabulated and analytical Ewald correction (GMX_GPU_NB_TAB_EWALD / GMX_GPU_NB_ANA_EWALD).
# Sourced after the env twin installs, with b2_in_lib.sh. smoke-check.txt on every path.
D=/tmp/out/gmx-step0; mkdir -p "$D"; cd "$D" || exit 1
. /tmp/b2_in_lib.sh
: > "$D/checks.txt"
GMX="mpiexec -n 1 --bind-to none gmx_mpi"
E_C1=-178904.578125   # results/b1-c1/step0-cpu.txt: C1's CPU step 0 on this staged tpr (pin d29eee7c...)

cp /tmp/spc21087.tpr /tmp/spc21087-fs016.tpr "$D/" 2>/dev/null
printf 'd29eee7cc9bee43e577d74b1d253b434f4fa51b25a9993000e56dee8948a07f1  spc21087.tpr\nda297800d1fe107583ca2507611b7e7ee064a58f031e018657159e51e5830974  spc21087-fs016.tpr\n' | sha256sum -c --quiet; RC_PIN=$?
chk tpr_is_the_staged_one $RC_PIN "$(sha256sum spc21087.tpr | cut -c1-16)... (want d29eee7c..., the tpr C1 read)"
gpu_capture
$GMX -version > "$D/gmx-version.txt" 2>&1
CUDA_RT=$(awk -F': *' '/^CUDA runtime/{print $2; exit}' "$D/gmx-version.txt")
rep cuda_runtime_used "CUDA runtime $CUDA_RT (gmx -version); $(awk -F': *' '/^CUDA driver/{print "CUDA driver (as GROMACS reads it) " $2; exit}' "$D/gmx-version.txt")"

# step0 TPR TAG NTOMP FLAGS... -> per-term step-0 energies at full precision into s0-TAG.terms
step0() {
  local tpr=$1 tag=$2 nt=$3; shift 3
  $GMX mdrun -s "$tpr" -deffnm "s0-$tag" -nsteps 0 -ntomp "$nt" "$@" > "s0-$tag.out" 2>&1
  printf 'LJ-(SR)\nCoulomb-(SR)\nCoul.-recip.\nPotential\n\n' | $GMX energy -f "s0-$tag.edr" -o "s0-$tag.xvg" -dp > "s0-$tag-energy.log" 2>&1
  awk '!/^[#@]/ && NF>=5 {print "LJ_SR " $2; print "Coulomb_SR " $3; print "Coul_recip " $4; print "Potential " $5}' "s0-$tag.xvg" > "s0-$tag.terms" 2>/dev/null
  awk '$1=="Potential"{print $2}' "s0-$tag.terms"
}
GPUF="-nb gpu -pme gpu -update gpu"
CPUF="-nb cpu -pme cpu -update cpu"
E_G1=$(step0 spc21087.tpr gpu 8 $GPUF)
E_G2=$(step0 spc21087.tpr gpu-repeat 8 $GPUF)
E_G16=$(step0 spc21087-fs016.tpr gpu-fs016 8 $GPUF)
E_C16=$(step0 spc21087.tpr cpu16 16 $CPUF)
E_C8=$(step0 spc21087.tpr cpu8 8 $CPUF)
E_GPMEC=$(step0 spc21087.tpr gpu-pmecpu 8 -nb gpu -pme cpu -update cpu)
E_TAB=$(export GMX_GPU_NB_TAB_EWALD=1; step0 spc21087.tpr gpu-tabewald 8 $GPUF)
E_ANA=$(export GMX_GPU_NB_ANA_EWALD=1; step0 spc21087.tpr gpu-anaewald 8 $GPUF)
grep -hE 'GPU.*selected|PME tasks will do|on the GPU|nonbonded short-range kernels|Ewald' s0-gpu.log > "$D/offload-step0.txt" 2>/dev/null
for t in gpu-tabewald gpu-anaewald; do echo "--- $t"; grep -iE 'Ewald|kernel' "s0-$t.log" | head -8; done >> "$D/offload-step0.txt" 2>/dev/null

GAP=$(rel "$E_G1" "$E_C1")
CTRL=$(rel "$E_G16" "$E_G1")
chk step0_gpu_parsed $(num "$E_G1" && num "$E_G16"; echo $?) "GPU Epot(step 0) $E_G1 (fs 0.12)  $E_G16 (fs 0.16) kJ/mol"
chk step0_control_exceeds_bound $(gt "$CTRL" 1e-5; echo $?) "GPU fs 0.12 vs 0.16 |dE|/|E| $CTRL  must exceed 1e-5"
chk step0_gpu_vs_c1_cpu $(lt "$GAP" 1e-5; echo $?) "GPU $E_G1 vs C1 CPU $E_C1: |dE|/|E| $GAP  want < 1e-5 (the plan's bound, unchanged)"
rep step0_gpu_repeat "$E_G2  ($(rel "$E_G2" "$E_G1") from the first GPU call)"
rep step0_cpu_this_box_16t "$E_C16  ($(rel "$E_C16" "$E_C1") from C1's c8a value; same binary, same threads, other host)"
rep step0_cpu_this_box_8t "$E_C8  ($(rel "$E_C8" "$E_C16") from 16 threads: reduction order alone)"
rep step0_gpu_pme_on_cpu "$E_GPMEC  ($(rel "$E_GPMEC" "$E_C1") from C1)"
rep step0_gpu_tab_ewald "$E_TAB  ($(rel "$E_TAB" "$E_C1") from C1)"
rep step0_gpu_ana_ewald "$E_ANA  ($(rel "$E_ANA" "$E_C1") from C1)"
{ printf '%-14s' term; for t in gpu gpu-repeat cpu16 cpu8 gpu-pmecpu gpu-tabewald gpu-anaewald gpu-fs016; do printf ' %22s' "$t"; done; echo
  for k in LJ_SR Coulomb_SR Coul_recip Potential; do
    printf '%-14s' "$k"
    for t in gpu gpu-repeat cpu16 cpu8 gpu-pmecpu gpu-tabewald gpu-anaewald gpu-fs016; do printf ' %22s' "$(awk -v k=$k '$1==k{print $2}' "s0-$t.terms" 2>/dev/null)"; done; echo
  done
  echo "C1 (c8a.4xlarge, 16 threads, the staged tpr): Potential $E_C1"
} > "$D/step0-terms.txt"
nvidia-smi -L > "$D/gpus-end.txt" 2>&1
{
  echo "status: $([ -z "$FAILS" ] && echo PASS || echo "FAIL:$FAILS")"
  echo "task: B2 step 1, GROMACS 2026.3 CUDA step-0 fixed point on the staged spc21087.tpr, GPU vs C1's CPU"
  echo "gpu: $GPUNAME  driver: $DRIVER  driver_cuda_ceiling: $DRV_CEIL  cuda_runtime_used: $CUDA_RT"
  echo "--- checks ---"; cat "$D/checks.txt"
  echo "--- per-term step-0 energies, kJ/mol (gmx energy -dp) ---"; cat "$D/step0-terms.txt"
  echo "--- md.log lines ---"; cat "$D/offload-step0.txt"
} > "$D/smoke-check.txt"
cat "$D/smoke-check.txt"
[ -z "$FAILS" ]
