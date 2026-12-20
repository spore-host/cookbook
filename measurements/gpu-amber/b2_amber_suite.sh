# B2 step 2b (#125): Amber's own CUDA test suite, on the rebuilt tree, on an L4, before any Amber timing
# row. Its own runner, its own way: $AMBERHOME/test/test_amber_cuda_serial.sh <PREC_MODEL>, from
# $AMBERHOME/test, with PMEMDHOME set (the runner sets AMBERHOME from it). It runs `make -k
# test.cuda.serial2`, each Run.* script diffs its output against the saved GPU_<PREC> file with dacdif at
# that test's own tolerance, and the runner counts "PASS", "FAILURE:" and "Program error" lines.
# Its own pass rule is kept as the bound: DPFP (its "testing mode") passes only with no failure beyond
# the ignored ones and no error; SPFP passes when failures do not outnumber passes and there is no
# error (the runner's comment: SPFP is more sensitive, ~230 passes / 90 failures typical on sm7).
# Logs and diffs are licensed output: /tmp/private only. /tmp/out gets counts, names and the verdicts.
# In the pinned runtime image, as root, the tree at /amber/pmemd26. SPFP first; DPFP if SPFP took < 20 min.
D=/tmp/out/amber-suite; mkdir -p "$D" /tmp/private/suite; cd "$D" || exit 1
: > "$D/checks.txt"
for pass in 1 2; do dpkg -i /tmp/amber-debs/*.deb > "$D/dpkg-pass$pass.log" 2>&1; RC_DPKG=$?; done
. /tmp/b2_in_lib.sh
chk debs_offline_install $([ $RC_DPKG = 0 ] && command -v python3 > /dev/null && command -v csh > /dev/null && command -v gawk > /dev/null; echo $?) "dpkg -i x2 (pre-depends) rc $RC_DPKG; python3 $(command -v python3) csh $(command -v csh) gawk $(command -v gawk)"
export PMEMDHOME=/amber/pmemd26 AMBERHOME=/amber/pmemd26 PATH=/amber/pmemd26/bin:$PATH LD_LIBRARY_PATH=/amber/pmemd26/lib:$LD_LIBRARY_PATH
gpu_capture
cd "$AMBERHOME/test" || { chk test_dir 1 "no $AMBERHOME/test"; }
for PREC in SPFP DPFP; do
  if [ $PREC = DPFP ] && ! awk -v w="${SPFP_WALL:-9999}" 'BEGIN{exit !(w < 1200)}'; then
    rep suite-DPFP "not run: SPFP took ${SPFP_WALL}s (the task runs DPFP only if SPFP took < 20 min)"; continue
  fi
  smp_start "suite-$PREC"
  ./test_amber_cuda_serial.sh $PREC > "$D/runner-$PREC.out" 2>&1; RC=$?
  smp_stop
  [ $PREC = SPFP ] && SPFP_WALL=$SMP_WALL
  LOG=$(ls -t "$AMBERHOME"/logs/test_amber_cuda_serial/*.log 2>/dev/null | head -1)
  cp "$LOG" "/tmp/private/suite/$PREC.log" 2>/dev/null; cp "${LOG%.log}.diff" "/tmp/private/suite/$PREC.diff" 2>/dev/null
  NP=$(grep --text PASS "$LOG" | wc -l | tr -d ' '); NF=$(grep --text "FAILURE:" "$LOG" | wc -l | tr -d ' ')
  NI=$(grep --text -e "FAILURE: (ignored)" "$LOG" | wc -l | tr -d ' '); NE=$(grep --text "Program [Ee]rror" "$LOG" | wc -l | tr -d ' ')
  # per test: the Run.* script make launched, and each comparison's outcome (names only, no output text)
  awk '/^cd .*&& *\.\/Run\./{t=$0; sub(/^cd +/,"",t); sub(/ *&& *\.\//,"/",t); sub(/ .*/,"",t)}
       /^diffing /{f=$2} /^PASSED/{print "PASS", t, f} /FAILURE:/{print ($0 ~ /ignored/ ? "FAIL-ignored" : "FAIL"), t, f}
       /Program [Ee]rror/{print "ERROR", t, "-"}' "$LOG" > "$D/suite-$PREC-outcomes.txt"
  awk '{print $1, $2}' "$D/suite-$PREC-outcomes.txt" | sort -u | awk '{n[$1]++} END{for (k in n) printf "%s=%d ", k, n[k]; print ""}' > "$D/suite-$PREC-per-test.txt"
  grep -E '^(FAIL|ERROR)' "$D/suite-$PREC-outcomes.txt" | awk '{print $2}' | sort -u | awk -F/ '{print $1}' | sort | uniq -c > "$D/suite-$PREC-fail-dirs.txt"
  if [ $PREC = DPFP ]; then OK=$([ "$NF" -le "$NI" ] && [ "$NE" = 0 ]; echo $?); RULE="failures <= ignored and no errors"
  else OK=$([ "$NF" -le "$NP" ] && [ "$NE" = 0 ]; echo $?); RULE="failures <= passes and no errors"; fi
  chk "suite-$PREC-runner-rule" $OK "$NP comparisons passed, $NF possible FAILURE ($NI ignored), $NE program errors; runner rc $RC; its own rule: $RULE; wall ${SMP_WALL}s"
  rep "suite-$PREC-tests" "$(cat "$D/suite-$PREC-per-test.txt")(Run.* scripts by worst outcome are in suite-$PREC-outcomes.txt)"
  rep "suite-$PREC-util" "$(plat "$SMP_CSV")"
  tail -6 "$LOG" > "$D/suite-$PREC-summary.txt"
done
du -sh "$AMBERHOME/logs" > "$D/logs-size.txt" 2>&1
nvidia-smi -L > "$D/gpus-end.txt" 2>&1
{
  echo "status: $([ -z "$FAILS" ] && echo PASS || echo "FAIL:$FAILS")"
  echo "task: B2 Amber 26 own CUDA test suite (test_amber_cuda_serial.sh), the rebuilt tree, $GPUNAME"
  echo "gpu: $GPUNAME  driver: $DRIVER  driver_cuda_ceiling: $DRV_CEIL  cuda_runtime: 12.8 (pinned runtime image)"
  echo "--- checks ---"; cat "$D/checks.txt"
  for p in SPFP DPFP; do [ -s "$D/suite-$p-summary.txt" ] && { echo "--- $p: the runner's own summary ---"; cat "$D/suite-$p-summary.txt"; echo "--- $p: failing test directories ---"; cat "$D/suite-$p-fail-dirs.txt"; }; done
} > "$D/smoke-check.txt"
cat "$D/smoke-check.txt"
chmod -R a+rX /tmp/private /tmp/out 2>/dev/null
[ -z "$FAILS" ]
