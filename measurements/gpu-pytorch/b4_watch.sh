# #125 watch legs: B4's tach setup (b4_host.sh) without its DCGM 4.8 canary, for a card type whose first
# landing already ran that canary and passed. The coordinator asked for one canary per card, not per leg.
# Sourced after b4_host.sh. tach_setup_seen WHERE does what tach_setup does except the canary: install
# the binary, start nvidia-dcgm, read the price, and use tach (TACH_USE=1) if dcgmi lists a GPU. The
# verdict names the leg whose canary covers this box. Nothing here can fail the run; a configuration
# never waits on tach (b4_host.sh).
tach_setup_seen() {  # WHERE: the leg, time and verdict of this card type's canary
  local C=$OUT/tach-canary T
  chmod +x "$TACH" 2>/dev/null
  mkdir -p "$TM" "$OUT/tach" "$C" && chmod 1777 "$TM"
  T=$(curl -s -m 5 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')
  case "$(curl -s -m 5 -H "X-aws-ec2-metadata-token: $T" http://169.254.169.254/latest/meta-data/instance-type)" in
    g6.2xlarge) TACH_PRICE=0.9776 ;; g6.4xlarge) TACH_PRICE=1.3232 ;; g6e.2xlarge) TACH_PRICE=2.2421 ;;
    g7e.2xlarge) TACH_PRICE=3.3631 ;; *) TACH_PRICE=0 ;;
  esac
  {
    echo "# tach setup $(date -u +%FT%TZ); price_per_hour $TACH_PRICE; the DCGM 4.8 canary is not re-run: $1"
    sha256sum "$TACH"
    "$TACH" version
    echo "--- sudo systemctl --now enable nvidia-dcgm ---"
    sudo systemctl --now enable nvidia-dcgm 2>&1
    systemctl is-active nvidia-dcgm 2>&1
  } > "$OUT/tach/setup.txt" 2>&1
  if ! dcgmi discovery -l > "$C/dcgmi-discovery.txt" 2>&1; then
    echo "--- dcgmi could not reach a host engine after systemctl; sudo nv-hostengine ---" >> "$OUT/tach/setup.txt"
    sudo nv-hostengine >> "$OUT/tach/setup.txt" 2>&1
    sleep 3
    dcgmi discovery -l > "$C/dcgmi-discovery.txt" 2>&1
  fi
  if grep -q '^| [0-9]' "$C/dcgmi-discovery.txt"; then
    TACH_USE=1
    echo "TACH_USE=1 reason: dcgmi lists the GPU; the canary ran on this card type in $1" > "$C/verdict.txt"
  else
    echo "TACH_USE=0 reason: dcgmi lists no GPU (dcgmi-discovery.txt); the canary that ran on this card type: $1" > "$C/verdict.txt"
  fi
  hlog "tach setup (no canary): nvidia-dcgm $(systemctl is-active nvidia-dcgm 2>&1), price $TACH_PRICE; $(cat "$C/verdict.txt")"
}
