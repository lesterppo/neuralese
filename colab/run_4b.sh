#!/bin/bash
# Colab LLM latent leg rerun wrapper (UNPROVEN pending rerun — see README.md).
# Provisions a T4, runs driver_4b.py with interim results.json pulls
# (bank-per-phase survival), tears down, restores the default account.
#
# Environment:
#   COLAB_CLI             path to a Colab CLI supporting
#                         new/exec/download/stop/sessions --registry-file
#   COLAB_ACCOUNT_SWITCH  optional account-switcher command; called with the
#                         account arg, and with $COLAB_RESTORE_ACCOUNT at end
#   COLAB_RESTORE_ACCOUNT account to restore afterwards (optional)
# Usage: bash colab/run_4b.sh [account]
set -u
ACCT="${1:-}"
cd "$(dirname "$0")"
COLAB="${COLAB_CLI:?set COLAB_CLI to your Colab CLI path}"
REG="$PWD/sessions4b.json"
mkdir -p results4b
restore() {
  if [ -n "${COLAB_ACCOUNT_SWITCH:-}" ] && [ -n "${COLAB_RESTORE_ACCOUNT:-}" ]; then
    "$COLAB_ACCOUNT_SWITCH" "$COLAB_RESTORE_ACCOUNT" || true
  fi
}
if [ -n "${COLAB_ACCOUNT_SWITCH:-}" ] && [ -n "$ACCT" ]; then
  "$COLAB_ACCOUNT_SWITCH" "$ACCT" || exit 1
fi
if ! "$COLAB" new -s neu4b --gpu T4 --registry-file "$REG" --json; then
  echo "PROVISION_FAILED acct=$ACCT"
  restore
  exit 2
fi
"$COLAB" exec -s neu4b --registry-file "$REG" -f driver_4b.py --timeout 3600 > driver4b.log 2>&1 &
EXEC_PID=$!
while kill -0 $EXEC_PID 2>/dev/null; do
  sleep 180
  timeout 120 "$COLAB" download -s neu4b --registry-file "$REG" \
    /content/results.json results4b/results.json >/dev/null 2>&1 || true
  echo "interim pull $(date -u +%H:%M:%S)UTC log_tail:"; tail -2 driver4b.log
done
wait $EXEC_PID; echo EXEC_RC=$?
tail -20 driver4b.log
"$COLAB" download -s neu4b --registry-file "$REG" /content/results.json results4b/results.json || true
"$COLAB" download -s neu4b --registry-file "$REG" /content/latent_adapter_4b.pt results4b/latent_adapter_4b.pt || true
"$COLAB" download -s neu4b --registry-file "$REG" /content/latent_adapter_4b_recurrent.pt results4b/latent_adapter_4b_recurrent.pt || true
"$COLAB" download -s neu4b --registry-file "$REG" /content/partner_translator_4b.pt results4b/partner_translator_4b.pt || true
sha256sum results4b/* 2>/dev/null | tee results4b/SHA256SUMS
"$COLAB" stop -s neu4b --json || "$COLAB" stop -s neu4b --registry-file "$REG" --json || true
"$COLAB" sessions --registry-file "$REG" --json || true
restore
echo "RUN_4B_DONE acct=$ACCT"
