# Extra HU windows appended (in this order) to the 5 windows of windows.yaml by nu_extract.py --extra "name:L:W" for the groups with W > 5.
# Token meaning depends on the exact windows AND their order, so these must equal the thin run's call.
# VERIFIED 2026-11-30 (user-approved) from two independent sources that agree:
#   (a) reproduction scripts: live_inference/live_features.py lines 118-123 (CROPS table: fa air:-700:1000; ath calc:300:800; gs stone:60:250, calc:300:800),
#       CG/10000_data/owl_best/remote/a6_gs.sh line 25 (--extra stone:60:250 calc:300:800; reproduced on 6 Merlin cases, error 5e-4),
#       CG/10000_data/owl_best/remote/b_extract.sh lines 18 (fa --extra air:-700:1000) and 20 (ath --extra calc:300:800);
#   (b) region_units report.md text (free_air air L-700/W1000; atherosclerosis calc L300/W800; gallstones stone L60/W250 + calc L300/W800).
#   free_air        W=6 : air:-700:1000
#   atherosclerosis W=6 : calc:300:800
#   gallstones      W=7 : stone:60:250 calc:300:800   (stone window first; extras become the 6th and 7th windows after the 5 of windows.yaml)
# Names are ignored by the extractor (only L and W are used); order is token order.  Override without editing:
#   EXTRA_ATH="calc:300:800" EXTRA_GS="stone:60:250 calc:300:800" EXTRA_FA="air:-700:1000"
# Gate: WINDOWS_VERIFIED now defaults to 1 (verified above); set WINDOWS_VERIFIED=0 with STRICT_EXTRA=1 to force the refusal again.
EXTRA_FA="air:-700:1000"
# Strict mode (STRICT_EXTRA=1, default) refuses to run ath / gs until WINDOWS_VERIFIED=1 is exported, i.e. until a human has confirmed them.
EXTRA_FA=${EXTRA_FA:-"air:-700:1000"}
EXTRA_ATH=${EXTRA_ATH:-"calc:300:800"}
EXTRA_GS=${EXTRA_GS:-"stone:60:250 calc:300:800"}
check_windows_verified() {
  if [ "${STRICT_EXTRA:-1}" = 1 ] && [ "${WINDOWS_VERIFIED:-1}" != 1 ]; then
    echo "WINDOWS_VERIFIED!=1: atherosclerosis / gallstones extra windows were explicitly set unverified (WINDOWS_VERIFIED=0)"
    return 1
  fi
}
