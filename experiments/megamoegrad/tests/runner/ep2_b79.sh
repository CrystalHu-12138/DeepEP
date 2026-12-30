# Source in a clean shell for the 32-core EP2 wide Wgrad experiment.
source "$(dirname "${BASH_SOURCE[0]}")/ep2_b64.sh"
export MEGAMOEGRAD_FIX_PAIR=2 MEGAMOEGRAD_PRIVATE_ROWS=1 MEGAMOEGRAD_WIDE_DW=1
