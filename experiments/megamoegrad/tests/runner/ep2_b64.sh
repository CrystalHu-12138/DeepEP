# Same kernel as b61. QP 21 uses Clos on the tested 32-core pair.
source "$(dirname "${BASH_SOURCE[0]}")/ep2_b61.sh"
export MEGAMOEGRAD_ROUTES=0x11x10x11x10x11x10x11x11x111111
