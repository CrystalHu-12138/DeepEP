#ifndef CV950_HOST_HANDSHAKE_H
#define CV950_HOST_HANDSHAKE_H
#include <stdatomic.h>
#include <stdint.h>

/* CPU model ONLY. One directed slot, one producer, one consumer.
 * 2k -> free for generation k; 2k+1 -> ready; 2k+2 -> released.
 * Map (direction, slot, k) to a unique data version in the tiling.
 * No wrap: reset only after quiescence, keep k < UINT32_MAX/2.
 * These atomics do not establish Ascend pipeline or GM visibility. */
typedef struct {
    _Atomic uint32_t turn;
} cv_hs;

static inline int cv_can_write(const cv_hs* p, uint32_t k)
{
    return atomic_load_explicit(&p->turn, memory_order_acquire) == 2u * k;
}
static inline void cv_publish(cv_hs* p, uint32_t k)
{
    atomic_store_explicit(&p->turn, 2u * k + 1, memory_order_release);
}
static inline int cv_can_read(const cv_hs* p, uint32_t k)
{
    return atomic_load_explicit(&p->turn, memory_order_acquire) == 2u * k + 1;
}
static inline void cv_release(cv_hs* p, uint32_t k)
{
    atomic_store_explicit(&p->turn, 2u * k + 2, memory_order_release);
}
#endif
