#ifndef CV950_COMM_POLICY_H
#define CV950_COMM_POLICY_H
#include <stdint.h>

/* Host C99 reference. One scheduling domain has 1..64 ranks. The caller
 * owns all queues and commits a selection only after a successful submit.
 * All masks are local snapshots, without self and out-of-domain bits. */
#define CV_NO_PEER 255u

static inline uint64_t cv_bit(unsigned peer)
{
    return UINT64_C(1) << peer;
}

static inline unsigned cv_first(uint64_t candidates, unsigned start)
{
    if (!candidates) return CV_NO_PEER;
    uint64_t tail = candidates & (UINT64_MAX << start);
    uint64_t x = tail ? tail : candidates;
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned)__builtin_ctzll(x);
#else
    unsigned i = 0;
    while (!(x & 1)) {
        x >>= 1;
        ++i;
    }
    return i;
#endif
}

/* A hint, never permission to issue. For uniform traffic, step through
 * offsets 1..ranks-1. Each source starts at a different destination. */
static inline unsigned cv_phase(unsigned src, unsigned ranks, uint32_t turn)
{
    if (ranks <= 1) return CV_NO_PEER;
    unsigned d = src + 1u + turn % (ranks - 1u);
    return d >= ranks ? d - ranks : d;
}

/* Chase a starved queue first, otherwise honor the spread-out preference.
 * A critical peer gets priority in fallback only, to avoid synchronized
 * many-to-one bursts. Keep the round-robin cursor independent of the hint. */
static inline unsigned cv_choose(uint64_t eligible, uint64_t aged, unsigned hint, uint64_t critical, unsigned cursor)
{
    if (eligible & aged) return cv_first(eligible & aged, cursor);
    if (hint < 64 && (eligible & cv_bit(hint))) return hint;
    if (eligible & critical) return cv_first(eligible & critical, cursor);
    return cv_first(eligible, cursor);
}

/* Everything in bytes and ticks. rate is rounded up. Use the queued
 * service of the actual bottleneck, not the sum of parallel paths. */
static inline int cv_refill(uint64_t queued_bytes, uint32_t rate, uint32_t prepare_ticks, uint32_t guard_ticks)
{
    uint64_t lead = (uint64_t)prepare_ticks + guard_ticks;
    if (rate && lead > UINT64_MAX / rate) return 1;
    return queued_bytes <= lead * rate;
}
#endif
