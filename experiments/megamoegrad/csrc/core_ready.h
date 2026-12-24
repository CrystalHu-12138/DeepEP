#ifndef CV950_CORE_READY_H
#define CV950_CORE_READY_H
#include "comm_policy.h"
#define CV_NO_TASK 255u

/* One immutable, core-local subscription table per program. A bit in
 * users[d] names one consumer task of the logical data version d. */
typedef struct {
    uint64_t users[64], tasks, urgent;
    uint8_t inputs[64];
} cv_graph64;

/* Private to one core. No other core writes ANY of this object. */
typedef struct {
    const cv_graph64* graph;
    uint64_t arrived, ready, running, done;
    uint32_t epoch;
    uint8_t left[64], cursor[2], burst;
} cv_coreq;

/* Host tiling helper. Initialize graph to zero before building it.
 * Jobs with no operands subscribe to an explicit launch token. */
static inline int cv_subscribe(cv_graph64* g, unsigned task, uint64_t inputs, int urgent)
{
    if (task >= 64 || !inputs || (g->tasks & cv_bit(task))) return 0;
    uint64_t bit = cv_bit(task);
    g->tasks |= bit;
    if (urgent) g->urgent |= bit;
    while (inputs) {
        unsigned d = cv_first(inputs, 0);
        g->users[d] |= bit;
        ++g->inputs[task];
        inputs &= inputs - 1;
    }
    return 1;
}

static inline void cv_core_init(cv_coreq* q, const cv_graph64* g, uint32_t epoch)
{
    *q = (cv_coreq){.graph = g, .epoch = epoch};
    for (unsigned i = 0; i < 64; ++i) q->left[i] = g->inputs[i];
}

/* Called by the consumer after the data is readable. Each logical
 * version arrives at most once. Visit subscribers only, not the DAG. */
static inline int cv_arrive(cv_coreq* q, uint32_t epoch, unsigned data)
{
    if (epoch != q->epoch || data >= 64 || (q->arrived & cv_bit(data))) return 0;
    uint64_t users = q->graph->users[data];
    if (!users) return 0;
    q->arrived |= cv_bit(data);
    while (users) {
        unsigned t = cv_first(users, 0);
        if (--q->left[t] == 0) q->ready |= cv_bit(t);
        users &= users - 1;
    }
    return 1;
}

/* allowed covers local output capacity, pipe and communication credits.
 * A blocked job keeps its bit. At most four urgent bypasses in a row. */
static inline unsigned cv_pop(cv_coreq* q, uint64_t allowed)
{
    uint64_t candidates = q->ready & allowed;
    if (!candidates) return CV_NO_TASK;
    uint64_t fast = candidates & q->graph->urgent;
    uint64_t normal = candidates & ~q->graph->urgent;
    uint64_t select = fast;
    if (!fast || (normal && q->burst >= 4)) {
        select = normal;
        q->burst = 0;
    } else if (q->burst < 4)
        ++q->burst;
    unsigned lane = select == fast;
    unsigned t = cv_first(select, q->cursor[lane]);
    q->cursor[lane] = (uint8_t)((t + 1) & 63);
    q->ready &= ~cv_bit(t);
    q->running |= cv_bit(t);
    return t;
}

/* Only after last actual input read, including asynchronous DMA reads.
 * Output readiness is signalled independently, possibly earlier. */
static inline int cv_finish(cv_coreq* q, uint32_t epoch, unsigned task)
{
    if (epoch != q->epoch || task >= 64 || !(q->running & cv_bit(task))) return 0;
    q->running &= ~cv_bit(task);
    q->done |= cv_bit(task);
    return 1;
}

static inline int cv_consumed(const cv_coreq* q, unsigned data)
{
    return data < 64 && (q->arrived & cv_bit(data)) && !(q->graph->users[data] & ~q->done);
}
#endif
