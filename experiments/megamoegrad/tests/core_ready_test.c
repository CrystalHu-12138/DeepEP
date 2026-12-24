/* CPU dataflow test. Three concurrent owners, no central dispatcher. */
#ifdef NDEBUG
#error "Build this test with assertions enabled."
#endif
#include <assert.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include "core_ready.h"
#include "host_handshake.h"

enum { T = 16, S = 2, ROUNDS = 1000 };
typedef struct {
    cv_hs input[2][S], result[2][S];
    unsigned x[2][S], y[S];
    unsigned sent[2][T];
    _Atomic int lane1_sent;
} pair_group;
static pair_group g;
static cv_graph64 cgraph, vgraph;
static unsigned roles[3] = {0, 1, 2};

static void graphs(void)
{
    for (unsigned t = 0; t < T; ++t) {
        /* Cube: both inputs + permission to overwrite the output slot. */
        assert(cv_subscribe(&cgraph, t, cv_bit(t) | cv_bit(T + t) | cv_bit(2 * T + t), 1));
        /* Vector: local source + free slot -> preparation.
         * Cube result -> postprocess -> independent communication. */
        assert(cv_subscribe(&vgraph, t, cv_bit(t) | cv_bit(3 * T + t), 0));
        assert(cv_subscribe(&vgraph, T + t, cv_bit(T + t), 1));
        assert(cv_subscribe(&vgraph, 2 * T + t, cv_bit(2 * T + t), 1));
    }
}

static unsigned value(unsigned e, unsigned v, unsigned t)
{
    return 10000 * e + 100 * v + t;
}
static uint32_t gen(unsigned e, unsigned t)
{
    return e * (T / S) + t / S;
}

static void cube(unsigned e)
{
    cv_coreq q;
    cv_core_init(&q, &cgraph, e);
    unsigned next[S] = {0, 1};
    while (q.done != cgraph.tasks) {
        for (unsigned s = 0; s < S; ++s) {
            unsigned t = next[s];
            if (t >= T) continue;
            unsigned k = gen(e, t);
            for (unsigned v = 0; v < 2; ++v)
                if (cv_can_read(&g.input[v][s], k)) cv_arrive(&q, e, v * T + t);
            if (cv_can_write(&g.result[0][s], k) && cv_can_write(&g.result[1][s], k)) cv_arrive(&q, e, 2 * T + t);
        }
        unsigned t = cv_pop(&q, UINT64_MAX);
        if (t == CV_NO_TASK) {
            sched_yield();
            continue;
        }
        unsigned s = t % S, k = gen(e, t);
        assert(t == next[s]);
        if (!q.done) assert(t == 1); /* tile 0 is deliberately late */
        assert(g.x[0][s] == value(e, 0, t) && g.x[1][s] == value(e, 1, t));
        g.y[s] = g.x[0][s] + g.x[1][s];
        assert(cv_finish(&q, e, t));
        for (unsigned v = 0; v < 2; ++v) {
            assert(cv_consumed(&q, v * T + t));
            cv_release(&g.input[v][s], k);
            cv_publish(&g.result[v][s], k);
        }
        next[s] += S;
    }
}

static void vector(unsigned e, unsigned v)
{
    cv_coreq q;
    cv_core_init(&q, &vgraph, e);
    unsigned pre[S] = {0, 1}, post[S] = {0, 1}, packed[T] = {0};
    for (unsigned t = 0; t < T; ++t)
        if (v || t) assert(cv_arrive(&q, e, t));
    while (q.done != vgraph.tasks) {
        /* Delay V0 input 0 and V0's read of result 1 until V1 has sent 1.
         * V1 has to progress independently, C must retain the shared slot. */
        int hold = !v && atomic_load(&g.lane1_sent) < (int)e + 1;
        if (!v && !hold) cv_arrive(&q, e, 0);
        for (unsigned s = 0; s < S; ++s) {
            unsigned t = pre[s];
            if (t < T && cv_can_write(&g.input[v][s], gen(e, t))) cv_arrive(&q, e, 3 * T + t);
            t = post[s];
            if (t < T && cv_can_read(&g.result[v][s], gen(e, t))) cv_arrive(&q, e, T + t);
        }
        uint64_t allowed = hold ? ~cv_bit(T + 1) : UINT64_MAX;
        unsigned id = cv_pop(&q, allowed);
        if (id == CV_NO_TASK) {
            sched_yield();
            continue;
        }
        unsigned t = id % T, s = t % S, k = gen(e, t);
        if ((e + 17 * t + v) % 13 == 0) sched_yield();
        if (id < T) {
            assert(t == pre[s]);
            g.x[v][s] = value(e, v, t);
            cv_publish(&g.input[v][s], k);
            pre[s] += S;
        } else if (id < 2 * T) {
            assert(t == post[s]);
            assert(g.y[s] == value(e, 0, t) + value(e, 1, t));
            packed[t] = g.y[s] + v;
            assert(cv_arrive(&q, e, 2 * T + t));
            post[s] += S;
        } else {
            g.sent[v][t] = packed[t];
            assert(g.sent[v][t] == value(e, 0, t) + value(e, 1, t) + v);
            if (v && t == 1) atomic_store(&g.lane1_sent, (int)e + 1);
        }
        assert(cv_finish(&q, e, id));
        if (id >= T && id < 2 * T) {
            assert(cv_consumed(&q, T + t));
            cv_release(&g.result[v][s], k);
        }
    }
}
static void* worker(void* arg)
{
    unsigned role = *(unsigned*)arg;
    for (unsigned e = 0; e < ROUNDS; ++e) {
        if (role == 2)
            cube(e);
        else
            vector(e, role);
    }
    return NULL;
}

static void local_test(void)
{
    cv_graph64 graph = {0};
    cv_coreq q;
    assert(cv_subscribe(&graph, 0, 3, 1) && cv_subscribe(&graph, 63, 1, 0));
    cv_core_init(&q, &graph, 2);
    assert(!cv_arrive(&q, 1, 0));
    assert(cv_arrive(&q, 2, 0) && !cv_arrive(&q, 2, 0));
    assert(cv_pop(&q, UINT64_MAX) == 63);
    assert(cv_finish(&q, 2, 63) && !cv_consumed(&q, 0));
    assert(cv_pop(&q, UINT64_MAX) == CV_NO_TASK);
    assert(cv_arrive(&q, 2, 1));
    assert(cv_pop(&q, 0) == CV_NO_TASK && cv_pop(&q, UINT64_MAX) == 0);
    assert(!cv_finish(&q, 1, 0) && cv_finish(&q, 2, 0) && cv_consumed(&q, 0));
    assert(!cv_finish(&q, 2, 0));
    cv_graph64 burst = {0};
    for (unsigned i = 0; i < 8; ++i) assert(cv_subscribe(&burst, i, 1, i < 7));
    cv_core_init(&q, &burst, 3);
    assert(cv_arrive(&q, 3, 0));
    for (unsigned i = 0; i < 4; ++i) assert(cv_pop(&q, UINT64_MAX) == i);
    assert(cv_pop(&q, UINT64_MAX) == 7);
}

static void policy_test(void)
{
    assert(cv_choose(0, 0, CV_NO_PEER, 0, 63) == CV_NO_PEER);
    assert(cv_choose(3, 2, 0, 0, 1) == 1);
    assert(cv_choose(5, 0, 1, 4, 0) == 2);
    assert(cv_choose(5, 0, 0, 4, 0) == 0);
    assert(cv_first(cv_bit(63), 63) == 63 && cv_first(1, 63) == 0);
    assert(cv_refill(9, 3, 2, 1) && !cv_refill(10, 3, 2, 1));
    assert(cv_phase(0, 1, 0) == CV_NO_PEER);
    for (unsigned n = 2; n <= 64; ++n) {
        for (unsigned turn = 0; turn < n - 1; ++turn) {
            uint64_t used = 0;
            for (unsigned s = 0; s < n; ++s) {
                unsigned d = cv_phase(s, n, turn);
                assert(d < n && s != d && !(used & cv_bit(d)));
                used |= cv_bit(d);
            }
        }
    }
}

int main(void)
{
    pthread_t th[3];
    policy_test();
    local_test();
    graphs();
    for (unsigned i = 0; i < 3; ++i) assert(!pthread_create(&th[i], 0, worker, &roles[i]));
    for (unsigned i = 0; i < 3; ++i) assert(!pthread_join(th[i], 0));
    for (unsigned v = 0; v < 2; ++v)
        for (unsigned s = 0; s < S; ++s) {
            assert(cv_can_write(&g.input[v][s], ROUNDS * T / S));
            assert(cv_can_write(&g.result[v][s], ROUNDS * T / S));
        }
    printf("PASS: %u epochs, %u tiles, %u independent outputs, %zu B/core, %zu B/graph\n", ROUNDS, ROUNDS * T,
           2 * ROUNDS * T, sizeof(cv_coreq), sizeof(cv_graph64));
}
