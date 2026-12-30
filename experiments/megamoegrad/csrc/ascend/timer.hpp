#pragma once

#include <cstdint>
#include <c_api/asc_simd.h>

namespace deep_ep::mega_moe_grad::timing {

// Keep the numeric IDs of existing queue events stable across builds.
enum Stage : uint32_t {
    kGetPair = 0x1,
    kPutDp = 0x4,
    kPutDx = 0x8,
    kPackW2 = 0x20,
    kPackDy = 0x40,
    kPackDyTokens = 0x80,
    kPackXTokens = 0x100,
    kPackX = 0x200,
    kPackW1Transposed = 0x400,
    kActivationGrad = 0x800,
    kPackZ = 0x1000,
    kPackW1 = 0x2000,
    kPackUTokens = 0x4000,
    kPackZTokens = 0x8000,
    kAddDw1 = 0x10000,
    kAddDw2 = 0x20000,
    kDownDgrad = 0x40000,
    kRecompute = 0x80000,
    kGateUpDgrad = 0x100000,
    kDownWgrad = 0x200000,
    kGateUpWgrad = 0x400000,
    kFindRuns = 0x10001,
    kClearReturns = 0x10002,
    kClearDxTiles = 0x1000f,
    kBindRows = 0x10003,
    kClearQueues = 0x10004,
    kBindPlan = 0x10005,
    kZeroEmpty = 0x10006,
    kMakePair = 0x10007,
    kGatherDp = 0x10008,
    kCombine = 0x10009,
    kReduceDw1 = 0x1000a,
    kReduceDw2 = 0x1000b,
    kActivation = 0x1000c,
    kReduceDp = 0x1000d,
    kCastDx = 0x1000e,
    kSendW2 = 0x10010,
    kSendW1 = 0x10011,
    kPutDw2 = 0x10012,
    kPutDw1 = 0x10013,
    kExchangeLengths = 0x10014,
    kExchangeStatus = 0x10015,
    kSyncRoutes = 0x10016,
    kSyncPlan = 0x10017,
    kSyncReturns = 0x10018,
    kCheckReuse = 0x10186,
    kPlanSnapshot = 0x10187,
    kReleaseLocal = 0x10188,
    kSealRoutes = 0x10189,
    kGetSeal = 0x1018a,
    kAdmit = 0x1018b,
    kUsePlan = 0x1018c,
    kSealLimit = 0x1018d,
    kReturnPlan = 0x10180,
    kPublishDw = 0x10181,
    kPublishDx = 0x10182,
    kWaitDw = 0x10183,
    kWaitDx = 0x10184,
    kJoinReturns = 0x10185,
    kSyncRetire = 0x10019,
    kInitMetadata = 0x1001a,
    kMetadata = 0x1001b,
    kGradDot = 0x1001c,
    kDxReady = 0x1001d,
    kOwnerTileW2 = 0x1001e,
    kOwnerTileW1 = 0x1001f,
    kOwnerDrainW2 = 0x10020,
    kOwnerDrainW1 = 0x10021,
    kOwnerPublishW2 = 0x10022,
    kOwnerPublishW1 = 0x10023,
    kAcceptW2 = 0x10024,
    kAcceptW1 = 0x10025,
    kUrmaW2 = 0x10170,
    kPullW2 = 0x10190,
    kPullW1 = 0x10191,
    kPullPlan = 0x10192,
    kDxPrefix = 0x10193,
    kFlagReset = 0x10194,
    kWeightStage = 0x10195,
    kWeightPost = 0x10196,
    kWeightConfirm = 0x10197,
    kWeightProbe = 0x10198,
    kDwStage = 0x10199,
    kDwConfirm = 0x1019a,
    kDwShardReduce = 0x1019b,
    kDwProbe = 0x1019c,
    kLocalDwDone = 0x1019d,
    kQpRelease = 0x1019e,
    kWeightScalePost = 0x1019f,
    kDgradDone = 0x101a0,  // FIX visible. y = column | (0: C3, 1: C5, 2: Gate) << 16.
    kMatrixTeam = 0x101a1,
    kDwOverlap = 0x101a2,  // Pending dW peers and count across one row task.
    kDxCastStage = 0x101a3,
    kDxPostStage = 0x101a4,
    // DxPostStage.y stores the peer mask plus bit 8 for cast-time route reuse.
    kDwSweep = 0x101a5,  // AIV0 starts its last nonblocking pass.
    kPairCache = 0x101a6,  // AIV1 copies the admitted remote token prefix.
    kPairWait = 0x101a7,   // Local completion of all stripes before gather.
    kDispatchPlan = 0x101a8,  // Expert group width and active dispatch mask.
    kPairGet = 0x101a9,  // URMA Get post. PairCache then measures its Quiet.
    kUrmaW1 = 0x10171,
    kUrmaDx = 0x10172,
    kUrmaDw1 = 0x10173,
    kUrmaDw2 = 0x10174,
    kUrmaRawW1 = 0x10175,
    kUrmaRawW2 = 0x10176,
    kUrmaDwQuiet = 0x10177,
    kDxPrepare = 0x10178,
    kDxSubmit = 0x10179,
    kDxPrecast = 0x1017a,
    kAckEarly = 0x10166,  // First observation before input/home gates, no consumption.
    kAckHome = 0x10167,   // Pending and jointly acknowledged block masks.
    kAckSkip = 0x10168,   // Unsupported slot, remaining dX and dP counts.
    kAckScans = 0x10169,  // Outer passes and rejected home return attempts.
    kAckDrain = 0x1016a,  // Ordinary home attempts, outstanding dW credits.
    kAckEarlySkip = 0x1016b,
};

#if MEGAMOEGRAD_DATA_FLAG
constexpr uint64_t kProtocol = 0x4d470004;
#elif MEGAMOEGRAD_EXPERT_PULL
constexpr uint64_t kProtocol = 0x4d470003;
#else
constexpr uint64_t kProtocol = 0x4d470002;
#endif
constexpr uint32_t kIssue = 1u << 31;
// Input and U/Z packs store the block index in x. MakePair stores its worker. Bit 31 flags SIMD.
constexpr uint32_t kPanelSimd = 1u << 31;
constexpr uint32_t kPackAssist = 1u << 30;  // Routed input shard won by AIV1, in x.
constexpr uint32_t kDxAssist = 1u << 30;    // Routed PutDx stripe won by AIV1, in x.
constexpr uint32_t kDxStream = 1u << 28;    // PutDx converts FP32 on its sending lane.
constexpr uint32_t kDxStride = 1u << 27;    // Read and cast two local rows, then PUT each separately.
constexpr uint32_t kCastOpen = 1u << 30;    // GetPair after all replica casts, before queue retirement.
constexpr uint32_t kBatchGet = 1u << 29;    // One strided local store per owned input stripe.
constexpr uint32_t kLeadC3 = 1u << 28;      // DownDgrad admitted ahead of the oldest unfinished expert.
constexpr uint32_t kSecondC3 = 1u << 21;    // Exactly two slots ahead.
constexpr uint32_t kRotatePack = 1u << 28;  // Input-pack origin rotates by one panel per slot.
constexpr uint32_t kWideWgrad = 1u << 27;   // Two 128-row logical stripes computed in one tile.
constexpr uint32_t kRowWgrad = 1u << 26;    // C6 row-major assignment, rotate the first packed stripe.
constexpr uint32_t kPairedK = 1u << 25;     // Two physical K steps per L1 fill.
constexpr uint32_t kFixOnly = 1u << 24;     // Routed result waits on FIX -> S.
constexpr uint32_t kDeferredDgrad = 1u << 22;
constexpr uint32_t kUnrolledRing = 1u << 23; // Full turns of the L1 ring.
constexpr uint32_t kJointDp = 1u << 29;     // PutDx also wrote dP using the same inverse routes.
// Activation and ActivationGrad use bit 30 for SIMD. Bit 31 identifies legacy unrolled SIMT.
constexpr uint32_t kActivationSimd = 1u << 30;
constexpr uint32_t kGateDma = 1u << 28;
constexpr uint32_t kGradPhaseShift = 26;  // ActivationGrad only, units of eight lanes.
constexpr uint32_t kGrad8 = 1u << 29;  // Eight-row SIMD with a separate routed GradDot.
constexpr uint32_t kSavedFull = 1u << 31;
// PackW1/2 x values 0 and 1 retain SIMT and MXFP8 SIMD semantics.
constexpr uint32_t kBf16Weight = 2;
// PutDw y holds rows in bits 0..7 and the target rank in bits 8..13.
constexpr uint32_t kDwWide = 1u << 31;  // dW1: eight groups, four workers each.
constexpr uint32_t kDwRoute = 1u << 29;
constexpr uint32_t kDwGroup = 1u << 30;
constexpr uint32_t kDwContinue = 1u << 28;  // Reuse the preceding dW task's DMA credits.
// y[14:19] primary peer, [20:22] probe distance, [23:25] local candidates,
// [26] forced primary. A row index is uint32_t / 128. x[25:31] stores the
// selection time in 32-cycle units, saturated at 127, outside the PUT interval.
constexpr uint32_t kDwQueue = 1u << 27;
constexpr uint32_t kDwForced = 1u << 26;
constexpr int32_t kGlobal = -2, kSharedSlot = -1;

// Each lane owns a header and a bounded append-only array. No atomics,
// cross-core timer barriers or writes to the symmetric workspace.
template <bool Enabled>
struct PipelineTimer {
    static constexpr bool kEnabled = Enabled;
    __gm__ uint64_t* data = nullptr;
    uint64_t first = 0, start = 0;
    uint32_t lane = 0, capacity = 0, count = 0;

    __aicore__ PipelineTimer(uint64_t address, uint32_t limit)
    {
        if constexpr (Enabled) {
            first = asc_get_system_cycle();
            lane = 3 * block_idx;
            if ASC_IS_AIV {
                lane += 1 + asc_get_sub_block_id();
            }
            capacity = limit;
            data = reinterpret_cast<__gm__ uint64_t*>(address) + lane * (uint64_t(limit) + 2) * 4;
        }
    }

    __aicore__ void begin()
    {
        if constexpr (Enabled) start = asc_get_system_cycle();
    }

    // Observe the existing boundary. Never drain a pipeline just for timing.
    __aicore__ void end(uint32_t stage, int32_t slot = kGlobal, uint32_t x = 0, uint32_t y = 0)
    {
        if constexpr (Enabled) {
            if (!stage) return;
            const uint64_t stop = asc_get_system_cycle();
            const uint32_t i = count++;
            if (i >= capacity) return;
            auto p = data + (uint64_t(i) + 2) * 4;
            asc_store_dev(p, start);
            asc_store_dev(p + 1, stop);
            asc_store_dev(p + 2, (uint64_t(uint32_t(slot)) << 32) | stage);
            asc_store_dev(p + 3, (uint64_t(y) << 32) | x);
        }
    }

    __aicore__ void issue(uint32_t stage, int32_t slot = kGlobal, uint32_t x = 0, uint32_t y = 0)
    {
        if constexpr (Enabled) end(stage ? stage | kIssue : 0, slot, x, y);
    }

    // Keep the outer AIV0 interval independent of the inner task stopwatch.
    __aicore__ uint64_t begin_metadata() const
    {
        if constexpr (Enabled) {
            if ASC_IS_AIV {
                if (!asc_get_sub_block_id()) return asc_get_system_cycle();
            }
        }
        return 0;
    }

    __aicore__ void end_metadata(uint64_t since)
    {
        if constexpr (Enabled) {
            if (!since) return;
            start = since;
            end(timing::kMetadata);
        }
    }

    __aicore__ void finish(uint32_t rank, uint32_t status)
    {
        if constexpr (Enabled) {
            const uint64_t stop = asc_get_system_cycle();
            asc_store_dev(data + 1, uint64_t(count));
            asc_store_dev(data + 2, first);
            asc_store_dev(data + 3, stop);
            asc_store_dev(data + 4, uint64_t(rank));
            asc_store_dev(data + 5, uint64_t(lane));
            asc_store_dev(data + 6, uint64_t(1));
            asc_store_dev(data + 7, uint64_t(status));
            asc_store_dev(data, kProtocol);
        }
    }
};

}  // namespace deep_ep::mega_moe_grad::timing
