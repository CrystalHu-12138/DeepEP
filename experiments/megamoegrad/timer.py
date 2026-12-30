"""Offline MegaMoEGrad trace reader. No device reads or PyTorch dependency."""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, pstdev, quantiles
from typing import NamedTuple


PROTOCOL = 0x4D470002
PULL_PROTOCOL = 0x4D470003
FLAG_PROTOCOL = 0x4D470004
ISSUE = 1 << 31
PANEL_SIMD = 1 << 31  # In the worker or block coordinate of MakePair and the input/U/Z packs.
GATE_DMA = 1 << 28
GRAD_PHASE_SHIFT = 26
ACTIVATION_SIMD = 1 << 30  # Activation and ActivationGrad. Bit 31 denotes legacy unrolled SIMT.
GRAD8 = 1 << 29  # Eight-row SIMD ActivationGrad with a separately timed GradDot.
INPUT_PACKS = ("PackX", "PackDy", "PackXTokens", "PackDyTokens")
PACK_ASSIST = 1 << 30  # Routed input shard won by idle AIV1.
DX_ASSIST = 1 << 30  # Routed PutDx won by idle AIV1.
CAST_OPEN = 1 << 30  # GetPair admitted by completed replica casts and reductions.
BATCH_GET = 1 << 29
LEAD_C3 = 1 << 28
SECOND_C3 = 1 << 21
ROTATE_PACK = 1 << 28
WIDE_WGRAD = 1 << 27
ROW_WGRAD = 1 << 26
PAIRED_K = 1 << 25
FIX_ONLY = 1 << 24
UNROLLED_RING = 1 << 23
DEFERRED_DGRAD = 1 << 22
DX_STREAM = 1 << 28
DX_STRIDE = 1 << 27
JOINT_DP = 1 << 29  # One PutDx completion also covers the matching FP32 dP stripe.
PANEL_STAGES = (*INPUT_PACKS, "PackUTokens", "PackZTokens", "PackZ")
SAVED_FULL = 1 << 31  # In the x coordinate of Activation and ActivationGrad.
ACTIVATIONS = ("Activation", "ActivationGrad")
BF16_WEIGHT = 2  # PackW1/2 x. Legacy traces use 0 for SIMT and 1 for MXFP8 SIMD.
DW_WIDE = 1 << 31
DW_ROUTE = 1 << 29  # PutDw y contains a target rank and a row count.
DW_GROUP = 1 << 30  # Four physical groups instead of full-grid striping.
DW_CONTINUE = 1 << 28  # Reuse DMA credits from the previous grouped transfer.
DW_QUEUE = 1 << 27
DW_FORCED = 1 << 26
DW_PUTS = ("PutDw1", "PutDw2")
CAPTURE_STEPS = 30
DISCARD_STEPS = 5
CYCLES_PER_US = 1000  # Ascend 950 DT system counter, independent of the Cube clock.
LANES = ("AIC", "AIV0", "AIV1")
TRACKS = (
    "AIC_0", "AIV_0", "AIV_1_Dispatch", "AIV_1_SwiGLU", "AIV_1_Combine",
    "AIV_0_Weight_dW", "AIV_1_Weight_dW",
)
WEIGHT_DW_TRACK = {lane: TRACKS.index(f"AIV_{i}_Weight_dW") for i, lane in enumerate(LANES[1:])}
WEIGHT_DW_STAGES = {
    "FlagReset", "WeightStage", "WeightPost", "WeightScalePost", "WeightConfirm", "WeightProbe",
    "DwStage", "DwConfirm", "DwShardReduce", "DwProbe", "LocalDwDone", "QpRelease", "DwOverlap",
    "PullW1", "PullW2", "DwSweep",
    "OwnerTileW1", "OwnerTileW2", "OwnerDrainW1", "OwnerDrainW2",
    "OwnerPublishW1", "OwnerPublishW2", "SendW1", "SendW2", "AcceptW1", "AcceptW2",
    "UrmaW1", "UrmaW2", "UrmaRawW1", "UrmaRawW2",
    *DW_PUTS, "PutWeightGrad", "UrmaDw1", "UrmaDw2", "UrmaDwQuiet",
    "PublishDw", "WaitDw", "DwTicket", "StreamDw",
    "ReduceDw1", "ReduceDw2", "AddDw1", "AddDw2",
}
NAMES = {
    0x10194: "FlagReset", 0x10195: "WeightStage", 0x10196: "WeightPost",
    0x10197: "WeightConfirm", 0x10198: "WeightProbe", 0x10199: "DwStage",
    0x1019A: "DwConfirm", 0x1019B: "DwShardReduce", 0x1019C: "DwProbe", 0x1019D: "LocalDwDone",
    0x1019E: "QpRelease",
    0x1019F: "WeightScalePost",
    0x101A0: "DgradDone",
    0x101A1: "MatrixTeam",
    0x101A2: "DwOverlap",
    0x101A3: "DxCastStage",
    0x101A4: "DxPostStage",
    0x101A5: "DwSweep",
    0x101A6: "PairCache",
    0x101A7: "PairWait",
    0x101A8: "DispatchPlan",
    0x101A9: "PairGet",
    0x10190: "PullW2",
    0x10191: "PullW1",
    0x10192: "PullPlan",
    0x10193: "DxPrefix",
    0x1: "GetPair",
    0x4: "PutDp",
    0x8: "PutDx",
    0x20: "PackW2",
    0x40: "PackDy",
    0x80: "PackDyTokens",
    0x100: "PackXTokens",
    0x200: "PackX",
    0x400: "PackW1Transposed",
    0x800: "ActivationGrad",
    0x1000: "PackZ",
    0x2000: "PackW1",
    0x4000: "PackUTokens",
    0x8000: "PackZTokens",
    0x10000: "AddDw1",
    0x20000: "AddDw2",
    0x40000: "DownDgrad",
    0x80000: "Recompute",
    0x100000: "GateUpDgrad",
    0x200000: "DownWgrad",
    0x400000: "GateUpWgrad",
    0x10001: "FindRuns",
    0x10002: "ClearReturns",
    0x1000F: "ClearDxTiles",
    0x10003: "BindRows",
    0x10004: "ClearQueues",
    0x10005: "BindPlan",
    0x10006: "ZeroEmpty",
    0x10007: "MakePair",
    0x10008: "GatherDp",
    0x10009: "Combine",
    0x1000A: "ReduceDw1",
    0x1000B: "ReduceDw2",
    0x1000C: "Activation",
    0x1000D: "ReduceDp",
    0x1000E: "CastDx",
    0x10010: "SendW2",
    0x10011: "SendW1",
    0x10012: "PutDw2",
    0x10013: "PutDw1",
    0x10014: "ExchangeLengths",
    0x10015: "ExchangeStatus",
    0x10016: "SyncRoutes",
    0x10017: "SyncPlan",
    0x10018: "SyncReturns",
    0x10186: "CheckReuse",
    0x10187: "PlanSnapshot",
    0x10188: "ReleaseLocal",
    0x10189: "SealRoutes",
    0x1018A: "GetSeal",
    0x1018B: "Admit",
    0x1018C: "UsePlan",
    0x1018D: "SealLimit",
    0x10180: "ReturnPlan",
    0x10181: "PublishDw",
    0x10182: "PublishDx",
    0x10183: "WaitDw",
    0x10184: "WaitDx",
    0x10185: "JoinReturns",
    0x10019: "SyncRetire",
    0x1001A: "InitMetadata",
    0x1001B: "Metadata",
    0x1001C: "GradDot",
    0x1001D: "DxReady",
    0x1001E: "OwnerTileW2",
    0x1001F: "OwnerTileW1",
    0x10020: "OwnerDrainW2",
    0x10021: "OwnerDrainW1",
    0x10022: "OwnerPublishW2",
    0x10023: "OwnerPublishW1",
    0x10024: "AcceptW2",
    0x10025: "AcceptW1",
    0x10170: "UrmaW2",
    0x10171: "UrmaW1",
    0x10172: "UrmaDx",
    0x10173: "UrmaDw1",
    0x10174: "UrmaDw2",
    0x10175: "UrmaRawW1",
    0x10176: "UrmaRawW2",
    0x10177: "UrmaDwQuiet",
    0x10178: "DxPrepare",
    0x10179: "DxSubmit",
    0x1017A: "DxPrecast",
    0x10166: "AckEarly",
    0x10167: "AckHome",
    0x10168: "AckSkip",
    0x10169: "AckScans",
    0x1016A: "AckDrain",
    0x1016B: "AckEarlySkip",
}

# Preserve physical AIV assignment, including assisted routed PutDx on
# AIV1's Combine track. Both lanes clear the return
# slots and reduce disjoint stripes after the communication pipeline drains.
GEMMS = {
    "DownDgrad": "GMM2_DGRAD",
    "DownWgrad": "GMM2_WGRAD",
    "GateUpDgrad": "GMM1_DGRAD",
    "GateUpWgrad": "GMM1_WGRAD",
    "Recompute": "GMM1_RECOMPUTE",
}
PROLOGUE = {
    "AcceptW2": "GMM2_ACCEPT_W2",
    "AcceptW1": "GMM1_ACCEPT_W1",
    "MakePair": "DISPATCH_MAKE_PAIR",
    "PackDy": "GMM2_PROLOGUE_DY",
    "PackDyTokens": "GMM2_PROLOGUE_DY_TOKENS",
    "PackW2": "GMM2_PROLOGUE_W2",
    "PackX": "GMM1_PROLOGUE_X",
    "PackXTokens": "GMM1_PROLOGUE_X_TOKENS",
    "PackW1": "GMM1_PROLOGUE_W1",
    "PackW1Transposed": "GMM1_PROLOGUE_W1_TRANSPOSED",
}
SWIGLU = {
    "Activation": "SWIGLU_TILE",
    "ActivationGrad": "SWIGLU_GRAD_TILE",
    "GradDot": "SWIGLU_GRAD_DOT",
    "PackUTokens": "SWIGLU_PACK_U_TOKENS",
    "PackZ": "SWIGLU_PACK_Z",
    "PackZTokens": "SWIGLU_PACK_Z_TOKENS",
}
COMBINE = {
    "DxPrefix": "DX_PREFIX",
    "ReduceDp": "COMBINE_REDUCE_DP",
    "CastDx": "COMBINE_CAST_DX",
    "DxReady": "COMBINE_DX_READY",
    "GatherDp": "COMBINE_GATHER_DP",
    "Combine": "COMBINE",
    "AddDw1": "COMBINE_ADD_DW1",
    "AddDw2": "COMBINE_ADD_DW2",
    "ReduceDw1": "COMBINE_REDUCE_DW1",
    "ReduceDw2": "COMBINE_REDUCE_DW2",
}
TRANSFERS = {
    "UrmaW2": "URMA_WRITE_W2",
    "UrmaW1": "URMA_WRITE_W1",
    "UrmaDx": "URMA_WRITE_DX",
    "UrmaDwQuiet": "URMA_DW_QUIET",
    "UrmaDw1": "URMA_WRITE_DW1",
    "UrmaDw2": "URMA_WRITE_DW2",
    "UrmaRawW1": "URMA_WRITE_RAW_W1",
    "UrmaRawW2": "URMA_WRITE_RAW_W2",
    "DxPrepare": "DX_CAST_STAGE",
    "DxSubmit": "URMA_DX_SUBMIT",
    "DxPrecast": "DX_PRECAST",
    "OwnerTileW2": "DISPATCH_PACK_SEND_W2",
    "OwnerTileW1": "DISPATCH_PACK_SEND_W1",
    "OwnerDrainW2": "DISPATCH_DRAIN_W2",
    "OwnerDrainW1": "DISPATCH_DRAIN_W1",
    "OwnerPublishW2": "DISPATCH_PUBLISH_W2",
    "OwnerPublishW1": "DISPATCH_PUBLISH_W1",
    "GetPair": "DISPATCH_BLOCK",
    "PairCache": "DISPATCH_CACHE",
    "PairWait": "DISPATCH_CACHE_WAIT",
    "DispatchPlan": "DISPATCH_PLAN",
    "PairGet": "DISPATCH_URMA_GET",
    "SendW1": "DISPATCH_SEND_W1",
    "SendW2": "DISPATCH_SEND_W2",
    "PutDp": "COMBINE_PUT_DP",
    "PutDx": "COMBINE_PUT_DX",
    "PutDw1": "COMBINE_PUT_DW1",
    "PutDw2": "COMBINE_PUT_DW2",
    "PrefetchPair": "DISPATCH_PREFETCH_PAIR",
    "PutWeightGrad": "COMBINE_PUT_WEIGHT_GRAD",
}
SYNC = {
    "SyncRoutes": "ROUTES_SYNC",
    "SyncPlan": "PLAN_SYNC",
    "SyncReturns": "RETURNS_SYNC",
    "PublishDw": "PUBLISH_DW",
    "PublishDx": "PUBLISH_DX_DP",
    "WaitDw": "WAIT_DW",
    "WaitDx": "WAIT_DX_DP",
    "JoinReturns": "LOCAL_JOIN_RETURNS",
    "SyncRetire": "RETIRE_SYNC",
}
METADATA = {
    "Metadata": "METADATA",
    "InitMetadata": "METADATA_INIT",
    "FindRuns": "METADATA_FIND_RUNS",
    "BindRows": "METADATA_BIND_ROWS",
    "BindPlan": "METADATA_BIND_PLAN",
    "ExchangeLengths": "METADATA_EXCHANGE_LENGTHS",
    "CheckReuse": "CHECK_CONSUMER_EPOCH",
    "PlanSnapshot": "PUBLISH_PLAN_SNAPSHOT",
    "ReleaseLocal": "RELEASE_LOCAL",
    "SealRoutes": "SEAL_ROUTES",
    "GetSeal": "GET_SEAL",
    "Admit": "ADMIT",
    "UsePlan": "USE_PLAN",
    "SealLimit": "SEAL_LIMIT",
    "ReturnPlan": "RETURN_PLAN",
    "ExchangeStatus": "METADATA_EXCHANGE_STATUS",
    "ClearQueues": "METADATA_CLEAR_QUEUES",
    "ClearReturns": "METADATA_CLEAR_RETURNS",
    "ClearDxTiles": "METADATA_CLEAR_DX_TILES",
    "ZeroEmpty": "METADATA_ZERO_EMPTY",
}
ACK = {"AckEarly": "ACK_SAMPLE", "AckHome": "ACK_HOME", "AckSkip": "ACK_FALLBACK",
       "AckEarlySkip": "ACK_SAMPLE_FALLBACK", "AckScans": "ACK_SCANS", "AckDrain": "ACK_DRAIN"}
DYNAMIC = GEMMS | PROLOGUE | SWIGLU | COMBINE | TRANSFERS | ACK
FAMILIES = DYNAMIC | SYNC | METADATA | {
    "FlagReset": "FLAG_RESET", "WeightStage": "WEIGHT_STAGE", "WeightPost": "WEIGHT_POST",
    "WeightConfirm": "WEIGHT_CONFIRM", "WeightProbe": "WEIGHT_PROBE",
    "DwStage": "DW_STAGE", "DwConfirm": "DW_CONFIRM", "DwShardReduce": "DW_SHARD_REDUCE",
    "DwProbe": "DW_PROBE", "LocalDwDone": "LOCAL_DW_DONE", "DgradDone": "DGRAD_DONE",
    "QpRelease": "QP_RELEASE",
    "MatrixTeam": "MATRIX_TEAM",
    "DwOverlap": "DW_OVERLAP",
    "DwSweep": "DW_SWEEP",
    "DxCastStage": "DX_CAST_STAGE", "DxPostStage": "URMA_DX_POST",
    "WeightScalePost": "WEIGHT_SCALE_POST",
    "PullW1": "PULL_W1", "PullW2": "PULL_W2", "PullPlan": "PULL_PLAN",
}


class Event(NamedTuple):
    rank: int
    path: str
    core: int
    lane: str
    index: int
    stage: str
    slot: int
    x: int
    y: int
    start_cycle: int
    end_cycle: int
    issue: bool = False
    panel_simd: bool = False
    saved_full: bool = False
    grad8: bool = False
    assisted: bool = False
    dw_peer: int = -1
    dw_groups: int = 0
    dw_workers: int = 0
    dw_continued: bool = False
    cast_open: bool = False
    joint_dp: bool = False
    stripe_rows: int = 0
    dx_stream: bool = False
    dx_stride: bool = False
    dw_primary: int = -1
    dw_probe: int = 0
    dw_visits: int = 0
    dw_forced: bool = False
    dw_select_cycles: int = 0
    transport_stage: str = ""
    remote_rows: int = 0
    peer_mask: int = 0
    dx_batch: bool = False
    dx_submits: int = 0
    dx_bank: int = -1
    dx_precast: bool = False
    grid: int = 32
    batch_get: bool = False
    lead_c3: bool = False
    rotate_pack: bool = False
    wide_wgrad: bool = False
    row_wgrad: bool = False
    paired_k: bool = False
    fix_only: bool = False
    unrolled_ring: bool = False
    reuse_routes: bool = False
    dx_prefetch: bool = False
    dw_triple: bool = False
    gate_dma: bool = False
    private_rows: bool = False
    defer_dp: bool = False
    deferred_dgrad: bool = False
    grad_phase: int = 0
    second_c3: bool = False

    @property
    def dw_hit(self):
        return self.dw_primary >= 0 and self.dw_primary != self.dw_peer

    @property
    def result_mask(self):
        """Physical completion bits for dX (1), dP (2), or both (3)."""
        return 3 if self.joint_dp else 1 if self.stage == "PutDx" else 2 if self.stage == "PutDp" else 0

    @property
    def duration_us(self):
        return (self.end_cycle - self.start_cycle) / CYCLES_PER_US


def decode(raw):
    """Decode one complete [3 * cores, capacity + 2, 4] CPU snapshot."""
    if hasattr(raw, "device") and str(raw.device) != "cpu":
        raise ValueError("decode requires an offline CPU snapshot")
    if hasattr(raw, "numpy"):
        raw = raw.numpy()
    view = memoryview(raw)
    if (
        view.ndim != 3
        or view.itemsize != 8
        or view.shape[2] != 4
        or not view.c_contiguous
        or not view.shape[0]
        or view.shape[0] % 3
        or view.shape[1] < 3
    ):
        raise ValueError("invalid timer shape or layout")
    lanes, stride, _ = view.shape
    groups_per_rank = lanes // 3
    shards = 294 if groups_per_rank == 28 else 224
    data = view.cast("B").cast("Q")
    events = []
    for lane in range(lanes):
        offset = lane * stride * 4
        version, count, first, last, rank, owner, path, status = data[offset : offset + 8]
        if (
            version not in (0x4D470001, PROTOCOL, PULL_PROTOCOL, FLAG_PROTOCOL)
            or version != data[0]
            or owner != lane
            or path != 1
            or rank != data[4]
            or path != data[6]
            or not first
            or first > last
        ):
            raise ValueError(f"invalid or incomplete timer header on lane {lane}")
        if status:
            raise ValueError(f"kernel status {status} on rank {rank} lane {lane}")
        if count > stride - 2:
            raise ValueError(f"timer overflow on rank {rank} lane {lane}: {count} events, capacity {stride - 2}")
        prefix = rank, "pipeline", lane // 3, LANES[lane % 3]
        pull = version in (PULL_PROTOCOL, FLAG_PROTOCOL)
        valid_grid = lanes == 96 or (lanes == 84 and version == FLAG_PROTOCOL)
        comm_lane, vector_lane = (2,1) if pull else (1,2)
        vectors = lanes // 3
        events.append(Event(*prefix, -1, "Kernel", -2, 0, 0, first, last))
        previous = first
        matrix_team = None
        metadata_seen = False
        for index in range(count):
            pos = offset + (index + 2) * 4
            start, end, tag, coords = data[pos : pos + 4]
            issue = bool(tag & ISSUE)
            stage = NAMES.get(tag & (ISSUE - 1))
            transport_stage, remote_rows, peer_mask = "", 0, 0
            dx_batch, dx_submits = False, 0
            bank = -1
            if stage and stage.startswith("Urma"):
                if (lane % 3 != comm_lane or not valid_grid or rank >= 8
                        or (issue and stage not in ("UrmaDw1", "UrmaDw2"))):
                    raise ValueError("invalid URMA QP owner")
                transport_stage = stage
                if stage == "UrmaDx":
                    peer_mask = coords >> 56
                    remote_rows = (coords >> 48) & 255
                    dx_batch = bool(coords & (1 << 45))
                    dx_submits = (coords >> 41) & 15 if dx_batch else remote_rows
                    if coords & (1 << 46):
                        bank = (coords >> 47) & 1
                    if ((bank < 0 and coords >> 47 & 1) or (not dx_batch and coords >> 41 & 15)
                            or not peer_mask.bit_count() <= dx_submits <= remote_rows):
                        raise ValueError("invalid URMA dX submissions")
                    coords &= (1 << 41) - 1
                    if not 1 <= coords >> 32 <= 256:
                        raise ValueError("invalid URMA dX panel size")
                    rows = ((coords >> 32) + groups_per_rank - 1 - lane // 3) // groups_per_rank
                    if (peer_mask & (1 << rank) or peer_mask.bit_count() > remote_rows
                            or bool(peer_mask) != bool(remote_rows) or remote_rows > rows):
                        raise ValueError("invalid URMA dX coverage")
                stage = {"UrmaDx": "PutDx", "UrmaDw1": "PutDw1", "UrmaDw2": "PutDw2",
                         "UrmaRawW1": "SendW1", "UrmaRawW2": "SendW2"}.get(stage, stage)
            slot = (tag >> 32) - ((tag >> 63) << 32)
            valid = previous <= start <= end <= last
            if stage == "Metadata":
                # AIV0 appends this outer interval after the individual metadata steps.
                valid = (
                    lane % 3 == 1
                    and not metadata_seen
                    and not issue
                    and slot == -2
                    and first <= start <= end <= last
                    and (not index or start <= data[offset + 8] <= previous <= end)
                )
                metadata_seen = True
            if not stage or slot < -2 or not valid or (version == 0x4D470001 and (metadata_seen or issue)):
                raise ValueError(f"bad timer event on rank {rank} lane {lane} index {index}")
            x = coords & 0xFFFFFFFF
            assisted = stage in INPUT_PACKS and bool(x & PACK_ASSIST)
            joint = stage == "PutDx" and bool(x & JOINT_DP)
            if stage == "PutDx":
                assisted = bool(x & DX_ASSIST)
                if assisted and (lane % 3 != 2 or issue or slot < 0 or coords >> 32 != 256 or x & PANEL_SIMD):
                    raise ValueError(f"invalid assisted PutDx on rank {rank} lane {lane} index {index}")
                if not assisted and lane % 3 != comm_lane:
                    raise ValueError(f"invalid PutDx lane on rank {rank} lane {lane} index {index}")
                if joint and (issue or slot < 0 or coords >> 32 != 256 or x & PANEL_SIMD or not 8 <= lanes // 3 <= 32):
                    raise ValueError(f"invalid joint PutDx on rank {rank} lane {lane} index {index}")
                x &= ~(DX_ASSIST | JOINT_DP)
            elif stage == "PutDp" and (lane % 3 != comm_lane or x & (DX_ASSIST | JOINT_DP | DX_STREAM | DX_STRIDE)):
                raise ValueError(f"invalid standalone PutDp on rank {rank} lane {lane} index {index}")
            elif assisted:
                if lane % 3 != 2 or slot < 0 or stage == "PackX" or issue or not (x & PANEL_SIMD):
                    raise ValueError(f"invalid AIV1 input pack on rank {rank} lane {lane} index {index}")
                x &= ~PACK_ASSIST
                shard = coords >> 32
                if shard >= 8 or ((x & ~PANEL_SIMD) * 8 + shard) % (lanes // 3) != lane // 3:
                    raise ValueError(f"invalid AIV1 input shard on rank {rank} lane {lane} index {index}")
            panel_simd = (stage in PANEL_STAGES or stage == "MakePair") and bool(x & PANEL_SIMD)
            saved_full = stage in ACTIVATIONS and bool(x & SAVED_FULL)
            grad8 = stage == "ActivationGrad" and bool(x & GRAD8)
            grad_phase = (x >> GRAD_PHASE_SHIFT) & 3 if stage == "ActivationGrad" else 0
            if grad_phase:
                if version != FLAG_PROTOCOL or groups_per_rank != 32 or lane % 3 != 1 or slot < 0 or issue:
                    raise ValueError("invalid gradient stripe phase")
                x &= ~(3 << GRAD_PHASE_SHIFT)
            gate_dma = stage in ACTIVATIONS and bool(x & GATE_DMA)
            if gate_dma:
                if not x & ACTIVATION_SIMD:
                    raise ValueError("missing SIMD flag on interleaved Gate/Up")
                x &= ~GATE_DMA
            if grad8 and not (x & ACTIVATION_SIMD):
                raise ValueError(f"missing SIMD flag on rank {rank} lane {lane} index {index}")
            if stage in ACTIVATIONS and x & ACTIVATION_SIMD:
                if saved_full:
                    raise ValueError(f"conflicting activation flags on rank {rank} lane {lane} index {index}")
                panel_simd = True
                x &= ~ACTIVATION_SIMD
                if grad8:
                    x &= ~GRAD8
            elif panel_simd or saved_full:
                x &= 0x7FFFFFFF
            y = coords >> 32
            if stage == "MakePair" and version == FLAG_PROTOCOL and y == groups_per_rank and (
                    lane % 3 != 1 or issue or not valid_grid or slot != -2 or x != lane // 3):
                raise ValueError("invalid AIV0 pair worker")
            if stage == "ClearDxTiles" and (version != FLAG_PROTOCOL or not issue or lane % 3 == 0
                                             or not valid_grid or slot != -2 or x != 16 or y != 3584):
                raise ValueError("invalid tiled dX clear")
            dw_triple = stage == "DwShardReduce" and bool(y & 512)
            if dw_triple:
                y &= ~512
            dx_prefetch = stage == "DxCastStage" and bool(y & 512)
            if dx_prefetch:
                y &= ~512
                if y != 256:
                    raise ValueError("dX prefetch requires a full panel")
            private_rows = stage == "DxPostStage" and bool(y & 512)
            defer_dp = stage == "DxPostStage" and bool(y & 1024)
            if defer_dp:
                if not private_rows:
                    raise ValueError("deferred dP requires a private owner")
                y &= ~1024
            if private_rows:
                y &= ~512
            reuse_routes = stage == "DxPostStage" and bool(y & 256)
            if reuse_routes:
                y &= ~256
            if stage in ("DxCastStage","DxPostStage") and (
                    version != FLAG_PROTOCOL or lane%3 != 2 or issue or slot < 0 or not valid_grid
                    or (not 0 < y <= 256 if stage == "DxCastStage" else y >= 256 or y & (1 << rank))):
                raise ValueError("invalid dX phase")
            if stage == "DwOverlap" and (version != FLAG_PROTOCOL or lane%3 != 2 or issue or slot != -2
                                          or not valid_grid or not 0 < x < 256 or x & (1 << rank)
                                          or not x.bit_count() <= y <= 7):
                raise ValueError("invalid dW overlap marker")
            if stage == "PairGet" and (lane // 3 >= groups_per_rank - 8 or not y):
                raise ValueError("invalid input Get on weight QP or empty stripe")
            if stage in ("PairCache", "PairWait", "PairGet") and (version != FLAG_PROTOCOL or not valid_grid
                    or (stage != "PairWait" and lane % 3 != 2)
                    or slot != -2 or issue or rank >= 2 or x != (rank ^ 1) or y >= 1 << 31):
                raise ValueError("invalid EP2 pair cache transfer")
            if stage == "DispatchPlan" and (version != FLAG_PROTOCOL or lane % 3 != 2 or not valid_grid
                    or issue or slot != -2 or x not in (1, 2, 4, 8, 16) or y >= 1 << 16):
                raise ValueError("invalid dispatch group")
            if stage == "DwSweep":
                if (version != FLAG_PROTOCOL or not valid_grid or issue or slot != -2 or lane % 3 != 1
                        or y != (shards + groups_per_rank - 1 - lane // 3) // groups_per_rank or x <= 0 or x % y):
                    raise ValueError("invalid dW sweep")
            if stage == "MatrixTeam":
                if (version != FLAG_PROTOCOL or issue or lane % 3 or slot != -2 or groups_per_rank != 28
                        or not 10 <= x <= 16 or y > 3 or (y & 1) != int(lane // 3 >= x) or matrix_team is not None):
                    raise ValueError("invalid matrix team")
                matrix_team = y
            if (matrix_team is not None and stage in GEMMS
                    and (slot >= 0 or (slot == -1 and matrix_team & 2 and stage in ("DownWgrad", "GateUpWgrad")))
                    and (matrix_team & 1) != int(stage in ("DownWgrad", "GateUpWgrad"))):
                raise ValueError("matrix job on wrong team")
            if stage == "DgradDone" and (version != FLAG_PROTOCOL or issue or lane % 3
                                          or slot < -1 or y >> 16 > 2 or not valid_grid):
                raise ValueError("invalid Dgrad completion")
            if stage == "QpRelease" and (version != FLAG_PROTOCOL or issue or x != lane // 3
                                        or y > 1 or lane % 3 != 1 + y or slot != -2):
                raise ValueError("invalid QP handoff")
            if stage in ("FlagReset", "WeightStage", "WeightPost", "WeightScalePost", "WeightConfirm", "WeightProbe",
                         "DwStage", "DwConfirm", "DwShardReduce", "DwProbe", "LocalDwDone"):
                owner = 0 if stage == "LocalDwDone" else 2 if stage in ("DwStage", "DwConfirm") else 1
                if version != FLAG_PROTOCOL or lane % 3 != owner or not valid_grid or issue:
                    raise ValueError("invalid flag event owner")
                if stage in ("DwShardReduce", "DwProbe") and (y >= shards or y % groups_per_rank != lane // 3):
                    raise ValueError("invalid reduction shard")
                if stage in ("WeightStage", "WeightPost", "WeightScalePost", "WeightConfirm") and (
                        x >= 64 or x // 8 == rank or y > 1 or not 0 <= slot < 8):
                    raise ValueError("invalid weight request")
            if stage in ("PullPlan","PullW1","PullW2","DxPrefix"):
                if not pull or not valid_grid or rank >= 8 or issue:
                    raise ValueError("invalid expert pull protocol")
                if stage == "PullPlan":
                    if slot != -2 or x >= 256 or (not groups_per_rank - 8 <= y <= groups_per_rank if version == FLAG_PROTOCOL else y != 32-x.bit_count()):
                        raise ValueError("invalid pull worker plan")
                    vectors = y
                elif stage == "DxPrefix":
                    if lane % 3 != comm_lane or slot != -2 or y > 1:
                        raise ValueError("invalid dX completion prefix")
                elif lane % 3 != vector_lane or lane//3 < vectors or not 8 <= slot < 16 or x >= 8 or x == rank or y >= 8:
                    raise ValueError("invalid expert pull owner")
            event = Event(*prefix, index, stage, slot, x, y, start, end, issue, panel_simd, saved_full, grad8, assisted, grid=groups_per_rank)
            if reuse_routes:
                event = event._replace(reuse_routes=True)
            if dx_prefetch:
                event = event._replace(dx_prefetch=True)
            if dw_triple:
                event = event._replace(dw_triple=True)
            if gate_dma:
                event = event._replace(gate_dma=True)
            if grad_phase:
                event = event._replace(grad_phase=grad_phase)
            if private_rows:
                event = event._replace(private_rows=True, defer_dp=defer_dp)
            if stage == "SealLimit" and (not valid_grid or rank>=8 or issue or slot!=-2
                                         or x>=8 or lane!=3*x+1 or y>=1<<31):
                raise ValueError("invalid source token bound")
            if stage == "UsePlan" and (not valid_grid or rank>=8 or issue or slot!=-2
                                       or x & 0x1fc or not (coords & ~511)):
                raise ValueError("invalid weight mode or Pair offset")
            if stage in ("SealRoutes","GetSeal","Admit"):
                if (not valid_grid or rank>=8 or issue or slot!=-2
                        or (stage=="SealRoutes" and (lane!=2 or x!=((y-1)&1)))
                        or (stage=="GetSeal" and (x>=8 or lane!=3*x+1 or y>1))
                        or (stage=="Admit" and (lane!=1 or x>127 or y>1 or (x and y)))):
                    raise ValueError("invalid plan admission")
            if stage in ("CheckReuse","PlanSnapshot","ReleaseLocal"):
                if (not valid_grid or rank>=8 or issue or slot!=-2 or lane!=(1 if stage=="ReleaseLocal" else 2)
                        or x & ~255 or (stage=="CheckReuse" and not x & (1<<rank))):
                    raise ValueError("invalid consumer release")
            if stage in ("ReturnPlan","PublishDw","PublishDx","WaitDw","WaitDx","JoinReturns"):
                if (not valid_grid or rank >= 8 or issue or (slot < 0 if stage=="WaitDw" else slot!=-2)
                        or (stage in ("ReturnPlan","PublishDw") and lane!=1)
                        or (stage=="PublishDx" and (lane%3!=2 if pull else lane!=1))
                        or (stage in ("WaitDw","WaitDx") and lane%3==0)
                        or x & ~255 or x & (1<<rank)
                        or (stage=="WaitDw" and x.bit_count()!=1)
                        or (stage=="ReturnPlan" and (y & ~255 or y & (1<<rank)))
                        or (stage=="JoinReturns" and (x or y))):
                    raise ValueError("invalid typed return dependency")
            if stage in ACK and (lane % 3 != comm_lane or issue or slot < 0 or
                                 (stage in ("AckEarly", "AckHome") and y & ~x) or
                                 (stage in ("AckScans", "AckDrain") and slot % 8) or
                                 (stage == "AckDrain" and y > 1)):
                raise ValueError("invalid home acknowledgement event")
            if stage.startswith("Owner"):
                tile = stage.startswith("OwnerTile")
                if (lane%3 != 1 or slot < 0 or tile != issue
                        or (tile and x % (lanes//3) != lane//3) or (not tile and x >= 64)):
                    raise ValueError("invalid owner weight event")
            if stage in ("AcceptW1", "AcceptW2") and (lane%3 != 2 or slot < 0 or issue or x or y):
                raise ValueError("invalid replica acceptance")
            if stage == "PutDx" and x & (DX_STREAM | DX_STRIDE):
                if issue or slot < 0 or y != 256 or lanes//3 > 32 or x & PANEL_SIMD or not x & DX_STREAM:
                    raise ValueError("invalid streaming PutDx")
                event = event._replace(x=x & ~(DX_STREAM | DX_STRIDE), dx_stream=True, dx_stride=bool(x & DX_STRIDE))
            if stage == "DxPrecast":
                if issue or lanes != 96 or lane%3 != 2 or slot < 0 or y > 1 or x >= 62:
                    raise ValueError("invalid dX precast stage")
                event = event._replace(dx_precast=bool(y))
            if stage in ("DxPrepare", "DxSubmit"):
                if (issue or not valid_grid or lane%3 != comm_lane or slot < 0 or y & ~1287
                        or y & 7 == rank or x & PANEL_SIMD):
                    raise ValueError("invalid buffered dX stage")
                event = event._replace(dx_bank=(y >> 8) & 1, peer_mask=1 << (y & 7), dx_precast=bool(y & 1024))
            if stage == "DxReady" and (lane%3 != vector_lane or issue or slot < 0 or y >= 4 or lanes//3 > 32
                                        or (4*x+y) % vectors != lane//3):
                raise ValueError("invalid DxReady shard")
            if (stage in GEMMS or stage == "DgradDone") and x & DEFERRED_DGRAD:
                if (stage not in ("DownDgrad","GateUpDgrad","DgradDone") or version != FLAG_PROTOCOL or
                        issue != (stage in GEMMS) or lane % 3 or not valid_grid or slot < 0):
                    raise ValueError("invalid deferred dgrad")
                x &= ~DEFERRED_DGRAD
                event = event._replace(x=x, deferred_dgrad=True)
            if x & UNROLLED_RING and (stage in GEMMS or stage in ("LocalDwDone", "DgradDone")):
                if version != FLAG_PROTOCOL or lane % 3 or not valid_grid or slot < -1 or issue != (stage in GEMMS):
                    raise ValueError("invalid L1 ring marker")
                x &= ~UNROLLED_RING
                event = event._replace(x=x, unrolled_ring=True)
            if stage in GEMMS and x & FIX_ONLY:
                if version != FLAG_PROTOCOL or not issue or lane % 3 or groups_per_rank != 28 or slot < 0:
                    raise ValueError("invalid FIX-only publication")
                x &= ~FIX_ONLY
                event = event._replace(x=x, fix_only=True)
            if stage in GEMMS and x & PAIRED_K:
                if version != FLAG_PROTOCOL or not issue or lane % 3 or not valid_grid:
                    raise ValueError("invalid paired K fetch")
                x &= ~PAIRED_K
                event = event._replace(x=x, paired_k=True)
            if stage in ("GateUpWgrad", "LocalDwDone") and x & ROW_WGRAD:
                if not x & WIDE_WGRAD or (stage == "LocalDwDone" and y >> 16 != 1):
                    raise ValueError("invalid row-wise C6 plan")
                x &= ~ROW_WGRAD
                event = event._replace(x=x, row_wgrad=True)
            if stage in ("DownWgrad","GateUpWgrad","LocalDwDone","PackUTokens","PackXTokens") and x & WIDE_WGRAD:
                x &= ~WIDE_WGRAD
                packed = stage in ("PackUTokens","PackXTokens")
                owner = 1 if stage == "PackUTokens" or (slot == -1 and packed) else 2 if packed else 0
                if (version != FLAG_PROTOCOL or slot < -1 or lane % 3 != owner or not valid_grid
                        or issue != (stage in ("DownWgrad","GateUpWgrad")) or (not packed and x % 2)):
                    raise ValueError("invalid wide Wgrad")
                event = event._replace(x=x, wide_wgrad=True)
            if stage in INPUT_PACKS and x & ROTATE_PACK:
                x &= ~ROTATE_PACK
                if (issue or version != FLAG_PROTOCOL or slot < 0 or lane % 3 != comm_lane
                        or not valid_grid or y >= 8 or ((x + slot) * 8 + y) % groups_per_rank != lane // 3):
                    raise ValueError("invalid rotated input shard")
                event = event._replace(x=x, rotate_pack=True)
            if stage == "DownDgrad" and x & SECOND_C3:
                if not x & LEAD_C3:
                    raise ValueError("missing C3 lookahead")
                x &= ~SECOND_C3
                event = event._replace(x=x, second_c3=True)
            if stage == "DownDgrad" and x & LEAD_C3:
                if not issue or version != FLAG_PROTOCOL or slot < 0 or lane % 3 or not valid_grid:
                    raise ValueError("invalid C3 lookahead")
                event = event._replace(x=x & ~LEAD_C3, lead_c3=True)
            if stage == "GetPair" and x & BATCH_GET:
                if version != FLAG_PROTOCOL or not valid_grid or lane % 3 != comm_lane or issue or slot < 0 or not 0 < y <= 256:
                    raise ValueError("invalid batched GetPair")
                x &= ~BATCH_GET
                event = event._replace(x=x, batch_get=True)
            if stage == "GetPair" and x & CAST_OPEN:
                if issue or lane % 3 != comm_lane or slot < 0 or not 0 < y <= 256:
                    raise ValueError("invalid cast-open GetPair")
                event = event._replace(x=x & ~CAST_OPEN, cast_open=True)
            if stage in ("PutDx", "PutDp"):
                event = event._replace(joint_dp=joint, stripe_rows=(y + lanes // 3 - 1 - event.core) // (lanes // 3))
            if stage in DW_PUTS and y & (DW_ROUTE | DW_CONTINUE | DW_QUEUE | DW_WIDE):
                wide = bool(y & DW_WIDE)
                if wide and (transport_stage != "UrmaDw1" or lanes != 96 or not y & DW_GROUP):
                    raise ValueError("invalid wide dW1 route")
                groups = 8 if wide else 4 if y & DW_GROUP else 1
                y &= ~DW_WIDE
                continued = bool(y & DW_CONTINUE)
                if y & DW_QUEUE:
                    primary, probe, visits = (y >> 14) & 63, (y >> 20) & 7, (y >> 23) & 7
                    forced = bool(y & DW_FORCED)
                    hit = primary != ((y >> 8) & 63)
                    if (groups not in (4, 8) or (forced and (visits or probe)) or (probe and not visits)
                            or (hit and (not probe or slot < probe))):
                        raise ValueError("invalid dW queue decision")
                    cycles, x = (x >> 25) * 32, x & ((1 << 25) - 1)
                    event = event._replace(x=x, dw_primary=primary, dw_probe=probe, dw_visits=visits,
                                           dw_forced=forced, dw_select_cycles=cycles)
                    y &= ~((1 << 28) - (1 << 14))
                peer = (y & ~(DW_ROUTE | DW_GROUP | DW_CONTINUE)) >> 8
                if (
                    not y & DW_ROUTE
                    or lane % 3 != comm_lane
                    or slot < 0
                    or (issue and not transport_stage)
                    or (continued and (groups != 4 or events[-1].dw_groups != 4))
                    or y & 255 != 128
                    or not 0 <= peer < 64
                    or (lanes // 3) % groups
                    or event.core % groups != ((4 * slot if wide else peer + 2 * slot) + x) % groups
                ):
                    raise ValueError(f"invalid dW ownership on rank {rank} lane {lane} index {index}")
                event = event._replace(
                    y=128, dw_peer=peer, dw_groups=groups, dw_workers=lanes // 3 // groups, dw_continued=continued
                )
            if transport_stage:
                if stage == "UrmaDwQuiet":
                    limit = 8 if version == FLAG_PROTOCOL else 4 if pull else 2
                    if slot != -2 or x >= 8 or x == rank or not 1 <= y <= limit:
                        raise ValueError("invalid URMA quiet")
                elif (slot < 0 or event.dw_continued or
                        (stage in DW_PUTS and (not 0 <= event.dw_peer < 8 or event.dw_peer == rank)) or
                        (stage in ("UrmaW1", "UrmaW2", "SendW1", "SendW2") and
                         (not 0 <= x < 8 or x == rank or y >= 8))):
                    raise ValueError("invalid URMA route")
                event = event._replace(transport_stage=transport_stage, remote_rows=remote_rows, peer_mask=peer_mask,
                                       dx_batch=dx_batch, dx_submits=dx_submits, dx_bank=bank)
                if bank >= 0 and (not event.joint_dp or not event.dx_stride or not dx_batch or
                                  dx_submits != 1 or remote_rows != rows or peer_mask.bit_count() != 1
                                  or slot >= (16 if version == FLAG_PROTOCOL else 8)):
                    raise ValueError("invalid buffered dX confirmation")
            events.append(event)
            previous = end
    return events


def check_ownerpack(events, *, local, workers, hidden, intermediate, outgoing, incoming):
    """outgoing maps each requested home to (peer, replica index), incoming uses local replica indices."""
    tiles = {"W2": hidden*intermediate//32768, "W1": hidden*intermediate//16384}
    shards, drained, published, accepted, first = {}, {}, {}, {}, {}
    costs = [0]*workers
    issued = 0
    transmitted = {}
    for e in events:
        part = e.stage[-2:]
        if e.stage in ("UrmaW1", "UrmaW2"):
            key = e.slot, part, e.core
            if (key in transmitted or key not in drained or drained[key] > e.start_cycle
                    or outgoing[e.slot] != (e.x, e.y) or e.transport_stage != e.stage):
                raise ValueError(f"invalid URMA weight stripe {e}")
            transmitted[key] = e.end_cycle
            costs[e.core] += e.end_cycle - e.start_cycle
        if e.stage in ("SendW1", "SendW2") or (e.stage in ("PackW1","PackW2","PackW1Transposed")
                                             and (e.slot >= local or e.slot in outgoing)):
            raise ValueError(f"duplicate legacy weight path {e}")
        if e.stage in ("DownDgrad","GateUpDgrad") and e.slot >= 0:
            key = e.slot, "W2" if e.stage=="DownDgrad" else "W1"
            first[key] = min(first.get(key,e.start_cycle),e.start_cycle)
        if e.stage.startswith("Owner"):
            if e.slot not in outgoing or not 0 <= e.core < workers or e.lane != "AIV0":
                raise ValueError(f"invalid owner {e}")
            costs[e.core] += e.end_cycle-e.start_cycle
            dest = outgoing[e.slot]
            key = e.slot, part, e.core
            if e.stage.startswith("OwnerTile"):
                expected = e.core + workers*shards.get(key,0)
                if (e.x != expected or e.x >= tiles[part] or not e.issue or key in drained
                        or e.y != dest[0]*local+dest[1] or
                        (part == "W1" and (e.slot,"W2",e.core) not in drained)):
                    raise ValueError(f"bad owner tile {e}")
                shards[key] = shards.get(key,0)+1
                issued += 1
            elif (e.x,e.y) != dest or e.issue:
                raise ValueError(f"bad owner destination {e}")
            elif e.stage.startswith("OwnerDrain"):
                if key in drained or shards.get(key,0) != len(range(e.core,tiles[part],workers)):
                    raise ValueError(f"incomplete owner stripe {e}")
                drained[key] = e.end_cycle
            else:
                if (e.slot,part) in published or key not in drained:
                    raise ValueError(f"invalid owner publication {e}")
                published[e.slot,part] = e.start_cycle
        elif e.stage in ("AcceptW1", "AcceptW2"):
            key = e.slot, part, e.core
            if e.slot-local not in incoming or key in accepted or e.lane != "AIV1" or e.issue:
                raise ValueError(f"invalid replica acceptance {e}")
            accepted[key] = e.end_cycle
    if transmitted:
        if transmitted.keys() != drained.keys():
            raise ValueError("missing URMA weight completion")
        drained = transmitted
    for slot, table in [(s,drained) for s in outgoing]+[(local+j,accepted) for j in incoming]:
        for part in tiles:
            key = slot,part
            if any((*key,c) not in table for c in range(workers)):
                raise ValueError(f"missing weight worker {key}")
            ready = max(table[(*key,c)] for c in range(workers))
            if table is drained and (key not in published or published[key] < ready):
                raise ValueError(f"missing or premature publication {key}")
            if key in first and first[key] < ready:
                raise ValueError(f"premature consumer {key}")
    return dict(tiles=issued, bytes_sent=issued*33792, drains=len(drained), publications=len(published),
                accepted=len(accepted), max_owner_us=max(costs)/CYCLES_PER_US)


def check_dw_returns(events, hidden, intermediate, replicas, expected_groups=None):
    """Check a decoded launch against its active physical replica slot -> target rank map."""
    seen = set()
    workers = defaultdict(set)
    for e in events:
        if e.stage not in DW_PUTS:
            continue
        key = e.stage, e.slot, e.x, e.core
        if not e.dw_groups or replicas.get(e.slot) != e.dw_peer or key in seen:
            raise ValueError(f"invalid or duplicate dW transfer {key}")
        seen.add(key)
        workers[e.stage].add((e.dw_groups, e.dw_workers))
    if not replicas:
        return
    if any(len(workers[s]) != 1 for s in DW_PUTS):
        raise ValueError("missing or inconsistent dW transfer path")
    layouts = {s: next(iter(workers[s])) for s in DW_PUTS}
    if layouts["PutDw1"] != layouts["PutDw2"] and layouts != {"PutDw1":(8,4), "PutDw2":(4,8)}:
        raise ValueError("inconsistent dW layer geometry")
    for stage, (groups, size) in layouts.items():
        want = expected_groups[stage] if isinstance(expected_groups, dict) else expected_groups
        if want is not None and groups != want:
            raise ValueError(f"expected {want} dW groups, observed {groups}")
    for slot, peer in replicas.items():
        for stage, rows in zip(DW_PUTS, (hidden, intermediate)):
            groups, size = layouts[stage]
            for x in range(rows // 128):
                group = ((4 * slot if groups == 8 else peer + 2 * slot) + x) % groups
                for worker in range(size):
                    key = stage, slot, x, group + worker * groups
                    if key not in seen:
                        raise ValueError(f"missing dW transfer {key}")
                    seen.remove(key)
    if seen:
        raise ValueError(f"unexpected dW transfer {next(iter(seen))}")


def check_dw_queue(dw, replicas, opened, enabled, issued):
    """Replay one complete AIV0 replica window after check_dw_returns has verified ownership."""
    slots = sorted(replicas)
    if not dw or not slots or len(slots) > 8 or slots != list(range(slots[0], slots[-1]+1)):
        raise ValueError("expected a populated contiguous dW window")
    live = defaultdict(set)
    for e in dw:
        live[e.stage, e.slot].add(e.x)
    cursor = dw[0].core // 4 % len(slots)
    # The old prefix did not encode its remaining diversion allowance.
    budgets = {0, 1, 2}
    marked = []
    for e in dw:
        active = enabled and e.start_cycle >= opened and len(slots) > 1 and e.dw_groups in (4,8)
        if active != (e.dw_primary >= 0):
            raise ValueError(f"dW queue enable boundary {e}")
        if active:
            marked.append(e)
            primary = e.slot - e.dw_probe if e.dw_hit else e.slot
            rows = live[e.stage, primary]
            if (not rows or replicas.get(primary) != e.dw_primary or
                    all(issued[e.stage, primary, x] > e.start_cycle for x in rows)):
                raise ValueError(f"missing dW primary or producer {e}")
            budgets = {v for v in budgets if (v == 2) == e.dw_forced}
            if not budgets:
                raise ValueError(f"invalid dW diversion budget {e}")
            visits = distance = 0
            if not e.dw_forced:
                for s in slots[cursor:] + slots[:cursor]:
                    if s <= primary or not live[e.stage, s]:
                        continue
                    visits += 1
                    if replicas[s] != e.dw_primary:
                        distance = s-primary
                        break
            if (distance, visits) != (e.dw_probe, e.dw_visits):
                raise ValueError(f"invalid dW candidate {e}")
            if e.dw_hit:
                if e.dw_forced or not distance or e.x != min(live[e.stage, e.slot]):
                    raise ValueError(f"invalid dW queue head {e}")
                cursor = (e.slot-slots[0]+1) % len(slots)
            budgets = {v+1 for v in budgets} if e.dw_hit else {0}
        live[e.stage, e.slot].remove(e.x)
    return dict(active=len(marked), visits=sum(e.dw_visits for e in marked),
                probes=sum(e.dw_probe != 0 for e in marked), hits=sum(e.dw_hit for e in marked),
                dw1_hits=sum(e.dw_hit and e.stage == "PutDw1" for e in marked),
                forced=sum(e.dw_forced for e in marked), saturated=sum(e.dw_select_cycles == 4064 for e in marked),
                select_lower_us=sum(e.dw_select_cycles for e in marked)/CYCLES_PER_US)


def check_home_ack(events, *, rows, workers):
    """Cross-check each consumed bit against the physical sender in this launch."""
    local = len(rows) // 2
    seq, sent = defaultdict(list), {}
    origin = min(e.start_cycle for e in events)
    owner = "AIV1" if any(e.stage == "PullPlan" for e in events) else "AIV0"
    for e in events:
        if e.lane == owner:
            seq[e.core].append(e)
        if e.stage == "PutDx" and 0 <= e.slot < local:
            key = e.core, e.slot, e.x
            if key in sent:
                raise ValueError("duplicate home dX")
            sent[key] = e
    result = []
    for core in range(workers):
        lane = seq[core]
        sync = [e for e in lane if e.stage == "SyncReturns"]
        stamps = [e for e in lane if e.stage in ACK]
        if len(sync) != 1 or not stamps or stamps[-1].index+1 != sync[0].index:
            raise ValueError(f"missing final acknowledgement drain on {core}")
        pos = 0
        for first in range(0, local, 8):
            count = min(local-first, 8)
            def read(names, length):
                nonlocal pos
                items = stamps[pos:pos+length]
                pos += length
                if (len(items) != length or any(e.stage not in names or e.slot != first+i or
                        e.index != items[0].index+i for i, e in enumerate(items))):
                    raise ValueError(f"missing or misplaced acknowledgement on {core}/{first}")
                return items
            early = ("AckEarly", "AckEarlySkip")
            sample = read(early, count) if pos < len(stamps) and stamps[pos].stage in early else []
            batch = read(("AckHome", "AckSkip"), count)
            scan, = read(("AckScans",), 1)
            drain, = read(("AckDrain",), 1)
            initial = sample or batch
            if drain.index != scan.index+1 or scan.y > drain.x:
                raise ValueError("invalid acknowledgement scan counters")
            dw = [e for e in lane if e.stage in DW_PUTS and first <= e.slot-local < first+count]
            last = max((e.end_cycle for e in dw), default=0)
            if local == 8 and any(e.dw_groups == 8 for e in dw):
                last = max(last, max((e.end_cycle for e in lane if e.stage == "UrmaDwQuiet"), default=0))
            if last > initial[0].start_cycle:
                raise ValueError("acknowledgement precedes final dW")
            if any(e.end_cycle > batch[0].start_cycle for e in lane
                   if e.stage == "GetPair" and first <= e.slot < first+count):
                raise ValueError("home not yet dispatched")
            for e in sample + batch:
                if e.stage.endswith("Skip"):
                    continue
                if e.x >> (rows[e.slot]//256) or e.y & ~e.x:
                    raise ValueError("invalid home block mask")
                mask = e.y
                while mask:
                    b = (mask & -mask).bit_length()-1
                    src = sent.get((core, e.slot, b))
                    if not src or not src.assisted or not src.joint_dp or src.issue or src.end_cycle > e.end_cycle:
                        raise ValueError(f"missing completed joint home result {core}/{e.slot}/{b}")
                    mask &= mask-1
            def bits(items, coord):
                return sum(getattr(e,coord).bit_count() for e in items if not e.stage.endswith("Skip"))
            result.append(dict(core=core, first=first, early=bool(sample),
                               first_pending=bits(initial,"x"), first_available=bits(initial,"y"),
                               first_skipped=sum(e.stage.endswith("Skip") for e in initial),
                               pending=bits(batch,"x"), confirmed=bits(batch,"y"),
                               fallback=bits(batch,"x")-bits(batch,"y"),
                               skipped=sum(e.stage=="AckSkip" for e in batch),
                               passes=scan.x, attempts=drain.x, misses=scan.y, live_credits=drain.y,
                               last_dw_us=(last-origin)/CYCLES_PER_US if last else None,
                               first_us=(initial[0].start_cycle-origin)/CYCLES_PER_US,
                               batch_us=(batch[-1].end_cycle-batch[0].start_cycle)/CYCLES_PER_US,
                               drain_us=drain.duration_us, sync_us=(sync[0].start_cycle-origin)/CYCLES_PER_US,
                               post_dw_us=(sync[0].start_cycle-last)/CYCLES_PER_US if last else None))
        if pos != len(stamps):
            raise ValueError("extra acknowledgement stamp")
    return result


def row_return_stats(events, hidden):
    """Count logical payload bytes and sum physical worker service once per event."""
    dx = dp = joint = dx_rows = dp_rows = cycles = 0
    for e in events:
        if e.stage not in ("PutDx", "PutDp"):
            continue
        cycles += e.end_cycle - e.start_cycle
        if e.result_mask & 1:
            dx += 1
            dx_rows += e.stripe_rows
        if e.result_mask & 2:
            dp += 1
            dp_rows += e.stripe_rows
        joint += e.joint_dp
    return dict(dx=dx, dp=dp, joint=joint, physical=dx+dp-joint, joint_fraction=joint/dx if dx else 0,
                dx_bytes=dx_rows * hidden * 2, dp_bytes=dp_rows * 4, service_cycles=cycles)


def validate_dx_returns(events, *, rows, workers, assist=True, hidden=None, stride=None):
    """Audit one rank/step, with routed row counts in home then replica order."""
    local = len(rows) // 2
    if not local or len(rows) != 2 * local or workers < 1 or min(rows) < 0:
        raise ValueError("invalid routed layout")
    tasks, dp_ready = {}, {}
    plans = {e.y for e in events if e.stage == "PullPlan"}
    independent = any(e.stage == "FlagReset" for e in events)
    if len(plans) > 1:
        raise ValueError("inconsistent vector team")
    vectors = next(iter(plans), workers)
    vector, comm = ("AIV0", "AIV1") if plans else ("AIV1", "AIV0")
    has_joint = False
    early_replicas = set()
    for e in events:
        if e.stage not in ("CastDx", "DxReady", "ReduceDp", "PutDx", "PutDp", "GetPair"):
            continue
        if not 0 <= e.slot < len(rows) or not 0 <= e.core < workers or e.issue:
            raise ValueError(f"invalid routed event {e}")
        if e.cast_open:
            if e.stage != "GetPair" or e.slot >= local:
                raise ValueError("invalid cast-open slot")
            early_replicas.add(e.slot + local)
        count = min(256, rows[e.slot] - 256 * e.x)
        if e.stage == "ReduceDp":
            key = e.slot, e.x
            if (key in dp_ready or count <= 0 or e.x < 0 or e.assisted or e.lane != vector
                    or e.core != e.x % vectors):
                raise ValueError(f"invalid ReduceDp {key}")
            dp_ready[key] = e.end_cycle
            continue
        cast = e.stage in ("CastDx", "DxReady")
        key = "CastDx" if cast else e.stage, e.slot, e.x, e.y if cast else e.core
        if key in tasks or count <= 0 or e.x < 0:
            raise ValueError(f"duplicate or invalid event {key}")
        if (e.assisted or e.joint_dp) and not (assist and e.stage == "PutDx" and count == 256
                                               and rows[e.slot] >= 512 and 8 <= workers <= 32):
            raise ValueError(f"invalid assistance {key}")
        if e.lane != (vector if cast or e.assisted else comm):
            raise ValueError(f"invalid lane {key}")
        if cast:
            if not 0 <= e.y < 4 or e.core != (4 * e.x + e.y) % vectors:
                raise ValueError(f"invalid CastDx shard {key}")
        elif e.y != count:
            raise ValueError(f"invalid row count {key}")
        tasks[key] = e
        if e.joint_dp:
            has_joint = True
            dp_key = "PutDp", e.slot, e.x, e.core
            if dp_key in tasks:
                raise ValueError(f"duplicate dP result {dp_key}")
            tasks[dp_key] = e
    # Use logical coordinates, since the sibling may finish out of order.
    released, produced = defaultdict(int), defaultdict(int)
    modes = {}
    try:
        for s in reversed(range(len(rows))):
            for b in range((rows[s] + 255) // 256):
                shards = [tasks["CastDx", s, b, k] for k in range(4)]
                ready = max(e.end_cycle for e in shards)
                stream = shards[0].stage == "DxReady"
                eligible = workers <= 32 and rows[s] >= (b + 1) * 256
                if (any(e.stage != shards[0].stage for e in shards) or (stream and not eligible)
                        or (hidden is not None and stream != (eligible and 0 < hidden <= 8192 and hidden % 256 == 0))):
                    raise ValueError(f"inconsistent dX readiness {s, b}")
                # A cast-open excerpt can omit home reductions. A joint
                # trace must include both producers for every routed block.
                reduced = dp_ready[s, b] if has_joint or s in early_replicas else dp_ready.get((s, b), 0)
                if s >= local:
                    produced[s-local] = max(produced[s-local], ready, reduced)
                for c in range(workers):
                    dx = tasks["PutDx", s, b, c]
                    if dx.dx_stream != stream:
                        raise ValueError(f"inconsistent PutDx source {s, b, c}")
                    eligible_pair = stream and (hidden is None or hidden <= 4096)
                    if (dx.dx_stride and not eligible_pair) or (stride is not None and dx.dx_stride != (stride and eligible_pair)):
                        raise ValueError(f"inconsistent PutDx stride {s, b, c}")
                    dp = tasks["PutDp", s, b, c]
                    get = tasks["GetPair", s, b, c]
                    if dx.start_cycle < ready:
                        raise ValueError(f"premature PutDx {s, b, c}")
                    if dp.start_cycle < reduced:
                        raise ValueError(f"premature PutDp {s, b, c}")
                    if s >= local:
                        key = s - local, c
                        released[key] = max(released[key], dx.end_cycle, dp.end_cycle)
                    elif modes.setdefault((s, c), get.cast_open) != get.cast_open:
                        raise ValueError("mixed home gates")
                    elif get.cast_open:
                        n = rows[s + local]
                        if not assist or not 2 <= n // 256 <= 32 or n % 256:
                            raise ValueError("unsupported cast-open geometry")
                        if get.start_cycle < produced[s]:
                            raise ValueError("premature cast-open home")
                    elif not independent and get.start_cycle < released[s, c]:
                        raise ValueError(f"premature home GetPair {s, b, c}")
    except KeyError as exc:
        raise ValueError(f"missing routed event {exc}") from exc


def dx_stride_stats(events, hidden):
    """Check all C5 column issues and quantify the routing lane after validate_dx_returns."""
    columns, marks = defaultdict(dict), defaultdict(list)
    dp, arrivals = {}, {}
    for e in events:
        key = e.slot, e.x
        if e.stage == "GateUpDgrad" and e.slot >= 0:
            if e.lane != "AIC" or not e.issue or not 0 <= e.y < hidden // 256 or e.y in columns[key]:
                raise ValueError("invalid C5 column")
            columns[key][e.y] = e.end_cycle
        if e.stage in ("DxReady", "CastDx"):
            marks[key].append(e)
        if e.stage == "ReduceDp":
            dp[key] = e.end_cycle
        if e.stage == "SyncReturns" and e.lane in ("AIV0", "AIV1"):
            arrivals[e.lane, e.core] = e.start_cycle
    if columns.keys() != marks.keys():
        raise ValueError("incomplete C5 coverage")
    ready = {}
    for key, cols in columns.items():
        check = marks[key]
        if (len(cols) != hidden // 256 or sorted(e.y for e in check) != [0,1,2,3]
                or max(cols.values()) > min(e.start_cycle for e in check)):
            raise ValueError(f"early or incomplete C5 readiness {key}")
        ready[key] = max(e.end_cycle for e in check)
    result = {}
    for lane in ("AIV0", "AIV1"):
        head = max((k for k in arrivals if k[0] == lane), key=arrivals.get)
        service, pairs, rows, joint = 0, 0, 0, 0
        delay, c5 = [], []
        for e in events:
            if e.lane != lane or e.stage != "PutDx":
                continue
            key = e.slot, e.x
            release = max(ready[key], dp[key] if e.joint_dp else 0)
            if e.start_cycle < release or e.end_cycle > arrivals[lane,e.core] or e.issue:
                raise ValueError(f"invalid PutDx interval {key}")
            rows += e.stripe_rows
            pairs += e.stripe_rows // 2 if e.dx_stride else 0
            joint += e.joint_dp
            if e.core == head[1]:
                service += e.end_cycle - e.start_cycle
                delay.append((e.start_cycle - release)/CYCLES_PER_US)
                c5.append((e.start_cycle - max(columns[key].values()))/CYCLES_PER_US)
        result[lane] = dict(rows=rows, pairs=pairs, reads=rows-pairs, joint=joint, last_core=head[1],
                            last_dx_us=service/CYCLES_PER_US, last_stripes=len(delay),
                            last_ready_delay_us=median(delay) if delay else None,
                            last_c5_issue_delay_us=median(c5) if c5 else None)
    return result


def _track(e, pull=False):
    if e.lane == "AIC":
        return 0
    # Both vector lanes can reduce concurrently. Shared packing is local to the shared expert.
    if e.stage in WEIGHT_DW_STAGES or (
        e.slot != -1 and e.stage in ("PackW1", "PackW2", "PackW1Transposed")
    ):
        return WEIGHT_DW_TRACK[e.lane]
    if pull and e.lane == "AIV0" and e.stage in SWIGLU:
        return 3
    if e.lane == "AIV0":
        return 1
    if e.stage in SWIGLU:
        return 3
    if e.stage in COMBINE or e.stage in ("PutDx","DxCastStage","DxPostStage","SyncReturns","SyncRetire","WaitDx","JoinReturns"):
        return 4
    return 2


def _family(e):
    if e.stage == "Kernel":
        return "KERNEL_TIMING", "scalar_envelope"
    prefix = "AIC" if e.lane == "AIC" else "AIV"
    if e.stage in ACK:
        return "AIV_" + ACK[e.stage], "queue"
    if e.stage in SYNC:
        if e.lane == "AIC" and e.stage == "SyncReturns":
            return "AIC_END_SYNC", "native_sync"
        return f"{prefix}_{SYNC[e.stage]}", "native_sync"
    if e.slot == -1 and e.stage != "PrefetchPair":
        prefix += "_SHARED"
    if e.stage == "PutDx" and e.dx_bank >= 0:
        return "AIV_URMA_DX_QUIET", "completion"
    family = f"{prefix}_{FAMILIES[e.transport_stage or e.stage]}"
    if e.issue:
        return family + "_ISSUE", "issue"
    return family, "scalar_envelope" if e.stage in METADATA else "completion"


def _details(e):
    args = dict(stage=e.stage, lane=e.lane, path=e.path, slot=e.slot, index=e.index)
    if e.path == "waves":
        return dict(args, wave=e.index + 1, offset=e.x, joined_cycles=e.y)
    args.update(x=e.x, y=e.y)
    if e.stage == "ClearDxTiles":
        args.update(tile_rows=e.x, hidden=e.y)
    if e.stage in ("WeightStage", "WeightPost", "WeightScalePost", "WeightConfirm"):
        args.update(target_rank=e.x // 8, replica=e.x % 8, layer=1 if e.y else 2, qp=e.core)
    elif e.stage in ("DwShardReduce", "DwProbe"):
        if e.stage == "DwShardReduce":
            args.update(dw_triple=e.dw_triple)
        args.update(contributor=e.x, shard=e.y, layer=2 if e.y < (98 if e.grid == 28 else 112) else 1)
    elif e.stage == "DwStage":
        args.update(shard=e.x, target_rank=e.y)
    elif e.stage == "LocalDwDone":
        args.update(row=e.x, column=e.y & 65535, layer=1 if e.y >> 16 else 2)
    elif e.stage == "DgradDone":
        args.update(row=e.x, column=e.y & 65535, producer=("DownDgrad", "GateUpDgrad", "Recompute")[e.y >> 16])
    elif e.stage == "MatrixTeam":
        args.update(dgrad_cores=e.x, wgrad_cores=e.grid-e.x, team="Wgrad" if e.y & 1 else "Dgrad",
                    shared_wgrad="Wgrad" if e.y & 2 else "all")
    elif e.stage in ("PairCache", "PairWait", "PairGet"):
        args.update(peer=e.x, tokens=e.y)
    elif e.stage == "DispatchPlan":
        args.update(experts_per_group=e.x, active_slots=e.y)
    elif e.stage == "DwSweep":
        args.update(candidates=e.x, shards_per_contributor=e.y)
    elif e.stage == "DwOverlap":
        args.update(pending_peers=e.x, pending_wqes=e.y)
    elif e.stage == "DxCastStage":
        args.update(panel=e.x, rows=e.y, dx_prefetch=e.dx_prefetch)
    elif e.stage == "DxPostStage":
        args.update(panel=e.x, peer_mask=e.y, qp=e.core, reuse_routes=e.reuse_routes,
                    private_rows=e.private_rows, defer_dp=e.defer_dp)
    if e.stage in ("DxPrepare", "DxSubmit", "DxPrecast"):
        args.update(dx_precast=e.dx_precast)
    if e.dx_bank >= 0:
        args.update(dx_bank=e.dx_bank, qp=e.core, peer_mask=e.peer_mask, target_rank=e.peer_mask.bit_length()-1)
    if e.transport_stage:
        args.update(transport_stage=e.transport_stage, qp=e.core, peer_mask=e.peer_mask, remote_rows=e.remote_rows)
        if e.stage == "PutDx":
            args.update(dx_batch=e.dx_batch, dx_submits=e.dx_submits)
    if e.stage in ACK:
        if e.stage in ("AckHome", "AckEarly"):
            args.update(pending_mask=e.x, dual_mask=e.y, pending=e.x.bit_count(), available=e.y.bit_count(),
                        confirmed=e.y.bit_count() if e.stage == "AckHome" else 0)
        elif e.stage in ("AckSkip", "AckEarlySkip"):
            args.update(remaining_dx=e.x, remaining_dp=e.y)
        elif e.stage == "AckScans":
            args.update(passes=e.x, failed_attempts=e.y)
        else:
            args.update(home_attempts=e.x, live_credits=e.y)
        return args
    if e.stage == "SealRoutes":
        args.update(bank=e.x, epoch_low=e.y)
    if e.stage == "GetSeal":
        args.update(source_rank=e.x, bank=e.y)
    if e.stage == "SealLimit":
        args.update(source_rank=e.x, token_limit=e.y)
    if e.stage == "UsePlan":
        args.update(owner_pack=bool(e.x&1), bank=(e.x>>1)&1, pair_offset=(e.y<<32)|(e.x&~511))
    if e.stage == "Admit":
        args.update(global_error=e.x, owner_pack=bool(e.y))
    if e.stage in ("CheckReuse","ReleaseLocal"):
        args.update(epoch_low=e.y)
    if e.stage in ("PublishDw","PublishDx","WaitDw","WaitDx"):
        args.update(peer_mask=e.x, epoch_low=e.y)
    if e.stage == "UrmaDwQuiet":
        args.update(target_rank=e.x, completed_windows=e.y)
    if e.stage == "GetPair":
        args.update(cast_open=int(e.cast_open))
        if e.batch_get:
            args.update(implementation="MTE_BATCH")
    if e.lead_c3:
        args.update(lookahead=True, second_slot=e.second_c3)
    if e.rotate_pack:
        args.update(rotate_pack=True)
    if e.wide_wgrad:
        args.update(wgrad_rows=256)
    if e.row_wgrad:
        args.update(assignment="row")
    if e.paired_k:
        args.update(k_per_fetch=256)
    if e.fix_only:
        args.update(result_wait="FIX -> S")
    if e.unrolled_ring:
        args.update(l1_ring="unrolled")
    if e.deferred_dgrad:
        args.update(deferred_dgrad=True)
    if e.stage == "MakePair" and not e.issue and e.y:
        args.update(worker=e.x, workers=e.y, implementation="SIMD" if e.panel_simd else "SIMT")
        if e.y == e.grid:
            args.update(pair_bind=True)
    elif e.stage == "ReduceDp":
        args.update(m_block=e.x, implementation="SIMD" if e.y else "SIMT")
    elif e.stage in ("CastDx", "DxReady"):
        args.update(m_block=e.x, shard=e.y)
    elif e.stage in ("PackW1", "PackW2") and e.x == 1 and e.y in (1, 2):
        args.update(implementation="SIMD_MX_SPLIT", input_format="MX", row_pair_unroll=e.y)
    elif e.stage in ("PackW1", "PackW2") and e.x == BF16_WEIGHT:
        args.update(implementation="SIMD_BF16", input_format="BF16", tile_lines=64)
    elif e.stage in ("PackW1", "PackW2", "PackW1Transposed", "Combine"):
        args.update(implementation="SIMD" if e.x else "SIMT")
    elif e.stage in GEMMS or e.stage in SWIGLU:
        args.update(m_block=e.x, n_block=e.y)
        if e.stage in SWIGLU:
            args.update(stripe_owner=e.core)
        if e.stage in ACTIVATIONS:
            args.update(gate_dma=e.gate_dma)
            if e.stage == "ActivationGrad":
                args.update(grad_phase=e.grad_phase)
            args.update(implementation="SIMD" if e.panel_simd else "SIMT_saved_full" if e.saved_full else "SIMT")
            if e.stage == "ActivationGrad" and e.panel_simd:
                reduction = "GradDot" if e.grad8 else "SIMT"
                args.update(tile_lines=8 if e.grad8 else 4, dp_reduction="none" if e.slot == -1 else reduction)
        if e.stage == "GradDot":
            args.update(implementation="SIMT", lanes=32)
        if e.stage in PANEL_STAGES:
            if e.stage in ("PackZ", "PackZTokens") and e.panel_simd and e.issue:
                args.update(deferred_flush=True)
            args.update(
                implementation="SIMD" if e.panel_simd else "SIMT",
                tile_lines=128 if e.stage == "PackUTokens" and not e.wide_wgrad else 256
            )
    elif e.stage in INPUT_PACKS:
        args.update(m_block=e.x, shard=e.y)
        if e.assisted:
            args.update(assisted=True)
            if e.stage in ("PackXTokens", "PackDyTokens"):
                args.update(ub_slots=1)
        # Legacy issue records do not distinguish routed SIMD token packs.
        if not e.issue:
            args.update(implementation="SIMD" if e.panel_simd else "SIMT")
        if not e.issue or e.stage in ("PackXTokens", "PackDyTokens"):
            args.update(tile_lines=128 if e.stage == "PackXTokens" and not e.wide_wgrad else 256)
        if e.stage == "PackXTokens":
            args.update(input_format="BF16" if e.slot == -1 else "MXFP8")
    elif e.stage.startswith("OwnerTile"):
        args.update(implementation="MX_OWNER_DUAL_STORE", tile=e.x, target_slot=e.y, tile_bytes=33792)
    elif e.stage in ("AcceptW1", "AcceptW2"):
        args.update(implementation="MX_REPLICA_VIEW")
    elif e.stage.startswith(("OwnerDrain", "OwnerPublish", "UrmaW")) or e.stage in ("SendW1", "SendW2"):
        args.update(target_rank=e.x, replica=e.y)
    elif e.stage in TRANSFERS:
        args.update(m_block=e.x, rows=e.y)
        if e.dw_groups:
            args.update(
                implementation="group8" if e.dw_groups == 8 else "group4" if e.dw_groups == 4 else "all_cores",
                target_rank=e.dw_peer,
                dw_group=e.core % e.dw_groups,
                dw_worker=e.core // e.dw_groups,
                dw_workers=e.dw_workers,
                dw_continued=int(e.dw_continued),
            )
            if e.dw_primary >= 0:
                primary = e.slot - e.dw_probe if e.dw_hit else e.slot
                args.update(dw_primary=e.dw_primary, dw_primary_slot=primary, dw_probe=e.dw_probe,
                            dw_visits=e.dw_visits, dw_forced=int(e.dw_forced), dw_hit=int(e.dw_hit),
                            dw_select_cycles=e.dw_select_cycles, dw_saturated=int(e.dw_select_cycles == 4064))
        elif e.stage in ("PutDx", "PutDp"):
            args.update(assisted=e.assisted, stripe_owner=e.core, joint_dp=int(e.joint_dp),
                        result_mask=e.result_mask, stripe_rows=e.stripe_rows, dx_stream=int(e.dx_stream),
                        dx_stride=int(e.dx_stride))
            if e.dx_stream:
                kind = "SIMD_CAST2_SEND" if e.dx_stride else "SIMD_CAST_SEND"
                args["implementation"] = kind + ("_DP" if e.joint_dp else "")
    elif e.stage in ("ReduceDw1", "ReduceDw2"):
        args.update(contributor=e.x)
    return args


def _write_trace(path, events, protocol, origin, span_us):
    """DeepGEMM track order and per-lane indices. All timestamps stay rank-relative."""
    rank = events[0].rank
    groups = max(e.core for e in events) + 1
    metadata_end = {e.core: e.index for e in events if e.stage == "Metadata"}
    counts = defaultdict(int)
    with path.open("w", encoding="utf-8") as out:
        out.write('{"traceEvents":[')
        for tid in range(groups * len(TRACKS)):
            core, track = divmod(tid, len(TRACKS))
            suffix = "AIV_0_SwiGLU" if protocol in (PULL_PROTOCOL, FLAG_PROTOCOL) and track == 3 else TRACKS[track]
            label = f"group_{core:02d}_{suffix}"
            for name, args in (("thread_name", {"name": label}), ("thread_sort_index", {"sort_index": tid})):
                if tid or name != "thread_name":
                    out.write(",")
                json.dump(dict(ph="M", name=name, pid=rank, tid=tid, args=args), out, separators=(",", ":"))
        for e in events:
            family, category = _family(e)
            name = family
            args = _details(e)
            if e.stage in DYNAMIC:
                key = e.core, e.lane, family
                name = f"{family}_{counts[key]}"
                args["local_index"] = counts[key]
                counts[key] += 1
            event = dict(
                ph="X",
                name=name,
                cat=category,
                pid=rank,
                tid=e.core * len(TRACKS) + _track(e, protocol in (PULL_PROTOCOL, FLAG_PROTOCOL)),
                ts=(e.start_cycle - origin) / CYCLES_PER_US,
                args=args,
            )
            if e.stage == "Kernel" or (e.lane == "AIV0" and e.index < metadata_end.get(e.core, -1)):
                # Keep nested details inspectable without stacking another row.
                event.update(ph="i", s="t")
                args["duration_us"] = e.duration_us
            else:
                event["dur"] = e.duration_us
            out.write(",")
            out.write(json.dumps(event, separators=(",", ":")))
        out.write('],"metadata":')
        metadata = dict(
            timer_protocol=protocol,
            cycles_per_us=CYCLES_PER_US,
            raw_event_count=len(events),
            visible_event_count=len(events),
            origin_cycle=origin,
            clock_alignment=None,
            clock="rank-relative, independent across ranks",
            index="per physical lane and family",
            issue="Scalar issue interval. Completion may occur later.",
        )
        metadata["worker_span_us" if protocol == "waves" else "kernel_span_us"] = span_us
        json.dump(metadata, out, separators=(",", ":"))
        out.write("}\n")


def export_trace(raw, directory, step=1):
    """Export exact cycles, the lane timeline, and per-stage worker statistics."""
    events = decode(raw)
    rank = events[0].rank
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = directory / f"rank{rank:04d}_step{step:02d}"
    origin = min(e.start_cycle for e in events)
    durations = defaultdict(list)
    tasks = {}
    span_us = (max(e.end_cycle for e in events) - origin) / CYCLES_PER_US
    _write_trace(stem.with_suffix(".json"), events, int(raw[0, 0, 0]), origin, span_us)
    with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        fields = Event._fields.index("issue")
        details = ("epoch_low", "completed_windows", "transport_stage", "qp", "peer_mask", "remote_rows", "dx_batch", "dx_submits", "dx_bank", "dx_precast",
                   "implementation", "assisted", "target_rank", "dw_group", "dw_worker", "dw_workers", "dw_continued",
                   "cast_open", "joint_dp", "result_mask", "stripe_rows", "dx_stream", "dx_stride", "tile", "target_slot", "tile_bytes", "replica",
                   "pending_mask", "dual_mask", "pending", "available", "confirmed", "remaining_dx", "remaining_dp",
                   "passes", "failed_attempts", "home_attempts", "live_credits",
                   "dw_primary", "dw_primary_slot", "dw_probe", "dw_visits", "dw_forced", "dw_hit",
                   "dw_select_cycles", "dw_saturated")
        writer.writerow((*Event._fields[:fields], "duration_us", "family", "category", *details))
        for e in events:
            args = _details(e)
            writer.writerow((*e[:fields], e.duration_us, *_family(e), *(int(e.assisted) if k == "assisted" else args.get(k, "") for k in details)))
            durations[e.lane, e.stage].append(e.duration_us)
            # One logical pipeline GEMM spans many independently scheduled tiles.
            # Keep the individual coordinates in the raw CSV and Perfetto trace.
            merge_tiles = e.lane == "AIC" and e.slot != -2
            coords = ("", "") if merge_tiles else (e.x, e.y)
            key = (e.stage, e.slot, *coords)
            span = tasks.setdefault(key, [e.start_cycle, e.end_cycle, 0])
            span[0] = min(span[0], e.start_cycle)
            span[1] = max(span[1], e.end_cycle)
            span[2] += 1
    with stem.with_suffix(".tasks.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("stage", "slot", "x", "y", "start_cycle", "end_cycle", "records", "span_us"))
        for key, (start, end, count) in sorted(tasks.items(), key=lambda item: item[1][0]):
            writer.writerow((*key, start, end, count, (end - start) / CYCLES_PER_US))
    with stem.with_suffix(".summary.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("lane", "stage", "count", "min_us", "median_us", "mean_us", "max_us", "cv"))
        for (lane, stage), values in sorted(durations.items()):
            avg = mean(values)
            writer.writerow(
                (
                    lane,
                    stage,
                    len(values),
                    min(values),
                    median(values),
                    avg,
                    max(values),
                    pstdev(values) / avg if avg else 0,
                )
            )
    return span_us


def export_worker(snapshot, directory, step):
    """Read an older worker-<rank>.npz. Only expert waves were timed in this format."""
    import numpy as np

    snapshot, directory = Path(snapshot), Path(directory)
    match = re.fullmatch(r"worker-(\d+)\.npz", snapshot.name)
    if not match or not DISCARD_STEPS < step <= CAPTURE_STEPS:
        raise ValueError("expected worker-<rank>.npz and a step from 6 to 30")
    rank = int(match[1])
    with np.load(snapshot, allow_pickle=False) as archive:
        cycles = archive["cycles"]
    if (
        cycles.ndim != 5
        or cycles.shape[:2] != (CAPTURE_STEPS, 3)
        or cycles.shape[-1] != 8
        or not cycles.size
        or cycles.dtype != np.int64
    ):
        raise ValueError("invalid worker capture")
    data = cycles[step - 1]
    if (
        np.any(data[..., 0] <= 0)
        or np.any(data[..., 0] > data[..., 1])
        or np.any(data[..., 1] > data[..., 2])
        or np.any(data[:, :, 1:, 0] < data[:, :, :-1, 2])
        or np.any(data[..., 3:] != data[0, 0, :, 3:])
    ):
        raise ValueError("inconsistent worker timestamps or wave assignments")
    names = {key: value for key, value in NAMES.items() if key.bit_count() == 1}
    names.update({2: "PrefetchPair", 16: "PutWeightGrad"})
    roles = GEMMS, TRANSFERS, PROLOGUE | SWIGLU | COMBINE
    events = []
    for role, lane in enumerate(LANES):
        for core, waves in enumerate(data[role]):
            for i, row in enumerate(waves.tolist()):
                code = row[5 + role]
                if not code:
                    continue
                if names.get(code) not in roles[role] or row[3] < 0:
                    raise ValueError(f"invalid worker task at wave {i + 1}")
                start, active, joined, slot, offset = row[:5]
                events.append(
                    Event(rank, "waves", core, lane, i, names[code], slot - 1, offset, joined - start, start, active)
                )
    if not events:
        raise ValueError("empty worker capture")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"rank{rank:04d}_step{step:02d}_waves.json"
    origin = int(data[..., 0].min())
    _write_trace(path, events, "waves", origin, (int(data[..., 2].max()) - origin) / CYCLES_PER_US)
    return path


def rank_details(source, rank):
    """Prefer kernel_details. Standalone CANN msprof exports the same task times in op_summary."""
    source = Path(source)
    paths = [source]
    if source.is_dir():
        paths = sorted(source.rglob("kernel_details*.csv")) or sorted(source.rglob("op_summary*.csv"))
    samples = []
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                row = {key.strip(): value.strip() for key, value in row.items() if key and value}
                keys = ("Name", "Kernel Name", "Op Name", "KernelName", "OP Type", "Op Type", "Type")
                name = next(
                    (row[k] for k in keys if re.search(r"mega_?moe_?grad_?(?:timed|impl)", row.get(k, ""), re.I)), ""
                )
                if not name:
                    continue
                try:
                    start = float(
                        row.get("Task Start Time(us)") or row.get("Start Time(us)") or row.get("Start Time(μs)")
                    )
                    duration = float(row.get("Task Duration(us)") or row.get("Duration(us)") or row.get("Duration(μs)"))
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"missing or invalid start/duration in {path}") from exc
                if not math.isfinite(start) or not math.isfinite(duration) or duration <= 0:
                    raise ValueError(f"invalid kernel sample in {path}")
                samples.append((start, duration, name))
    if len(samples) != CAPTURE_STEPS or len({s[2] for s in samples}) != 1:
        raise ValueError(f"{source}: expected {CAPTURE_STEPS} launches of one target kernel, found {len(samples)}")
    if len({s[0] for s in samples}) != CAPTURE_STEPS:
        raise ValueError(f"{source}: duplicate target timestamps")
    times = [s[1] for s in sorted(samples)[DISCARD_STEPS:]]
    low, _, high = quantiles(times, n=4, method="inclusive")
    margin = 1.5 * (high - low)
    outliers = [i for i, t in enumerate(times, DISCARD_STEPS + 1) if not low - margin <= t <= high + margin]
    return dict(
        rank=rank,
        name=samples[0][2],
        files=list(map(str, paths)),
        samples_us=times,
        min_us=min(times),
        median_us=median(times),
        max_us=max(times),
        cv=pstdev(times) / mean(times),
        outlier_steps=outliers,
    )


def compare_ranks(ranks):
    if not ranks or any(
        r["rank"] != i or len(r["samples_us"]) != CAPTURE_STEPS - DISCARD_STEPS for i, r in enumerate(ranks)
    ):
        raise ValueError("incomplete or unordered rank samples")
    if len({r["name"] for r in ranks}) != 1:
        raise ValueError("different kernels across ranks")
    gaps = []
    for step, values in enumerate(zip(*(r["samples_us"] for r in ranks)), DISCARD_STEPS + 1):
        gaps.append(
            dict(
                step=step,
                gap_us=max(values) - min(values),
                slowest=values.index(max(values)),
                fastest=values.index(min(values)),
            )
        )
    outliers = [r["rank"] for r in ranks if r["outlier_steps"]]
    return dict(
        ranks=ranks,
        gaps=gaps,
        largest_gap=max(gaps, key=lambda g: g["gap_us"]),
        outlier_ranks=outliers,
        has_timing_outliers=bool(outliers),
    )


def kernel_details(paths):
    """One isolated profiler file or directory per rank, in rank order."""
    return compare_ranks([rank_details(source, i) for i, source in enumerate(paths)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, nargs="?", help="one rank's int64 .npy, single launch or 30 launches")
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument(
        "--worker-step", type=int, help="export one measured step (6-30) from a legacy worker-<rank>.npz"
    )
    parser.add_argument(
        "--kernel-details", nargs="+", type=Path, help="one CSV or capture directory per rank, in rank order"
    )
    args = parser.parse_args()
    if args.kernel_details:
        print(json.dumps(kernel_details(args.kernel_details), indent=2))
        if args.snapshot is None:
            raise SystemExit(0)
    if args.snapshot is None or args.directory is None:
        parser.error("supply a snapshot and output directory or --kernel-details")
    if args.worker_step is not None:
        print(export_worker(args.snapshot, args.directory, args.worker_step))
        raise SystemExit(0)
    import numpy as np

    batch = np.load(args.snapshot, mmap_mode="r", allow_pickle=False)
    if batch.ndim == 3:
        batch = batch[None]
    if batch.ndim != 4 or len(batch) not in (1, CAPTURE_STEPS) or batch.dtype != np.int64:
        parser.error("expected one diagnostic launch or 30 consecutive timer captures")
    for i, snapshot in enumerate(batch, 1):
        if len(batch) == CAPTURE_STEPS and i <= DISCARD_STEPS:
            decode(snapshot)  # Check completion and bounds without including these in the sample.
        else:
            export_trace(snapshot, args.directory, step=i)
