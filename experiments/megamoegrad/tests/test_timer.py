"""Offline protocol and device writer checks. Run directly with Python, NumPy and a C++17 compiler."""

import csv
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from .. import timer
else:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT.parents[1]))
    import timer


class TimerTest(unittest.TestCase):
    def test_split_mx(self):
        for stage in ("PackW1", "PackW2"):
            e = timer.Event(0, "pipeline", 0, "AIV0", 1, stage, 1, 1, 1, 100, 200, False)
            self.assertEqual(timer._details(e)["implementation"], "SIMD_MX_SPLIT")
            self.assertEqual(timer._details(e)["row_pair_unroll"], 1)
            self.assertEqual(timer._details(e._replace(y=2))["row_pair_unroll"], 2)
            self.assertEqual(timer._details(e._replace(y=0))["implementation"], "SIMD")

    def test_dispatch_plan(self):
        raw = np.zeros((96, 3, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(96)
        raw[:, 1, 2] = 1
        raw[2, 0, 1] = 1
        for width in (1, 2, 4, 8, 16):
            raw[2, 2] = 120, 170, (-2 << 32) | 0x101a8, (65535 << 32) | width
            event, = (e for e in timer.decode(raw) if e.stage == "DispatchPlan")
            self.assertEqual(timer._details(event)["experts_per_group"], width)
        raw[2, 2, 3] -= 1
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_pair_cache(self):
        raw = np.zeros((96, 3, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(96)
        raw[:, 1, 2] = 1
        raw[2, 0, 1] = 1
        raw[2, 2] = 120, 170, (-2 << 32) | 0x101a6, (4096 << 32) | 1
        event, = (e for e in timer.decode(raw) if e.stage == "PairCache")
        self.assertEqual(timer._details(event)["tokens"], 4096)
        raw[2, 2, 2] += 3
        self.assertTrue(any(e.stage == "PairGet" for e in timer.decode(raw)))
        raw[74, 0, 1] = 1
        raw[74, 2] = raw[2, 2]
        with self.assertRaises(ValueError):
            timer.decode(raw)
        raw[74, 0, 1] = 0
        raw[2, 2, 2] -= 3
        raw[2, 2, 2] += 1
        self.assertTrue(any(e.stage == "PairWait" for e in timer.decode(raw)))
        raw[2, 2, 2] -= 1
        raw[2, 2, 3] -= 1
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_dw_sweep(self):
        for workers, shards in ((28, 11), (32, 7)):
            self.check_sweep(workers, shards)

    def check_sweep(self, workers, shards):
        raw = np.zeros((workers*3, 3, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(workers*3)
        raw[:, 1, 2] = 1
        raw[1, 0, 1] = 1
        raw[1, 2] = 120, 170, (-2 << 32) | 0x101a5, (shards << 32) | shards*8
        event, = (e for e in timer.decode(raw) if e.stage == "DwSweep")
        self.assertEqual(timer._details(event)["candidates"], shards*8)
        raw[1, 2, 3] += 1
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_dx_cast_and_post_phases(self):
        raw = np.zeros((84, 4, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(84)
        raw[:, 1, 2] = 1
        raw[2, 0, 1] = 2
        raw[2, 2] = 120, 170, (9 << 32) | 0x101a3, (256 << 32) | 2
        raw[2, 3] = 170, 180, (9 << 32) | 0x101a4, (4 << 32) | 2
        cast,post = (x for x in timer.decode(raw) if x.stage in ("DxCastStage","DxPostStage"))
        self.assertEqual((timer._details(cast)["rows"], timer._details(post)["peer_mask"]), (256,4))
        self.assertFalse(post.reuse_routes)
        self.assertFalse(cast.dx_prefetch)
        raw[2, 2, 3] |= 512 << 32
        ahead, = (e for e in timer.decode(raw) if e.stage == "DxCastStage")
        self.assertTrue(timer._details(ahead)["dx_prefetch"])
        self.assertEqual(ahead.y, 256)
        raw[2, 2, 3] = (513 << 32) | 2
        with self.assertRaises(ValueError):
            timer.decode(raw)
        raw[2, 2, 3] = (256 << 32) | 2
        raw[2, 3, 3] |= 256 << 32
        cached, = (e for e in timer.decode(raw) if e.stage == "DxPostStage")
        self.assertTrue(timer._details(cached)["reuse_routes"])
        self.assertEqual(cached.y, 4)
        self.assertFalse(cached.private_rows)
        raw[2, 3, 3] |= 512 << 32
        owner, = (e for e in timer.decode(raw) if e.stage == "DxPostStage")
        self.assertTrue(timer._details(owner)["private_rows"])
        self.assertTrue(owner.reuse_routes)
        self.assertEqual(owner.y, 4)
        self.assertFalse(owner.defer_dp)
        raw[2, 3, 3] |= 1024 << 32
        deferred, = (e for e in timer.decode(raw) if e.stage == "DxPostStage")
        self.assertTrue(timer._details(deferred)["defer_dp"])
        self.assertEqual(deferred.y, 4)
        raw[2, 3, 3] |= 1 << 32
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_dw_overlap(self):
        for workers in (28, 32):
            with self.subTest(workers=workers):
                self.check_dw_overlap(workers)

    def check_dw_overlap(self, workers):
        raw = np.zeros((3 * workers, 3, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(3 * workers)
        raw[:, 1, 2] = 1
        raw[2, 0, 1] = 1
        raw[2, 2] = 120, 170, (-2 << 32) | 0x101a2, (3 << 32) | 6
        e, = (x for x in timer.decode(raw) if x.stage == "DwOverlap")
        self.assertEqual(timer._details(e)["pending_wqes"], 3)
        raw[2, 2, 3] |= 1
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_deferred_dgrad(self):
        raw = np.zeros((96, 3, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(96)
        raw[:, 1, 2] = 1
        raw[0, 0, 1] = 1
        for tag in (0x40000, 0x100000):
            raw[0, 2] = 120, 170, (8 << 32) | timer.ISSUE | tag, timer.DEFERRED_DGRAD | timer.UNROLLED_RING | 7
            event, = (e for e in timer.decode(raw) if e.deferred_dgrad)
            self.assertTrue(event.unrolled_ring)
            self.assertEqual(event.x, 7)
            self.assertTrue(timer._details(event)["deferred_dgrad"])
        raw[0, 2] = 171, 180, (8 << 32) | 0x101a0, (65536 << 32) | timer.DEFERRED_DGRAD | 7
        done, = (e for e in timer.decode(raw) if e.stage == "DgradDone")
        self.assertEqual((done.x, done.y, done.deferred_dgrad), (7, 65536, True))
        raw[0, 2, 2] = (8 << 32) | timer.ISSUE | 0x400000
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_wide_wgrad(self):
        raw = np.zeros((84, 3, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(84)
        raw[:, 1, 2] = 1
        raw[0, 0, 1] = 1
        raw[0, 2] = 120, 170, (8 << 32) | timer.ISSUE | 0x400000, timer.WIDE_WGRAD | 26
        event, = (e for e in timer.decode(raw) if e.stage == "GateUpWgrad")
        self.assertEqual((event.x, timer._details(event)["wgrad_rows"]), (26, 256))
        raw[0, 2, 2] = (-1 << 32) | timer.ISSUE | 0x400000
        event, = (e for e in timer.decode(raw) if e.stage == "GateUpWgrad")
        self.assertTrue(event.wide_wgrad and event.slot == -1)
        raw[0, 2, 2] = (8 << 32) | timer.ISSUE | 0x400000
        raw[0, 2, 3] |= timer.ROW_WGRAD | timer.PAIRED_K | timer.FIX_ONLY | timer.UNROLLED_RING
        event, = (e for e in timer.decode(raw) if e.stage == "GateUpWgrad")
        self.assertEqual((event.x, timer._details(event)["assignment"]), (26, "row"))
        self.assertEqual(timer._details(event)["k_per_fetch"], 256)
        self.assertEqual(timer._details(event)["result_wait"], "FIX -> S")
        self.assertEqual(timer._details(event)["l1_ring"], "unrolled")
        raw[0, 2, 3] |= 1
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_wide_32(self):
        raw = np.zeros((96, 3, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(96)
        raw[:, 1, 2] = 1
        names = {v: k for k, v in timer.NAMES.items()}
        for lane, name in enumerate(("GateUpWgrad", "PackUTokens", "PackXTokens"), 93):
            raw[lane, 0, 1] = 1
            tag = (8 << 32) | names[name] | (timer.ISSUE if lane == 93 else 0)
            raw[lane, 2] = 120, 170, tag, timer.WIDE_WGRAD | (26 if lane == 93 else timer.PANEL_SIMD)
        events = [e for e in timer.decode(raw) if e.wide_wgrad]
        self.assertEqual(len(events), 3)
        for e in events:
            self.assertEqual(timer._details(e)["wgrad_rows"], 256)
            if e.panel_simd:
                self.assertEqual(timer._details(e)["tile_lines"], 256)

    def test_matrix_teams(self):
        raw = np.zeros((84, 4, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(84)
        raw[:, 1, 2] = 1
        lane = raw[42]
        lane[0, 1] = 2
        lane[2] = 120, 124, (-2 << 32) | 0x101a1, (1 << 32) | 14
        lane[3] = 124, 170, (8 << 32) | timer.ISSUE | 0x200000, 4
        event, = (e for e in timer.decode(raw) if e.stage == "MatrixTeam")
        self.assertEqual(timer._details(event)["team"], "Wgrad")
        lane[2, 3] |= 2 << 32
        lane[3, 2] = (-1 << 32) | timer.ISSUE | 0x200000
        event, = (e for e in timer.decode(raw) if e.stage == "MatrixTeam")
        self.assertEqual(timer._details(event)["shared_wgrad"], "Wgrad")
        lane[2, 3] = (2 << 32) | 15
        with self.assertRaises(ValueError):
            timer.decode(raw)
        lane[2, 3] = (1 << 32) | 14
        lane[3, 2] = (8 << 32) | timer.ISSUE | 0x40000
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_dgrad_done(self):
        raw = np.zeros((84, 3, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(84)
        raw[:, 1, 2] = 1
        raw[0, 0, 1] = 1
        raw[0, 2] = 120, 170, (8 << 32) | 0x101a0, (65540 << 32) | 3
        e, = (x for x in timer.decode(raw) if x.stage == "DgradDone")
        self.assertEqual(timer._details(e)["producer"], "GateUpDgrad")
        self.assertEqual(timer._details(e)["column"], 4)
        raw[0, 2, 3] |= 2 << 48
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_input_rotation(self):
        raw = np.zeros((84, 3, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(84)
        raw[:, 1, 2] = 1
        lane = raw[3 * 8 + 2]
        lane[0, 1] = 1
        tag = next(k for k,v in timer.NAMES.items() if v == "PackDyTokens")
        lane[2] = 120, 170, (8 << 32) | tag, timer.PANEL_SIMD | timer.ROTATE_PACK
        e, = (x for x in timer.decode(raw) if x.stage == "PackDyTokens")
        self.assertEqual((e.x, e.y, e.slot, e.rotate_pack), (0, 0, 8, True))
        lane[2, 3] += 1
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_c3_lookahead(self):
        raw = np.zeros((84, 3, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(84)
        raw[:, 1, 2] = 1
        raw[0, 0, 1] = 1
        raw[0, 2] = 120, 170, (8 << 32) | timer.ISSUE | 0x40000, timer.LEAD_C3 | 4
        e, = (x for x in timer.decode(raw) if x.stage == "DownDgrad")
        self.assertEqual((e.x, e.y, e.slot, timer._details(e)["lookahead"]), (4, 0, 8, True))
        raw[0, 2, 3] |= timer.SECOND_C3
        e, = (x for x in timer.decode(raw) if x.stage == "DownDgrad")
        self.assertTrue(timer._details(e)["second_slot"])
        self.assertEqual(e.x, 4)
        raw[0, 2, 3] ^= timer.LEAD_C3
        with self.assertRaises(ValueError):
            timer.decode(raw)
        raw[0, 2, 3] ^= timer.LEAD_C3
        raw[0, 2, 2] ^= timer.ISSUE
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_replica_dx_bank_rows(self):
        for core, rows in ((0, 10), (3, 10), (4, 9), (27, 9)):
            raw = np.zeros((84, 5, 4), dtype=np.int64)
            raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
            raw[:, 1, 1] = range(84)
            raw[:, 1, 2] = 1
            lane = raw[3 * core + 2]
            lane[0, 1] = 3
            lane[2] = 120, 130, (8 << 32) | 0x10178, (257 << 32) | 3
            lane[3] = 130, 140, (8 << 32) | 0x10179, (257 << 32) | 3
            info = 256 | (1 << 9) | (7 << 13) | (rows << 16) | (2 << 24)
            coord = 3 | timer.DX_STREAM | timer.DX_STRIDE | timer.JOINT_DP
            lane[4] = 140, 145, (8 << 32) | 0x10172, (info << 32) | coord
            events = [e for e in timer.decode(raw) if e.dx_bank >= 0]
            self.assertEqual([e.stage for e in events], ["DxPrepare", "DxSubmit", "PutDx"])
            self.assertTrue(all((e.core, e.peer_mask, e.dx_bank) == (core, 2, 1) for e in events))
            lane[4, 3] -= 1 << 48
            with self.assertRaises(ValueError):
                timer.decode(raw)

    def test_28_groups_and_batched_dispatch(self):
        raw = np.zeros((84, 4, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(84)
        raw[:, 1, 2] = 1
        raw[2, 0, 1] = 1
        raw[2, 2] = 120, 160, (8 << 32) | 1, (256 << 32) | timer.BATCH_GET | 7
        raw[40, 0, 1] = 1
        raw[40, 2] = 170, 185, 0x1019B, 293 << 32
        ev = timer.decode(raw)
        get, = (v for v in ev if v.stage == "GetPair")
        self.assertEqual((get.x, get.y, get.batch_get, get.grid), (7, 256, True, 28))
        raw[40, 2, 3] = 294 << 32
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_direct_weight_scale_post(self):
        raw = np.zeros((96, 3, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(96)
        raw[:, 1, 2] = 1
        raw[73, 0, 1] = 1
        raw[73, 2] = 120, 160, (5 << 32) | 0x1019F, (1 << 32) | 9
        e, = (v for v in timer.decode(raw) if v.stage == "WeightScalePost")
        self.assertEqual((e.lane, e.core, timer._track(e, True)), ("AIV0", 24, 5))
        self.assertEqual(timer._details(e)["target_rank"], 1)
        raw[73, 2, 3] = 7
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_pull_deferred_dw_completion(self):
        raw = np.zeros((96, 4, 4), dtype=np.int64)
        raw[:, 0] = timer.PULL_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(96)
        raw[:, 1, 2] = 1
        raw[2, 0, 1] = 1
        for count in range(1, 6):
            raw[2, 2] = 120, 160, (-2 << 32) | 0x10177, (count << 32) | 1
            if count == 5:
                with self.assertRaises(ValueError):
                    timer.decode(raw)
            else:
                event, = (e for e in timer.decode(raw) if e.stage == "UrmaDwQuiet")
                self.assertEqual((event.lane, event.x, event.y), ("AIV1", 1, count))

    def test_clear_dx_tiles(self):
        raw = np.zeros((96, 3, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(96)
        raw[:, 1, 2] = 1
        raw[1:3, 0, 1] = 1
        raw[1:3, 2] = 120, 140, (-2 << 32) | timer.ISSUE | 0x1000F, (3584 << 32) | 16
        tiles = [e for e in timer.decode(raw) if e.stage == "ClearDxTiles"]
        self.assertEqual([timer._details(e)["tile_rows"] for e in tiles], [16, 16])
        raw[1, 2, 3] -= 1
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_flag_protocol(self):
        raw = np.zeros((96, 6, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(96)
        raw[:, 1, 2] = 1
        raw[1, 0, 1] = 3
        raw[1, 2] = 120, 125, (-2 << 32) | 0x10192, (32 << 32) | 4
        raw[1, 3] = 130, 135, 0x10196, 9
        raw[1, 4] = 140, 150, 0x1019B, 192 << 32
        raw[2, 0, 1] = 2
        raw[2, 2] = 170, 180, (8 << 32) | 0x10199, (1 << 32) | 112
        raw[2, 3] = 190, 200, (-2 << 32) | 0x1019E, 1 << 32
        events = timer.decode(raw)
        stages = [e for e in events if e.stage in timer.WEIGHT_DW_STAGES]
        self.assertEqual([timer._track(e, True) for e in stages], [5, 5, 6, 6])
        self.assertEqual(timer._details(stages[1])["layer"], 1)
        self.assertFalse(stages[1].dw_triple)
        raw[1, 4, 3] = (512 + 192) << 32
        triple, = (e for e in timer.decode(raw) if e.stage == "DwShardReduce")
        self.assertEqual(timer._details(triple)["shard"], 192)
        self.assertTrue(timer._details(triple)["dw_triple"])
        raw[1, 4, 3] = (512 + 193) << 32
        with self.assertRaises(ValueError):
            timer.decode(raw)
        raw[1, 4, 3] = 192 << 32
        raw[2, 3, 3] = 0
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_pull_protocol(self):
        raw = np.zeros((96, 6, 4), dtype=np.int64)
        raw[:,0] = timer.PULL_PROTOCOL,0,100,900
        raw[:,1,1] = range(96)
        raw[:,1,2] = 1
        raw[94,0,1] = 3
        raw[94,2] = 120,125,(-2 << 32) | 0x10192,(31 << 32) | 4
        raw[94,3] = 130,135,(10 << 32) | 0x10190,(2 << 32) | 3
        raw[94,4] = 140,150,(10 << 32) | 0x10191,(2 << 32) | 3
        raw[95,0,1] = 1
        raw[95,2] = 170,180,(-2 << 32) | 0x10193,(1 << 32) | 4096
        events = timer.decode(raw)
        self.assertEqual([(e.stage, timer._track(e, True)) for e in events if e.stage.startswith("PullW")],
                         [("PullW2", 5), ("PullW1", 5)])
        raw[94,3,3] = 0
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_dx_stride_stats(self):
        def rec(stage, lane, y, start):
            return timer.Event(0, "pipeline", 0, lane, 0, stage, 0, 0, y, start, start+5, issue=lane=="AIC")
        events = [rec("GateUpDgrad", "AIC", c, 100+10*c) for c in range(2)]
        events += [rec("DxReady", "AIV1", j, 120+j*10) for j in range(4)]
        events += [rec("ReduceDp", "AIV1", 1, 160),
                   rec("PutDx", "AIV1", 256, 180)._replace(dx_stride=True, dx_stream=True, joint_dp=True, stripe_rows=9),
                   rec("SyncReturns", "AIV0", 0, 210), rec("SyncReturns", "AIV1", 0, 210)]
        data = timer.dx_stride_stats(events,512)
        self.assertEqual((data["AIV1"]["reads"], data["AIV1"]["pairs"], data["AIV0"]["rows"]), (5,4,0))
        self.assertEqual(data["AIV1"]["last_ready_delay_us"], 0.015)
        for bad in (events[1:], events+events[:1], events[:1]+events[2:],
                    [e._replace(end_cycle=190) if e.stage=="ReduceDp" else e for e in events]):
            with self.assertRaises(ValueError):
                timer.dx_stride_stats(bad,512)

    def test_home_ack(self):
        raw = np.zeros((24, 10, 4), dtype=np.int64)
        raw[:,0] = timer.PROTOCOL,0,100,900
        raw[:,1,1] = range(24)
        raw[:,1,2] = 1
        ids = {stage:code for code,stage in timer.NAMES.items()}
        route = timer.DW_ROUTE | 128
        for core in range(8):
            lane = 3*core+1
            raw[lane,0,1] = 7
            stamps = (("PutDw1",1,0,route),("AckEarly",0,3,1),("AckHome",0,3,1),
                      ("PutDx",0,1 | timer.JOINT_DP,256),("AckScans",0,1,0),
                      ("AckDrain",0,1,0),("SyncReturns",0,0,0))
            for i,(op,s,x,y) in enumerate(stamps):
                raw[lane,i+2] = 220+60*i,255+60*i,ids[op] | (s<<32),(y<<32)|x
            raw[lane+1,0,1] = 1
            raw[lane+1,2] = 120,210,ids["PutDx"],(256<<32)|timer.DX_ASSIST|timer.JOINT_DP|timer.DX_STREAM|timer.DX_STRIDE

        def audit(data):
            return timer.check_home_ack(timer.decode(data),rows=[512]*2,workers=8)

        info = audit(raw)
        paired = [e for e in timer.decode(raw) if e.assisted]
        self.assertEqual(len(paired),8)
        self.assertTrue(all(e.dx_stride and e.joint_dp and e.x == 0 for e in paired))
        self.assertEqual(len(info),8)
        for s in info:
            self.assertTrue(s["early"])
            self.assertEqual((s["first_pending"],s["first_available"],s["confirmed"],s["fallback"]),(2,1,1,1))
            self.assertEqual((s["passes"],s["attempts"],s["misses"],s["drain_us"]),(1,1,0,.035))
        for lane,i,col,value in ((1,4,3,(2<<32)|1),(1,4,3,(2<<32)|3),(1,4,2,ids["AckEarly"]),
                                 (2,2,3,(256<<32)|timer.DX_ASSIST),(2,2,1,490),(1,6,3,2<<32),
                                 (1,7,3,2<<32),(1,4,2,ids["AckHome"]|timer.ISSUE)):
            bad = raw.copy()
            bad[lane,i,col] = value
            with self.assertRaises(ValueError):
                audit(bad)
        with tempfile.TemporaryDirectory() as tmp:
            timer.export_trace(raw,tmp)
            with (Path(tmp)/"rank0000_step01.csv").open() as stream:
                output = list(csv.DictReader(stream))
                rows = [r for r in output if r["stage"] in timer.ACK]
            self.assertEqual([r["dx_stride"] for r in output if r["stage"]=="PutDx" and r["assisted"]=="1"], ["1"]*8)
            self.assertEqual([r["confirmed"] for r in rows[:2]],["0","1"])
            self.assertTrue(all(r["category"]=="queue" for r in rows))

    def test_interleaved_home(self):
        for stage, slot in (("PutDx", 8), ("GetPair", 0), ("PutDw1", 8)):
            e = timer.Event(0, "pipeline", 31, "AIV0", 1, stage, slot, 3, 128, 100, 150, False)
            self.assertEqual(timer._family(e)[1], "completion")
            self.assertEqual((timer._details(e)["m_block"], timer._details(e)["rows"]), (3, 128))

    def test_pair_bind_worker(self):
        raw = np.zeros((96, 3, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 500
        raw[:, 1, 1] = range(96)
        raw[:, 1, 2] = 1
        raw[4, 0, 1] = 1
        raw[4, 2] = 110, 170, 0x10007 - (2 << 32), (32 << 32) | timer.PANEL_SIMD | 1
        event, = (e for e in timer.decode(raw) if e.stage == "MakePair")
        self.assertTrue(timer._details(event)["pair_bind"])
        raw[4, 2, 3] += 1
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_make_pair_workers(self):
        raw = np.zeros((3 * 32, 4, 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 500
        raw[:, 1, 1] = range(len(raw))
        raw[:, 1, 2] = 1
        for worker in range(64):
            lane = 3 * (worker // 2) + 1 + worker % 2
            raw[lane, 0, 1] = 2
            for i, flag in enumerate((0, timer.PANEL_SIMD)):
                raw[lane, 2 + i] = 110 + i * 100, 170 + i * 100, 0x10007 - (2 << 32), (64 << 32) | flag | worker
        tasks = [e for e in timer.decode(raw) if e.stage == "MakePair"]
        self.assertEqual(len(tasks), 128)
        for index, e in enumerate(tasks):
            worker, path = divmod(index, 2)
            self.assertEqual((e.core, e.lane, e.slot), (worker // 2, f"AIV{worker % 2}", -2))
            self.assertEqual((e.x, e.y, e.panel_simd), (worker, 64, bool(path)))
            self.assertEqual(timer._details(e)["implementation"], ("SIMT", "SIMD")[path])
            self.assertEqual(timer._family(e)[1], "completion")
            self.assertEqual((timer._details(e)["worker"], timer._details(e)["workers"]), (worker, 64))
            self.assertNotIn("worker", timer._details(e._replace(issue=True, x=0, y=0)))
        with tempfile.TemporaryDirectory() as tmp:
            timer.export_trace(raw, tmp)
            with (Path(tmp) / "rank0000_step01.csv").open() as stream:
                rows = [r for r in csv.DictReader(stream) if r["stage"] == "MakePair"]
            self.assertEqual(
                [(int(r["x"]), int(r["y"]), r["implementation"]) for r in rows],
                [(w, 64, path) for w in range(64) for path in ("SIMT", "SIMD")],
            )

    def test_interleaved_weight_destinations(self):
        for core in range(32):
            for stage in ("SendW1", "SendW2"):
                for i in range(8):
                    j = i ^ (core & 1)
                    event = timer.Event(0, "pipeline", core, "AIV0", i, stage, j, 3, j, 1, 2, False)
                    details = timer._details(event)
                    self.assertEqual((details["target_rank"], details["replica"]), (3, j))
                    self.assertEqual(timer._family(event)[1], "completion")

    def test_dp_path(self):
        raw = np.zeros((3, 4, 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(3)
        raw[:, 1, 2] = 1
        raw[2, 0, 1] = 2
        for y in range(2):
            raw[2, 2+y] = 120+y*100, 190+y*100, 0x1000D, (y << 32) | 3
        dp = [e for e in timer.decode(raw) if e.stage == "ReduceDp"]
        self.assertEqual([timer._details(e)["implementation"] for e in dp], ["SIMT", "SIMD"])
        self.assertTrue(all(timer._family(e)[1] == "completion" for e in dp))

    def test_panel_paths(self):
        raw = np.zeros((3, 8, 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(3)
        raw[:, 1, 2] = 1
        raw[2, 0, 1] = 6
        ids = {stage: code for code, stage in timer.NAMES.items()}
        for i, stage in enumerate(("PackUTokens", "PackZTokens", "PackZ")):
            tag = ids[stage] | (4 << 32)
            t = 100 + 200 * i
            raw[2, 2 + 2 * i] = t, t + 80, tag, (7 << 32) | (1 << 31) | 2
            raw[2, 3 + 2 * i] = t + 80, t + 140, tag | (timer.ISSUE if i else 0), (5 << 32) | 3
        events = [e for e in timer.decode(raw) if e.stage != "Kernel"]
        for i, event in enumerate(events):
            details = timer._details(event)
            self.assertEqual(details["implementation"], "SIMD" if i % 2 == 0 else "SIMT")
            self.assertEqual(details["tile_lines"], 128 if i < 2 else 256)
            self.assertEqual((event.x, event.y), (2, 7) if i % 2 == 0 else (3, 5))
            self.assertEqual(timer._track(event), 3)
            self.assertEqual(timer._family(event)[1], "issue" if i in (3, 5) else "completion")
        with tempfile.TemporaryDirectory() as tmp:
            timer.export_trace(raw, tmp)
            with (Path(tmp) / "rank0000_step01.csv").open() as stream:
                packs = [r for r in csv.DictReader(stream) if r["stage"] != "Kernel"]
                self.assertEqual([r["implementation"] for r in packs], ["SIMD", "SIMT"] * 3)
                self.assertEqual([r["x"] for r in packs], ["2", "3"] * 3)
        # Earlier PackZ events can be completed SIMT tasks without the SIMD bit.
        raw[2, 7, 2] &= ~timer.ISSUE
        legacy = timer.decode(raw)[-1]
        self.assertEqual(timer._details(legacy)["implementation"], "SIMT")
        self.assertEqual(timer._family(legacy), ("AIV_SWIGLU_PACK_Z", "completion"))

    def test_deferred_z_flush(self):
        for stage in ("PackZ", "PackZTokens"):
            panel = timer.Event(0, "pipeline", 0, "AIV0", 1, stage, 1, 2, 3, 100, 200, True, True)
            self.assertTrue(timer._details(panel)["deferred_flush"])
            self.assertEqual(timer._family(panel)[1], "issue")
            self.assertNotIn("deferred_flush", timer._details(panel._replace(issue=False)))
            self.assertNotIn("deferred_flush", timer._details(panel._replace(panel_simd=False)))

    def test_input_pack_completions(self):
        raw = np.zeros((3, 6, 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(3)
        raw[:, 1, 2] = 1
        raw[1:, 0, 1] = 4
        for i, code in enumerate((0x40, 0x200, 0x80, 0x100)):
            coords = (7 << 32) | 3
            # Full routed block and a partial shared block with recompute.
            flags = 0 if code == 0x200 else timer.PANEL_SIMD
            raw[1, i + 2] = 100 + 90 * i, 180 + 90 * i, (5 << 32) | code, coords | flags
            raw[2, i + 2] = 110 + 90 * i, 170 + 90 * i, code - (1 << 32), coords | (timer.PANEL_SIMD if code == 0x80 else 0)
        packs = [e for e in timer.decode(raw) if e.stage != "Kernel"]
        self.assertEqual([e.stage for e in packs], ["PackDy", "PackX", "PackDyTokens", "PackXTokens"] * 2)
        for e in packs:
            self.assertEqual(timer._family(e)[1], "completion")
            self.assertEqual(timer._track(e), 1 if e.slot == 5 else 2)
            details = timer._details(e)
            self.assertEqual((details["m_block"], details["shard"]), (3, 7))
            self.assertEqual(details["tile_lines"], 128 if e.stage == "PackXTokens" else 256)
        with tempfile.TemporaryDirectory() as tmp:
            timer.export_trace(raw, tmp)
            with (Path(tmp) / "rank0000_step01.csv").open() as stream:
                rows = [r for r in csv.DictReader(stream) if r["stage"] != "Kernel"]
            self.assertEqual([r["implementation"] for r in rows], ["SIMD", "SIMT", "SIMD", "SIMD"] + ["SIMT", "SIMT", "SIMD", "SIMT"])
            self.assertTrue(all((r["x"], r["y"], r["category"]) == ("3", "7", "completion") for r in rows))

    def test_peer_rotation_windows(self):
        for core in range(4):
            with self.subTest(core=core):
                self._check_rotation(core)

    def test_dw_group(self):
        for groups in (1, 4):
            cores = 32
            raw = np.zeros((3 * cores, 46, 4), dtype=np.int64)
            raw[:, 0] = timer.PROTOCOL, 0, 100, 900
            raw[:, 1, 1] = range(3 * cores)
            raw[:, 1, 2] = 1
            slot, peer = 9, 6
            ids = {stage: code for code, stage in timer.NAMES.items()}
            route = timer.DW_ROUTE | (timer.DW_GROUP if groups == 4 else 0) | (peer << 8) | 128
            for core in range(cores):
                lane = core * 3 + 1
                i = 0
                for stage, count in (("PutDw1", 28), ("PutDw2", 14)):
                    for x in range(count):
                        if core % groups == (peer + 2 * slot + x) % groups:
                            raw[lane, i + 2] = 100 + 10 * i, 105 + 10 * i, (slot << 32) | ids[stage], (route << 32) | x
                            i += 1
                raw[lane, 0, 1] = i
            events = [e for e in timer.decode(raw) if e.stage != "Kernel"]
            self.assertEqual(len(events), 42 * cores // groups)
            timer.check_dw_returns(events, 3584, 1792, {slot: peer}, expected_groups=groups)
            with self.assertRaisesRegex(ValueError, "dW groups"):
                timer.check_dw_returns(events, 3584, 1792, {slot: peer}, expected_groups=5 - groups)
            for bad in (events[:-1], events + events[:1]):
                with self.assertRaises(ValueError):
                    timer.check_dw_returns(bad, 3584, 1792, {slot: peer})
            with self.assertRaises(ValueError):
                timer.check_dw_returns(events, 3584, 1792, {slot: peer - 1})
            with tempfile.TemporaryDirectory() as tmp:
                timer.export_trace(raw, tmp)
                with (Path(tmp) / "rank0000_step01.csv").open() as stream:
                    rows = [r for r in csv.DictReader(stream) if r["stage"] != "Kernel"]
                for r in rows:
                    core = int(r["core"])
                    self.assertEqual((r["y"], r["category"], r["target_rank"]), ("128", "completion", "6"))
                    self.assertEqual(r["implementation"], "group4" if groups == 4 else "all_cores")
                    self.assertEqual(int(r["dw_group"]), core % groups)
                    self.assertEqual(int(r["dw_worker"]), core // groups)
                    self.assertEqual(int(r["dw_workers"]), cores // groups)
            # The group bit in dW.y and assist bit in dX.x share bit 30.
            # Mixed traces must retain both ownership schemes independently.
            for core in range(cores):
                lane = 3 * core + 1 + core % 2
                i = raw[lane, 0, 1]
                x = 3 | (timer.DX_ASSIST if core % 2 else 0)
                raw[lane, 2 + i] = 600, 700, (slot << 32) | ids["PutDx"], (256 << 32) | x
                raw[lane, 3 + i] = 720, 810, (1 << 32) | ids["PutDx"], (256 << 32) | x
                raw[lane, 0, 1] += 2
            mixed = timer.decode(raw)
            timer.check_dw_returns(mixed, 3584, 1792, {slot: peer}, expected_groups=groups)
            self.assertEqual([e for e in mixed if e.stage in timer.DW_PUTS], events)
            dx = [e for e in mixed if e.stage == "PutDx"]
            self.assertEqual([(e.core,e.slot) for e in dx], [(c,s) for c in range(cores) for s in (slot,1)])
            for e in dx:
                self.assertEqual((e.x, e.y, e.assisted), (3, 256, bool(e.core % 2)))
                self.assertNotIn("dw_group", timer._details(e))
            if groups == 4:
                raw[1, 2, 3] ^= 1
                with self.assertRaisesRegex(ValueError, "dW ownership"):
                    timer.decode(raw)

    def test_dw_queue(self):
        peers = {8: 7, 9: 6, 10: 6, 11: 4}
        raw = np.zeros((96, 7, 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(96)
        raw[:, 1, 2] = 1
        raw[1, 0, 1] = 5
        code = next(k for k, v in timer.NAMES.items() if v == "PutDw1")
        # Two hits, forced primary, miss at the next head, final primary.
        jobs = [(9, 0, 7, 1, 1), (10, 2, 7, 2, 1), (8, 1, 7, 0, 0), (8, 5, 7, 3, 1), (11, 2, 4, 0, 0)]
        for i, (slot, row, primary, delta, visits) in enumerate(jobs):
            y = timer.DW_ROUTE | timer.DW_GROUP | timer.DW_QUEUE | (peers[slot] << 8) | 128
            y |= (primary << 14) | (delta << 20) | (visits << 23)
            if i:
                y |= timer.DW_CONTINUE
            if i == 2:
                y |= timer.DW_FORCED
            x = row | ((127 if i == 3 else 1) << 25)
            raw[1, 2+i] = 150+100*i, 180+100*i, (slot << 32) | code, (y << 32) | x
        events = [e for e in timer.decode(raw) if e.stage in timer.DW_PUTS]
        issued = {(e.stage, e.slot, e.x): 110 for e in events}
        stats = timer.check_dw_queue(events, peers, 120, True, issued)
        self.assertEqual(stats, dict(active=5, hits=2, dw1_hits=2, forced=1, visits=3, probes=3,
                                     saturated=1, select_lower_us=4.192))
        self.assertEqual([e.x for e in events], [0, 2, 1, 5, 2])
        with tempfile.TemporaryDirectory() as tmp:
            timer.export_trace(raw, tmp)
            with (Path(tmp) / "rank0000_step01.csv").open() as stream:
                rows = [r for r in csv.DictReader(stream) if r["stage"] == "PutDw1"]
            self.assertEqual([r["dw_hit"] for r in rows], ["1", "1", "0", "0", "0"])
            self.assertEqual([r["dw_primary_slot"] for r in rows], ["8", "8", "8", "8", "11"])
            self.assertEqual(rows[3]["dw_saturated"], "1")
        for i, fields in [(0, dict(dw_primary=5)), (1, dict(dw_visits=2)), (2, dict(dw_forced=False)),
                          (3, dict(dw_probe=2)), (4, dict(dw_primary=-1))]:
            bad = events.copy()
            bad[i] = bad[i]._replace(**fields)
            with self.assertRaises(ValueError):
                timer.check_dw_queue(bad, peers, 120, True, issued)
        for idx, flag in [(2, timer.DW_GROUP), (2, timer.DW_FORCED), (3, 1 << 23), (4, 1 << 20)]:
            bad = raw.copy()
            bad[1, idx, 3] ^= flag << 32
            with self.assertRaisesRegex(ValueError, "queue"):
                timer.decode(bad)
        for opened, enabled in [(160, True), (120, False)]:
            with self.assertRaises(ValueError):
                timer.check_dw_queue(events, peers, opened, enabled, issued)
        with self.assertRaises(ValueError):
            timer.check_dw_queue(events, peers, 120, True, dict.fromkeys(issued, 160))

    def test_dw_continuation(self):
        raw = np.zeros((96, 6, 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(len(raw))
        raw[:, 1, 2] = 1
        raw[1, 0, 1] = 4
        ids = {stage: code for code, stage in timer.NAMES.items()}
        # Core 0 switches peer, slot and stage before a deliberate restart.
        for i, (stage, slot, peer, row) in enumerate((
            ("PutDw2", 8, 7, 1), ("PutDw1", 9, 6, 0), ("PutDw1", 8, 7, 5), ("PutDw1", 8, 7, 9),
        )):
            route = timer.DW_ROUTE | timer.DW_GROUP | (peer << 8) | 128
            if i in (1, 2):
                route |= timer.DW_CONTINUE
            raw[1, i+2] = 120+i*100, 200+i*100, ids[stage] | (slot << 32), (route << 32) | row
        events = [e for e in timer.decode(raw) if e.stage in timer.DW_PUTS]
        self.assertEqual([e.dw_continued for e in events], [False, True, True, False])
        self.assertEqual([e.dw_peer for e in events], [7, 6, 7, 7])
        self.assertTrue(all(e.y == 128 and timer._family(e)[1] == "completion" for e in events))
        with tempfile.TemporaryDirectory() as tmp:
            timer.export_trace(raw, tmp)
            with (Path(tmp) / "rank0000_step01.csv").open() as stream:
                rows = [r for r in csv.DictReader(stream) if r["stage"] in timer.DW_PUTS]
            self.assertEqual([r["dw_continued"] for r in rows], ["0", "1", "1", "0"])
        for i, flag in ((2, timer.DW_CONTINUE), (3, timer.DW_GROUP), (3, timer.DW_ROUTE)):
            bad = raw.copy()
            bad[1, i, 3] ^= flag << 32
            with self.assertRaisesRegex(ValueError, "dW ownership"):
                timer.decode(bad)
        # Only an actual transfer on the same lane breaks the dW chain.
        raw[2, 0, 1] = 1
        raw[2, 2] = 160, 205, (8 << 32) | ids["PutDx"], (256 << 32) | timer.DX_ASSIST | timer.JOINT_DP
        events = timer.decode(raw)
        self.assertEqual(sum(e.dw_continued for e in events), 2)
        self.assertEqual([e.result_mask for e in events if e.assisted], [3])
        raw[1, 2] = 120, 200, (8 << 32) | ids["PutDx"], (256 << 32) | timer.JOINT_DP
        with self.assertRaisesRegex(ValueError, "dW ownership"):
            timer.decode(raw)

    def _check_rotation(self, core):
        # Keep the selected replica, logical window and physical stripe together.
        slots = ((8 + core, 4), (8 + core, 0), (8, 0)) if core else ((8, 0),)
        events = [(stage, slot, x - d) for stage, x in (("PutDw2", 13), ("PutDw1", 27)) for slot, d in slots]
        raw = np.zeros((12, 2 + len(events), 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(12)
        raw[:, 1, 2] = 1
        lane = 3 * core + 1
        raw[lane, 0, 1] = len(events)
        ids = {stage: code for code, stage in timer.NAMES.items()}
        for n, (stage, slot, x) in enumerate(events):
            raw[lane, n + 2] = 120 + 90 * n, 180 + 90 * n, (slot << 32) | ids[stage], (128 << 32) | x
        decoded = [e for e in timer.decode(raw) if e.stage != "Kernel"]
        self.assertEqual([(e.stage, e.slot, e.x) for e in decoded], events)
        for e in decoded:
            self.assertEqual((e.core, e.lane, e.y, timer._family(e)[1]), (core, "AIV0", 128, "completion"))

    def test_pack_first_interleaved_returns(self):
        # Home 0 packs after replica 8's dX but before its dW1 finishes.
        events = [
            ("PutDw2", 8, 2, 128),
            ("PutDp", 8, 3, 256),
            ("PutDx", 8, 3, 256),
            ("GetPair", 0, 3, 256),
            ("PackDy", 0, 3 | timer.PANEL_SIMD, 5),
            ("PackDyTokens", 0, 3 | timer.PANEL_SIMD, 5),
            ("PackXTokens", 0, 3 | timer.PANEL_SIMD, 5),
            ("PutDw1", 8, 6, 128),
        ]
        raw = np.zeros((3, 2 + len(events), 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(3)
        raw[:, 1, 2] = 1
        raw[1, 0, 1] = len(events)
        ids = {stage: code for code, stage in timer.NAMES.items()}
        for n, (stage, slot, x, y) in enumerate(events):
            raw[1, n + 2] = 120 + 90 * n, 180 + 90 * n, (slot << 32) | ids[stage], (y << 32) | x
        decoded = [e for e in timer.decode(raw) if e.stage != "Kernel"]
        self.assertEqual([(e.stage, e.slot, e.x, e.y) for e in decoded],
                         [(stage, slot, x & ~timer.PANEL_SIMD, y) for stage, slot, x, y in events])
        for e in decoded:
            track = 5 if e.stage in ("PutDw1", "PutDw2") else 1
            self.assertEqual((e.lane, timer._track(e), timer._family(e)[1]), ("AIV0", track, "completion"))

    def test_shared_x_tokens(self):
        raw = np.zeros((3, 4, 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(3)
        raw[:, 1, 2] = 1
        raw[2, 0, 1] = 2
        for b in range(2):
            coords = (7 << 32) | b | (0 if b else timer.PANEL_SIMD)
            raw[2, 2 + b] = 100 + 200 * b, 250 + 200 * b, 0x100 - (1 << 32), coords
        events = [e for e in timer.decode(raw) if e.stage == "PackXTokens"]
        self.assertEqual([timer._details(e)["implementation"] for e in events], ["SIMD", "SIMT"])
        for b, e in enumerate(events):
            self.assertEqual((e.lane, e.slot, e.x, e.y, e.issue), ("AIV1", -1, b, 7, False))
            self.assertEqual(timer._family(e), ("AIV_SHARED_GMM1_PROLOGUE_X_TOKENS", "completion"))
            self.assertEqual(timer._details(e)["input_format"], "BF16")
            self.assertEqual(timer._details(e._replace(slot=1))["input_format"], "MXFP8")

    def test_dx_assist(self):
        raw = np.zeros((96, 4, 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(len(raw))
        raw[:, 1, 2] = 1
        tag = next(code for code, name in timer.NAMES.items() if name == "PutDx")
        for c in range(32):
            assist = c % 2
            lane = 3*c+1+assist
            raw[lane, 0, 1] = 1
            slot = 8 if c >= 16 else 0
            raw[lane, 2] = 110, 160, tag | (slot << 32), (256 << 32) | 7 | (timer.DX_ASSIST if assist else 0)
        puts = [e for e in timer.decode(raw) if e.stage == "PutDx"]
        self.assertEqual([e.core for e in puts], list(range(32)))
        for e in puts:
            self.assertEqual(e.slot, 8 if e.core >= 16 else 0)
            self.assertEqual((e.assisted, e.x, e.y), (bool(e.core % 2), 7, 256))
            self.assertEqual(timer._track(e), 4 if e.assisted else 1)
            self.assertEqual(timer._details(e)["stripe_owner"], e.core)
            self.assertEqual(timer._family(e)[1], "completion")
        with tempfile.TemporaryDirectory() as tmp:
            timer.export_trace(raw, tmp)
            with (Path(tmp) / "rank0000_step01.csv").open() as stream:
                rows = [r for r in csv.DictReader(stream) if r["stage"] == "PutDx"]
            self.assertEqual(sum(int(r["assisted"]) for r in rows), 16)
            self.assertTrue(all((r["lane"] == "AIV1") == (r["assisted"] == "1") for r in rows))
        for lane, flags, n in ((1, timer.DX_ASSIST, 256), (5, 0, 256), (5, timer.DX_ASSIST, 127)):
            bad = raw.copy()
            bad[lane, 2, 3] = (n << 32) | flags | 7
            with self.assertRaisesRegex(ValueError, "PutDx"):
                timer.decode(bad)

    def test_stream_dx_flag(self):
        raw = np.zeros((96,4,4),dtype=np.int64)
        raw[:,0] = timer.PROTOCOL,0,100,900
        raw[:,1,1] = range(96)
        raw[:,1,2] = 1
        raw[2,0,1] = 2
        raw[2,2] = 101,110,0x1001D,0
        raw[2,3] = 120,160,8,(256<<32)|timer.DX_ASSIST|timer.DX_STREAM
        raw[4,0,1] = 1
        raw[4,2] = 120,170,8,(256<<32)|timer.DX_STREAM
        ready,helper,owner = [e for e in timer.decode(raw) if e.stage!="Kernel"]
        self.assertEqual(ready.stage,"DxReady")
        self.assertEqual((helper.assisted,owner.assisted),(True,False))
        for e in (helper,owner):
            self.assertTrue(e.dx_stream)
            self.assertEqual((e.x,timer._details(e)["implementation"]),(0,"SIMD_CAST_SEND"))
        raw[2,3,3] |= timer.JOINT_DP
        joint = next(e for e in timer.decode(raw) if e.joint_dp)
        self.assertTrue(joint.assisted and joint.dx_stream)
        self.assertEqual((joint.x, joint.result_mask, timer._details(joint)["implementation"]),
                         (0, 3, "SIMD_CAST_SEND_DP"))
        raw[2,3,3] |= timer.DX_STRIDE
        raw[4,2,3] |= timer.DX_STRIDE
        pair = [e for e in timer.decode(raw) if e.stage=="PutDx"]
        self.assertTrue(all(e.dx_stride and e.dx_stream and e.x==0 for e in pair))
        self.assertEqual([timer._details(e)["implementation"] for e in pair], ["SIMD_CAST2_SEND_DP", "SIMD_CAST2_SEND"])
        raw[2,3,3] ^= timer.DX_STREAM
        with self.assertRaisesRegex(ValueError,"streaming PutDx"):
            timer.decode(raw)
        raw[2,3,3] ^= timer.DX_STREAM
        raw[4,2,3] -= 1<<32
        with self.assertRaisesRegex(ValueError,"streaming PutDx"):
            timer.decode(raw)

    def test_cast_open_flag(self):
        raw = np.zeros((3, 3, 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(3)
        raw[:, 1, 2] = 1
        raw[1, 0, 1] = 1
        tag = next(i for i, name in timer.NAMES.items() if name == "GetPair")
        raw[1, 2] = 120, 150, tag, (256 << 32) | timer.CAST_OPEN | 5
        evt = next(e for e in timer.decode(raw) if e.stage == "GetPair")
        self.assertEqual((evt.x, evt.y, timer._details(evt)["cast_open"]), (5, 256, 1))
        raw[2, 2] = raw[1, 2]
        raw[2, 0, 1] = 1
        with self.assertRaisesRegex(ValueError, "cast-open"):
            timer.decode(raw)

    def test_joint_dp(self):
        raw = np.zeros((24, 24, 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 1200
        raw[:, 1, 1] = range(len(raw))
        raw[:, 1, 2] = 1
        ids = {stage: code for code, stage in timer.NAMES.items()}

        def emit(lane, stage, start, duration, x, y=256):
            i = raw[lane, 0, 1] + 2
            raw[lane, i] = start, start+duration, (slot << 32) | ids[stage], (y << 32) | x
            raw[lane, 0, 1] += 1

        for slot in (1, 0):
            for b in range(2):
                base = (100 if slot else 600) + b*200
                for c in range(8):
                    lane = 3*c+1
                    emit(lane, "GetPair", base, 10, b)
                    if c == b:
                        emit(lane+1, "ReduceDp", base+20, 5, b, 1)
                    if c//4 == b:
                        emit(lane+1, "CastDx", base+30, 5, b, c%4)
                    flags = timer.DX_ASSIST if c%2 else 0
                    if c%4 == 3:
                        emit(lane, "PutDp", base+40, 11, b)
                    else:
                        flags |= timer.JOINT_DP
                    emit(lane+c%2, "PutDx", base+60, 23, b | flags)
        events = timer.decode(raw)

        def check(items):
            timer.validate_dx_returns(items, rows=[512,512], workers=8)

        check(events)
        stats = timer.row_return_stats(events, 3584)
        fused = raw.copy()
        for e in events:
            if e.stage not in ("CastDx", "PutDx"):
                continue
            lane = 3*e.core + (2 if e.lane == "AIV1" else 1)
            rec = fused[lane, e.index + 2]
            if e.stage == "CastDx":
                rec[2] = (e.slot << 32) | ids["DxReady"]
            else:
                rec[3] |= timer.DX_STREAM
        streamed = timer.decode(fused)
        timer.validate_dx_returns(streamed, rows=[512,512], workers=8, hidden=3584)
        self.assertEqual(timer.row_return_stats(streamed, 3584), stats)
        with tempfile.TemporaryDirectory() as tmp:
            timer.export_trace(fused, tmp)
            with (Path(tmp) / "rank0000_step01.csv").open() as stream:
                dx = [r for r in csv.DictReader(stream) if r["stage"] == "PutDx"]
            self.assertEqual(sum(r["dx_stream"] == "1" for r in dx), 32)
            self.assertEqual(sum(r["implementation"] == "SIMD_CAST_SEND_DP" for r in dx), 24)
            self.assertEqual(sum(r["implementation"] == "SIMD_CAST_SEND" for r in dx), 8)
            for e in streamed:
                if e.stage == "PutDx":
                    lane = 3*e.core + (2 if e.lane=="AIV1" else 1)
                    fused[lane,e.index+2,3] |= timer.DX_STRIDE
            timer.export_trace(fused, tmp)
            with (Path(tmp) / "rank0000_step01.csv").open() as stream:
                dx = [r for r in csv.DictReader(stream) if r["stage"] == "PutDx"]
            self.assertEqual(sum(r["dx_stride"] == "1" for r in dx), 32)
            self.assertEqual(sum(r["implementation"] == "SIMD_CAST2_SEND_DP" for r in dx), 24)
            self.assertEqual(sum(r["implementation"] == "SIMD_CAST2_SEND" for r in dx), 8)
        self.assertEqual(stats, dict(dx=32, dp=32, joint=24, physical=40, joint_fraction=0.75,
                                     dx_bytes=1024*3584*2, dp_bytes=1024*4, service_cycles=32*23+8*11))
        with tempfile.TemporaryDirectory() as tmp:
            timer.export_trace(raw, tmp)
            with (Path(tmp) / "rank0000_step01.csv").open() as stream:
                rows = [r for r in csv.DictReader(stream) if r["stage"] in ("PutDx", "PutDp")]
            self.assertEqual(len(rows), 40)
            self.assertEqual(sum(int(r["joint_dp"]) for r in rows), 24)
            self.assertEqual(sum(int(r["end_cycle"])-int(r["start_cycle"]) for r in rows), stats["service_cycles"])
            for r in rows:
                self.assertEqual(int(r["stripe_rows"]), 32)
                mask = 3 if int(r["joint_dp"]) else 1 if r["stage"] == "PutDx" else 2
                self.assertEqual(int(r["result_mask"]), mask)
        joint = next(e for e in events if e.joint_dp and e.assisted)
        self.assertEqual((joint.stage, joint.lane, joint.x, timer._track(joint)), ("PutDx", "AIV1", 0, 4))
        extra = joint._replace(stage="PutDp", lane="AIV0", assisted=False, joint_dp=False)
        for items in ([extra, *events], [*events, extra], [e for e in events if e.stage != "ReduceDp"]):
            with self.assertRaises(ValueError):
                check(items)
        for stage, end, error in (("ReduceDp", 170, "premature PutDp"), ("CastDx", 170, "premature PutDx"),
                                  ("PutDx", 601, "premature home")):
            target = joint if stage == "PutDx" else next(e for e in events if e.stage == stage and e.slot == 1)
            with self.assertRaisesRegex(ValueError, error):
                check([e._replace(end_cycle=end) if e is target else e for e in events])
        for e in (joint, next(e for e in events if e.stage == "PutDp")):
            bad = raw.copy()
            lane = 3*e.core + 1 + int(e.assisted)
            bad[lane, e.index+2, 3] = (128 << 32) | timer.JOINT_DP | (timer.DX_ASSIST if e.assisted else 0)
            with self.assertRaises(ValueError):
                timer.decode(bad)

    def test_cast_open_joint_returns(self):
        # Half the workers open the home while AIV1 is about to return
        # replica dX+dP. The rest wait for their own AIV0 return queue.
        workers = 16
        raw = np.zeros((3*workers, 16, 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 500
        raw[:, 1, 1] = range(len(raw))
        raw[:, 1, 2] = 1
        tags = {stage: code for code, stage in timer.NAMES.items()}

        def emit(lane, stage, slot, x, start, y=256):
            i = raw[lane, 0, 1]+2
            raw[lane, i] = start, start+5, (slot << 32) | tags[stage], (y << 32) | x
            raw[lane, 0, 1] += 1

        for core in range(workers):
            a = 3*core+1
            early = core < workers//2
            for b in range(2):
                emit(a, "GetPair", 1, b, 110+b*10)
            if core < 8:
                emit(a+1, "CastDx", 1, core//4, 145+core, core%4)
            if core < 2:
                emit(a+1, "ReduceDp", 1, core, 160+core, 1)
            for b in range(2):
                emit(a+int(early), "PutDx", 1, b | timer.JOINT_DP | (timer.DX_ASSIST if early else 0), 200+b*15)
            for b in range(2):
                emit(a, "GetPair", 0, b | (timer.CAST_OPEN if early else 0), (180 if early else 260)+b*10)
            if core < 2:
                emit(a+1, "ReduceDp", 0, core, 300+core, 1)
            if core < 8:
                emit(a+1, "CastDx", 0, core//4, 310+core, core%4)
            for b in range(2):
                emit(a, "PutDx", 0, b | timer.JOINT_DP, 340+b*10)
        events = timer.decode(raw)

        def check(items):
            timer.validate_dx_returns(items, rows=[512,512], workers=workers)

        check(events)
        self.assertEqual(sum(e.cast_open for e in events), 16)
        fused = [e._replace(stage="DxReady") if e.stage == "CastDx"
                 else e._replace(dx_stream=True) if e.stage == "PutDx" else e for e in events]
        check(fused)
        paired = [e._replace(dx_stride=True) if e.stage == "PutDx" else e for e in fused]
        timer.validate_dx_returns(paired, rows=[512,512], workers=workers, hidden=3584, stride=True)
        for bad, h in ((paired,4352),(fused,3584)):
            with self.assertRaisesRegex(ValueError, "PutDx stride"):
                timer.validate_dx_returns(bad, rows=[512,512], workers=workers, hidden=h, stride=True)
        with self.assertRaisesRegex(ValueError, "premature cast-open"):
            check([e._replace(end_cycle=185) if e.slot == 1 and e.stage == "DxReady" and e.x == 1
                   else e for e in fused])
        stats = timer.row_return_stats(events, 2048)
        self.assertEqual((stats["dx"],stats["dp"],stats["physical"],stats["service_cycles"]), (64,64,64,320))
        with tempfile.TemporaryDirectory() as tmp:
            timer.export_trace(raw, tmp)
            with (Path(tmp) / "rank0000_step01.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(sum(r["cast_open"] == "1" for r in rows), 16)
            self.assertEqual(sum(r["result_mask"] == "3" for r in rows), 64)
        for stage in ("ReduceDp", "CastDx"):
            # A late producer for a different core still blocks early GetPair.
            with self.assertRaisesRegex(ValueError, "premature cast-open"):
                check([e._replace(end_cycle=185) if e.slot == 1 and e.stage == stage and e.x == 1 else e
                       for e in events])
        with self.assertRaisesRegex(ValueError, "mixed home gates"):
            check([e._replace(cast_open=False) if e.cast_open and e.x == 1 else e for e in events])
        with self.assertRaisesRegex(ValueError, "premature home"):
            check([e._replace(cast_open=False) for e in events])
        with self.assertRaisesRegex(ValueError, "missing routed event"):
            check([e for e in events if not (e.slot == 1 and e.stage == "PutDx" and e.assisted)])

    def test_replica_dx_gate(self):
        events = []
        for slot in (1, 0):
            base = 100 if slot else 500
            for b in range(2):
                for c in range(8):
                    def add(stage, lane, start, y=256, assisted=False):
                        events.append(timer.Event(0, "pipeline", c, lane, len(events), stage, slot, b, y,
                                                  base+start, base+start+5, assisted=assisted))
                    add("GetPair", "AIV0", b*10)
                    if c//4 == b:
                        add("CastDx", "AIV1", 40+b*10, c%4)
                    add("PutDp", "AIV0", 70+b*10)
                    helper = bool((b+c)%2)
                    add("PutDx", "AIV1" if helper else "AIV0", 100-b*10, assisted=helper)
        def check(items, assist=True):
            timer.validate_dx_returns(items, rows=[512,512], workers=8, assist=assist)
        check(events)
        early = [e._replace(cast_open=True, start_cycle=160, end_cycle=165)
                 if e.slot == 0 and e.stage == "GetPair" else e for e in events]
        early.extend(timer.Event(0, "pipeline", b, "AIV1", 0, "ReduceDp", 1, b, 1, 120, 155) for b in (0, 1))
        check(early)
        streamed = [e._replace(stage="DxReady") if e.stage == "CastDx"
                    else e._replace(dx_stream=True) if e.stage == "PutDx" else e for e in early]
        timer.validate_dx_returns(streamed, rows=[512,512], workers=8, hidden=3584)
        with self.assertRaisesRegex(ValueError, "inconsistent dX readiness"):
            timer.validate_dx_returns(streamed, rows=[512,512], workers=8, hidden=8448)
        i = next(i for i,e in enumerate(streamed) if e.stage=="PutDx")
        streamed[i] = streamed[i]._replace(dx_stream=False)
        with self.assertRaisesRegex(ValueError, "inconsistent PutDx"):
            check(streamed)
        early[-1] = early[-1]._replace(end_cycle=161)
        with self.assertRaisesRegex(ValueError, "premature cast-open"):
            check(early)
        with self.assertRaisesRegex(ValueError, "invalid assistance"):
            check(events, False)
        i = next(i for i,e in enumerate(events) if e.stage=="PutDx" and e.assisted)
        for bad in (events+[events[i]], events[:i]+events[i+1:]):
            with self.assertRaises(ValueError):
                check(bad)
        for change, error in ((dict(start_cycle=120), "premature PutDx"),
                              (dict(end_cycle=501), "premature home"),
                              (dict(lane="AIV0"), "invalid lane")):
            bad = events.copy()
            bad[i] = bad[i]._replace(**change)
            with self.assertRaisesRegex(ValueError, error):
                check(bad)

    def test_assisted_input(self):
        raw = np.zeros((3 * 32, 5, 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(3 * 32)
        raw[:, 1, 2] = 1
        tags = {name: code | (8 << 32) for code, name in timer.NAMES.items()}
        for shard in range(8):
            assist = shard % 2
            lane = (24 + shard) * 3 + 1 + assist
            raw[lane, 0, 1] = 3
            x = 3 | timer.PANEL_SIMD | (timer.PACK_ASSIST if assist else 0)
            for i, stage in enumerate(("PackDy", "PackDyTokens", "PackXTokens")):
                raw[lane, i + 2] = 100 + 100 * i, 180 + 100 * i, tags[stage], (shard << 32) | x
        events = [e for e in timer.decode(raw) if e.stage != "Kernel"]
        self.assertEqual(len(events), 24)
        for e in events:
            self.assertEqual((e.slot, e.x, e.core), (8, 3, 24 + e.y))
            self.assertEqual((e.lane, e.assisted), ("AIV1", True) if e.y % 2 else ("AIV0", False))
            self.assertEqual(timer._track(e), 2 if e.assisted else 1)
            self.assertEqual(timer._family(e)[1], "completion")
            self.assertTrue(e.panel_simd)
            if e.assisted and e.stage != "PackDy":
                self.assertEqual(timer._details(e)["ub_slots"], 1)
        with tempfile.TemporaryDirectory() as tmp:
            timer.export_trace(raw, tmp)
            with (Path(tmp) / "rank0000_step01.csv").open() as stream:
                rows = [r for r in csv.DictReader(stream) if r["stage"] != "Kernel"]
            self.assertEqual(sum(int(r["assisted"]) for r in rows), 12)
            self.assertTrue(all((r["lane"] == "AIV1") == (r["assisted"] == "1") for r in rows))
        raw[3 * 24 + 1, 2, 3] |= timer.PACK_ASSIST
        with self.assertRaisesRegex(ValueError, "invalid AIV1 input pack"):
            timer.decode(raw)

    def test_routed_pack_and_cast_shards(self):
        for lane in ("AIV0", "AIV1"):
            for stage in ("PackX", "PackDy", "PackXTokens", "PackDyTokens"):
                event = timer.Event(0, "pipeline", 0, lane, 1, stage, 0, 3, 7, 100, 150, True)
                self.assertEqual(timer._track(event), 1 if lane == "AIV0" else 2)
                self.assertEqual(timer._details(event)["shard"], 7)
                self.assertEqual(timer._details(event)["m_block"], 3)
                self.assertEqual(timer._family(event)[1], "issue")
                self.assertNotIn("implementation", timer._details(event))
                if stage in ("PackXTokens", "PackDyTokens"):
                    self.assertEqual(timer._details(event)["tile_lines"], 128 if stage == "PackXTokens" else 256)
        for shard in range(4):
            event = timer.Event(0, "pipeline", 0, "AIV1", 1, "CastDx", 0, 3, shard, 100, 150)
            self.assertEqual(timer._details(event)["shard"], shard)

    def test_saved_activation_paths(self):
        raw = np.zeros((3, 6, 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(3)
        raw[:, 1, 2] = 1
        raw[2, 0, 1] = 4
        ids = {stage: code for code, stage in timer.NAMES.items()}
        for i, stage in enumerate(("Activation", "ActivationGrad")):
            tag = ids[stage] | ((i - 1) << 32)
            t = 100 + 200 * i
            raw[2, 2 + 2 * i] = t, t + 80, tag, (6 << 32) | (1 << 31) | 2
            raw[2, 3 + 2 * i] = t + 80, t + 140, tag, (6 << 32) | 3
        events = [e for e in timer.decode(raw) if e.stage != "Kernel"]
        for i, event in enumerate(events):
            self.assertEqual(event.saved_full, i % 2 == 0)
            self.assertFalse(event.issue or event.panel_simd)
            self.assertEqual((event.x, event.y, event.slot), (2 + i % 2, 6, i // 2 - 1))
            self.assertEqual(timer._track(event), 3)
            self.assertEqual(timer._family(event)[1], "completion")
        with tempfile.TemporaryDirectory() as tmp:
            timer.export_trace(raw, tmp)
            with (Path(tmp) / "rank0000_step01.csv").open() as stream:
                rows = [r for r in csv.DictReader(stream) if r["stage"] != "Kernel"]
                self.assertEqual([r["implementation"] for r in rows], ["SIMT_saved_full", "SIMT"] * 2)
                self.assertEqual([r["x"] for r in rows], ["2", "3"] * 2)

    def test_activation_paths(self):
        raw = np.zeros((3, 6, 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(3)
        raw[:, 1, 2] = 1
        raw[2, 0, 1] = 4
        for i, flag in enumerate((1 << 30, 0, 1 << 31)):
            raw[2, 2 + i] = 100 + 100 * i, 180 + 100 * i, 0x1000C - (1 << 32), (6 << 32) | flag | 3
        raw[2, 5] = 500, 600, 0x800, (6 << 32) | timer.ACTIVATION_SIMD | 3
        events = [e for e in timer.decode(raw) if e.stage != "Kernel"]
        self.assertEqual([e.panel_simd for e in events], [True, False, False, True])
        self.assertEqual(timer._details(events[-1])["dp_reduction"], "SIMT")
        self.assertEqual(timer._details(events[-1]._replace(slot=-1))["dp_reduction"], "none")
        self.assertEqual([e.saved_full for e in events], [False, False, True, False])
        for e in events:
            self.assertEqual((e.x, e.y, e.issue, timer._track(e)), (3, 6, False, 3))
            self.assertEqual(timer._family(e)[1], "completion")
        with tempfile.TemporaryDirectory() as tmp:
            timer.export_trace(raw, tmp)
            with (Path(tmp) / "rank0000_step01.csv").open() as stream:
                rows = [r for r in csv.DictReader(stream) if r["stage"] != "Kernel"]
            self.assertEqual([r["implementation"] for r in rows], ["SIMD", "SIMT", "SIMT_saved_full", "SIMD"])
            self.assertTrue(all(r["x"] == "3" and r["y"] == "6" for r in rows))
        for index in (2, 5):
            invalid = raw.copy()
            invalid[2, index, 3] |= timer.SAVED_FULL
            with self.assertRaisesRegex(ValueError, "conflicting activation flags"):
                timer.decode(invalid)

    def test_grad_dot(self):
        raw = np.zeros((3, 6, 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(3)
        raw[:, 1, 2] = 1
        raw[2, 0, 1] = 4
        coord = (5 << 32) | 3
        simd = coord | timer.ACTIVATION_SIMD
        raw[2, 2] = 110, 210, 0x800, simd
        raw[2, 3] = 220, 310, 0x800 - (1 << 32), simd | timer.GRAD8
        raw[2, 4] = 320, 410, 0x800, simd | timer.GRAD8
        raw[2, 5] = 420, 490, 0x1001C, coord
        old, shared, grad, dot = [e for e in timer.decode(raw) if e.stage != "Kernel"]
        self.assertEqual([timer._details(e)["tile_lines"] for e in (old, shared, grad)], [4, 8, 8])
        self.assertEqual([timer._details(e)["dp_reduction"] for e in (old, shared, grad)], ["SIMT", "none", "GradDot"])
        self.assertEqual(timer._details(dot)["lanes"], 32)
        self.assertEqual(timer._family(dot), ("AIV_SWIGLU_GRAD_DOT", "completion"))
        for e in (old, shared, grad, dot):
            self.assertEqual((e.x, e.y, e.issue, timer._track(e)), (3, 5, False, 3))
        raw[2, 4, 3] |= 1 << 28
        interleaved, = (e for e in timer.decode(raw) if e.gate_dma)
        self.assertEqual(interleaved.x, 3)
        self.assertTrue(timer._details(interleaved)["gate_dma"])
        raw[2, 4, 3] = coord | timer.GRAD8
        with self.assertRaisesRegex(ValueError, "missing SIMD flag"):
            timer.decode(raw)

    def test_gradient_phase(self):
        raw = np.zeros((96, 3, 4), dtype=np.int64)
        raw[:, 0] = timer.FLAG_PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(96)
        raw[:, 1, 2] = 1
        raw[1, 0, 1] = 1
        for phase in range(1, 4):
            raw[1, 2] = 125, 165, (8 << 32) | 0x800, (3 << 32) | timer.ACTIVATION_SIMD | timer.GRAD8 | (phase << 26) | 2
            e, = (x for x in timer.decode(raw) if x.stage == "ActivationGrad")
            self.assertEqual((e.x, e.y, timer._details(e)["grad_phase"]), (2, 3, phase))
        raw[1, 2, 2] = (-1 << 32) | 0x800
        with self.assertRaises(ValueError):
            timer.decode(raw)

    def test_rotating_stripes(self):
        for stage, phase in [("Activation", 0)] + [("ActivationGrad", i * 8) for i in range(4)]:
            counts = [0] * 32
            for slot in range(16):
                shift = 8 * ((slot + 8) % 4) + phase
                tasks = []
                for core in range(32):
                    for q in range((core - shift) % 32, 56, 32):
                        b, j = divmod(q, 7)
                        e = timer.Event(0, "pipeline", core, "AIV1", 0, stage, slot, b, j, 1, 2)
                        self.assertEqual(timer._details(e)["stripe_owner"], (q + shift) % 32)
                        counts[core] += 1
                        tasks.append(q)
                self.assertEqual(sorted(tasks), list(range(56)))
            self.assertEqual(counts, [28] * 32)

    def test_return_tasks_on_both_lanes(self):
        for lane, track in (("AIV0", 1), ("AIV1", 4)):
            for stage in ("ClearReturns", "GatherDp", "Combine", "AddDw1", "AddDw2", "ReduceDw1", "ReduceDw2"):
                event = timer.Event(0, "pipeline", 0, lane, 1, stage, 0, 0, 0, 100, 150, True)
                expected = 2 if stage == "ClearReturns" and lane == "AIV1" else track
                if stage.startswith(("ReduceDw", "AddDw")):
                    expected = 5 if lane == "AIV0" else 6
                self.assertEqual(timer._track(event), expected)
                self.assertEqual(timer._family(event)[1], "issue")
                if stage == "GatherDp":
                    drained = event._replace(issue=False)
                    self.assertEqual(timer._family(drained), ("AIV_COMBINE_GATHER_DP", "completion"))
                    self.assertEqual(timer._track(drained), track)
                if stage == "Combine":
                    self.assertEqual(timer._family(event), ("AIV_COMBINE_ISSUE", "issue"))
                    self.assertEqual(timer._details(event)["implementation"], "SIMT")
                    simd = event._replace(x=1, issue=False)
                    self.assertEqual(timer._details(simd)["implementation"], "SIMD")
                    self.assertEqual(timer._family(simd), ("AIV_COMBINE", "completion"))
                    self.assertEqual(timer._track(simd), track)

    def test_capture_order(self):
        log = []
        dist = SimpleNamespace(
            get_world_size=lambda _: 2,
            get_rank=lambda _: 1,
            all_reduce=lambda *a, **kw: log.append(("all_reduce", kw["async_op"])),
        )
        npu = SimpleNamespace(
            device=lambda _: nullcontext(),
            current_stream=lambda _: SimpleNamespace(npu_stream=9),
            synchronize=lambda: log.append("sync"),
        )
        torch = SimpleNamespace(
            distributed=dist,
            npu=npu,
            Tensor=object,
            float32="float32",
            no_grad=lambda: lambda fn: fn,
            ones=Mock(),
            empty_like=Mock(),
            zeros=lambda shape, **kw: log.append(shape),
            exp=lambda *a, **kw: log.append("exp"),
        )
        # FlexBal tests may have already bound the real @torch.no_grad decorator.
        # Keep its module intact while mocking the collective and device operations.
        module = sys.modules.get("torch", torch)
        with patch.dict(sys.modules, {"torch": module, "torch.distributed": dist}), patch.object(
            module, "distributed", dist, create=True
        ):
            from experiments.megamoegrad.tests import device_cases

            case = device_cases.DeviceCase(
                SimpleNamespace(buffer=SimpleNamespace(rank=1, peers=(1, 2), device="npu")), None, {}, None
            )
            case.outputs = Mock(return_value=dict(dx=0, dp=1, dw1=2, dw2=3))
            raw = SimpleNamespace(unbind=lambda: tuple(range(30)))
            alloc = Mock(return_value=raw)
            with patch.multiple(
                device_cases,
                torch=torch,
                allocate_timer=alloc,
                _prepare=lambda *a, **kw: (None,) * 4,
                _submit=lambda *args: log.append(args[-1]),
            ):
                self.assertIsNone(case.enqueue_batch())
                alloc.assert_not_called()
                prefix = [(20000, 30000), ("all_reduce", True), "sync"] + ["exp"] * 20
                self.assertEqual(log, prefix + [None] * 30)
                log.clear()
                self.assertIs(case.enqueue_timer(), raw)
                self.assertEqual(log, prefix + list(range(30)))
                dist.get_rank = lambda _: 0
                with self.assertRaisesRegex(ValueError, "HCCL group"):
                    case.enqueue_batch()
            self.assertEqual(alloc.call_args.kwargs["steps"], 30)

    def test_perf_runner(self):
        torch = SimpleNamespace(Tensor=object, no_grad=lambda: lambda fn: fn)
        with patch.dict(sys.modules, {"torch": torch}), tempfile.TemporaryDirectory() as tmp:
            from experiments.megamoegrad.tests import run_megamoegrad as runner

            def profile(command, *, env, check):
                self.assertEqual(command[0], "msprof")
                self.assertEqual(env["MEGAMOEGRAD_PROFILE_WORKER"], "1")
                self.assertEqual(env["TASK_QUEUE_ENABLE"], "0")
                self.assertEqual(env["ASCEND_LAUNCH_BLOCKING"], "0")
                self.assertTrue(check)
                dest = Path(command[1].split("=", 1)[1])
                for part in range(2):
                    with (dest / f"op_summary_{part}.csv").open("w", newline="") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(("Op Name", "OP Type", "Task Start Time(us)", "Task Duration(us)"))
                        writer.writerow(("AllReduce", "HCCL", "0", "1000"))
                        for i in range(part, 30, 2):
                            writer.writerow(("custom", "mega_moe_grad_impl", i * 500, 300 if i < 5 else 10))

            output = Path(tmp) / "summary.json"
            argv = ["--perf", "--profile-dir", tmp, "--output", str(output)]
            args, cfg = runner.parse_args(argv, 1)
            self.assertTrue(args.skip_precision)
            self.assertEqual(args.loops, 30)
            self.assertTrue(runner.parse_args(["--loops", "30"], 1)[0].perf)
            with (
                patch.object(runner.subprocess, "run", profile),
                patch.object(sys, "argv", ["runner", *argv]),
                patch.dict(runner.os.environ, RANK="0"),
                patch("builtins.print"),
            ):
                runner.profile(args, 1)
            report = json.loads(output.read_text())
            self.assertEqual(report["timing"]["round_max_us"], [10] * 25)
            self.assertEqual(report["first_step"], 6)
            self.assertEqual(report["outlier_ranks"], [])
            # The worker must never fall through to validate() or read back device metadata.
            case = SimpleNamespace(enqueue_batch=Mock())
            fake = SimpleNamespace(empty=lambda *a, **kw: Mock(__getitem__=Mock(), data_ptr=lambda: 512), uint8=0)
            with patch.multiple(runner, torch=fake, prepare_random=Mock(return_value=case)):
                self.assertIs(runner.run(args, cfg, "npu"), case)
            case.enqueue_batch.assert_called_once_with()

    def test_ep_worker_keeps_precision_out_of_profile(self):
        dist = SimpleNamespace(init_process_group=Mock(), destroy_process_group=Mock(), distributed_c10d=Mock())
        torch = SimpleNamespace(
            Tensor=object,
            no_grad=lambda: lambda fn: fn,
            distributed=dist,
            npu=SimpleNamespace(set_device=Mock()),
            device=Mock(return_value="npu:1"),
        )
        modules = {"torch": torch, "torch.distributed": dist, "torch_npu": Mock()}
        with patch.dict(sys.modules, modules):
            from experiments.megamoegrad.tests import run_megamoegrad as runner

            def worker(args, cfg, dev, world, batch):
                self.assertIsNone(batch)
                self.assertEqual(world, 2)
                self.assertEqual(cfg.local, 8)
                group = SimpleNamespace(rank=lambda: 1, size=lambda: 2, barrier=Mock(), all_gather=lambda x, _: [x, x])
                case = SimpleNamespace(enqueue_batch=Mock())
                fixture = Mock(return_value=case)
                window = Mock(return_value=(Mock(__getitem__=Mock()), (512, 1024)))
                with (
                    patch("experiments.megamoegrad.tests.capture_timer.capture",
                          side_effect=lambda c, directory, rank: c.enqueue_batch()) as capture,
                    patch.object(runner.check_ep32, "prepare_ep32", fixture),
                    patch.object(runner, "mapped_window", window),
                ):
                    self.assertIs(runner.run(args, cfg, dev, group, object()), case)
                capture.assert_called_once_with(case, None, 1)
                self.assertTrue(fixture.call_args.kwargs["skip_precision"])
                case.enqueue_batch.assert_called_once_with()
                group.barrier.assert_not_called()

            with (
                patch.multiple(runner, torch=torch, run_worker=worker),
                patch.dict(runner.os.environ, WORLD_SIZE="2", LOCAL_RANK="1", MEGAMOEGRAD_PROFILE_WORKER="1"),
                patch.object(sys, "argv", ["runner", "--ep", "2", "--analytical", "--perf"]),
            ):
                runner.main()
            self.assertEqual(dist.init_process_group.call_args.args, ("hccl",))
            dist.destroy_process_group.assert_called_once_with()

    def test_kernel_details(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"rank{i}.csv" for i in range(2)]
            for rank, path in enumerate(paths):
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("Name", "Start Time(us)", "Duration(us)"))
                    writer.writerow(("exp", 0, 1000))
                    for i in reversed(range(1, 31)):
                        writer.writerow(
                            ("mega_moe_grad_timed", i * 1000, 99 if i <= 5 else 17 if i == 12 and rank else 10)
                        )
            result = timer.kernel_details(paths)
            self.assertEqual(result["ranks"][0]["max_us"], 10)
            self.assertEqual(result["ranks"][1]["outlier_steps"], [12])
            self.assertEqual(result["outlier_ranks"], [1])
            self.assertEqual(len(result["gaps"]), 25)
            self.assertEqual(result["largest_gap"], dict(step=12, gap_us=7, slowest=1, fastest=0))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                duplicate = paths[0].with_name("duplicate.csv")
                duplicate.write_text(paths[0].read_text().replace(",30000,", ",29000,"))
                timer.rank_details(duplicate, 0)
            with self.assertRaisesRegex(ValueError, "expected 30"):
                missing = paths[0].with_name("missing.csv")
                missing.write_text("\n".join(paths[0].read_text().splitlines()[:-1]))
                timer.rank_details(missing, 0)
            with paths[0].open("a") as out:
                out.write("mega_moe_grad_timed,50000,10\n")
            with self.assertRaisesRegex(ValueError, "expected 30"):
                timer.kernel_details(paths)

    def test_ownerpack(self):
        raw = np.zeros((6,12,4), dtype=np.int64)
        raw[:,0] = timer.PROTOCOL,0,100,900
        raw[:,1,1] = range(6)
        raw[:,1,2] = 1
        ids = {s:i for i,s in timer.NAMES.items()}
        def emit(lane, t, name, slot=0, x=0, y=0, issue=False):
            k = raw[lane,0,1]+2
            tag = (slot<<32) | ids[name] | (timer.ISSUE if issue else 0)
            raw[lane,k] = t,t+5,tag,(y<<32)|x
            raw[lane,0,1] += 1
        for c in range(2):
            lane=3*c+1
            for i,part in enumerate(("W2","W1")):
                base=110+100*i
                for tile in range(c,2*(i+1),2):
                    emit(lane,base+tile*10,"OwnerTile"+part,0,tile,1,True)
                emit(lane,base+50,"OwnerDrain"+part,0,1,0)
                if c==1:
                    emit(lane,base+60,"OwnerPublish"+part,0,1,0)
                emit(lane+1,base+70,"Accept"+part,1)
        emit(0,400,"DownDgrad",1,issue=True)
        emit(3,410,"GateUpDgrad",0,issue=True)
        def check(ev):
            return timer.check_ownerpack(ev,local=1,workers=2,hidden=256,intermediate=256,
                                         outgoing={0:(1,0)},incoming=[0])
        events=timer.decode(raw)
        info=check(events)
        self.assertEqual([info[k] for k in ("tiles","bytes_sent","drains","publications","accepted")],
                         [6,6*33792,4,2,4])
        with tempfile.TemporaryDirectory() as tmp:
            timer.export_trace(raw,tmp)
            with (Path(tmp)/"rank0000_step01.csv").open() as f:
                rows=[r for r in csv.DictReader(f) if r["stage"].startswith("OwnerTile")]
            self.assertEqual(len(rows),6)
            self.assertTrue(all(r["category"]=="issue" and r["tile_bytes"]=="33792" for r in rows))
        for stage,fields in (("OwnerTileW2",dict(y=2)),("OwnerPublishW1",dict(start_cycle=102)),
                ("DownDgrad",dict(start_cycle=101)),("GateUpDgrad",dict(start_cycle=101))):
            with self.assertRaises(ValueError):
                check([e._replace(**fields) if e.stage==stage else e for e in events])
        for stage in ("OwnerTileW1","OwnerDrainW2","OwnerPublishW1","AcceptW2"):
            with self.assertRaises(ValueError):
                check([e for e in events if e.stage!=stage])
        raw[1,2,3] ^= 1
        with self.assertRaisesRegex(ValueError,"owner weight"):
            timer.decode(raw)

    def test_stage_ids(self):
        header = (ROOT / "csrc/ascend/timer.hpp").read_text()
        stages = header.split("enum Stage : uint32_t {")[1].split("};")[0]
        entries = re.findall(r"k(\w+) = (0x[\da-fA-F]+)", stages)
        self.assertEqual(len(entries), len(timer.NAMES))
        self.assertEqual({int(value, 16): name for name, value in entries}, timer.NAMES)
        self.assertIn("kSavedFull = 1u << 31", header)  # Legacy traces and the SIMT probe.
        self.assertIn("kActivationSimd = 1u << 30", header)
        self.assertIn("kPackAssist = 1u << 30", header)
        self.assertIn("kDxAssist = 1u << 30", header)
        self.assertEqual(timer.DX_ASSIST, 1 << 30)
        self.assertIn("kBatchGet = 1u << 29", header)
        self.assertIn("kLeadC3 = 1u << 28", header)
        self.assertIn("kSecondC3 = 1u << 21", header)
        self.assertIn("kDeferredDgrad = 1u << 22", header)
        self.assertEqual(timer.DEFERRED_DGRAD, 1 << 22)
        self.assertEqual(timer.BATCH_GET, 1 << 29)
        self.assertIn("kJointDp = 1u << 29", header)
        self.assertEqual(timer.JOINT_DP, 1 << 29)
        self.assertIn(f"kBf16Weight = {timer.BF16_WEIGHT};", header)
        self.assertIn("kDwGroup = 1u << 30", header)
        self.assertIn("kGateDma = 1u << 28", header)
        self.assertIn("kGradPhaseShift = 26", header)
        self.assertEqual(timer.GRAD_PHASE_SHIFT, 26)
        self.assertEqual(timer.GATE_DMA, 1 << 28)
        self.assertIn("kDwRoute = 1u << 29", header)
        self.assertIn("kDwContinue = 1u << 28", header)
        self.assertIn("kDwQueue = 1u << 27", header)
        self.assertEqual(timer.DW_WIDE, 1 << 31)
        self.assertIn("kDwWide = 1u << 31", header)
        self.assertIn("kDwForced = 1u << 26", header)
        self.assertEqual((timer.DW_QUEUE, timer.DW_FORCED), (1 << 27, 1 << 26))
        self.assertEqual(set(timer.FAMILIES) - {"PrefetchPair", "PutWeightGrad"}, set(timer.NAMES.values()))
        source = "\n".join(p.read_text() for p in (ROOT / "csrc").rglob("*") if p.suffix in {".hpp", ".asc"})
        self.assertEqual(
            set(re.findall(r"timing::k(\w+)", source)),
            set(timer.NAMES.values())
            | {"UnrolledRing", "FixOnly", "PairedK", "RowWgrad", "WideWgrad", "RotatePack", "LeadC3", "BatchGet", "SharedSlot", "Global", "PanelSimd", "ActivationSimd", "Grad8", "Bf16Weight"}
            | {"DwWide", "DwGroup", "DwRoute", "DwContinue", "DwQueue", "DwForced", "DeferredDgrad"}
            | {"PackAssist", "DxAssist", "CastOpen", "JointDp", "DxStream", "DxStride", "GateDma", "GradPhaseShift", "SecondC3"},
        )

    def test_device_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "c_api").mkdir()
            (root / "c_api/asc_simd.h").write_text("""
#define __gm__
#define __aicore__
#define ASC_IS_AIV (role != 0)
unsigned block_idx, role, drains;
uint64_t cycles;
unsigned asc_get_sub_block_id() { return role - 1; }
uint64_t asc_get_system_cycle() { return ++cycles; }
void asc_sync() { ++drains; }
void asc_store_dev(uint64_t* p, uint64_t x) { *p = x; }
""")
            src = root / "writer.cpp"
            src.write_text("""
#include <ascend/timer.hpp>
#include <cassert>
#include <cstdio>
using namespace deep_ep::mega_moe_grad::timing;
int main() {
    uint64_t raw[6][4][4]{};
    PipelineTimer<false> disabled(0, 0);
    disabled.end_metadata(disabled.begin_metadata());
    disabled.begin();
    disabled.issue(kPackX);
    disabled.finish(0, 0);
    assert(!cycles && !drains);
    for (unsigned i = 0; i < 6; ++i) {
        block_idx = i / 3;
        role = i % 3;
        PipelineTimer<true> t(uint64_t(raw), 2);
        t.begin();
        t.issue(0);
        t.begin();
        t.end(kSyncRoutes);
        t.begin();
        if (!role) t.issue(kDownDgrad, -1, 7, 13);
        else t.end(role == 1 ? kSendW2 : kActivation, -1, 7, 13);
        t.finish(2, 0);
    }
    assert(!drains);
    fwrite(raw, sizeof(raw), 1, stdout);
    block_idx = 0;
    role = 1;
    PipelineTimer<true> meta(uint64_t(raw), 2);
    auto start = meta.begin_metadata();
    meta.begin();
    meta.end(kSyncPlan);
    meta.end_metadata(start);
    meta.finish(2, 0);
    assert(raw[1][3][0] < raw[1][2][0] && raw[1][3][1] > raw[1][2][1]);
    assert(uint32_t(raw[1][3][2]) == kMetadata);
    block_idx = role = 0;
    PipelineTimer<true> full(uint64_t(raw), 2);
    for (int i = 0; i < 3; ++i) { full.begin(); full.end(kSyncPlan); }
    full.finish(2, 0);
    assert(raw[0][0][1] == 3 && raw[1][0][0] == kProtocol);
}
""")
            exe = root / "writer"
            subprocess.run(["c++", "-std=c++17", "-I", tmp, "-I", ROOT / "csrc", src, "-o", exe], check=True)
            raw = np.frombuffer(subprocess.check_output([exe]), dtype=np.int64).reshape(6, 4, 4)
            events = timer.decode(raw)
            self.assertEqual([e.stage for e in events[2::3]], ["DownDgrad", "SendW2", "Activation"] * 2)
            self.assertEqual([e.lane for e in events[2::3]], list(timer.LANES) * 2)
            self.assertTrue(all((e.slot, e.x, e.y, e.duration_us) == (-1, 7, 13, 0.001) for e in events[2::3]))
            self.assertEqual(events[-1].core, 1)
            self.assertEqual(events[1].slot, -2)
            timer.export_trace(raw, root)
            with (root / "rank0002_step01.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), len(events))
            with (root / "rank0002_step01.tasks.csv").open() as stream:
                tasks = {row["stage"]: row for row in csv.DictReader(stream)}
                self.assertEqual(int(tasks["SyncRoutes"]["records"]), 6)
                gemm = tasks["DownDgrad"]
                self.assertEqual(int(gemm["records"]), 2)
                self.assertEqual(float(gemm["span_us"]), (events[11].end_cycle - events[2].start_cycle) / 1000)
            data = json.loads((root / "rank0002_step01.json").read_text())
            trace = data["traceEvents"]
            self.assertEqual(data["metadata"]["timer_protocol"], timer.PROTOCOL)
            self.assertEqual(data["metadata"]["raw_event_count"], len(events))
            self.assertEqual(sum(e["ph"] == "X" for e in trace), len(events) - 6)
            self.assertEqual(
                [e["args"]["name"] for e in trace if e["name"] == "thread_name"],
                [f"group_{core:02d}_{track}" for core in range(2) for track in timer.TRACKS],
            )
            self.assertEqual(
                [e["args"]["sort_index"] for e in trace if e["name"] == "thread_sort_index"], list(range(14))
            )
            self.assertTrue(all(e["pid"] == 2 for e in trace))
            markers = [e for e in trace if e["ph"] == "i"]
            self.assertEqual(len(markers), 6)
            self.assertTrue(
                all(e["name"] == "KERNEL_TIMING" and e["s"] == "t" and "duration_us" in e["args"] for e in markers)
            )
            self.assertEqual([e["tid"] for e in trace if e["name"] == "AIC_SHARED_GMM2_DGRAD_ISSUE_0"], [0, 7])
            self.assertEqual([e["tid"] for e in trace if e["name"] == "AIV_SHARED_SWIGLU_TILE_0"], [3, 10])
            for coord, value, reason in (
                ((0, 1, 2), 0, "header"),
                ((0, 0, 0), 0, "header"),
                ((2, 0, 1), 3, "overflow"),
                ((2, 1, 3), 16, "status"),
                ((2, 1, 1), 5, "header"),
                ((3, 2, 2), 0, "bad timer"),
                ((4, 2, 1), 1, "bad timer"),
            ):
                bad = raw.copy()
                bad[coord] = value
                with self.assertRaisesRegex(ValueError, reason):
                    timer.decode(bad)
            np.save(root / "batch.npy", np.repeat(raw[None], 30, axis=0))
            subprocess.run([sys.executable, ROOT / "timer.py", root / "batch.npy", root / "result"], check=True)
            self.assertEqual(
                sorted(p.stem for p in (root / "result").glob("*.json")),
                [f"rank0002_step{i:02d}" for i in range(6, 31)],
            )

    def test_insight_tracks(self):
        raw = np.zeros((3, 6, 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 4, 1000, 9000
        raw[:, 1, 1] = range(3)
        raw[:, 1, 2] = 1
        ids = {name: code for code, name in timer.NAMES.items()}

        def task(start, end, name, slot=-2, issue=False):
            args = 1 if name == "Combine" else (13 << 32) | 7
            return start, end, (slot << 32) | ids[name] | (timer.ISSUE if issue else 0), args

        raw[0, 2:] = [
            task(1500, 2000, "GateUpWgrad", 3, True),
            task(2200, 2400, "GateUpWgrad", -1, True),
            task(2600, 3100, "GateUpWgrad", 4, True),
            task(4000, 6000, "SyncReturns"),
        ]
        raw[1, 2:] = [
            task(1100, 1150, "InitMetadata"),
            task(1150, 1300, "SyncPlan"),
            task(1080, 1450, "Metadata"),
            task(1500, 1900, "GetPair", 3),
        ]
        raw[2, 2:] = [
            task(1200, 1500, "PackDy", 4, True),
            task(2000, 3000, "ActivationGrad", 4),
            task(5000, 6000, "SyncReturns"),
            task(7000, 8000, "Combine"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(timer.export_trace(raw, tmp), 8.0)
            trace = json.loads((Path(tmp) / "rank0000_step01.json").read_text())["traceEvents"]
        spans = {e["name"]: e for e in trace if e["ph"] == "X"}
        self.assertEqual([e["tid"] for e in spans.values()], [0, 0, 0, 0, 1, 1, 2, 3, 4, 4])
        self.assertEqual(spans["AIC_GMM1_WGRAD_ISSUE_0"]["ts"], 0.5)
        self.assertEqual(spans["AIC_SHARED_GMM1_WGRAD_ISSUE_0"]["dur"], 0.2)
        self.assertEqual(spans["AIC_GMM1_WGRAD_ISSUE_1"]["args"]["slot"], 4)
        self.assertEqual(spans["AIC_GMM1_WGRAD_ISSUE_1"]["args"]["n_block"], 13)
        self.assertEqual(spans["AIC_END_SYNC"]["cat"], "native_sync")
        self.assertEqual(spans["AIV_METADATA"]["dur"], 0.37)
        self.assertEqual(spans["AIV_DISPATCH_BLOCK_0"]["tid"], 1)
        self.assertEqual(spans["AIV_DISPATCH_BLOCK_0"]["args"]["rows"], 13)
        self.assertEqual(spans["AIV_GMM2_PROLOGUE_DY_ISSUE_0"]["cat"], "issue")
        self.assertEqual(spans["AIV_SWIGLU_GRAD_TILE_0"]["cat"], "completion")
        self.assertEqual(spans["AIV_COMBINE_0"]["args"]["lane"], "AIV1")
        self.assertEqual(spans["AIV_COMBINE_0"]["args"]["implementation"], "SIMD")
        self.assertEqual(spans["AIV_COMBINE_0"]["cat"], "completion")
        raw[1, 4, 0] = 1110
        with self.assertRaisesRegex(ValueError, "bad timer event"):
            timer.decode(raw)
        raw[:, 0, 0] = 0x4D470001
        raw[:, 0, 1] = 1
        with self.assertRaisesRegex(ValueError, "bad timer event"):
            timer.decode(raw)
        raw[:, 2, 2] &= ~timer.ISSUE
        self.assertFalse(any(e.issue for e in timer.decode(raw)))

    def test_shared_bf16_weight_paths(self):
        raw = np.zeros((3, 8, 4), dtype=np.int64)
        raw[:, 0] = timer.PROTOCOL, 0, 100, 900
        raw[:, 1, 1] = range(3)
        raw[:, 1, 2] = 1
        raw[2, 0, 1] = 6
        for i, code in enumerate((0x2000, 0x20)):
            for x in range(3):
                t = 100 + (i * 3 + x) * 100
                raw[2, 2 + i * 3 + x] = t, t + 80, code - (1 << 32), x
        packs = [e for e in timer.decode(raw) if e.stage != "Kernel"]
        for e in packs:
            self.assertEqual(timer._family(e)[1], "completion")
            self.assertEqual((e.lane, e.slot, e.y), ("AIV1", -1, 0))
            if e.x == timer.BF16_WEIGHT:
                self.assertEqual(timer._details(e)["input_format"], "BF16")
                self.assertEqual(timer._details(e)["tile_lines"], 64)
        with tempfile.TemporaryDirectory() as tmp:
            timer.export_trace(raw, tmp)
            with (Path(tmp) / "rank0000_step01.csv").open() as stream:
                rows = [r for r in csv.DictReader(stream) if r["stage"] != "Kernel"]
            self.assertEqual([r["implementation"] for r in rows], ["SIMT", "SIMD", "SIMD_BF16"] * 2)

    def test_weight_dw_tracks_keep_physical_lane(self):
        events = [
            timer.Event(5, "pipeline", 1, lane, 0, "ReduceDw1", 0, 0, 0, 120, 170, True)
            for lane in ("AIV0", "AIV1")
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            timer._write_trace(path, events, timer.PROTOCOL, 100, 0.1)
            trace = json.loads(path.read_text())["traceEvents"]
        labels = {e["tid"]: e["args"]["name"] for e in trace if e["name"] == "thread_name"}
        spans = [e for e in trace if e["ph"] == "X"]
        self.assertEqual(len(spans), 2)
        for i, span in enumerate(spans):
            self.assertEqual(labels[span["tid"]], f"group_01_AIV_{i}_Weight_dW")
            self.assertEqual((span["args"]["lane"], span["ts"], span["dur"]), (f"AIV{i}", 0.02, 0.05))
            for stage in ("OwnerTileW1", "SendW2", "AcceptW1", "UrmaW2", "PutDw1",
                          "UrmaDwQuiet", "PublishDw", "WaitDw", "StreamDw", "DwTicket", "AddDw2"):
                event = events[i]._replace(stage=stage)
                self.assertEqual(timer.TRACKS[timer._track(event)], f"AIV_{i}_Weight_dW")

    def test_weight_pack_tracks(self):
        for stage, name in (
            ("PackW1", "GMM1_PROLOGUE_W1"),
            ("PackW2", "GMM2_PROLOGUE_W2"),
            ("PackW1Transposed", "GMM1_PROLOGUE_W1_TRANSPOSED"),
        ):
            for slot, prefix in ((-1, "AIV_SHARED_"), (0, "AIV_")):
                event = timer.Event(0, "pipeline", 0, "AIV1", 0, stage, slot, 0, 0, 100, 150)
                self.assertEqual(timer._family(event), (prefix + name, "completion"))
                expected = "AIV_1_Dispatch" if slot == -1 else "AIV_1_Weight_dW"
                self.assertEqual(timer.TRACKS[timer._track(event)], expected)
                self.assertEqual(timer._details(event)["implementation"], "SIMT")
                if stage != "PackW1Transposed":
                    self.assertEqual(timer._details(event._replace(x=1))["implementation"], "SIMD")

    def test_legacy_worker(self):
        cycles = np.zeros((30, 3, 2, 1, 8), dtype=np.int64)
        cycles[18] = 3000, 3200, 3500, 0, 512, 0x40000, 2, 0x800
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "worker-1.npz"
            np.savez(path, cycles=cycles)
            with self.assertRaisesRegex(ValueError, "step"):
                timer.export_worker(path, path.parent, 5)
            data = json.loads(timer.export_worker(path, path.parent, 19).read_text())
            self.assertNotIn("kernel_span_us", data["metadata"])
            events = [e for e in data["traceEvents"] if e["ph"] == "X"]
            self.assertEqual([e["tid"] for e in events], [0, 7, 1, 8, 3, 10])
            self.assertTrue(
                all(e["dur"] == 0.2 and e["pid"] == 1 and e["args"]["joined_cycles"] == 500 for e in events)
            )
            self.assertEqual(events[2]["name"], "AIV_DISPATCH_PREFETCH_PAIR_0")


if __name__ == "__main__":
    unittest.main()
