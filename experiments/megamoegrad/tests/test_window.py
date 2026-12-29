"""Exercise the real C++ window export and Python launch checks without an NPU."""
import ctypes as ct
import importlib
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

try:
    from .test_pipeline import ROOT, MOCK
except ImportError:
    from test_pipeline import ROOT, MOCK


class Window(unittest.TestCase):
    def exercise_runner(self, b, cfg, plan):
        # Run both production helpers against an unaligned fake SHMEM allocation.
        runner = (ROOT/"tests/run_megamoegrad.py").read_text()
        ns = SimpleNamespace
        group = ns(size=lambda:8, rank=lambda:0, all_gather=lambda x,key:[x]*8)
        native = ns(next_instance_id=lambda:0, megamoe_workspace_address=lambda _:513,
                    shmem_library_path=lambda:"shmem")
        def runtime(group, capacity, **kwargs):
            return ns(native=ns(capacity=capacity), _megamoe_udma_qps=kwargs["udma_qps"])
        def construct(addr, dev, size):
            self.assertEqual((addr,size),(1024,plan.length))
            return ns(data_ptr=lambda:addr, numel=lambda:size)
        def view(raw, offset, shape, strides):
            self.assertEqual(shape,(plan.length,))
            return raw
        torch = ns(_C=ns(_construct_storage_from_data_pointer=construct),
                   empty=lambda *a,**k:ns(set_=view), uint8=0)
        env = dict(torch=torch, ct=ct)
        exec(runner[runner.index("def create_runtime"):runner.index("def timing_summary")],env)
        modules = {"deep_ep._native":ns(require_native=lambda _:native),
                   "deep_ep_experimental.megamoe.api":ns(_MegaRuntime=runtime),
                   "experiments.megamoegrad.backward":b}
        shmem = ns(aclshmem_ptr=lambda addr,p:addr+p*plan.capacity)
        with patch.dict(sys.modules,modules), patch.object(ct,"CDLL",return_value=shmem):
            rt = env["create_runtime"](group,cfg,300)
            self.assertEqual(rt.native.capacity,plan.capacity)
            storage,peers = env["mapped_window"](rt,group,None,cfg.size)
            self.assertEqual(storage._usr001_window,(peers[0],32,plan.length))
            rt.native.capacity = plan.length+510
            with self.assertRaisesRegex(ValueError,"native workspace"):
                env["mapped_window"](rt,group,None,cfg.size)

    def test_window(self):
        package = ModuleType("window_test")
        package.__path__ = [str(ROOT)]
        torch = SimpleNamespace(no_grad=lambda: lambda f: f)
        with patch.dict(sys.modules, {"torch":torch, "window_test":package}):
            b = importlib.import_module("window_test.backward")
            Layout = importlib.import_module("window_test.metadata").Layout
        src = (ROOT/"csrc/backward.asc").read_text()
        code = """
#include <layout/mega_moe_grad.hpp>
using namespace deep_ep::mega_moe_grad;
""" + src[src.index('extern "C" unsigned megamoegrad_urma_qps'):src.index('extern "C" int megamoegrad_cores')]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"c_api").mkdir()
            (path/"c_api/asc_simd.h").write_text(MOCK)
            lengths = []
            for urma,admit in [(0,0),(1,0),(1,1)]:
                so = path/f"layout{urma}{admit}.so"
                subprocess.run(["c++","-std=c++17","-shared","-fPIC","-I",tmp,"-I",ROOT/"csrc",
                                f"-DMEGAMOEGRAD_URMA={urma}",f"-DMEGAMOEGRAD_ADMIT={admit}",
                                "-x","c++","-","-o",so],input=code,text=True,check=True)
                lib = ct.CDLL(str(so))
                with patch.object(ct,"CDLL",return_value=lib):
                    b.transport.cache_clear()
                    for seq,returns in [(257,0),(4096,8),(4096,32)]:
                        cfg = Layout(3584,1792,8,seq,8,returns)
                        plan = b.window_plan(cfg,8)
                        args = b._KernelArgs()
                        args.config = b._Config(3584,1792,8,seq,8,returns,7,8,32,seq,seq*8,1792,1)
                        required = lib.megamoegrad_window_bytes(ct.byref(args))
                        self.assertEqual(plan.qps,32*urma)
                        self.assertEqual(plan.length,max(required,cfg.size))
                        self.assertEqual(plan.capacity%(2<<20),0)
                        for base in range(512,1024):
                            self.assertEqual(plan.mapped_length(base,cfg.size),plan.length)
                            self.assertLessEqual(plan.length+(-base%512),plan.capacity)
                        with self.assertRaises(ValueError):
                            plan._replace(capacity=plan.length+510).mapped_length(513,cfg.size)
                        with self.assertRaises(ValueError):
                            plan.mapped_length(512,cfg.size-1)
                        storage = SimpleNamespace(data_ptr=lambda:512,numel=lambda:plan.length)
                        if urma:
                            with self.assertRaises(ValueError):
                                b._check_window(storage,args)
                            storage._usr001_window=(512,32,plan.length)
                        b._check_window(storage,args)
                        if urma:
                            storage._usr001_window=(512,32,plan.length-1)
                            with self.assertRaises(ValueError):
                                b._check_window(storage,args)
                        storage.numel=lambda:required-1
                        with self.assertRaisesRegex(ValueError,"too small"):
                            b._check_window(storage,args)
                        if (seq,returns)==(4096,8):
                            lengths.append(required)
                            print("URMA",urma,"ADMIT",admit,"cfg",cfg.size,"required",required,"capacity",plan.capacity)
                            if urma:
                                self.exercise_runner(b,cfg,plan)
                            if admit:
                                n = cfg.h*cfg.i
                                old = cfg.size+8*(12*n+3*n*33//32)+64*256*cfg.h*2+3*512
                                self.assertLess(lengths[1],old)
                                self.assertLess(old,required)
                                self.assertGreater(required-lengths[1],4096*7392)
                                print("previous estimate",old,"short",required-old,"layout delta",required-lengths[1])
                                storage.numel=lambda:old
                                storage._usr001_window=(512,32,old)
                                with self.assertRaisesRegex(ValueError,"too small"):
                                    b._check_window(storage,args)
