"""Defer resource teardown to a stream callback, with optional async Timer export."""
import asyncio
import ctypes as ct

import numpy as np
import torch

from experiments.megamoegrad.timer import CAPTURE_STEPS


def capture(case, directory, rank):
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    from experiments.megamoegrad.backward import _launcher
    b = case.meta.buffer
    groups = b.cores or _launcher(b.device, True)[1]
    shape = (CAPTURE_STEPS, 3 * groups, 8192 + 2, 4)
    size = ct.c_size_t(int(np.prod(shape)) * 8)
    acl = ct.CDLL("libascendcl.so")
    ptr = ct.c_void_p
    host = ptr()
    loop = asyncio.new_event_loop()
    stream = ptr(torch.npu.current_stream().npu_stream)

    @ct.CFUNCTYPE(None, ptr)
    def finished(_):
        loop.call_soon_threadsafe(loop.stop)

    def check(status):
        if status:
            raise RuntimeError(f"ACL Timer capture failed with code {status}")

    if directory is None:
        case.enqueue_batch()
    else:
        check(acl.aclrtMallocHost(ct.byref(host), size))
        raw = case.enqueue_timer(capacity=shape[2]-2)
        if tuple(raw.shape) != shape:
            raise ValueError(f"unexpected Timer shape {raw.shape}")
        check(acl.aclrtMemcpyAsync(host, size, ptr(raw.data_ptr()), size, 2, stream))
    check(acl.aclrtLaunchHostFunc(stream, finished, None))
    # Host-side export is dispatched only by the stream callback. There is
    # no NPU wait, blocking readback, or trailing synchronize in the batch.
    loop.run_forever()
    try:
        if directory is None:
            return
        data = np.ctypeslib.as_array(ct.cast(host, ct.POINTER(ct.c_int64)), shape=(size.value//8,))
        with (directory/f"rank{rank}.npy").open("xb") as output:
            np.save(output, data.reshape(shape))
    finally:
        loop.close()
        if host.value:
            check(acl.aclrtFreeHost(host))
