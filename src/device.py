"""Optional FP64 batch distance evaluation. Only a single idle GPU may be used."""

import os
import subprocess
import numpy as np

from .measure import compare
from .vq import nearest


def idle_devices():
    fields = "index,uuid,memory.used,utilization.gpu"
    lines = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        text=True,
    )
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        text=True,
    ).splitlines()
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    for line in lines.splitlines():
        index, uuid, memory, busy = map(str.strip, line.split(","))
        if visible is not None and not {index, uuid}.intersection(visible.split(",")):
            continue
        if memory == "0" and busy == "0" and uuid not in active:
            yield index, uuid


def single_device():
    chosen = next(idle_devices(), None)
    if not chosen:
        raise RuntimeError("no idle, visible GPU")
    index, uuid = chosen
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import torch

    if chosen not in idle_devices() or torch.cuda.device_count() != 1:
        raise RuntimeError("device availability changed")
    torch.set_num_threads(1)
    return torch, dict(
        index=int(index),
        name=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        idle_checks=2,
    )


def device_ids(torch, x, centers, size):
    ids = []
    for part in x.split(size):
        dist = part @ centers.T
        dist.mul_(-2)
        dist.add_(part.square().sum(1, keepdim=True))
        dist.add_(centers.square().sum(1))
        ids.append(dist.clamp_min_(0).argmin(1))
    return torch.cat(ids)


def gpu_sweep(torch, x, centers, reference):
    # Both sides start with FP64 inputs. Transfer mode copies the complete
    # input and codebook once per call, then returns all final indices.
    a, c = x.astype(float), centers.astype(float)
    hx, hc = torch.from_numpy(a), torch.from_numpy(c)
    dx, dc = hx.cuda(), hc.cuda()
    torch.cuda.synchronize()
    result = {}
    for size in (256, 1024, 4096):

        def cpu():
            return np.concatenate(
                [nearest(a[i : i + size], c) for i in range(0, len(a), size)]
            )

        def resident():
            output = device_ids(torch, dx, dc, size)
            torch.cuda.synchronize()
            return output

        def transfer():
            output = device_ids(torch, hx.cuda(), hc.cuda(), size).cpu()
            torch.cuda.synchronize()
            return output

        methods = dict(cpu=cpu, gpu_resident=resident, gpu_transfer=transfer)
        result[size] = compare(
            methods,
            dict.fromkeys(methods, reference),
            to_host=lambda r: r if isinstance(r, np.ndarray) else r.cpu().numpy(),
        )
    return result
