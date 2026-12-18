"""Where a network runs. The same code on an NVIDIA card, on a Mac and on a machine without a GPU.

    pick_device()                 cuda if there is one, else mps (the GPU of a Mac), else cpu
    pick_dtype(device)            the number format a language model is loaded in on that device
    autocast_for('bf16', device)  mixed precision where the device has it, full precision where it has not

MEDGEMMA_TOOLS_DEVICE=cpu (or cuda, cuda:1, mps) in the environment chooses the device wherever the code names none.
torch is imported when these are called, so the rest of the package runs without it.
"""
import os
import warnings

ENVIRONMENT = 'MEDGEMMA_TOOLS_DEVICE'


def mps_available():
    import torch
    mps = getattr(torch.backends, 'mps', None)
    return bool(mps is not None and mps.is_available())


def pick_device(device=None):
    """The device as torch names it. Asked for one, that one; otherwise the environment's; otherwise the best there is.
    Nothing is assumed: a machine without a GPU gets the CPU."""
    import torch
    wanted = device if device is not None else os.environ.get(ENVIRONMENT) or 'auto'
    if str(wanted) != 'auto':
        return torch.device(wanted)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if mps_available():
        return torch.device('mps')
    return torch.device('cpu')


def computes_in(dtype, device):
    """whether the device can do arithmetic in the number format: tried on four numbers, never assumed"""
    import torch
    try:
        x = torch.ones(2, 2, dtype=dtype, device=device)
        return bool(torch.isfinite((x @ x).float().sum()).item())
    except Exception:                                # whatever the backend raises: not usable here
        return False


def pick_dtype(device):
    """The number format to load a language model in.

        cuda    bfloat16 (the format MedGemma 2 is published in; half the memory of float32); float16 on a card without it
        mps     bfloat16 where this Mac and this torch compute in it, else float32
        cpu     float32
    float16 is not chosen for a Mac: models of this family can overflow in it. It can be asked for (MedGemma(dtype=...))."""
    import torch
    device = torch.device(device)
    if device.type == 'cuda':
        supported = getattr(torch.cuda, 'is_bf16_supported', None)
        if supported() if supported else computes_in(torch.bfloat16, device):
            return torch.bfloat16
        warnings.warn('this card does not compute in bfloat16: the model is loaded in float16, in which models of this family can '
                      'overflow. Check its answers, or pass dtype=torch.float32 if the memory allows.', stacklevel=3)
        return torch.float16
    if device.type == 'mps':
        if computes_in(torch.bfloat16, device):
            return torch.bfloat16
        warnings.warn('this Mac or this version of torch does not compute in bfloat16 on the GPU: the model is loaded in float32, '
                      'which takes twice the memory. A newer macOS and torch may lift this.', stacklevel=3)
    return torch.float32


def autocast_for(autocast, device):
    """None; a function that opens the context; or 'bf16' / 'fp16' -> a function that opens mixed precision on the
    device. Where the device has no mixed precision in that format the answer is None: the network then runs in full
    precision, slower and never wrong. The function is called anew for every sampled pass (torch_tools.mc_passes)."""
    if autocast is None or callable(autocast):
        return autocast
    import torch
    if autocast not in ('bf16', 'fp16'):
        raise ValueError("autocast: 'bf16', 'fp16', a function that opens the context, or None; got %r" % (autocast,))
    kind, dtype = torch.device(device).type, {'bf16': torch.bfloat16, 'fp16': torch.float16}[autocast]
    try:
        with warnings.catch_warnings(record=True) as said:      # torch does not raise for a format it lacks: it warns and switches autocast off
            warnings.simplefilter('always')
            with torch.autocast(device_type=kind, dtype=dtype):
                pass
        usable = not said
    except Exception:
        usable = False
    if not usable:
        warnings.warn('no mixed precision (%s) on %s here: the network runs in full precision' % (autocast, kind), stacklevel=3)
        return None
    return lambda: torch.autocast(device_type=kind, dtype=dtype)
