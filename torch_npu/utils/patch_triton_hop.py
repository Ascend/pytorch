"""Fall through NPU autocast for user Triton higher-order operators."""


def _register_npu_triton_hop_autocast():
    # Objects stay on triton_kernel_wrap after upstream moved the registration
    # list into user_kernel_hop. Probe the attributes; a version cut lags the
    # file move and would miss the nightly in between.
    try:
        from torch._higher_order_ops.triton_kernel_wrap import (
            triton_kernel_wrapper_functional,
            triton_kernel_wrapper_mutation,
        )
    except ImportError:
        return
    from torch._C import DispatchKey

    for hop in (triton_kernel_wrapper_mutation, triton_kernel_wrapper_functional):
        hop.fallthrough(DispatchKey.AutocastPrivateUse1)
