from torch_npu._init.patches.patch_manager import PatchManager


@PatchManager.register_patch("dynamo")
def apply_dynamo_methods_patch():
    from torch_npu._compat.inductor import register_npubin_cache_format
    from torch_npu.utils._dynamo import add_dynamo_methods

    add_dynamo_methods()
    # A fresh process imports the runtime cache before the first TE compilation.
    register_npubin_cache_format()
