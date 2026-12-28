# PT2 Archive

## Introduction

PT2 Archive is the underlying packaging format of `.pt2` model files. When `torch.export.save` is called, the in-memory exported graph object (`ExportedProgram`) is packaged into a single `.pt2` file in this format, which internally contains the computation graph structure, weight parameters, metadata, and version identifier; it is later parsed and restored through `torch.export.load`.

The PT2 Archive format itself is hardware-independent, but the computation graph recorded in the file is bound to the device information at export time (including the device index and the operator implementation of the corresponding backend). Cross-device loading may cause device index or operator mismatch, so when using `torch.export`, it is recommended to follow the principle of "export on the same device and load on the same device".

## Application Scenarios

- **Decoupling training from deployment**: Export the model and save it as a `.pt2` file on the training side, and directly load and run it on the inference side.
- **Cross-process delivery**: The target process can execute by loading the `.pt2` file without introducing the original model definition code.
- **Model archiving**: Package and retain the computation graph of a fixed structure together with the weights for version backtracking and reproduction.

## Usage Guide

The following table summarizes the interfaces and rules involved in saving, loading, and artifact verification of `.pt2` files and their TorchNPU adaptation status. For complete usage of each item, see the corresponding community documentation.

| Interface or Capability | Purpose | Special Notes | Community Documentation |
| -- | -- | -- | -- |
| `torch.export.save` | Saves the exported graph object as a single `.pt2` file in PT2 Archive format. | The calling method is the same as the community version. | [torch.export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html) (serialization chapter) |
| `torch.export.load` | Reads a `.pt2` file and restores it to an executable exported graph object. | The calling method is the same as the community version. | [torch.export API Reference](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/api_reference.html) (save and load interface definitions) |
| Device consistency | Export, saving, and loading must be completed on the same NPU device index (for example, use `npu:0` consistently). | `.pt2` files generated on different devices are not guaranteed to be universal; it is recommended to complete export and loading directly on the target device. | [PT2 Archive Spec](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/pt2_archive.html) (artifact composition and metadata) |
| Artifact structure verification | Confirm the directory and file composition inside the `.pt2` file according to the specification. | Same as the community version. | [PT2 Archive Spec](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/pt2_archive.html) (artifact composition) |

## Usage Examples

Community examples usually demonstrate export and loading on CUDA within the same process. When migrating to TorchNPU, in addition to importing `torch_npu` and changing the device to NPU, ensure that saving and loading use the same device index.

The following example demonstrates exporting and saving a `.pt2` file on `npu:0`, and then loading and executing it in a new process:

```python
# producer.py: export, verify, and save as a .pt2 file
import torch
import torch_npu  # Register the NPU backend


class M(torch.nn.Module):
    def forward(self, x):
        return x * 2


device = torch.device("npu:0")
torch.npu.set_device(device)
model = M().to(device)
x = (torch.arange(64, dtype=torch.float32).reshape(8, 8) / 64).to(device)

ep = torch.export.export(model, (x,))
actual = ep.module()(x)
torch.npu.synchronize()
torch.testing.assert_close(actual.cpu(), (x * 2).cpu())
torch.export.save(ep, "model.pt2")
```

When loading and executing in a new process, the shape, data type, and NPU device index of the input tensors must be consistent with those at export time:

```python
# consumer.py: load and execute in a new process
import torch
import torch_npu  # Register the NPU backend

loaded = torch.export.load("model.pt2")
x = (torch.arange(64, dtype=torch.float32).reshape(8, 8) / 64).to("npu:0")
y = loaded.module()(x)
torch.npu.synchronize()
assert y.device == x.device
assert torch.equal(y.cpu(), x.cpu() * 2)
```

## Debugging and Verification

- **Verify device consistency**: After loading is complete, first confirm that the model and input tensors are on the same NPU device index.
- **Verify numerical accuracy**: Use fixed inputs to execute the loaded model and compare the output values to confirm that the file saving and restoration are lossless.
- **Troubleshoot loading errors**: If loading fails, check in turn whether the `.pt2` file is complete, whether the PyTorch versions of the saving and loading environments are consistent, and whether the NPU device index is consistent.

## Related Documentation

The following table lists the community documentation on the PT2 Archive format and serialization interfaces as a whole, which can be read in comparison with this chapter; for the specific rules involved, the relevant details have been given in the corresponding items of the "Usage Guide".

| Topic | Description | Community Documentation |
| -- | -- | -- |
| PT2 Archive specification | Directory composition and metadata of `.pt2` files | [PT2 Archive Spec](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/pt2_archive.html) |
| Serialization interfaces | Parameter and return value definitions of interfaces such as `save` and `load` | [torch.export API Reference](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/api_reference.html) |
