# PT2 Archive

## Introduction

PT2 Archive is the underlying packaging format of `.pt2` model files. When `torch.export.save` is called, the exported graph object (`ExportedProgram`) in memory is packaged into a single `.pt2` file according to this format, containing the computation graph structure, weight parameters, metadata, and version identifiers; it can later be parsed and restored with `torch.export.load`.

The PT2 Archive format itself is hardware-independent, but the computation graph recorded in the file is bound to the device information at export time (including the device index and the corresponding backend operator implementations). Loading across devices may result in device index or operator mismatches. Therefore, when using `torch.export`, it is recommended to follow the principle of "export on the same device, load on the same device".

## Application Scenarios

- **Decoupling training from deployment**: Complete model export on the training side and save it as a `.pt2` file; the inference side loads and runs it directly.
- **Cross-process delivery**: The target process does not need to include the original model definition code; it can execute by loading the `.pt2` file.
- **Model archiving**: Package and retain the computation graph and weights with a fixed structure, facilitating version rollback and reproduction.

## Usage Guide

The following table summarizes the interfaces and rules involved in saving, loading, and artifact verification of `.pt2` files, along with their TorchNPU adaptation status. For the complete usage of each item, refer to the corresponding community documentation.

| Interface or Capability | Function | Special Notes | Community Documentation |
| -- | -- | -- | -- |
| `torch.export.save` | Saves the exported graph object as a single `.pt2` file in the PT2 Archive format. | The calling convention is consistent with the community. | [torch.export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html) (serialization section) |
| `torch.export.load` | Reads a `.pt2` file and restores it to an executable exported graph object. | The calling convention is consistent with the community. | [torch.export API Reference](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/api_reference.html) (definitions of the save and load interfaces) |
| Device consistency | Export, saving, and loading must be performed on the same NPU device index (for example, uniformly using `npu:0`). | `.pt2` files generated on different devices are not guaranteed to be interchangeable; it is recommended to complete export and loading directly on the target device. | [PT2 Archive Spec](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/pt2_archive.html) (artifact composition and metadata) |
| Artifact structure check | Confirms the directory and file composition inside the `.pt2` file according to the specification. | Consistent with the community. | [PT2 Archive Spec](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/pt2_archive.html) (artifact composition) |

## Usage Examples

Community examples usually demonstrate export and loading based on CUDA in the same process. When migrating to TorchNPU, besides importing `torch_npu` and changing the device to NPU, you also need to ensure that saving and loading use the same device index.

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

When loading and executing in a new process, the shape, data type, and NPU device index of the input tensor must be consistent with those at export time:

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

- **Check device consistency**: After loading, first confirm that the model and input tensors are on the same NPU device index.
- **Verify numerical precision**: Execute the loaded model with fixed inputs and compare the output values to confirm that file saving and restoration are lossless.
- **Troubleshooting load errors**: If loading fails, check in order whether the `.pt2` file is complete, whether the PyTorch versions of the saving and loading environments match, and whether the NPU device indices match.

## Reference Documentation

The following table lists the overall community documentation on the PT2 Archive format and serialization interfaces, which can be read alongside this chapter for reference; the specific rules covered by the documents have their relevant details given in the corresponding entries under Usage Guide.

| Topic | Description | Community Documentation |
| -- | -- | -- |
| PT2 Archive specification | Directory composition and metadata of `.pt2` files | [PT2 Archive Spec](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/pt2_archive.html) |
| Serialization interfaces | Parameter and return value definitions of interfaces such as `save` and `load` | [torch.export API Reference](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/api_reference.html) |
