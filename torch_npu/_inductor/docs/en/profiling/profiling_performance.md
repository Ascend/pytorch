# Model Performance Analysis

For Inductor performance tuning methods, refer to the PyTorch official documentation, [Profiling to understand torch.compile performance](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_profiling_torch_compile.html). The `torch.profiler.profile()` needs to be adapted according to the related `TorchNPU` interfaces. For the adaptation method, refer to [Ascend PyTorch Tuning Tools](https://www.hiascend.com/document/detail/zh/canncommercial/850/devaids/Profiling/atlasprofiling_16_0033.html).

For example, the `ModelWithBreaks` use case in the Torch community can be adapted as follows. The adapted code is as follows:

```python
import torch
import torch._dynamo
import torch_npu
# user can switch between cuda and npu
device = 'npu'

class ModelWithBreaks(torch.nn.Module):
    def __init__(self):
        super().__init__()
        def create_sequential():
            return torch.nn.Sequential(
                torch.nn.Linear(128, 128),
                torch.nn.ReLU(),
                torch.nn.Linear(128, 128),
                torch.nn.ReLU(),
            )
        self.mod1 = create_sequential()
        self.mod2 = create_sequential()
        self.mod3 = create_sequential()
        self.mod4 = create_sequential()

    def forward(self, inp):
        mod1 = self.mod1(inp)
        torch._dynamo.graph_break()
        mod2 = self.mod2(mod1)
        torch._dynamo.graph_break()
        mod3 = self.mod3(mod2)
        torch._dynamo.graph_break()
        mod4 = self.mod4(mod3)
        return mod4

model = ModelWithBreaks().to(device)
inputs = [torch.randn((128, 128), device=device) for _ in range(10)]

model_c = torch.compile(model)

def fwd(inp):
    out = model_c(inp)
    return out

# warm up
fwd(inputs[0])

print("start profiling...")
with torch_npu.profiler.profile() as prof:
    for i in range(1, 4):
        fwd(inputs[i])
        prof.step()

prof.export_chrome_trace("trace_break.json")
```

During profiling, you can observe the Torch-Compiled Region and CompiledFunction corresponding to the official sample.
![Profiling timeline: correspondence between the Torch-Compiled Region and CompiledFunction in the ModelWithBreaks sample](./trace.drawio.svg)
