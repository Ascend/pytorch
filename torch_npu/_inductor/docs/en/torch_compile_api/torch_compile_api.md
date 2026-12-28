# torch.compile API Details

## Usage Guide

Interface prototype:

```python
def compile(model, *, fullgraph = False, dynamic = None, backend = "inductor", mode = None, options = None, disable = False)
```

Parameter description:

- **model**: Required parameter. The model or function to compile.
- **fullgraph**: Optional parameter. Whether to force whole-graph compilation. The default value is False.
- **dynamic**: Optional parameter. Whether dynamic shape compilation is required. The default value is None.
- **backend**: Optional parameter. The compilation backend, which supports inductor and npugraphs. The default value is inductor.
- **mode**: Optional parameter. The compilation mode, which currently supports None (default value) and "reduce-overhead".
- **options**: Optional parameter. Compilation options. The following are currently supported:
  - triton.cudagraphs
  - trace.enabled
  - [enable_shape_handling](../feature/dynamicshape/shapehandling.md) (shape handling feature switch; see the feature introduction page for details)

- **disable**: Optional parameter. Whether to disable the torch.compile capability. The default value is False.

For details about this interface, refer to the native [torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html).

## Usage Sample

- Inductor backend torch.compile\(backend="inductor"\) sample:

    ```Python
    import torch
    import torch_npu
    import torch.nn as nn
    
    # 1. Define a simple model (such as an MLP)
    class SimpleMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(128, 256)
            self.fc2 = nn.Linear(256, 10)
    
        def forward(self, x):
            x = torch.relu(self.fc1(x))
            return self.fc2(x)
    
    # 2. Compile the model (the core line)
    model = SimpleMLP().npu()
    compiled_model = torch.compile(
        model,
        backend="inductor",  # specify the backend as Inductor
        mode="reduce-overhead"  # optimization strategy: reduce overhead
    )
    
    # 3. Normal training/inference (the usage is exactly the same as the original model)
    optimizer = torch.optim.Adam(compiled_model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(32, 128).npu()  # input tensor (batch_size=32)
    y = torch.randint(0, 10, (32,)).npu()
    

    for _ in range(100):  # iterative training

        output = compiled_model(x)
        loss = criterion(output, y)
    
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    ```
    