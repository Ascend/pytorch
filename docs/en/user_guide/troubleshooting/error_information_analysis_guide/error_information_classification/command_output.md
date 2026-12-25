# Command Output

Command output usually contains a large amount of information. Many components output error information on the screen, which can be roughly divided into the following categories:

- Python call stacks and exception information
- TorchNPU error codes
- CANN software error codes
- Error information from the native framework

## Python Call Stacks and Exception Information

When a Python error occurs, the call stack at that time is printed on the screen. You can view the call stack of the Python application by searching for the keyword "Traceback". If multiple call stacks exist, view the first Traceback first, as shown in [Figure 1](#viewing-the-python-application-call-stack).

**Figure 1** Viewing the Call Stack of a Python Application <a id="viewing-the-python-application-call-stack"></a>  
![Traceback call stack printed on the screen when a Python error occurs; the last call stack is on the set_autocast_enabled interface of TorchNPU](../../../../figures/viewing_stack_information_python_applications.png)

In the preceding command output example, you can see that the last call stack is on the `set_autocast_enabled` interface of TorchNPU. Generally, you can submit an issue on the [Ascend Community](https://gitcode.com/Ascend/pytorch/issues) for help.

If the last call stack is on native PyTorch, trace up the call stack to find an Ascend-related call stack. If the entire call stack contains no Ascend-related call stack, check whether the model training script itself is faulty.

## TorchNPU Error Codes

During model training, the printed error code information may vary depending on the scenario, mode, and fault cause. Therefore, locate the fault by combining the specific error information with plog logs and other information. For details about TorchNPU error codes, see [Error Code Description](../../error_code_description/_menu_error_code_description.md).

Error codes are displayed in the command output in the following format:

\[ERROR\] \[%s\] \(PID:\[%s\], Device:\[%s\], RankID:\[%s\]\) ERR\[%s\]\[%s\] \[%s\] \[%s\]

## CANN Software Error Codes

Because the scenario, use case, and fault cause vary, the printed error code information differs. Therefore, in the examples, the \[%s\] variable is used to replace the actual printed logs, and the actual logs replaced by \[%s\] are subject to the screen output. For details about CANN software error codes, see the "[Error Code Reference](https://gitcode.com/cann/docs/blob/9.2.0/docs/en/troubleshooting/error_code_desc.md)" section in *CANN Fault Handling*.

For example, error code E10035 is represented in the manual as follows:

E10035: \[PID: _xxxxxx_\]  _timestamp_  The \[--dynamic\_batch\_size\], \[--dynamic\_image\_size\], or \[--dynamic\_dims\] argument has  \[%s\] profiles, which is less than the minimum \[%s\].

As shown in [Figure 2](#cann-software-error-code-display-example), the output contains both a Python call stack error and the TorchNPU error code (ERR00100) as well as the CANN software error code (EZ3002). You can see that the CANN software error code is at the front of the example, so pay main attention to its error information. From the error information, you can see that an unsupported operator exists. Generally, you can collect logs and click [Link](https://www.hiascend.com/support) to contact technical support.

**Figure 2** Example of CANN Software Error Code Display <a id="cann-software-error-code-display-example"></a>  
![Mixed error display example: the CANN software error code EZ3002 is at the front, followed by the TorchNPU error code ERR00100 and the Python call stack](../../../../figures/CANN_software_error_code.png "Example of CANN Software Error Code Display")

## Error Information from the Native Framework

Check whether the Python call stack involves error information from the native framework, similar to the following command output (using PyTorch 2.1.0 as an example). You can click [Link](https://github.com/pytorch/pytorch/issues) to obtain more technical support.

```Python
import torch
t1 = torch.tensor([[1, 2], [3, 4]],dtype=torch.bfloat16)
t2 = torch.tensor([2, 3],dtype=torch.bfloat16)
torch.isin(t1, t2)
Traceback (most recent call last):
  File "<stdin>", line 1, in <module>
RuntimeError: Unsupported input type encountered for isin(): BFloat16
```
