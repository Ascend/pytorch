# Version Compatibility

TorchNPU must be used together with specific versions of PyTorch, CANN, Python, and firmware and driver. The matching relationships between versions are maintained by the Ascend community. Use the recommended version combinations to ensure optimal compatibility and performance. Visit the [Version Compatibility Query Assistant](https://www.hiascend.com/developer/download/compatibility) to query the firmware and driver (Ascend HDK) versions that match the Ascend hardware and CANN version you use.

## Recommended Version Combination

|    Component    |               Recommended Version               |
|:--------:|:--------------------------------:|
| TorchNPU |              2.15.0.post1 (package version)             |
| PyTorch  |              2.15.0              |
|   CANN   |              9.3.X               |
|  Python  |     3.11 / 3.12 / 3.13 / 3.14    |

## TorchNPU Version Compatibility Table

The TorchNPU version and the TorchNPU package version in the following table use different naming rules:

- **TorchNPU version**: Identifies the release version of the product and uses a version number independent of PyTorch, such as `26.2.X` and `26.1.X`. A formal version usually uses three numbers, and a historical pre-release version contains the `RC` identifier, such as `6.0.RC3`. A TorchNPU product version can be used with multiple PyTorch versions, so multiple packages with different version numbers are released.
- **TorchNPU package version**: Based on the matched PyTorch version and usually takes the form of `{PyTorch version}` or `{PyTorch version}.postN`. `.postN` distinguishes subsequent releases of the package under the same PyTorch version, where `N` is the release sequence number and cannot be directly converted to the TorchNPU product version. A historical pre-release package may also contain the `rc` identifier. When you use `pip` to install or query `torch_npu`, use the package version number.

For example, when TorchNPU `26.2.X` is used with PyTorch `2.7.1`, the package version is `2.7.1.post11`; when it is used with PyTorch `2.13.0`, the package version is `2.13.0`. The mapping between the TorchNPU product version, the package version, and the dependency versions is defined in the following table.

The following is the matching relationship of the currently active versions:

> The package versions of 26.2.X and the matching scope of CANN `9.2.X` are defined in the [Release Notes](https://gitcode.com/Ascend/pytorch/releases).

| TorchNPU Version | TorchNPU Package Version | PyTorch Version | CANN Version |
|:---:|:---:|:---:|:---:|
| 26.3.0 | 2.15.0.post1 | 2.15.0 | CANN 9.3.0 |
| 26.3.0 | 2.14.0.post2 | 2.14.0 | CANN 9.3.0 |
| 26.3.0 | 2.13.0.post2 | 2.13.0 | CANN 9.3.0 |
| 26.3.0 | 2.12.0.post5 | 2.12.0 | CANN 9.3.0 |
| 26.3.0 | 2.11.0.post5 | 2.11.0 | CANN 9.3.0 |
| 26.3.0 | 2.10.0.post9 | 2.10.0 | CANN 9.3.0 |
| 26.2.0 | 2.14.0 | 2.14.0 | CANN 9.2.0 |
| 26.2.0 | 2.13.0 | 2.13.0 | CANN 9.2.0 |
| 26.2.0 | 2.12.0.post3 | 2.12.0 | CANN 9.2.0 |
| 26.2.0 | 2.11.0.post3 | 2.11.0 | CANN 9.2.0 |
| 26.2.0 | 2.10.0.post7 | 2.10.0 | CANN 9.2.0 |
| 26.2.0 | 2.9.0.post9 | 2.9.0 | CANN 9.2.0 |
| 26.2.0 | 2.7.1.post11 | 2.7.1 | CANN 9.2.0 |
| 26.1.1 | 2.12.0.post2 | 2.12.0 | CANN 9.1.X |
| 26.1.1 | 2.11.0.post2 | 2.11.0 | CANN 9.1.X |
| 26.1.1 | 2.10.0.post6 | 2.10.0 | CANN 9.1.X |
| 26.1.1 | 2.9.0.post8 | 2.9.0 | CANN 9.1.X |
| 26.1.1 | 2.7.1.post10 | 2.7.1 | CANN 9.1.X |
| 26.1.0 | 2.12.0 | 2.12.0 | CANN 9.1.0 |
| 26.1.0 | 2.11.0 | 2.11.0 | CANN 9.1.0 |
| 26.1.0 | 2.10.0.post4 | 2.10.0 | CANN 9.1.0 |
| 26.1.0 | 2.9.0.post6 | 2.9.0 | CANN 9.1.0 |
| 26.1.0 | 2.7.1.post8 | 2.7.1 | CANN 9.1.0 |
| 26.0.0 | 2.10.0 | 2.10.0 | CANN 9.0.0 |
| 26.0.0 | 2.9.0.post2 | 2.9.0 | CANN 9.0.0 |
| 26.0.0 | 2.8.0.post4 | 2.8.0 | CANN 9.0.0 |
| 26.0.0 | 2.7.1.post4 | 2.7.1 | CANN 9.0.0 |
| 7.3.0 | 2.9.0 | 2.9.0 | CANN 8.5.0 |
| 7.3.0 | 2.8.0.post2 | 2.8.0 | CANN 8.5.0 |
| 7.3.0 | 2.7.1.post2 | 2.7.1 | CANN 8.5.0 |
| 7.3.0 | 2.6.0.post5 | 2.6.0 | CANN 8.5.0 |
| 7.2.0 | 2.8.0 | 2.8.0 | CANN 8.3.RC1 |
| 7.2.0 | 2.7.1 | 2.7.1 | CANN 8.3.RC1 |
| 7.2.0 | 2.6.0.post3 | 2.6.0 | CANN 8.3.RC1 |
| 7.2.0 | 2.1.0.post17 | 2.1.0 | CANN 8.3.RC1 |
| 7.1.0 | 2.6.0 | 2.6.0 | CANN 8.2.RC1 |
| 7.1.0 | 2.5.1.post1 | 2.5.1 | CANN 8.2.RC1 |
| 7.1.0 | 2.1.0.post13 | 2.1.0 | CANN 8.2.RC1 |
| 7.0.0 | 2.5.1 | 2.5.1 | CANN 8.1.RC1 |
| 7.0.0 | 2.4.0.post4 | 2.4.0 | CANN 8.1.RC1 |
| 7.0.0 | 2.3.1.post6 | 2.3.1 | CANN 8.1.RC1 |
| 7.0.0 | 2.1.0.post12 | 2.1.0 | CANN 8.1.RC1 |
| 6.0.0 | 2.4.0.post2 | 2.4.0 | CANN 8.0.0 |
| 6.0.0 | 2.3.1.post4 | 2.3.1 | CANN 8.0.0 |
| 6.0.0 | 2.1.0.post10 | 2.1.0 | CANN 8.0.0 |

<details>
<summary>Click to expand historical versions (including EOL)</summary>

| TorchNPU Version | TorchNPU Package Version | PyTorch Version | CANN Version |
|:---:|:---:|:---:|:---:|
| 6.0.RC3 | 2.4.0 | 2.4.0 | CANN 8.0.RC3 |
| 6.0.RC3 | 2.3.1.post2 | 2.3.1 | CANN 8.0.RC3 |
| 6.0.RC3 | 2.1.0.post8 | 2.1.0 | CANN 8.0.RC3 |
| 6.0.RC2 | 2.3.1 | 2.3.1 | CANN 8.0.RC2 |
| 6.0.RC2 | 2.2.0.post2 | 2.2.0 | CANN 8.0.RC2 |
| 6.0.RC2 | 2.1.0.post6 | 2.1.0 | CANN 8.0.RC2 |
| 6.0.RC2 | 1.11.0.post14 | 1.11.0 | CANN 8.0.RC2 |
| 6.0.RC1 | 2.2.0 | 2.2.0 | CANN 8.0.RC1 |
| 6.0.RC1 | 2.1.0.post4 | 2.1.0 | CANN 8.0.RC1 |
| 6.0.RC1 | 1.11.0.post11 | 1.11.0 | CANN 8.0.RC1 |
| 5.0.0 | 2.1.0 | 2.1.0 | CANN 7.0.0 |
| 5.0.0 | 2.0.1.post1 | 2.0.1 | CANN 7.0.0 |
| 5.0.0 | 1.11.0.post8 | 1.11.0 | CANN 7.0.0 |
| 5.0.RC3 | 2.1.0.rc1 | 2.1.0 | CANN 7.0.RC1 |
| 5.0.RC3 | 2.0.1 | 2.0.1 | CANN 7.0.RC1 |
| 5.0.RC3 | 1.11.0.post4 | 1.11.0 | CANN 7.0.RC1 |
| 5.0.RC2.2 | 1.11.0.post3 | 1.11.0 | CANN 6.3.RC3.1 |
| 5.0.RC2.1 | 1.11.0.post2 | 1.11.0 | CANN 6.3.RC3 |
| 5.0.RC2 | 2.0.1.rc1 | 2.0.1 | CANN 6.3.RC2 |
| 5.0.RC2 | 1.11.0.post1 | 1.11.0 | CANN 6.3.RC2 |
| 5.0.RC2 | 1.8.1.post2 | 1.8.1 | CANN 6.3.RC2 |
| 5.0.RC1 | 1.11.0 | 1.11.0 | CANN 6.3.RC1 |
| 5.0.RC1 | 1.8.1.post1 | 1.8.1 | CANN 6.3.RC1 |
| 3.0.0 | 1.5.0.post8 | 1.5.0 | CANN 6.0.1 |
| 3.0.0 | 1.8.1 | 1.8.1 | CANN 6.0.1 |
| 3.0.0 | 1.11.0.rc2 (beta) | 1.11.0 | CANN 6.0.1 |
| 3.0.RC3 | 1.5.0.post7 | 1.5.0 | CANN 6.0.RC1 |
| 3.0.RC3 | 1.8.1.rc3 | 1.8.1 | CANN 6.0.RC1 |
| 3.0.RC3 | 1.11.0.rc1 (beta) | 1.11.0 | CANN 6.0.RC1 |
| 3.0.RC2 | 1.5.0.post6 | 1.5.0 | CANN 5.1.RC2 |
| 3.0.RC2 | 1.8.1.rc2 | 1.8.1 | CANN 5.1.RC2 |
| 3.0.RC1 | 1.5.0.post5 | 1.5.0 | CANN 5.1.RC1 |
| 3.0.RC1 | 1.8.1.rc1 | 1.8.1 | CANN 5.1.RC1 |
| 2.0.4 | 1.5.0.post4 | 1.5.0 | CANN 5.0.4 |
| 2.0.3 | 1.5.0.post3 | 1.8.1 | CANN 5.0.3 |
| 2.0.2 | 1.5.0.post2 | 1.5.0 | CANN 5.0.2 |

</details>

## PyTorch and Python Version Compatibility Table

|   PyTorch Version   |                           Python Version                           |
|:--------------:|:-------------------------------------------------------------:|
| PyTorch 2.15.0 |       Python 3.11, Python 3.12, Python 3.13, Python 3.14      |
| PyTorch 2.14.0 | Python3.10, Python3.11, Python 3.12, Python 3.13, Python 3.14 |
| PyTorch 2.13.0 | Python3.10, Python3.11, Python 3.12, Python 3.13, Python 3.14 |
| PyTorch 2.12.0 | Python3.10, Python3.11, Python 3.12, Python 3.13, Python 3.14 |
| PyTorch 2.11.0 | Python3.10, Python3.11, Python 3.12, Python 3.13, Python 3.14 |
| PyTorch 2.10.0 | Python3.10, Python3.11, Python 3.12, Python 3.13, Python 3.14 |
| PyTorch 2.9.0  |       Python3.10, Python3.11, Python 3.12, Python 3.13        |
| PyTorch 2.8.0  | Python3.9, Python3.10, Python 3.11, Python 3.12, Python 3.13  |
| PyTorch 2.7.1  | Python3.9, Python3.10, Python 3.11, Python 3.12, Python 3.13  |
| PyTorch 2.6.0  |              Python3.9, Python3.10, Python 3.11               |
| PyTorch 2.5.1  |              Python3.9, Python3.10, Python 3.11               |
| PyTorch 2.4.0  |         Python3.8, Python3.9, Python3.10, Python 3.11         |
| PyTorch 2.3.1  |         Python3.8, Python3.9, Python3.10, Python 3.11         |
| PyTorch 2.2.0  |               Python3.8, Python3.9, Python3.10                |
| PyTorch 2.1.0  |         Python3.8, Python3.9, Python3.10, Python 3.11         |
| PyTorch 1.11.0 |     Python3.7(>=3.7.5), Python3.8, Python3.9, Python3.10      |

## Hardware Support

TorchNPU supports the following Ascend product series:

|     Product Series      |
|:-------------:|
| Ascend 950DT products |
| Atlas A3 training products |
| Atlas A2 training products |
