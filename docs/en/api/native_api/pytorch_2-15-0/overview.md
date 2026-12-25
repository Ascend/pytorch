# Overview

This document describes the support status and constraints of the PyTorch 2.15.0 native APIs on Ascend NPU. For details on how to use the PyTorch 2.15.0 native APIs, see [PyTorch native documentation](https://docs.pytorch.org/docs/2.15/).

This support list is scoped to the APIs listed in the PyTorch 2.15.0 upstream documentation; the API support status for each product is determined by the test results of that version on the corresponding Ascend NPU product. APIs that are listed in the upstream documentation but not included in this list have not yet been verified on Ascend NPU. A few entries provide links to the upstream source code of the corresponding version.

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - The scope of this support list is based on the [PyTorch native documentation](https://docs.pytorch.org/docs/2.15/). APIs not listed in the native documentation are outside the scope of this list. APIs that exist in the native documentation but are not included in this list have not been verified yet. Use them with caution. We will update the document after the verification is complete.
> - Product support scope: This document only lists verified products.
