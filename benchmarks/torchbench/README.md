# Torchbenchmark

## Overview

To evaluate graph-mode capability, the pytorch community provides, on the CI HUD, the acceleration results of graph mode applied to multiple models in the torchbench and huggingface repositories. Referencing the community implementation, benchmarks provides support for a set of specified models. Follow this README to run NPU graph-mode tests.

## Torchbench

## Prepare the Environment

1. Download the pytorch source code

    ```shell
    git clone https://gitcode.com/Ascend/pytorch.git
    cd pytorch
    ```

2. Go to the `benchmarks/torchbench` directory and install the dependency packages in requirements.txt

    ```shell
    cd benchmarks/torchbench
    pip install -r requirements.txt
    ```

3. Install torch and torch_npu

    ```shell
    pip install torch torch_npu
    ```

4. Install triton-ascend (required when using the triton backend)

    ```shell
    pip install triton-ascend
    ```

5. Install torch_mlir and akg (required when using the mlir or akg backend)

    torch_mlir download URL:

    ```text
    https://repo.oepkgs.net/ascend/pytorch/vllm/torch/Torch-MLIR/
    ```

    akg download URL:

    ```text
    https://repo.mindspore.cn/mindspore/akg/newest/scheduler/
    ```

    After the download completes, install them:

    ```shell
    pip install torch_mlir
    pip install akg
    ```

6. In the `benchmarks/torchbench` directory, download the pytorch/benchmark source code and switch to the specified commit id

    ```shell
    git clone https://github.com/pytorch/benchmark.git --depth=1
    cd benchmark
    git fetch --depth 1 origin fb14629994956c16d27c7a9940c5f081afbf68dc
    git checkout fb14629994956c16d27c7a9940c5f081afbf68dc
    cd ..
    ```

For the Python dependencies required by newly added models, see `requirements.txt` in this directory. Keep the rest of the environment preparation steps unchanged.

## Prepare the Dataset

`TORCHBENCH_DATA_PATH` specifies the TorchBench data directory. PTA uses it to override TorchBench's `DATA_PATH` so that models using that directory can locate data; it does not download data or change model computation. When it is not set, the default TorchBench directory is used. A few datasets use fixed paths; see the special note in step 3.

1. Some models require a small number of datasets. The list is as follows:

    ```text
    INPUT_TARBALLS:
        # index file for S3 storage of the input data
        - Super_SloMo_inputs.tar.gz
        - pytorch_stargan_inputs.tar.gz
        - LearningToPaint_inputs.tar.gz
        - speech_transformer_inputs.tar.gz
        - coco128.tar.gz
        - Background_Matting_inputs.tar.gz
        - coco2017-minimal.tar.gz  # place in the specified path; see step 3
    # other data files
        - obs.pkl
        - sam_vit_h_4b8939.pth
        - truck.jpg
        - pizza.jpg
    ```

2. Use the following URLs to download the datasets

    ```text
    # access directly to download the datasets
    https://ossci-datasets.s3.amazonaws.com/torchbench/data/Super_SloMo_inputs.tar.gz
    https://ossci-datasets.s3.amazonaws.com/torchbench/data/pytorch_stargan_inputs.tar.gz
    https://ossci-datasets.s3.amazonaws.com/torchbench/data/LearningToPaint_inputs.tar.gz
    https://ossci-datasets.s3.amazonaws.com/torchbench/data/speech_transformer_inputs.tar.gz
    https://ossci-datasets.s3.amazonaws.com/torchbench/data/coco128.tar.gz
    https://ossci-datasets.s3.amazonaws.com/torchbench/data/Background_Matting_inputs.tar.gz
    https://ossci-datasets.s3.amazonaws.com/torchbench/data/coco2017-minimal.tar.gz
    https://ossci-datasets.s3.amazonaws.com/torchbench/models/drq/obs.pkl
    https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
    https://github.com/facebookresearch/segment-anything/raw/main/notebooks/images/truck.jpg
    https://ossci-assets.s3.us-east-1.amazonaws.com/2880px-Pizza-3007395.jpg
    https://ossci-datasets.s3.amazonaws.com/torchbench/models/maml_omniglot/batch.pt
    ```

3. Run the following commands in the `benchmarks/torchbench` directory. Put the downloaded files in the current directory and extract the datasets to `./dataset`; then use the `TORCHBENCH_DATA_PATH` environment variable to specify the dataset directory.

    ```shell
    # create the ./dataset directory
    mkdir -p ./dataset

    # extract the common datasets
    tar -xvzf Super_SloMo_inputs.tar.gz -C ./dataset
    tar -xvzf pytorch_stargan_inputs.tar.gz -C ./dataset
    tar -xvzf LearningToPaint_inputs.tar.gz -C ./dataset
    tar -xvzf speech_transformer_inputs.tar.gz -C ./dataset
    tar -xvzf coco128.tar.gz -C ./dataset
    tar -xvzf Background_Matting_inputs.tar.gz -C ./dataset

    # put other data files directly into the dataset directory
    cp obs.pkl sam_vit_h_4b8939.pth truck.jpg pizza.jpg ./dataset/

    # coco2017-minimal and MAML Omniglot use fixed paths and are not placed in ./dataset
    mkdir -p benchmark/torchbenchmark/data/.data
    tar -xvzf coco2017-minimal.tar.gz -C benchmark/torchbenchmark/data/.data
    mkdir -p benchmark/torchbenchmark/models/maml_omniglot
    cp batch.pt benchmark/torchbenchmark/models/maml_omniglot/batch.pt

    # specify the data directory
    export TORCHBENCH_DATA_PATH="./dataset"
    ```

## Run Tests

1. Accuracy and end-to-end total time verification

    ```shell
    # without --only, all models in torchbench_models_list.txt run by default
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --iterations 50

    # with --only, run the specified model
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --only BERT_pytorch --iterations 50

    # with --model-list, run the models in a custom list
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --model-list /path/to/models.txt --iterations 50
    ```

    After running the commands above, the terminal prints the per-step "end-to-end time" of model execution (eager mode and graph mode), the per-step loss, the average "end-to-end time", and the accuracy comparison result between eager mode and graph mode (pass_accuracy or fail_accuracy).

    For inference-only models, even when `--training` is used, execution automatically switches to inference to avoid training initialization failing on models that do not support training.

2. Total compilation time verification

    ```shell
    # add --dump-compile-time to output the compilation time measurement after the model test finishes
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --iterations 50 --dump-compile-time
    ```

    After running the commands above, the terminal prints the operator compilation time in graph mode.

3. Total operator time verification

    Operator time verification requires enabling the profiler tool by adding the `--enable-profiler` parameter. When the level is not specified, this parameter uses `level0` by default. The default output path of the profiler results is `./profile`; to specify the output path, use the `--prof-output-path` parameter.

    ```shell
    # without specifying the profile output path
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --iterations 50 --enable-profiler

    # specify the profile output path
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --iterations 50 --enable-profiler --prof-output-path 'your/path/for/profile/output/'

    # specify the profile level
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --iterations 50 --enable-profiler=0
    ```

    An example of the directory structure under `./profile` is as follows. The `step_trace_time.csv` file records the per-step operator time of model execution (eager mode and graph mode).

    ```text
    ./profile
    ├── BERT_pytorch
    │   ├── compile
    │   │   └── localhost.localdomain_xxxx_ascend_pt
    │   │       └── ASCEND_PROFILER_OUTPUT
    |   |           └── step_trace_time.csv
    │   └── eager
    │       └── localhost.localdomain_xxxx_ascend_pt
    │           └── ASCEND_PROFILER_OUTPUT
    |               └── step_trace_time.csv
    | ······
    ```

4. Specify the execution mode

    TorchBench runs both eager and compile modes by default. Use `--execution-mode` to specify the execution mode. When it is set to `eager`, only eager warmup and latency measurement run, and no compiled model is built; when it is set to `both`, the default behavior is kept. The usage example is as follows:

    ```shell
    # measure eager performance only
    python3 torchbench.py --performance --training --float32 --backend inductor --iterations 50 --execution-mode eager

    # measure both eager and compile performance
    python3 torchbench.py --performance --training --float32 --backend inductor --iterations 50 --execution-mode both
    ```

5. Specify the NPU graph-mode backend

    The NPU graph-mode backend is currently specified with the `--npu-backend` parameter, which supports five modes: `mlir`, `dvm`, `akg`, `triton`, and `triton_experimental`. When it is not specified explicitly, the graph-mode backend with the largest end-to-end time speedup ratio is selected by default. `triton` corresponds to the default Triton backend, and `triton_experimental` corresponds to the standalone experimental Triton backend. The usage example is as follows:

    ```shell
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --only BERT_pytorch --iterations 50

    # use the triton_experimental backend
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend triton_experimental --only nvidia_deeprecommender --iterations 50 --disable-aclgraph --dynamic-shapes
    ```

    The `--mfusion` parameter can be used to enable the MFusion graph-operator fusion optimization, which works with different NPU graph-mode backends to further improve model performance. The usage example is as follows:

    ```shell
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --mfusion --only BERT_pytorch --iterations 50
    ```

6. Enable or disable aclgraph and specify its mode

    The NPU graph-mode backend currently enables aclgraph by default under static-shape conditions. To disable aclgraph, add the `--disable-aclgraph` parameter. This parameter also disables Triton cudagraphs and cudagraph_trees to avoid entering graph capture after aclgraph is disabled. The example is as follows:

    ```shell
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --only BERT_pytorch --iterations 50 --disable-aclgraph
    ```

    aclgraph supports two modes: `max-autotune` and `reduce-overhead`. The default is `reduce-overhead`. Use the `--aclgraph-mode` parameter to specify the aclgraph mode. The example is as follows:

    ```shell
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --only BERT_pytorch --iterations 50 --aclgraph-mode reduce-overhead
    ```

7. Specify dynamic shapes

    The NPU graph-mode backend currently runs static shapes by default. Use the `--dynamic-shapes` parameter to enable dynamic-shape mode, or use the `--dynamic-batch-only` parameter to enable dynamic shapes only for the batch axis of the input data. The examples are as follows:

    ```shell
    # enable dynamic-shape mode
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --only BERT_pytorch --iterations 50 --dynamic-shapes

    # enable dynamic shapes only for the batch axis of the input data
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --only BERT_pytorch --iterations 50 --dynamic-batch-only
    ```

8. Locate accuracy differences between eager and aot\_eager

    ```shell
    # without --only, all models in torchbench_models_list.txt run by default
    python3 torchbench.py --precision-checker --train --float32 --backend aot_eager

    # with --only, run the specified model
    python3 torchbench.py --precision-checker --train --float32 --backend aot_eager --only BERT_pytorch

    # with --model-list, run the models in a custom list
    python3 torchbench.py --precision-checker --train --float32 --backend aot_eager --model-list /path/to/models.txt
    ```

    After running the commands above, the terminal prints the accuracy comparison results of each module of the network model. The tool currently supports comparison between eager and aot_eager modes only.

## Results Display

1. Run the following command to test accuracy, compilation time, and end-to-end total time, and save the log:

    ```shell
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --iterations 50 --dump-compile-time 2>&1 | tee models.log
    ```

2. Run the following command to enable the profiler and obtain the total operator time:

    ```shell
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --iterations 50 --enable-profiler
    ```

3. Run the following command to obtain the model test results, which are output to the `./analysis.xlsx` file by default:

    ```shell
    python3 extract_log.py --log_file models.log
    ```

4. The basic content of the `./analysis.xlsx` file is as follows. It shows the model name, the accuracy comparison result between graph mode and eager mode, the operator compilation time (ms), the eager-mode end-to-end time (ms), the graph-mode end-to-end time (ms), the end-to-end time speedup ratio, the eager-mode operator time (ms), the graph-mode operator time (ms), and the operator time speedup ratio.

| model_name | accuracy | op_compile_time | eager_E2E_avg_time | compile_E2E_avg_time | E2E_speed_up_rate | eager_OP_avg_time | compile_OP_avg_time | OP_speed_up_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BERT_pytorch | pass_accuracy | 41055.906 | 48.49 | 20.26 | 2.393385982 | 20.399543 | 17.4955115 | 1.16598723 |

## HuggingFace

## Prepare the Environment

1. Download the pytorch source code

    ```shell
    git clone https://gitcode.com/Ascend/pytorch.git
    cd pytorch
    ```

2. Go to the `benchmarks/torchbench` directory and install the dependency packages in requirements.txt

    ```shell
    cd benchmarks/torchbench
    pip install -r requirements.txt
    ```

3. Install torch and torch_npu

    ```shell
    pip install torch torch_npu
    ```

4. Install triton-ascend (required when using the triton backend)

    ```shell
    pip install triton-ascend
    ```

5. Install torch_mlir and akg (required when using the mlir or akg backend)

    torch_mlir download URL:

    ```text
    https://repo.oepkgs.net/ascend/pytorch/vllm/torch/Torch-MLIR/
    ```

    akg download URL:

    ```text
    https://repo.mindspore.cn/mindspore/akg/newest/scheduler/
    ```

    After the download completes, install them:

    ```shell
    pip install torch_mlir
    pip install akg
    ```

## Run Tests

1. Specify the NPU graph-mode backend

    The NPU graph-mode backend is currently specified with the `--npu-backend` parameter, which supports five modes: `mlir`, `dvm`, `akg`, `triton`, and `triton_experimental`. `triton` corresponds to the default Triton backend, and `triton_experimental` corresponds to the standalone experimental Triton backend. The usage example is as follows:

    ```shell
    python3 huggingface.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --only AlbertForMaskedLM --iterations 50
    ```

    The `--mfusion` parameter can be used to enable the MFusion graph-operator fusion optimization, which works with different NPU graph-mode backends to further improve model performance. The usage example is as follows:

    ```shell
    python3 huggingface.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --mfusion --only AlbertForMaskedLM --iterations 50
    ```

2. Accuracy and end-to-end total time verification

    ```shell
    # without --only, all models in huggingface_models_list.txt run by default
    python3 huggingface.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --iterations 50

    # with --only, run the specified model
    python3 huggingface.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --only AlbertForMaskedLM --iterations 50
    ```

    After running the commands above, the terminal prints the per-step "end-to-end time" of model execution (eager mode and graph mode), the per-step loss, the average "end-to-end time", and the accuracy comparison result between eager mode and graph mode (pass_accuracy or fail_accuracy).

3. Total compilation time verification

    ```shell
    # add --dump-compile-time to output the compilation time measurement after the model test finishes
    python3 huggingface.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --iterations 50 --dump-compile-time
    ```

    After running the commands above, the terminal prints the operator compilation time in graph mode.

4. Total operator time verification

    Operator time verification requires enabling the profiler tool by adding the `--enable-profiler` parameter. The default output path of the profiler results is `./profile`; to specify the output path, use the `--prof-output-path` parameter.

    ```shell
    # without specifying the profile output path
    python3 huggingface.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --iterations 50 --enable-profiler

    # specify the profile output path
    python3 huggingface.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --iterations 50 --enable-profiler --prof-output-path 'your/path/for/profile/output/'
    ```

    An example of the directory structure under `./profile` is as follows. The `step_trace_time.csv` file records the per-step operator time of model execution (eager mode and graph mode).

    ```text
    ./profile
    ├── AlbertForMaskedLM
    │   ├── compile
    │   │   └── localhost.localdomain_xxxx_ascend_pt
    │   │       └── ASCEND_PROFILER_OUTPUT
    |   |           └── step_trace_time.csv
    │   └── eager
    │       └── localhost.localdomain_xxxx_ascend_pt
    │           └── ASCEND_PROFILER_OUTPUT
    |               └── step_trace_time.csv
    | ······
    ```

5. Enable or disable aclgraph and specify its mode

    The NPU graph-mode backend currently enables aclgraph by default under static-shape conditions. To disable aclgraph, add the `--disable-aclgraph` parameter. The example is as follows:

    ```shell
    python3 huggingface.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --only AlbertForMaskedLM --iterations 50 --disable-aclgraph
    ```

    aclgraph supports two modes: `max-autotune` and `reduce-overhead`. The default is `reduce-overhead`. Use the `--aclgraph-mode` parameter to specify the aclgraph mode. The example is as follows:

    ```shell
    python3 huggingface.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --only AlbertForMaskedLM --iterations 50 --aclgraph-mode reduce-overhead
    ```

## Results Display

1. Run the following command to test accuracy, compilation time, and end-to-end total time, and save the log:

    ```shell
    python3 huggingface.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --iterations 50 --dump-compile-time 2>&1 | tee models.log
    ```

2. Run the following command to enable the profiler and obtain the total operator time:

    ```shell
    python3 huggingface.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --iterations 50 --enable-profiler
    ```

3. Run the following command to obtain the model test results, which are output to the `./analysis.xlsx` file by default:

    ```shell
    python3 extract_log.py --log_file models.log
    ```

4. The basic content of the `./analysis.xlsx` file is as follows. It shows the model name, the accuracy comparison result between graph mode and eager mode, the operator compilation time (ms), the eager-mode end-to-end time (ms), the graph-mode end-to-end time (ms), the end-to-end time speedup ratio, the eager-mode operator time (ms), the graph-mode operator time (ms), and the operator time speedup ratio.

| model_name | accuracy | op_compile_time | eager_E2E_avg_time | compile_E2E_avg_time | E2E_speed_up_rate | eager_OP_avg_time | compile_OP_avg_time | OP_speed_up_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AlbertForMaskedLM | pass_accuracy | 58395.435 | 150.77 | 139.67 | 1.07794325 | 147.834943 | 136.9055115 | 1.0798731 |

## TIMM

## Prepare the Environment

1. Download the pytorch source code

    ```shell
    git clone https://gitcode.com/Ascend/pytorch.git
    cd pytorch
    ```

2. Go to the `benchmarks/torchbench` directory and install the dependency packages in requirements.txt

    ```shell
    cd benchmarks/torchbench
    pip install -r requirements.txt
    ```

3. Install torch and torch_npu

    ```shell
    pip install torch torch_npu
    ```

4. Install triton-ascend (required when using the triton backend)

    ```shell
    pip install triton-ascend
    ```

5. Install torch_mlir and akg (required when using the mlir or akg backend)

    torch_mlir download URL:

    ```text
    https://repo.oepkgs.net/ascend/pytorch/vllm/torch/Torch-MLIR/
    ```

    akg download URL:

    ```text
    https://repo.mindspore.cn/mindspore/akg/newest/scheduler/
    ```

    After the download completes, install them:

    ```shell
    pip install torch_mlir
    pip install akg
    ```

## Run Tests

1. Specify the NPU graph-mode backend

    The NPU graph-mode backend is currently specified with the `--npu-backend` parameter, which supports four modes: `mlir`, `dvm`, `akg`, and `triton`. The usage example is as follows:

    ```shell
    python3 timm_models.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --only adv_inception_v3 --iterations 50
    ```

    The `--mfusion` parameter can be used to enable the MFusion graph-operator fusion optimization, which works with different NPU graph-mode backends to further improve model performance. The usage example is as follows:

    ```shell
    python3 timm_models.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --mfusion --only adv_inception_v3 --iterations 50
    ```

2. Accuracy and end-to-end total time verification

    ```shell
    # without --only, all models in timm_models_list.txt run by default
    python3 timm_models.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --iterations 50

    # with --only, run the specified model
    python3 timm_models.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --only adv_inception_v3 --iterations 50
    ```

    After running the commands above, the terminal prints the per-step "end-to-end time" of model execution (eager mode and graph mode), the per-step loss, the average "end-to-end time", and the accuracy comparison result between eager mode and graph mode (pass_accuracy or fail_accuracy).

3. Total compilation time verification

    ```shell
    # add --dump-compile-time to output the compilation time measurement after the model test finishes
    python3 timm_models.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --iterations 50 --dump-compile-time
    ```

    After running the commands above, the terminal prints the operator compilation time in graph mode.

4. Total operator time verification

    Operator time verification requires enabling the profiler tool by adding the `--enable-profiler` parameter. The default output path of the profiler results is `./profile`; to specify the output path, use the `--prof-output-path` parameter.

    ```shell
    # without specifying the profile output path
    python3 timm_models.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --iterations 50 --enable-profiler

    # specify the profile output path
    python3 timm_models.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --iterations 50 --enable-profiler --prof-output-path 'your/path/for/profile/output/'
    ```

    An example of the directory structure under `./profile` is as follows. The `step_trace_time.csv` file records the per-step operator time of model execution (eager mode and graph mode).

    ```text
    ./profile
    ├── adv_inception_v3
    │   ├── compile
    │   │   └── localhost.localdomain_xxxx_ascend_pt
    │   │       └── ASCEND_PROFILER_OUTPUT
    |   |           └── step_trace_time.csv
    │   └── eager
    │       └── localhost.localdomain_xxxx_ascend_pt
    │           └── ASCEND_PROFILER_OUTPUT
    |               └── step_trace_time.csv
    | ······
    ```

5. Enable or disable aclgraph and specify its mode

    The NPU graph-mode backend currently enables aclgraph by default under static-shape conditions. To disable aclgraph, add the `--disable-aclgraph` parameter. The example is as follows:

    ```shell
    python3 timm_models.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --only adv_inception_v3 --iterations 50 --disable-aclgraph
    ```

    aclgraph supports two modes: `max-autotune` and `reduce-overhead`. The default is `reduce-overhead`. Use the `--aclgraph-mode` parameter to specify the aclgraph mode. The example is as follows:

    ```shell
    python3 timm_models.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --only adv_inception_v3 --iterations 50 --aclgraph-mode reduce-overhead
    ```

## Results Display

1. Run the following command to test accuracy, compilation time, and end-to-end total time, and save the log:

    ```shell
    python3 timm_models.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --iterations 50 --dump-compile-time 2>&1 | tee models.log
    ```

2. Run the following command to enable the profiler and obtain the total operator time:

    ```shell
    python3 timm_models.py --accuracy --cold-start-latency --train --float32 --backend inductor --npu-backend mlir --iterations 50 --enable-profiler
    ```

3. Run the following command to obtain the model test results, which are output to the `./analysis.xlsx` file by default:

    ```shell
    python3 extract_log.py --log_file models.log
    ```

4. The basic content of the `./analysis.xlsx` file is as follows. It shows the model name, the accuracy comparison result between graph mode and eager mode, the operator compilation time (ms), the eager-mode end-to-end time (ms), the graph-mode end-to-end time (ms), the end-to-end time speedup ratio, the eager-mode operator time (ms), the graph-mode operator time (ms), and the operator time speedup ratio.

| model_name | accuracy | op_compile_time | eager_E2E_avg_time | compile_E2E_avg_time | E2E_speed_up_rate | eager_OP_avg_time | compile_OP_avg_time | OP_speed_up_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adv_inception_v3 | pass_accuracy | 58395.435 | 113.26 | 56.3 | 2.011722913 | 80.118958 | 51.9484 | 1.54228108 |
