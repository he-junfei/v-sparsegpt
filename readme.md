# auto_agtq_parallel

## Overview

This project is adapted from [auto_gptq v0.8.0](https://github.com/AutoGPTQ/AutoGPTQ/tree/v0.8.0) and supports distributing network layers across multiple GPUs for parallel quantization, saving time.

## Installation


```bash
pip install -r requirements.txt
```

For auto_gptq, simply use the source code in this directory—adapted from auto_gptq v0.8.0. Since it’s only used for model quantization, there’s no need for a compiled version to accelerate inference.

## Quick Start

1. **Layer Splitting**  
   The first step for layer parallel quantization is to split the network into individual layers, storing each layer and its corresponding inputs separately. Run the following command:
   ```bash
   python split.py
   ```

2. **Parallel Quantization**
    Next, perform parallel quantization across multiple GPUs using multi-processing. For example, if you have GPUs with IDs 0, 1, 2, and 3, execute:
    ```bash
    chmod +x ./run_quantization.sh
    ./run_quantization.sh 0 1 2 3
    ```

3. **Merge Quantized Layers**
    Finally, merge the quantized layers back together to form the final quantized model and save it by running:
    ```bash
    python merge.py
    ```

## Arguments 
Typically, you only need to modify the parameters related to the model path.

### arguments for split.py

| Argument                 | Type      | Default                                                       | Description                                                                 |
|--------------------------|-----------|---------------------------------------------------------------|-----------------------------------------------------------------------------|
| `--model_path`           | `str`     | `/data/hefly/deepseek/models/DeepSeek-V2-Coder-236B/`         | Path to the pretrained model directory                                       |
| `--cal_data_json_file`   | `str`     | `./merged.json`                                               | Path to the JSON file containing the calibration dataset                     |
| `--attn_bits`            | `int`     | `4`                                                           | Number of bits for attention quantization                                    |
| `--mlp_bits_2`           | `int`     | `4`                                                           | Number of bits for the second MLP quantization stage                         |
| `--mlp_bits_3`           | `int`     | `4`                                                           | Number of bits for the third MLP quantization stage                          |
| `--bits`                 | `int`     | `4`                                                           | Global number of bits for quantization                                       |
| `--group_size`           | `int`     | `128`                                                         | Group size to use for block quantization                                     |
| `--damp_percent`         | `float`   | `0.01`                                                        | Damping factor percentage                                                    |
| `--desc_act`             | `flag`    | `False`                                                       | Enable descending activation (higher accuracy but slower inference)          |
| `--static_groups`        | `flag`    | `False`                                                       | Enable static grouping for quantization                                      |
| `--sym`                  | `flag`    | `False`                                                       | Enable symmetric quantization                                                |
| `--true_sequential`      | `flag`    | `False`                                                       | Enable true sequential quantization                                          |
| `--max_len`              | `int`     | `1024`                                                        | Maximum token sequence length (will truncate longer sequences)               |
| `--seed`                 | `int`     | `42`                                                          | Random seed for shuffling the dataset                                         |
| `--sample_size`          | `int`     | `128`                                                         | Number of samples to draw from the dataset                                   |
| `--save_dir`             | `str`     | `split_layers_236B`                                           | Directory where split layers and inputs will be saved                        |
| `--batch_size`           | `int`     | `2`                                                           | Batch size for splitting and saving layers                                   |

### arguments for run_quantization.sh

Global Configuration Variables

| Variable               | Default                                                                          | Description                                                                    |
| ---------------------- | -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| `TOTAL_LAYER_NUM`      | `60`                                                                             | Total number of layers to quantize.                                            |
| `YAML_CONFIG`          | `"quantization_parameters_layers_236B.yaml"`                                     | Path to the per-layer quantization parameters YAML file.                       |
| `SPLIT_DIR`            | `"split_layers_236B"`                                                            | Directory containing the split layer tensors and input data.                   |
| `SAVE_DIR`             | `"quantized_layers_deepseekv2_236B"`                                             | Directory where the quantized layer outputs will be saved.                     |
| `CONFIG_MODULE_PATH`   | `"/data/hefly/deepseek/models/DeepSeek-V2-Coder-236B/configuration_deepseek.py"` | File path to the `configuration_deepseek.py` module required for model import. |
| `MODELING_MODULE_PATH` | `"/data/hefly/deepseek/models/DeepSeek-V2-Coder-236B/modeling_deepseek.py"`      | File path to the `modeling_deepseek.py` module required for model import.      |


Default Quantization Parameters

| Variable          | Default             | Description                                                      |
| ----------------- | ------------------- | ---------------------------------------------------------------- |
| `ATTN_BITS`       | `4`                 | Number of bits for attention quantization.                       |
| `MLP_BITS_2`      | `2`                 | Number of bits for the second-stage MLP quantization.            |
| `MLP_BITS_3`      | `3`                 | Number of bits for the third-stage MLP quantization.             |
| `BITS`            | `4`                 | Global bit-width for quantization.                               |
| `GROUP_SIZE`      | `128`               | Group size for block-wise quantization.                          |
| `DAMP_PERCENT`    | `0.01`              | Damping factor percentage for quantization.                      |
| `DESC_ACT`        | `--desc_act`        | If set, enables descending activation (higher accuracy, slower). |
| `STATIC_GROUPS`   | (empty)             | If set to `--static_groups`, enables static grouping.            |
| `SYM`             | `--sym`             | If set, enables symmetric quantization.                          |
| `TRUE_SEQUENTIAL` | `--true_sequential` | If set, enables true sequential quantization.                    |

### arguments for merge.py


| Argument                   | Type    | Default                                                                                                                   | Description                                                   |
|----------------------------|---------|---------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------|
| `--pretrained_model_dir`   | `str`   | `/data/hefly/deepseek/models/DeepSeek-V2-Coder-236B/`                                                                     | Path to the original pretrained model directory               |
| `--quantized_model_dir`    | `str`   | `/data/lyh/quant_models/DeepSeek-V2-Coder-236B-Parallel-GPTQ-Int2-INT3-INT4/`                                             | Directory where the final quantized model will be saved       |
| `--quantized_layers_dir`   | `str`   | `quantized_layers_deepseekv2_236B`                                                                                        | Directory containing per-layer quantized files                |
| `--total_layers`           | `int`   | `60`                                                                                                                      | Total number of layers in the model                           |
| `--attn_bits`              | `int`   | `4`                                                                                                                       | Number of bits for attention quantization                     |
| `--mlp_bits_2`             | `int`   | `2`                                                                                                                       | Number of bits for the second MLP quantization stage          |
| `--mlp_bits_3`             | `int`   | `3`                                                                                                                       | Number of bits for the third MLP quantization stage           |
| `--bits`                   | `int`   | `4`                                                                                                                       | Global number of bits for quantization                        |
| `--group_size`             | `int`   | `128`                                                                                                                     | Group size for block-wise quantization                        |
| `--damp_percent`           | `float` | `0.01`                                                                                                                    | Damping factor percentage                                     |
| `--desc_act`               | `flag`  | `False`                                                                                                                   | Enable descending activation (higher accuracy, slower)        |
| `--static_groups`          | `flag`  | `False`                                                                                                                   | Enable static grouping                                        |
| `--sym`                    | `flag`  | `False`                                                                                                                   | Enable symmetric quantization                                 |
| `--true_sequential`        | `flag`  | `False`                                                                                                                   | Enable true sequential quantization                           |
| `--device_map`             | `str`   | `auto`                                                                                                                    | Device map for model loading (e.g., `auto`, `cuda:0`, etc.)   |
