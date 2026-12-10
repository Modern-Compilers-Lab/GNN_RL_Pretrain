# Weights

Both files are PyTorch `state_dict`s of the `GAT` policy/value network in `agent/policy_value_nn.py`
(embedding `concat_final_hidden_cell_state`, as in `config/config.yaml`).

| File | Content | sha256 |
|---|---|---|
| `pretrained_encoder.pt` | Starting point of RL training: the supervised-pretrained graph encoder. Same tensors as `pretrained_model_12.5k_dropout_L2_Regularization.pt` (branch `ablation_study`), with the policy (`π`) and value (`v`) head layers renamed to the layer indices of this network (`.3`→`.2`, `.6`→`.4`). | `9e30235e60d6bbdf402de7fb14ef5043c0dac7c0091522ddd3d9f9e726e2d33c` |
| `pearl_c2.pt` | Final RL policy: 1000 PPO updates from `pretrained_encoder.pt` with `config/c2/train.yaml`, training code of commit `0744e728e4d8`, on the c2 partition of the NYU Abu Dhabi Dalma cluster. All numbers in `results/` use this file. | `c12a5ca176e7f23b327e704babcaf2628171ae729f4599be38673fe18ef59c0f` |

Load:

```python
import torch
state = torch.load("weights/pearl_c2.pt", map_location="cpu")
model.load_state_dict(state)
```

Training setup of `pearl_c2.pt`:

| | |
|---|---|
| Algorithm | PPO, hyperparameters of the Pearl paper (Table 2): lr 1e-4, clip 0.3, γ 0.99, λ 0.95, value coefficient 2, entropy coefficient 0.1 → 0, batch 512, minibatch 64, 5 epochs; 1000 updates |
| Training programs | the 2.5k-program training set of the Pearl paper (dataset tag `2.5k`); the dataset is not part of this repository |
| Reward | log4 of the measured speedup of the schedule |
| Code generator during training | Tiramisu [`ef8659c6dbd7`](https://github.com/Tiramisu-Compiler/tiramisu/commit/ef8659c6dbd7b31e7d93e06df2a83d2b4bf31478) with Halide 14.0.0 (binary release `6b9ed2afd1d6`); conda-forge gcc 13.3.0-2 |
| Software | Python 3.10, PyTorch 2.5.1 (CPU), PyTorch Geometric 2.8.1, Ray 2.40.0 |
| Hardware | 50 nodes of the c2 partition of the NYU Abu Dhabi Dalma cluster (described in `results/README.md`), one Ray rollout worker per node, exclusive nodes |
