# Model and verification notes

## Architecture and provenance

The classifier implements the spatial attention design used in the project's cell classification experiments, with a state layout compatible with the local extension of [STFlow](https://github.com/Graph-and-Geometric-Learning/STFlow) (upstream base commit `880c2eeaa64aaf64ffcd30f3c3278bdab4ab1dbe`). The implementation here is standalone PyTorch. Preserve upstream attribution when using this work. Pretrained models and third-party libraries are subject to their own terms.

1. Detect nuclei with [StarDist](https://github.com/stardist/stardist) on RGB pixels normalized channel-wise by the 1st and 99.8th percentiles, or supply registered positions. For small inputs the tile count is capped by image dimensions.
2. Rotate the RGB ROI 90 degrees counterclockwise. In full-slide pixel coordinates the mapping is `(x, y) → (y, width − 1 − x)`. Round before cropping, pad outside the image with white, normalize with ImageNet mean and standard deviation, and encode with frozen [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h). GPU embedding defaults to FP16 autocast with FP32 storage. Use `--fp32` to disable autocast.
3. Subtract the per-field coordinate mean. For each centre find eight nearest other centres by Euclidean distance. Neighbour indices are directed. Distance computations use query blocks to limit peak memory. The search is still quadratic in field size. Do not combine independent cores.
4. Project 1,536 features to 128 channels. In each of four spatial blocks, four attention heads use the centre query, neighbour keys, local geometry and differences in a 50-channel latent state. Geometry uses the four sign combinations of a 2D principal frame and the pair distance. Attention weights aggregate neighbour values and edge features. Residual updates and a feed-forward layer refine the embedding. The latent state starts at zero and is updated inside the network. A linear classification head with a hidden GELU layer reads the final embedding.
5. Apply softmax within each fold before aligning labels. The project ensemble has one nine-class fold and three ten-class folds. Preserve the full label union even when a class has no support in an evaluation cohort. Review flags are screening heuristics, not calibrated error probabilities.

## Checks performed during extraction

| Check | Result |
|---|---|
| Original vs independent classifier, one fold, 256 stored embeddings on the same CPU | Maximum absolute logit difference 0 |
| Original vs independent four-fold ensemble, 12,597 centres on the same CPU and neighbour indices | Maximum absolute probability difference 0 |
| CPU rerun vs archived GPU probabilities using the same embeddings | 12,590 of 12,597 predicted classes agreed (99.94%). Mean absolute probability difference 0.0000766, maximum 0.1672 |
| Three RGB crops from a level-zero pyramidal TIFF, CPU UNI2-h vs stored GPU mixed-precision embeddings | All cosine similarities above 0.999999 |

The cross-device differences were observed, not assigned to a single cause. Ties in the neighbour search and floating-point operations can differ across hardware. These are implementation checks on a limited sample, not measures of agreement with biological reference labels. The original classifier weights and data are not distributed here. Full slide inference was checked by stage rather than rerunning all samples.

The tests cover orientation, white padding, overlapping ROI ownership, TIFF pyramid reads, neighbour indexing, state-dict loading, fold alignment, historical coordinates, split validation and a synthetic train/predict smoke test. The smoke test uses a stub encoder. Training new weights uses one complete field per optimization step and requires patient-disjoint training and validation groups.
