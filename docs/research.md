# Research

## The idea

Image generators usually take text, sketches and layouts through different encoders. FlowInOne tries a single form for all of them: draw every input as a picture, including symbols and text, and let one flow-matching generator work from that picture. For example, the instruction "remove grass" would be drawn as a checked box with a label, and a sketched tree and an arrow as shapes on the same canvas.

A flow-matching generator learns a velocity that moves a noise image toward a clean image along a straight path, `x_t = (1 - t) * x0 + t * noise`. At generation time it starts from noise and takes small steps against the learned velocity; the code uses 50 (`x = x - v / 50`).

## What the repository shows

- A rasterizer that draws three kinds of symbols, an encoder, a U-Net, the straight-path loss and a Lightning training wrapper, in `src/sketch2dream/`.
- The U-Net does not run (see [Architecture](architecture.md#known-defects)), and it would ignore the encoded picture if it did. No model has been trained or sampled.
- There is no dataset, no checkpoint, no evaluation script and no recorded result.

## What the paper reports

The paper (`paper/FlowInOne-Young2026.pdf`, source `paper/main.tex`) describes a method with several parts that the code does not contain: separate encoders per modality, cross-attention fusion, a learned semantic-grounding module, BERT instruction embeddings and a geometry regulariser. It reports an FID of 18.7 and user-study ratings. None of these is reproduced here: no data, weights or evaluation code is in the repository. The paper carries a correction note on its first page.

## Related work

- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) (ICLR 2023): the training objective family the straight-path loss belongs to.
- Liu et al., [Flow Straight and Fast: Rectified Flow](https://arxiv.org/abs/2209.03003): straight-path transport between noise and data.
- Rombach et al., [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752).
- Isola et al., [Image-to-Image Translation with Conditional Adversarial Networks](https://arxiv.org/abs/1611.07004).
- Zhang, Rao and Agrawala, [Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543).

The code is not an implementation of any of these.
