# ProductStudio Model

The high-quality background-removal model used by the Product Studio Android app. The app downloads it once, on first opening, and checks its SHA-256 before use.

| | |
|---|---|
| File | [`birefnet_lite_768.onnx`](https://github.com/RobbieUK1/ProductStudio-Model/releases/download/v1/birefnet_lite_768.onnx) (release v1) |
| Size | 92,155,022 bytes |
| SHA-256 | `81ae9c20e80cdefa07777c833403f3a29c7db8e29bc6374590660ddb13cd46e3` |
| Model | [BiRefNet-lite](https://huggingface.co/ZhengPeng7/BiRefNet_lite) by Peng Zheng et al. ([paper](https://arxiv.org/abs/2401.03407), [code](https://github.com/ZhengPeng7/BiRefNet)) |
| Licence | MIT (see [LICENSE](LICENSE), from the BiRefNet project) |

## What was changed

Only the file format. The weights are the authors' published BiRefNet-lite weights, unchanged apart from storage precision:

1. [`tools/export_birefnet.py`](tools/export_birefnet.py) exports the model to ONNX (opset 17) with a fixed 768 × 768 input and a sigmoid on the output. torchvision's deformable convolution has no ONNX export, so it is replaced by an equivalent built from `grid_sample` and a matrix multiply (checked against torchvision: max difference about 6e-5).
2. [`tools/fp16_weights.py`](tools/fp16_weights.py) stores the weights as 16-bit floats, widened back to 32-bit when the model loads. Masks match the 32-bit export with an IoU of 0.9998.

**Input:** `input_image`, float32 `[1, 3, 768, 768]`, RGB scaled to 0–1 then normalised with ImageNet mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225).
**Output:** `output_image`, float32 `[1, 1, 768, 768]`, foreground probability 0–1.
