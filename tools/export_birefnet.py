"""Export BiRefNet_lite to ONNX at a fixed smaller input size.

Usage: python -I export.py <birefnet_src_dir> <out_dir> <size> [<size> ...]
torchvision's deform_conv2d has no ONNX export, so it is replaced by an equivalent built from
grid_sample + matmul (checked against torchvision numerically before exporting).
"""
import importlib.util, sys, os, types
import torch, torch.nn.functional as F
import torchvision.ops

src, out_dir, sizes = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]]


def deform_conv2d_gs(input, offset, weight, bias=None, stride=(1, 1), padding=(0, 0), dilation=(1, 1), mask=None):
    sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = (padding, padding) if isinstance(padding, int) else padding
    dh, dw = (dilation, dilation) if isinstance(dilation, int) else dilation
    n, c, h, w = input.shape
    cout, cin, kh, kw = weight.shape
    k = kh * kw
    ho, wo = offset.shape[2], offset.shape[3]
    # Base sampling positions for every output pixel and kernel tap: (k, ho, wo)
    ys = torch.arange(ho, dtype=input.dtype) * sh - ph
    xs = torch.arange(wo, dtype=input.dtype) * sw - pw
    ki = torch.arange(kh, dtype=input.dtype).repeat_interleave(kw) * dh
    kj = torch.arange(kw, dtype=input.dtype).repeat(kh) * dw
    base_y = ki.view(k, 1, 1) + ys.view(1, ho, 1)
    base_x = kj.view(k, 1, 1) + xs.view(1, 1, wo)
    off = offset.view(n, k, 2, ho, wo)
    py = base_y.unsqueeze(0) + off[:, :, 0]
    px = base_x.unsqueeze(0) + off[:, :, 1]
    gx = px * (2.0 / max(w - 1, 1)) - 1.0
    gy = py * (2.0 / max(h - 1, 1)) - 1.0
    grid = torch.stack((gx, gy), dim=-1).view(n, k * ho, wo, 2)
    sampled = F.grid_sample(input, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
    sampled = sampled.view(n, c, k, ho, wo)
    if mask is not None:
        sampled = sampled * mask.view(n, 1, k, ho, wo)
    cols = sampled.reshape(n, c * k, ho * wo)
    out = torch.matmul(weight.reshape(cout, cin * k), cols).view(n, cout, ho, wo)
    if bias is not None:
        out = out + bias.view(1, cout, 1, 1)
    return out


# --- check the replacement against torchvision
torch.manual_seed(0)
for ks, pad in ((3, 1), (1, 0), (7, 3)):
    x = torch.randn(1, 8, 20, 24)
    off = torch.randn(1, 2 * ks * ks, 20, 24) * 2
    m = torch.sigmoid(torch.randn(1, ks * ks, 20, 24)) * 2
    wt = torch.randn(5, 8, ks, ks); b = torch.randn(5)
    ref = torchvision.ops.deform_conv2d(x, off, wt, b, padding=pad, mask=m)
    mine = deform_conv2d_gs(x, off, wt, b, padding=pad, mask=m)
    print(f'deform check k={ks}: max abs diff {(ref - mine).abs().max().item():.2e}')

# --- load the model code and weights
pkg = types.ModuleType('brn'); pkg.__path__ = [src]; sys.modules['brn'] = pkg
spec = importlib.util.spec_from_file_location('brn.birefnet', os.path.join(src, 'birefnet.py'))
mod = importlib.util.module_from_spec(spec); sys.modules['brn.birefnet'] = mod
spec.loader.exec_module(mod)
mod.deform_conv2d = deform_conv2d_gs
model = mod.BiRefNet(bb_pretrained=False)
from safetensors.torch import load_file
missing, unexpected = model.load_state_dict(load_file(os.path.join(src, 'model.safetensors')), strict=False)
print('missing', len(missing), 'unexpected', len(unexpected))
model.eval()


class Wrapped(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        return torch.sigmoid(self.m(x)[-1])


wm = Wrapped(model).eval()
os.makedirs(out_dir, exist_ok=True)
for s in sizes:
    dst = os.path.join(out_dir, f'birefnet_lite_{s}.onnx')
    with torch.no_grad():
        torch.onnx.export(wm, torch.randn(1, 3, s, s), dst, input_names=['input_image'],
                          output_names=['output_image'], opset_version=17, dynamo=False)
    print('exported', dst, os.path.getsize(dst) // 1_000_000, 'MB')
