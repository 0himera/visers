"""Export exp3b_star_nano to VST1 and regenerate its two PyTorch parity oracles."""
import argparse
import copy
import io
import json
from pathlib import Path
import struct
import sys

sys.dont_write_bytecode = True  # The upstream Forge checkout is read-only.
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/stellate"
OUTPUTS = ("z", "z_inv", "z_eq", "z_style", "tokens")


def check_graph(model):
    assert [(f["num_chs"], f["reduction"]) for f in model.backbone.feature_info.get_dicts()] == [
        (24, 4), (48, 8), (96, 16), (192, 32),
    ]
    assert list(model.backbone.return_layers) == [f"stages_{i}" for i in range(4)]
    assert isinstance(model.backbone.stem_1, nn.ReLU6)
    assert model.last_hw == (4, 4) and model.mix_weights == (0.65, 0.175, 0.175)
    assert model.style_norm.normalized_shape == (336,) and model.style_norm.eps == 1e-5
    for head in (model.eq_head, model.style_head):
        assert isinstance(head[1], nn.GELU) and head[1].approximate == "none"


def layers(model):
    yield model.backbone.stem_0.conv
    for i, depth in enumerate((2, 2, 8, 3)):
        stage = getattr(model.backbone, f"stages_{i}")
        assert len(stage) == 1 + depth
        yield stage[0].conv
        for block in stage[1:]:
            for op in (block.dwconv, block.f1, block.f2, block.g, block.dwconv2):
                yield op.conv
    yield from (model.inv_f1, model.inv_f2, model.inv_out,
                model.tok_f1, model.tok_f2, model.tok_out,
                model.style_head[0], model.style_head[2],
                model.eq_head[0], model.eq_head[2])


def write_f32(stream, tensor):
    stream.write(tensor.detach().numpy().astype("<f4", copy=False).tobytes())


def pack(model, audit_w8):
    stream = io.BytesIO()
    stream.write(struct.pack("<4sI6f", b"VST1", 1, *model.data_mean, *model.data_std))
    exported = list(layers(model))
    assert set(exported) == {m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))}
    for layer, oracle in zip(exported, layers(audit_w8), strict=True):
        w = layer.weight
        if isinstance(layer, nn.Conv2d):
            ci, co, k, groups = layer.in_channels, layer.out_channels, w.shape[2], layer.groups
            assert layer.kernel_size == (k, k) and layer.dilation == (1, 1)
            assert layer.stride == ((2, 2) if k == 3 else (1, 1))
            assert layer.padding == (k // 2, k // 2)
            w = w.permute(2, 3, 1, 0)  # kernel y, kernel x, input within group, output
        else:
            ci, co, k, groups = layer.in_features, layer.out_features, 1, 1
            w = w.T
        w = w.reshape(-1, co)
        scale = w.abs().amax(dim=0).clamp_min(1e-8) / 127
        q = (w / scale).round().clamp(-127, 127).to(torch.int8).contiguous()
        decoded = (q.float() * scale).T
        if isinstance(layer, nn.Conv2d):
            decoded = decoded.reshape(co, k, k, ci // groups).permute(0, 3, 1, 2)
        torch.testing.assert_close(decoded, oracle.weight, rtol=0, atol=0)
        torch.testing.assert_close(layer.bias, oracle.bias, rtol=0, atol=0)
        stream.write(struct.pack("<4H", ci, co, k, groups))
        write_f32(stream, scale)
        write_f32(stream, layer.bias)
        stream.write(q.numpy().tobytes())
    for param in (model.style_norm.weight, model.style_norm.bias):
        write_f32(stream, param)
    return stream.getvalue()


def reference_outputs(model):
    frames = []
    for path in sorted(FIXTURES.glob("*.ppm")):
        header = b"P6\n128 128\n255\n"
        data = path.read_bytes()
        assert data.startswith(header) and len(data) == len(header) + 128 * 128 * 3
        rgb = torch.from_numpy(np.frombuffer(data[len(header):], np.uint8).copy())
        rgb = rgb.view(128, 128, 3).permute(2, 0, 1).float() / 255
        mean, std = (torch.tensor(v)[:, None, None] for v in (model.data_mean, model.data_std))
        frames.append(model.encode_lab(((rgb - mean) / std)[None]))
    assert frames
    return {key: torch.cat([frame[key] for frame in frames]) for key in OUTPUTS}


def save_reference(name, outputs):
    with (FIXTURES / f"{name}.bin").open("wb") as stream:
        for i in range(len(outputs["z"])):
            for key in OUTPUTS:
                write_f32(stream, outputs[key][i])


def verify_retrieval(source, models, include_native):
    from forge.lab.eval_suite import encode_rgb_indices
    from forge.v6_metrics import evaluate

    corpus = source / "artifacts/visers-data-v5/full-view"
    rgb = np.load(corpus / "rgb.npy", mmap_mode="r")
    manifest = json.loads((corpus / "manifest.json").read_text())["rows"]
    ids = np.array([i for i, row in enumerate(manifest) if row["split"] == "test"])
    rows = [manifest[i] for i in ids]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def score(name, embeddings):
        scores = {}
        for key, matrix in embeddings.items():
            res = evaluate(matrix, rows, "test")
            scores[key] = res["selection_score"]
            print(f"{len(rows)} test images {name} {key} selection_score={scores[key]:.9f}", flush=True)
        return scores

    results = {}
    for name, model in models.items():
        embeddings = encode_rgb_indices(model.to(device), rgb, ids, keys=("z", "z_inv"))
        results[name] = score(name, embeddings)

    if include_native:
        from visers import stellate

        # P6 transports the canonical bytes losslessly through the installed wheel.
        embeddings = {k: np.empty((len(ids), d), np.float32) for k, d in (("z", 256), ("z_inv", 128))}
        for start in range(0, len(ids), 256):
            chunk = ids[start:start + 256]
            frames = [b"P6\n128 128\n255\n" + rgb[i].tobytes() for i in chunk]
            fields = stellate.encode(frames, jobs=6)
            for k, matrix in embeddings.items():
                matrix[start:start + len(chunk)] = fields[k]
        results["rust"] = score("rust", embeddings)

    for name in results.keys() - {"fp32"}:
        for key, baseline in results["fp32"].items():
            if results[name][key] < baseline:
                raise ValueError(f"{name} {key} held-out selection score fell below FP32")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visers", type=Path, default=ROOT.parent / "visers")
    parser.add_argument("--verify-test", action="store_true", help="rerun held-out v6 retrieval")
    parser.add_argument("--verify-native", action="store_true",
                        help="include the installed visers.stellate wheel in the held-out comparison")
    args = parser.parse_args()
    sys.path.insert(0, str(args.visers.resolve() / "forge"))
    from forge.lab.models import StarFactoredNano
    from forge.v2_backbone_distill import fold_all_bn, quantize_weights_int8_per_channel

    torch.set_num_threads(1)
    model = StarFactoredNano(model_name="starnet_s1.in1k", pretrained=False).eval()
    checkpoint = args.visers / "artifacts/lab/exp3b_star_nano/best.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["arch"] == "star"
    model.load_state_dict(state["model"], strict=True)
    check_graph(model)
    folded = copy.deepcopy(model)
    fold_all_bn(folded)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in folded.modules())
    audit_w8 = copy.deepcopy(folded)
    quantize_weights_int8_per_channel(audit_w8)
    payload = pack(folded, audit_w8)
    fp, folded_fp, w8 = map(reference_outputs, (model, folded, audit_w8))
    for key in OUTPUTS:
        torch.testing.assert_close(fp[key], folded_fp[key], atol=2e-5, rtol=2e-5)
        a, b = fp[key].double(), w8[key].double()
        cosine = nn.functional.cosine_similarity(a, b, dim=-1).min().item()
        error = (a - b).abs().max().item()
        print(f"{key:8} min_cos={cosine:.10f} max_abs={error:.9g}")
    (ROOT / "weights/stellate_v1.bin").write_bytes(payload)
    save_reference("fp32", fp)
    save_reference("w8", w8)
    print(f"{len(list(layers(folded)))} W8 tensors equal the audit model, {len(payload)} bytes", flush=True)
    if args.verify_test or args.verify_native:
        verify_retrieval(args.visers, {"fp32": model, "w8": audit_w8}, args.verify_native)


if __name__ == "__main__":
    main()
