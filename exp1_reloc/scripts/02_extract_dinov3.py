"""Write offline DINOv3 descriptors with explicit frame IDs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from roi import masked_roi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--hf-snapshot", type=Path)
    parser.add_argument("--native-repo", type=Path)
    parser.add_argument("--native-checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.hf_snapshot:
        snapshot = args.hf_snapshot
        if not (snapshot / "config.json").is_file() or not list(snapshot.glob("*.safetensors")):
            parser.error("Offline Hugging Face snapshot requires config.json and local safetensors")
        from transformers import AutoModel
        model = AutoModel.from_pretrained(snapshot, local_files_only=True)
        encode = lambda batch: model(pixel_values=batch).last_hidden_state[:, 0]
    else:
        if not args.native_repo or not args.native_checkpoint or not args.native_checkpoint.is_file():
            parser.error("Supply a complete offline HF snapshot or the local native DINOv3 checkpoint and repo")
        model = torch.hub.load(str(args.native_repo), "dinov3_vitb16", source="local",
                               weights=str(args.native_checkpoint.resolve()))
        encode = lambda batch: model.forward_features(batch)["x_norm_clstoken"]
    model = model.eval().cuda()
    ids = json.loads(args.ids_file.read_text())["ids"] if args.ids_file else list(range(601))
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]
    for mode in ("raw", "normalized"):
        features = []
        for start in range(0, len(ids), args.batch_size):
            crops = []
            for idx in ids[start:start + args.batch_size]:
                with Image.open(args.dataset / "frames" / f"frame_{idx:06d}.png") as image:
                    rgb = np.asarray(image.convert("RGB"))
                with Image.open(args.dataset / "mask_png" / f"mask_{idx:06d}.png") as image:
                    mask = np.asarray(image.convert("L")) > 0
                crop, _, _ = masked_roi(rgb, mask, 224, normalize=mode == "normalized")
                crops.append(crop)
            batch = torch.from_numpy(np.stack(crops)).cuda().permute(0, 3, 1, 2).float() / 255
            with torch.inference_mode():
                features.append(torch.nn.functional.normalize(encode((batch - mean) / std)).cpu().numpy())
        np.save(args.output.with_name(args.output.name + f"_{mode}.npy"), np.concatenate(features))
    np.save(args.output.with_name(args.output.name + "_ids.npy"), np.asarray(ids))


if __name__ == "__main__":
    main()
