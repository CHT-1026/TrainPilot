"""Export the original Full-SFT checkpoint, without merging or changing V6."""
import argparse
import io
import json
from pathlib import Path
import shutil
import zipfile


def main():
    import torch
    from safetensors.torch import save_file
    from model.serving.weights import CheckpointMetadata, read_tensor, sha256, tensor_hash
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/qwen-fullsft/checkpoint.pt"))
    parser.add_argument("--config-dir", type=Path, default=Path("runs/qwen-base-reference"))
    parser.add_argument("--output", type=Path, default=Path("runs/distill_fullsft_base"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Export directory exists; inspect its manifest before reusing")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True)
    config = json.loads((args.config_dir / "config.json").read_text(encoding="utf-8"))
    config["torch_dtype"] = "bfloat16"
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for name in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"]:
        source = args.config_dir / name
        if source.exists(): shutil.copy2(source, args.output / name)
    weight_map, shard, shard_bytes, total_bytes, shard_index = {}, {}, 0, 0, 0
    def flush():
        nonlocal shard, shard_bytes, shard_index
        if not shard: return
        shard_index += 1
        name = f"model-{shard_index:05d}.safetensors"
        save_file(shard, args.output / name, metadata={"format": "pt"})
        weight_map.update({key: name for key in shard})
        print(f"EXPORTED_SHARD {shard_index} {shard_bytes}", flush=True)
        shard, shard_bytes = {}, 0
    with zipfile.ZipFile(args.checkpoint) as archive:
        member = next(n for n in archive.namelist() if n.endswith("/data.pkl"))
        prefix = member[:-len("data.pkl")]
        state = CheckpointMetadata(io.BytesIO(archive.read(member))).load()
        for name, ref in state["weights"].items():
            if name == "lm_head.weight" and config.get("tie_word_embeddings"):
                embedding = state["weights"]["model.embed_tokens.weight"]
                if (ref.storage.key, ref.offset) != (embedding.storage.key, embedding.offset):
                    if tensor_hash(archive, prefix, ref) != tensor_hash(archive, prefix, embedding):
                        raise ValueError("Tied output weights differ")
                continue
            tensor_bytes = 2
            for dimension in ref.shape: tensor_bytes *= dimension
            if shard_bytes and shard_bytes + tensor_bytes > 256 * 1024**2: flush()
            shard[name] = read_tensor(archive, prefix, ref, "cpu", torch.bfloat16)
            shard_bytes += tensor_bytes; total_bytes += tensor_bytes
        flush()
    (args.output / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2), encoding="utf-8")
    info = {"source_checkpoint": str(args.checkpoint.resolve()), "source_sha256": sha256(args.checkpoint),
            "dtype": "bfloat16", "unique_parameters": total_bytes // 2,
            "v6_merged": False, "weights": {p.name: sha256(p) for p in args.output.glob("*.safetensors")}}
    (args.output / "export_manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
