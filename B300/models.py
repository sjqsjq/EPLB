"""B300 checkpoint registry. Resolve one immutable Hub revision per model and allocation.

No network or GPU access on import. The CLI downloads only the root inference
files of the selected official repository and keeps private metadata off Git.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

GIB = 1 << 30
REPO = Path(__file__).resolve().parents[1]
INDEX = "model.safetensors.index.json"
REQUIRED = ("config.json", INDEX, "tokenizer.json", "tokenizer_config.json")


@dataclass(frozen=True)
class ModelSpec:
    repo: str
    model_type: str
    precision: str
    layers: int
    experts: int
    top_k: int
    hidden: int
    intermediate: int
    dense_layers: int = 0
    shared_experts: int = 0
    legacy_supported: bool = True

    @property
    def moe_layers(self):
        return self.layers - self.dense_layers

    def matches(self, cfg):
        if cfg.get("model_type") != self.model_type:
            return False
        flash = self.model_type == "deepseek_v41"
        text = cfg.get("text_config", {}) if flash else cfg
        expected = dict(num_hidden_layers=self.layers, num_experts_per_tok=self.top_k,
                        hidden_size=self.hidden, moe_intermediate_size=self.intermediate)
        if self.model_type == "qwen3_moe":
            expected["num_experts"] = self.experts
        else:
            expected.update(n_routed_experts=self.experts, n_shared_experts=self.shared_experts)
            if flash:
                expected["model_type"] = "deepseek_v41_text"
            else:
                expected.update(first_k_dense_replace=self.dense_layers, moe_layer_freq=1)
        quant = cfg.get("quantization_config") or {}
        if quant.get("quant_method") != "fp8":
            return False
        if quant.get("weight_block_size") != ([32, 32] if flash else [128, 128]):
            return False
        if flash and quant.get("expert_dtype") != "fp4":
            return False
        return all(text.get(k) == v for k, v in expected.items())


# Geometry comes from https://huggingface.co/<repo>/blob/main/config.json.
# For V4.1, only text_config is relevant. Vision, MTP and DSpark are excluded.
# A quantization block size is not a measured GEMM row alignment.
MODELS = {
    "q235": ModelSpec("Qwen/Qwen3-235B-A22B-FP8", "qwen3_moe", "fp8", 94, 128, 8, 4096, 1536),
    "v3": ModelSpec("deepseek-ai/DeepSeek-V3", "deepseek_v3", "fp8", 61, 256, 8, 7168, 2048, 3, 1),
    "v41flash": ModelSpec("deepseek-ai/DeepSeek-V4.1-Flash", "deepseek_v41", "fp8+fp4",
                          40, 384, 6, 5120, 2304, 0, 1, legacy_supported=False),
    "glm53": ModelSpec("zai-org/GLM-5.3", "glm_moe_dsa", "fp8", 78, 256, 8, 6144, 2048,
                       3, 1, legacy_supported=False),
}


def infer_model_id(cfg, model_id=None):
    if model_id is not None:
        if model_id not in MODELS or not MODELS[model_id].matches(cfg):
            raise ValueError(f"checkpoint architecture or precision does not match {model_id}")
        return model_id
    ids = [key for key, spec in MODELS.items() if spec.matches(cfg)]
    if len(ids) != 1:
        raise ValueError("unrecognized or ambiguous model configuration, supply --model-id")
    return ids[0]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as t:
        json.dump(data, t, indent=2, sort_keys=True)
        t.write("\n")
    os.replace(t.name, path)


def model_pin(path, model_id):
    """Resolve the private pin next to the model store, never by basename alone."""
    path = Path(path).resolve()
    if path.parent.name != "models":
        return None
    pinfile = path.parent.parent / "private" / f"{path.name}.pin.json"
    if not pinfile.exists():
        return None
    pin = json.loads(pinfile.read_text())
    if (path.name != model_id or pin.get("model_id") != model_id
            or pin.get("repo") != MODELS[model_id].repo
            or not re.fullmatch("[0-9a-f]{40}", pin.get("revision", ""))):
        raise ValueError("model ID, official repository or pinned revision mismatch")
    return pin


def check_model(path, model_id=None):
    """Verify the downloaded file inventory without rereading hundreds of GB per run."""
    path = Path(path).resolve()
    cfg = json.loads((path / "config.json").read_text())
    model_id = infer_model_id(cfg, model_id)
    spec = MODELS[model_id]
    pin = model_pin(path, model_id)
    if model_id != "q235" and pin is None:
        raise ValueError("run models.py fetch to verify the official repository and revision")
    shards = set(json.loads((path / INDEX).read_text())["weight_map"].values())
    if not shards:
        raise ValueError("empty weight index")
    hashes = {}
    for name in sorted(shards | set(REQUIRED)):
        file = path / name
        if (Path(name).name != name or not file.is_file() or not file.stat().st_size or
                (name in shards and not name.endswith(".safetensors"))):
            raise ValueError(f"missing, empty or invalid checkpoint file: {name}")
        if pin is not None and file.stat().st_size != pin["sizes"].get(name):
            raise ValueError(f"size differs from pin: {name}")
        if name in REQUIRED:
            hashes[name] = fingerprint(file)
    if pin is not None:
        if hashes != pin.get("hashes") or set(pin.get("weights", {})) != shards:
            raise ValueError("checkpoint metadata or shard list has changed since fetch")
        for name in shards:
            stat = (path / name).stat()
            if pin["weights"][name] != stat.st_mtime_ns:
                raise ValueError(f"checkpoint shard changed since fetch: {name}")
    return dict(model_id=model_id, repo=spec.repo, revision=pin["revision"] if pin else None,
                layers=spec.layers, moe_layers=spec.moe_layers, experts=spec.experts,
                precision=spec.precision, legacy_supported=spec.legacy_supported, shards=len(shards), index_sha256=hashes[INDEX],
                config_sha256=hashes["config.json"], tokenizer_sha256=hashes["tokenizer.json"],
                tokenizer_config_sha256=hashes["tokenizer_config.json"])


def resolve(model_id, api):
    spec = MODELS[model_id]
    info = api.model_info(spec.repo, files_metadata=True)
    if not re.fullmatch("[0-9a-f]{40}", info.sha):
        raise ValueError("Hub did not return a full commit SHA")
    # Exclude subtrees, alternative formats and unrelated artifacts.
    sizes = {}
    for f in info.siblings:
        name = f.rfilename
        if Path(name).name == name and name.endswith((".json", ".safetensors", ".txt", ".model", ".jinja")):
            if not isinstance(f.size, int) or f.size < 0:
                raise ValueError(f"missing size metadata for {name}")
            sizes[name] = f.size
    if not set(REQUIRED) <= sizes.keys() or not any(n.endswith(".safetensors") for n in sizes):
        raise ValueError("incomplete remote checkpoint listing")
    return dict(model_id=model_id, repo=spec.repo, revision=info.sha, sizes=sizes)


def fetch(root, model_id, *, reserve_gib=64, workers=8, inspect_only=False):
    """Pin before downloading. On interruption, reuse the same pin and HF local_dir."""
    from huggingface_hub import HfApi, snapshot_download

    root = Path(root).expanduser().resolve()
    if root == REPO or REPO in root.parents:
        raise ValueError("keep models and private pins outside the Git checkout")
    if model_id not in MODELS or reserve_gib < 0 or workers < 1:
        raise ValueError("invalid model, reserve or worker count")
    path, private = root / "models" / model_id, root / "private"
    cache = root / "cache" / "hf" / model_id
    for folder in (path, private, cache):
        folder.mkdir(parents=True, exist_ok=True)
    pinfile = private / f"{model_id}.pin.json"
    with (private / f"{model_id}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pin = model_pin(path, model_id)
        if not pin:
            if any(path.iterdir()):
                raise ValueError("nonempty unpinned model directory; use a clean target to avoid mixed revisions")
            pin = resolve(model_id, HfApi())
            atomic_json(pinfile, pin)
        if inspect_only:
            from huggingface_hub import hf_hub_download
            # Only fetch the pinned root config. No remote Python, weights or GPU code.
            config = Path(hf_hub_download(repo_id=pin["repo"], revision=pin["revision"],
                                          filename="config.json", cache_dir=str(cache)))
            cfg = json.loads(config.read_text())
            infer_model_id(cfg, model_id)
            sha = fingerprint(config)
            if (config.stat().st_size != pin["sizes"]["config.json"] or
                    pin.get("config_sha256", sha) != sha or
                    pin.get("hashes", {}).get("config.json", sha) != sha):
                raise ValueError("pinned config changed")
            pin["config_sha256"] = sha
            atomic_json(pinfile, pin)
            spec = MODELS[model_id]
            result = dict(status="metadata_only", model_id=model_id, repo=spec.repo,
                          revision=pin["revision"], config_sha256=sha, model_type=spec.model_type,
                          architectures=cfg.get("architectures"), layers=spec.layers,
                          moe_layers=spec.moe_layers, experts=spec.experts, top_k=spec.top_k,
                          dense_layers=spec.dense_layers, shared_experts=spec.shared_experts,
                          hidden=spec.hidden, intermediate=spec.intermediate, precision=spec.precision,
                          weight_block_size=cfg["quantization_config"]["weight_block_size"],
                          legacy_supported=spec.legacy_supported, download_bytes=sum(pin["sizes"].values()),
                          free_bytes=shutil.disk_usage(path).free)
            atomic_json(private / f"{model_id}.metadata.json", result)
            return result
        if "weights" in pin:
            return check_model(path, model_id)
        sizes = pin["sizes"]
        if any(Path(n).name != n or type(size) is not int or size < 0 for n, size in sizes.items()):
            raise ValueError("invalid checkpoint inventory in pin")
        remaining = sum(size for n, size in sizes.items()
                        if not (path/n).is_file() or (path/n).stat().st_size != size)
        free = shutil.disk_usage(path).free
        if free < remaining + reserve_gib * GIB:
            raise OSError(f"{remaining/GIB:.1f} GiB pending + {reserve_gib} GiB reserve, "
                          f"only {free/GIB:.1f} GiB free on checkpoint volume")
        print(f"{model_id} {pin['repo']} @ {pin['revision']} remaining {remaining/GIB:.1f} GiB",
              flush=True)
        snapshot_download(repo_id=pin["repo"], revision=pin["revision"], local_dir=str(path),
                          cache_dir=str(cache), allow_patterns=sorted(sizes), max_workers=workers)
        for name, size in sizes.items():
            if (path/name).stat().st_size != size:
                raise ValueError(f"download size mismatch: {name}")
        infer_model_id(json.loads((path/"config.json").read_text()), model_id)
        if "config_sha256" in pin and pin["config_sha256"] != fingerprint(path/"config.json"):
            raise ValueError("downloaded config differs from the inspected revision")
        shards = set(json.loads((path/INDEX).read_text())["weight_map"].values())
        if not shards or not shards <= sizes.keys() or any(not n.endswith(".safetensors") for n in shards):
            raise ValueError("invalid remote weight index")
        pin.update(hashes={n: fingerprint(path/n) for n in REQUIRED},
                   weights={n: (path/n).stat().st_mtime_ns for n in shards})
        atomic_json(pinfile, pin)
        return check_model(path, model_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    download = sub.add_parser("fetch")
    inspect = sub.add_parser("inspect", help="pin and check HF metadata + config only")
    for command in (download, inspect):
        command.add_argument("--model-id", choices=MODELS, required=True)
        command.add_argument("--root", type=Path, default=os.environ.get("AERO_ROOT"))
    download.add_argument("--reserve-gib", type=int, default=64)
    download.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.cmd == "list":
        for alias, spec in MODELS.items():
            print(f"{alias:5} {spec.repo:33} {spec.precision:4} {spec.moe_layers} MoE layers "
                  f"{spec.experts} routed experts top-{spec.top_k} "
                  + ("legacy" if spec.legacy_supported else "separate runtime required"))
        return
    if args.root is None:
        parser.error("provide --root or set AERO_ROOT")
    os.umask(0o077)
    if args.cmd == "inspect":
        result = fetch(args.root, args.model_id, inspect_only=True)
    else:
        result = fetch(args.root, args.model_id, reserve_gib=args.reserve_gib, workers=args.workers)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
