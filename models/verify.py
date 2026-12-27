"""Verify archived bytes without deserializing models. Python 3.11+."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, help="Restore original forest files in a local directory")
    parser.add_argument("--checkpoint", type=Path, help="Path to an authorized model.safetensors copy")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    models = {}
    for b in ("B0", "B1", "B2", "B4"):
        name = f"detecteur_{b}.joblib"
        meta = manifest["forests"][name]
        data = lzma.decompress((ROOT / (name + ".xz")).read_bytes())
        if len(data) != meta["bytes"] or hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise SystemExit(f"Mismatch: {name}")
        models[name] = data
        print(f"OK: {name}")
    if args.checkpoint:
        with args.checkpoint.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != manifest["checkpoint"]["sha256"]:
            raise SystemExit("Checkpoint differs from the archived ASR evaluation fingerprint")
        print("OK: checkpoint matches archived ASR evaluation fingerprint")
    else:
        print("Checkpoint not checked (no --checkpoint argument)")
    if args.extract:
        args.extract.mkdir(parents=True, exist_ok=True)
        for name in models:
            if (args.extract / name).exists():
                raise SystemExit(f"Refusing to replace existing file: {name}")
        for name, data in models.items():
            with (args.extract / name).open("xb") as f:
                f.write(data)


if __name__ == "__main__":
    main()
