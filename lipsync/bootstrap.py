"""Download only the weights used by the inference service."""

from pathlib import Path
from urllib.request import urlretrieve

import gdown
from huggingface_hub import snapshot_download

from .config import MUSE, VIENEU


def download(repo: str, revision: str, target: Path, files: list[str]) -> None:
    snapshot_download(repo, revision=revision, local_dir=target, allow_patterns=files)
    for name in files:
        if "*" not in name and not (target / name).is_file():
            raise RuntimeError(f"Missing weight: {target / name}")


def main() -> None:
    models = MUSE / "models"
    download("TMElyralab/MuseTalk", "c9ac4cdcedcae22c186fbbf67261961e246c4760", models,
             ["musetalkV15/musetalk.json", "musetalkV15/unet.pth"])
    download("stabilityai/sd-vae-ft-mse", "31f26fdeee1355a5c34592e401dd41e45d25a493",
             models / "sd-vae", ["config.json", "diffusion_pytorch_model.safetensors"])
    download("openai/whisper-tiny", "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
             models / "whisper", ["config.json", "model.safetensors", "preprocessor_config.json"])
    download("yzd-v/DWPose", "1a7144101628d69ee7a3768d1ee3a094070dc388",
             models / "dwpose", ["dw-ll_ucoco_384.onnx"])
    download("pnnbao-ump/VieNeu-TTS-v3-Turbo", "61b85e3d937fbbacb387714180e8182823512523",
             VIENEU / "models" / "turbo", ["update/config.json", "update/model.safetensors",
                                           "update/*token*.json", "config.json", "speaker_encoder.onnx",
                                           "denoiser.onnx"])
    download("OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano", "6aa02b01e445cc585582cf0ba480bc3ea6c8dd68",
             VIENEU / "models" / "moss", ["*.py", "config.json", "model.safetensors.index.json",
                                          "model-00001-of-00001.safetensors"])

    parsing = models / "face-parse-bisent"
    parsing.mkdir(parents=True, exist_ok=True)
    weights = parsing / "79999_iter.pth"
    if not weights.is_file():
        temporary = weights.with_suffix(".part")
        if not gdown.download(id="154JgKpzCPW82qINcVieuPH3fZ2e0P812", output=str(temporary)):
            raise RuntimeError(f"Download FaceParsing weights to {weights} and rerun setup.")
        temporary.replace(weights)

    files = {
        parsing / "resnet18-5c106cde.pth": "https://download.pytorch.org/models/resnet18-5c106cde.pth",
        models / "s3fd.pth": "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth",
    }
    for target, url in files.items():
        if not target.is_file():
            temporary = target.with_suffix(".part")
            urlretrieve(url, temporary)
            temporary.replace(target)


if __name__ == "__main__":
    main()
