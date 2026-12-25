"""Self-contained fp32 PyTorch inference backend for Textile Loop AI candidate (unfreeze_last2).
Used by Phase 3 full diagnostic eval and Phase 4 isolated staging server (port 8766).
Never modifies live server.py, screening.py, or experiment/clip_head.npz.
"""
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
CKPT_PATH = ROOT / "phases/phase2/clip_lora_v4/unfreeze_last2_best.pt"
LABELS = ["Denim", "Lace", "Satin", "Velvet", "Other"]
ACTIVE = ["Denim", "Lace", "Velvet", "Satin"]
NEGATIVE = ["flower", "building", "food", "car", "animal", "landscape", "electronics", "paper", "wood", "metal"]
EXCLUDED = ["Corduroy", "Fleece", "Mesh", "Chiffon", "Knitted", "terry cloth"]
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def quality_q10(source, dark_thresh: float = 10.0) -> str:
    """App quality gate with dark-fabric threshold lowered 18 -> 10 (rescues dark Velvet)."""
    with Image.open(source) as im:
        im = ImageOps.exif_transpose(im)
        if min(im.size) < 150:
            return "Image too small. Take a closer, higher-resolution photo."
        gray = np.asarray(ImageOps.fit(im.convert("L"), (224, 224)), dtype=float)
    if gray.mean() < dark_thresh or gray.mean() > 242:
        return "Very dark or bright image. Try even lighting."
    center = gray[1:-1, 1:-1]
    lap = 4 * center - gray[2:, 1:-1] - gray[:-2, 1:-1] - gray[1:-1, 2:] - gray[1:-1, :-2]
    if lap.var() < 4:
        return "Little visible detail. Refocus on a textured area."
    return ""


class ClipClassifier(nn.Module):
    def __init__(self, visual, n_classes: int = 5):
        super().__init__()
        self.visual = visual
        self.head = nn.Linear(512, n_classes)

    def encode(self, x):
        f = self.visual(x)
        return F.normalize(f.float(), dim=-1)

    def forward(self, x):
        return self.head(self.encode(x))


class StagingModel:
    def __init__(self, ckpt_path: Path = CKPT_PATH, device: str = "cpu", dark_thresh: float = 10.0, margin: float = 0.0):
        self.device = torch.device(device)
        self.dark_thresh = dark_thresh
        self.margin = margin
        self._lock = Lock()

        base_model, _, _ = open_clip.create_model_and_transforms("hf-hub:Marqo/marqo-fashionCLIP")
        tokenizer = open_clip.get_tokenizer("hf-hub:Marqo/marqo-fashionCLIP")
        base_model.eval()

        prompts = (
            ["a photo of " + s + " fabric" for s in ACTIVE]
            + ["a photo of " + s for s in NEGATIVE]
            + ["a photo of " + s + " fabric" for s in EXCLUDED]
        )
        with torch.no_grad():
            toks = tokenizer(prompts)
            self.text_matrix = F.normalize(base_model.encode_text(toks).float(), dim=-1).cpu().numpy()

        visual = base_model.visual
        del base_model
        self.net = ClipClassifier(visual, n_classes=len(LABELS))
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.labels = list(ckpt.get("labels", LABELS))
        self.net.load_state_dict(ckpt["state_dict"])
        self.net = self.net.to(self.device).eval()

        # Optional Phase 6 bonus Clean-vs-Spot/Defect head (reuses same embedding, ~0 ms extra).
        self.defect_head = None
        d_path = ROOT / "phases" / "phase6" / "defect_head.npz"
        if d_path.exists():
            with np.load(d_path, allow_pickle=False) as df:
                self.defect_head = (
                    df["weights"].astype(np.float32).reshape(-1),
                    float(df["bias"].reshape(-1)[0]),
                    float(df["thresh"].reshape(-1)[0]),
                )

    def _preprocess(self, source) -> torch.Tensor:
        with Image.open(source) as im:
            rgb = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (224, 224), Image.Resampling.BICUBIC)
        arr = (np.asarray(rgb, dtype=np.float32) / 255.0 - CLIP_MEAN) / CLIP_STD
        return torch.from_numpy(arr.transpose(2, 0, 1)[None])

    @torch.no_grad()
    def analyze_bytes(self, raw: bytes) -> dict:
        with Image.open(BytesIO(raw)) as im:
            # Some phone JPEGs contain an auxiliary image (MPO). Use frame zero only.
            if im.format not in ("JPEG", "MPO", "PNG", "WEBP") or im.width * im.height > 24_000_000:
                raise ValueError("Choose a JPEG, PNG or WebP under 24 megapixels.")
            im.verify()
        warn = quality_q10(BytesIO(raw), self.dark_thresh)
        if warn:
            return {"matches": [], "warning": warn, "top": "Other", "scores": {}}
        x = self._preprocess(BytesIO(raw))
        with self._lock:
            x = x.to(self.device)
            feat = self.net.encode(x)
            logits = self.net.head(feat)
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()[0]
            vec = feat.cpu().numpy()[0]
        return self._decide(probs, vec)

    @torch.no_grad()
    def analyze_path(self, path: Path) -> dict:
        warn = quality_q10(path, self.dark_thresh)
        if warn:
            return {"matches": [], "warning": warn, "top": "Other", "scores": {}}
        x = self._preprocess(path)
        with self._lock:
            x = x.to(self.device)
            feat = self.net.encode(x)
            logits = self.net.head(feat)
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()[0]
            vec = feat.cpu().numpy()[0]
        return self._decide(probs, vec)

    def _defect_check(self, vec: np.ndarray):
        if self.defect_head is None:
            return None
        w, b, thresh = self.defect_head
        logit = float(np.dot(w, vec) + b)
        prob = 1.0 / (1.0 + float(np.exp(-np.clip(logit, -20.0, 20.0))))
        return {"flagged": bool(prob >= thresh), "score": round(prob, 4), "thresh": round(thresh, 2)}

    def _decide(self, probs: np.ndarray, vec: np.ndarray) -> dict:
        scores = {l: round(float(probs[i]), 4) for i, l in enumerate(self.labels)}
        defect = self._defect_check(vec)
        sem = self.text_matrix @ vec
        bi = int(sem.argmax())
        if len(ACTIVE) <= bi < len(ACTIVE) + len(NEGATIVE):
            return {"matches": [], "warning": "Possible non-fabric photo", "top": "Other", "scores": scores, "defect": defect}
        other_i = self.labels.index("Other")
        sup = sorted([(float(probs[i]), self.labels[i]) for i in range(len(self.labels)) if self.labels[i] != "Other"], reverse=True)
        top_p, top_lbl = sup[0]
        p_o = float(probs[other_i])
        if top_lbl not in ACTIVE or top_p < p_o or (top_p - p_o) < self.margin:
            return {"matches": [], "warning": "Possible unsupported fabric", "top": "Other", "scores": scores, "defect": defect}
        return {"matches": [lbl for _, lbl in sup[:3]], "warning": "", "top": top_lbl, "scores": scores, "defect": defect}
