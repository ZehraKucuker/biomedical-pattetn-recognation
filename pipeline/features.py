import hashlib
import json

import numpy as np
import pandas as pd
import pywt
from PIL import Image, ImageDraw
from scipy.fft import dctn
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

SIDE = 224
MARGIN = 0.10
FEATURE_SCHEMA = "roi224_margin10_v1"
DEEP_MODELS = ("resnet18.a1_in1k", "deit_tiny_patch16_224.fb_in1k")


def roi_box(mask):
    ys, xs = np.nonzero(mask)
    left, right, top, bottom = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    dx, dy = int(np.ceil((right - left) * MARGIN)), int(np.ceil((bottom - top) * MARGIN))
    h, w = mask.shape
    return max(0, left - dx), max(0, top - dy), min(w, right + dx), min(h, bottom + dy)


def image_roi(image, mask):
    return Image.fromarray(image).crop(roi_box(mask)).resize((SIDE, SIDE), Image.Resampling.BILINEAR)


def summaries(values, prefix):
    return {
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_std": float(values.std()),
        f"{prefix}_energy": float(np.mean(values ** 2)),
        f"{prefix}_q90_abs": float(np.quantile(np.abs(values), 0.90)),
    }


def classical(roi):
    image = np.asarray(roi, dtype=np.uint8)
    scaled = image.astype(np.float32) / 255.0
    values = scaled.ravel()
    features = {
        "intensity_mean": float(values.mean()),
        "intensity_std": float(values.std()),
        "intensity_median": float(np.median(values)),
    }
    for q in (5, 10, 25, 75, 90, 95):
        features[f"intensity_p{q}"] = float(np.percentile(values, q))
    quantized = image // 8
    glcm = graycomatrix(quantized, distances=[1, 2], angles=np.pi * np.arange(4) / 4,
                       levels=32, symmetric=True, normed=True)
    for name in ("contrast", "dissimilarity", "homogeneity", "ASM", "energy", "correlation"):
        measurements = graycoprops(glcm, name)
        features[f"glcm_{name}_mean"] = float(measurements.mean())
        features[f"glcm_{name}_std"] = float(measurements.std())
    lbp = local_binary_pattern(image, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp[1:-1, 1:-1], bins=np.arange(11))
    for i, value in enumerate(hist / hist.sum()):
        features[f"lbp_bin{i}"] = float(value)
    # DC bileşeni çıkartılır ve üç ayrık DCT bandı özetlenir.
    dct = dctn(scaled, norm="ortho")
    r, c = np.ogrid[:SIDE, :SIDE]
    frequency = (r + c) / (2 * (SIDE - 1))
    for name, low, high in (("low", 0, 0.125), ("middle", 0.125, 0.375), ("high", 0.375, 1.001)):
        band = dct[(frequency >= low) & (frequency < high) & (frequency > 0)]
        features.update(summaries(band, f"dct_{name}"))
    ll, (lh, hl, hh) = pywt.dwt2(scaled, "haar", mode="symmetric")
    for name, band in zip(("LL", "LH", "HL", "HH"), (ll, lh, hl, hh)):
        features.update(summaries(band, f"dwt_{name}"))
    return features


def prepare_rois(root, manifest_path, out):
    from pipeline.data import grayscale, mask_union

    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    dest = out / "roi_images"
    dest.mkdir(parents=True, exist_ok=True)
    montages = {}
    rows = []
    for i, row in enumerate(manifest.itertuples(index=False), 1):
        img = grayscale(root / row.image_path)
        mask = mask_union([root / p for p in json.loads(row.mask_paths)], img.shape)
        roi = image_roi(img, mask)
        suffix = hashlib.sha256(row.sample_id.encode()).hexdigest()[:16]
        name = f"{row.dataset}_{suffix}.png"
        roi.save(dest / name, compress_level=1)
        rows.append(dict(sample_id=row.sample_id, roi_file=f"roi_images/{name}", **classical(roi)))
        examples = montages.setdefault(row.dataset, {})
        if row.label not in examples:
            examples[row.label] = (img, roi.copy(), roi_box(mask))
        if i % 500 == 0:
            print(f"ROI ve öznitelikler çıkarıldı: {i}/{len(manifest)}", flush=True)
    frame = pd.DataFrame(rows)
    assert len(frame) == len(manifest) and np.isfinite(frame.iloc[:, 2:].to_numpy()).all()
    frame.to_csv(out / "features.csv", index=False)
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    (out / "feature_config.json").write_text(json.dumps({
        "schema": FEATURE_SCHEMA, "manifest_sha256": manifest_sha,
        "side": SIDE, "margin": MARGIN, "images": len(frame),
        "feature_count": len(frame.columns)-2,
    }, indent=2), encoding="utf-8")
    (out / "feature_dictionary.csv").write_text(
        "feature,family\n" + "".join(f"{f},{f.split('_')[0]}\n" for f in frame.columns[2:]),
        encoding="utf-8",
    )
    montage = Image.new("RGB", (720, 6 * 230), "white")
    painter = ImageDraw.Draw(montage)
    for i, (dataset, label, img, roi, box) in enumerate(
        (d, y, *t) for d, ds in montages.items() for y, t in ds.items()
    ):
        original = Image.fromarray(img).convert("RGB")
        ImageDraw.Draw(original).rectangle(box, outline="yellow", width=2)
        original.thumbnail((330, 199))
        roi.thumbnail((195, 195))
        pos = i * 230
        painter.text((10, pos + 5), f"{dataset} | {'malignant' if label else 'benign'}", fill="black")
        montage.paste(original, (10, pos + 24))
        montage.paste(roi.convert("RGB"), (365, pos + 24))
    montage.save(out / "roi_examples.png")
    print(f"{len(frame)} ROI için {len(frame.columns) - 2} öznitelik çıkarıldı.", flush=True)


def pretrained_embeddings(out, model_name, device, batch_size):
    import torch
    import timm

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA kullanılabilir durumda bulunamadı. Varsayılan ayarla CPU kullanılır.")
    torch.set_grad_enabled(False)
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    cfg = timm.data.resolve_model_data_config(model)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = model.to(device).eval()
    if tuple(cfg["input_size"]) != (3, SIDE, SIDE):
        raise ValueError(f"Beklenen model giriş boyutu doğrulanamadı: {cfg['input_size']}")
    mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
    inputs = pd.read_csv(out / "features.csv", usecols=["sample_id", "roi_file"])
    batch_arrays, ids = [], []
    with torch.inference_mode():
        for left in range(0, len(inputs), batch_size):
            batch = inputs.iloc[left:left + batch_size]
            arrays = []
            for path in batch.roi_file:
                with Image.open(out / path) as img:
                    arrays.append(np.asarray(img.convert("RGB")))
            tensor = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float() / 255
            result = model(((tensor - mean) / std).to(device)).cpu().numpy()
            batch_arrays.append(result)
            ids.extend(batch.sample_id)
            if (left // batch_size) % 75 == 0:
                print(f"{model_name}: {len(ids)}/{len(inputs)}", flush=True)
    fname = out / f"embeddings_{model_name}_full.npz"
    vectors = np.concatenate(batch_arrays)
    assert len(ids) == len(inputs) and np.isfinite(vectors).all() and vectors.ndim == 2
    np.savez_compressed(fname, sample_id=np.array(ids), vectors=vectors, model=model_name,
                        feature_config=(out / "feature_config.json").read_text(encoding="utf-8"))
    print(f"{fname.name} dosyası kaydedildi: {vectors.shape}", flush=True)
