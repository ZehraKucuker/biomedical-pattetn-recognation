import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn

LABELS = {"benign": 0, "malignant": 1}
DEVELOPMENT = "BUS-BRA"
EXTERNAL = ("BrEaST", "BUSI")


def record(dataset, image_id, patient_id, diagnosis, image, masks, verification, fold=None):
    return dict(
        dataset=dataset, sample_id=f"{dataset}:{image_id}", patient_id=str(patient_id),
        diagnosis=diagnosis, label=LABELS.get(diagnosis), image_path=image,
        mask_paths=masks, verification=verification, fold=fold,
        status="included" if diagnosis in LABELS else "outside_binary_task",
    )


def locate(root, pattern):
    paths = sorted(root.rglob(pattern))
    if len(paths) != 1:
        raise ValueError(f"{root} altında bir {pattern} beklenir. {len(paths)} eşleşme bulundu.")
    return paths[0]


def read_sources(root):
    bra_file = locate(root, "bus_data.csv")
    bra = pd.read_csv(bra_file, dtype={"Case": str})
    folds = pd.read_csv(bra_file.with_name("5-fold-cv.csv"))[["ID", "Pathology", "kFold"]]
    bra = bra.merge(folds, on=["ID", "Pathology"], validate="one_to_one", how="left")
    if bra["kFold"].isna().any():
        raise ValueError("BUS-BRA için eksik kat ataması bulundu.")
    parent = bra_file.parent
    samples = [
        record(DEVELOPMENT, r.ID, f"BRA:{r.Case}", r.Pathology,
               parent / "Images" / f"{r.ID}.png",
               [parent / "Masks" / f"{r.ID.replace('bus_', 'mask_', 1)}.png"],
               "biopsy", int(r.kFold))
        for r in bra.itertuples(index=False)
    ]
    xlsx = locate(root, "BrEaST*clinical-data*.xlsx")
    breast = pd.read_excel(xlsx, keep_default_na=False)
    breast.columns = breast.columns.str.strip().str.lower()
    image_root = locate(root, "case001.png").parent
    for row in breast.to_dict("records"):
        image = str(row["image_filename"]).strip()
        if not image.lower().endswith(".png"):
            continue
        mask_names = re.findall(r"[\w-]+\.png", str(row["mask_tumor_filename"]), re.I)
        diagnosis = str(row["classification"]).strip().lower()
        samples.append(record(
            "BrEaST", Path(image).stem, f"BREAST:{Path(image).stem}", diagnosis,
            image_root / image, [image_root / name for name in mask_names],
            str(row.get("verification", "")).strip(),
        ))
    busi_roots = [p.parent for p in root.rglob("benign") if p.is_dir()
                  and (p.parent / "normal").is_dir() and (p.parent / "malignant").is_dir()]
    if len(busi_roots) != 1:
        raise ValueError(f"benign, malignant ve normal alt dizinlerini içeren bir BUSI dizini beklenir: {busi_roots}")
    for diagnosis in ("benign", "malignant", "normal"):
        folder = busi_roots[0] / diagnosis
        for image in sorted(folder.glob("*.png")):
            if "_mask" in image.stem.lower():
                continue
            masks = sorted(folder.glob(image.stem + "_mask*.png"))
            samples.append(record("BUSI", image.stem, "", diagnosis, image, masks, "source_label"))
    return samples


def grayscale(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def mask_union(paths, shape):
    result = np.zeros(shape, dtype=bool)
    for p in paths:
        mask = grayscale(p)
        if mask.shape != shape:
            raise ValueError(f"Maske boyutu {mask.shape}, görüntü boyutu {shape} ile eşleşmedi.")
        result |= mask > 0
    if not result.any():
        raise ValueError("Lezyon pikseli içeren bir maske bulunamadı.")
    return result


def thumbnail(img):
    small = np.asarray(Image.fromarray(img).resize((32, 32), Image.Resampling.BILINEAR))
    low = dctn(small.astype(np.float32), norm="ortho")[:8, :8].ravel()[1:]
    bits = low > np.median(low)
    normalized = small.astype(np.float32).ravel()
    normalized -= normalized.mean()
    normalized /= max(float(np.linalg.norm(normalized)), 1e-8)
    return bits, normalized


def duplicates(rows, bits, thumbs):
    parents = list(range(len(rows)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    pairs = []
    datasets = np.array([row["dataset"] for row in rows])
    signatures = np.stack(bits)
    mini = np.stack(thumbs)
    for i, left in enumerate(rows):
        # Yakın kopyalar kaynaklar arasında ve BUSI içinde aranır.
        eligible = (datasets[i + 1:] != left["dataset"]) | (left["dataset"] == "BUSI")
        distances = np.count_nonzero(signatures[i + 1:] != signatures[i], axis=1)
        exact = [j for j in range(i + 1, len(rows)) if rows[j]["pixel_sha256"] == left["pixel_sha256"]]
        nearby = np.flatnonzero(eligible & (distances <= 6)) + i + 1
        for j in sorted(set(exact) | set(nearby)):
            right = rows[j]
            correlation = float(mini[i] @ mini[j])
            is_exact = right["pixel_sha256"] == left["pixel_sha256"]
            if not is_exact and correlation < 0.985:
                continue
            parents[find(j)] = find(i)
            pairs.append(dict(left=left["sample_id"], right=right["sample_id"],
                              exact=is_exact, hamming=int(distances[j-i-1]),
                              correlation=round(correlation, 6)))
    components = defaultdict(list)
    for i, row in enumerate(rows):
        components[find(i)].append(row)
    for component in components.values():
        if len(component) < 2:
            continue
        sources = {r["dataset"] for r in component}
        classes = {r["label"] for r in component}
        if len(classes) > 1:
            for r in component:
                r["status"] = "duplicate_label_conflict"
        elif len(sources) > 1:
            for r in component:
                if r["dataset"] != DEVELOPMENT:
                    r["status"] = "possible_cross_dataset_overlap"
        elif sources == {"BUSI"}:
            for r in component[1:]:
                r["status"] = "duplicate_busi"
        elif sources == {DEVELOPMENT}:
            if len({r["patient_id"] for r in component}) > 1:
                for r in component:
                    r["status"] = "duplicate_between_patients"
            else:
                for r in component[1:]:
                    r["status"] = "duplicate_within_patient"
        elif sources == {"BrEaST"}:
            for r in component[1:]:
                r["status"] = "duplicate_breast"
    return pairs


def apply_busi_review(rows, review_path):
    notes = pd.read_csv(review_path, sep=";", keep_default_na=False)
    busi = {r["sample_id"].split(":", 1)[1]: r for r in rows if r["dataset"] == "BUSI"}
    seen = set()
    for entry in notes.itertuples(index=False):
        names = entry.Filename.strip("{}").split("&")
        if len(set(names)) != len(names) or seen.intersection(names):
            raise ValueError("BUSI kalite listesinde yinelenen görüntü kaydı bulundu.")
        seen.update(names)
        candidates = []
        for name in names:
            if name not in busi:
                continue
            row = busi[name]
            row["quality_group"] = entry.ID.strip("{}")
            row["quality_annotation"] = entry.Annotation
            if row["status"] != "included":
                continue
            if entry.Objection:
                row["status"] = f"busi_review_{entry.Objection}"
            elif "doppler" in entry.Annotation.split("&"):
                row["status"] = "busi_review_doppler"
            else:
                candidates.append(row)
        for row in candidates[1:]:
            row["status"] = "busi_review_duplicate"
    if set(busi) != seen:
        raise ValueError(
            f"BUSI kalite listesinde {len(set(busi) - seen)} yerel görüntü eşleştirilemedi. "
            f"Listedeki {len(seen - set(busi))} görüntü yerel dizinde bulunamadı."
        )


def audit(root, out):
    started = read_sources(root)
    rows, bits, thumbs = [], [], []
    for row in started:
        path = row["image_path"]
        paths = row["mask_paths"]
        try:
            img = grayscale(path)
            row["height"], row["width"] = img.shape
            row["pixel_sha256"] = hashlib.sha256(
                np.array(img.shape, dtype="<u4").tobytes() + img.tobytes()
            ).hexdigest()
            if row["status"] == "included":
                mask = mask_union(paths, img.shape)
                row["mask_pixels"] = int(mask.sum())
                bit, thumb = thumbnail(img)
                rows.append(row)
                bits.append(bit)
                thumbs.append(thumb)
        except (OSError, ValueError) as exc:
            row["status"] = "invalid_image_or_mask"
            row["detail"] = str(exc).replace(str(root), "datasets")
        row["image_path"] = path.relative_to(root).as_posix()
        row["mask_paths"] = json.dumps([p.relative_to(root).as_posix() for p in paths])
    review_path = Path(__file__).resolve().parents[1] / "references/busi_pawlowska_2023.csv"
    apply_busi_review(started, review_path)
    eligible = [(r, b, t) for r, b, t in zip(rows, bits, thumbs) if r["status"] == "included"]
    pairs = duplicates(*map(list, zip(*eligible)))
    frame = pd.DataFrame(started)
    if frame["sample_id"].duplicated().any():
        raise ValueError("Yinelenen örnek kimliği bulundu.")
    included = frame.loc[frame.status == "included"].copy()
    included["label"] = included["label"].astype(int)
    bra = included.loc[included.dataset == DEVELOPMENT]
    if not (bra.groupby("patient_id")["fold"].nunique() == 1).all():
        raise ValueError("Aynı BUS-BRA hastasına birden fazla kat atandığı belirlendi.")
    if not (bra.groupby("patient_id")["label"].nunique() == 1).all():
        raise ValueError("Aynı BUS-BRA hastasına farklı sınıf etiketleri verildiği belirlendi.")
    if set(bra["fold"]) != set(range(1, 6)):
        raise ValueError("BUS-BRA için yayımlanan beş kat bulunamadı.")
    for dataset, part in included.groupby("dataset"):
        if set(part.label) != {0, 1}:
            raise ValueError(f"{dataset} için değerlendirilecek iki sınıf bulunamadı.")
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "inventory_all.csv", index=False)
    included.to_csv(out / "manifest.csv", index=False)
    pd.DataFrame(pairs, columns=["left", "right", "exact", "hamming", "correlation"]).to_csv(
        out / "duplicate_pairs.csv", index=False
    )
    counts = frame.groupby(["dataset", "diagnosis", "status"]).size().rename("images").reset_index()
    counts.to_csv(out / "dataset_counts.csv", index=False)
    partitions = bra.groupby(["fold", "diagnosis"]).agg(
        images=("sample_id", "size"), patients=("patient_id", "nunique")
    ).reset_index()
    partitions.to_csv(out / "busbra_folds.csv", index=False)
    print(counts.to_string(index=False), flush=True)
    print(partitions.to_string(index=False), flush=True)
