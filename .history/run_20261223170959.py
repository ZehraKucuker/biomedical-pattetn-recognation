import argparse
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("PYTHONUTF8", "1")


def main():
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description="Meme ultrasonunda öznitelik seçimi ve doğrusal SVM değerlendirmesi")
    parser.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    sub = parser.add_subparsers(dest="step", required=True)
    sub.add_parser("audit", help="Görüntüler, maskeler, etiketler ve hasta katları denetlenir.")
    sub.add_parser("features", help="ROI görüntüleri ve klasik öznitelikler üretilir.")
    deep = sub.add_parser("embed", help="Sabit ağırlıklı ağdan derin öznitelikler çıkarılır.")
    deep.add_argument("model", choices=("resnet18", "deit_tiny"))
    deep.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    deep.add_argument("--batch-size", type=int, choices=range(1, 9), default=4)
    common = sub.add_parser("shared-svm", help="Dokuz doğrusal SVM koşulu değerlendirilir.")
    common.add_argument("--report-only", action="store_true", help="Mevcut deney kayıtlarından tablolar ve grafikler üretilir.")
    args = parser.parse_args()
    out = args.out.resolve()
    data_dir = out / "data"
    with threadpool_limits(limits=1):
        if args.step == "audit":
            from pipeline.data import audit
            audit(args.datasets.resolve(), data_dir)
        elif args.step == "features":
            from pipeline.features import prepare_rois
            prepare_rois(args.datasets.resolve(), data_dir / "manifest.csv", data_dir)
        elif args.step == "embed":
            from pipeline.features import DEEP_MODELS, pretrained_embeddings
            name = dict(zip(("resnet18", "deit_tiny"), DEEP_MODELS))[args.model]
            pretrained_embeddings(data_dir, name, args.device, args.batch_size)
        elif args.step == "shared-svm":
            from pipeline.models import evaluate
            from pipeline.shared_report import shared_report

            target = out / "shared_svm"
            if not args.report_only:
                evaluate(data_dir, target)
            shared_report(data_dir, target)


if __name__ == "__main__":
    main()
