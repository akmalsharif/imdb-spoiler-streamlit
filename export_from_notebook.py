# Salin dan jalankan kode ini sebagai sel terakhir notebook 03 (sesudah Bagian 8).
# Tidak melatih ulang. Mengemas semua artefak yang diperlukan untuk deployment.
from pathlib import Path
import json
import zipfile
import importlib.metadata as metadata

root = Path(PROJECT_ROOT)
required = ["models/final_model.joblib", "models/final_model_meta.json"]
optional = ["artifacts/figures/evaluation_confusion_matrix.png",
            "artifacts/figures/evaluation_roc_pr_curves.png"]
for name in required:
    if not (root / name).is_file():
        raise FileNotFoundError(f"Jalankan notebook 03 hingga menghasilkan {name}")
meta = json.loads((root / required[1]).read_text(encoding="utf-8"))
if "threshold_tuned" not in meta or "test_metrics_tuned" not in meta:
    raise ValueError("Selesaikan Bagian 8 terlebih dahulu.")

# Pin dependensi inti ke versi yang dipakai training; hindari inkompatibilitas pickle.
packages = ["scikit-learn", "numpy", "scipy", "joblib", "pandas", "nltk"]
pins = "\n".join(f"{p}=={metadata.version(p)}" for p in packages)
pins += "\nstreamlit>=1.40,<2\nmatplotlib>=3.8,<4\nwordcloud>=1.9,<2\n"
out = root / "streamlit_artifacts.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for name in required + optional:
        if (root / name).is_file():
            z.write(root / name, name)
        else:
            print("Opsional belum tersedia:", name)
    z.writestr("requirements.txt", pins)
print("Siap diekstrak ke folder aplikasi:", out.resolve())
