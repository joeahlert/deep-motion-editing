import os
import sys
import json
import subprocess
import uuid
import hashlib
import shutil
import yaml
from pathlib import Path
from flask import Flask, jsonify, send_file, request, send_from_directory
from flask_cors import CORS

app = Flask(__name__, static_folder="web_ui", static_url_path="")
CORS(app)

BASE_DIR = Path(__file__).resolve().parent
MIXAMO_DIR = BASE_DIR / "retargeting" / "datasets" / "Mixamo"
RETARGET_DIR = BASE_DIR / "retargeting"
STYLE_DATA_DIR = BASE_DIR / "style_transfer" / "data"
RESULTS_DIR = BASE_DIR / "web_results"
RESULTS_DIR.mkdir(exist_ok=True)
SKINNED_DIR = RESULTS_DIR / "skinned"
SKINNED_DIR.mkdir(exist_ok=True)
MODELS_DIR = BASE_DIR / "web_ui" / "models"
BLENDER_SCRIPT = BASE_DIR / "blender_export_glb.py"
BLENDER_BIN = shutil.which("blender") or "blender"

CHARACTERS = sorted([
    d for d in os.listdir(MIXAMO_DIR)
    if (MIXAMO_DIR / d).is_dir() and d not in ("std_bvhs", "mean_var")
])

GROUP_A = {"Aj", "BigVegas", "Kaya", "SportyGranny"}
GROUP_B = {"Goblin_m", "Mousey_m", "Mremireh_m", "Vampire_m"}

STYLE_CONFIGS = {
    "mocap_bfa": {
        "label": "BFA Style Transfer",
        "config": BASE_DIR / "style_transfer" / "global_info" / "bfa_dataset.yml",
    },
    "mocap_xia": {
        "label": "Xia Style Transfer",
        "config": BASE_DIR / "style_transfer" / "global_info" / "xia_dataset.yml",
    },
}

CMU_DIR = STYLE_DATA_DIR / "cmu_mocap"
CMU_DESCRIPTIONS = {}


def parse_cmu_index():
    """Parse the CMU index file to get motion descriptions."""
    index_file = CMU_DIR / "cmu-mocap-index-text.txt"
    descriptions = {}
    if not index_file.is_file():
        return descriptions
    with open(index_file, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("Subject") or line.startswith("Carnegie"):
                continue
            parts = line.split("\t", 1)
            if len(parts) == 2:
                motion_id = parts[0].strip()
                desc = parts[1].strip()
                descriptions[motion_id] = desc
    return descriptions


def discover_cmu():
    """Discover CMU mocap subjects and their motions."""
    if not CMU_DIR.is_dir():
        return None
    global CMU_DESCRIPTIONS
    CMU_DESCRIPTIONS = parse_cmu_index()

    subjects = {}
    for subj_dir in sorted(CMU_DIR.iterdir()):
        if not subj_dir.is_dir():
            continue
        subj_id = subj_dir.name
        bvh_files = sorted([f.name for f in subj_dir.iterdir() if f.suffix == ".bvh"])
        if not bvh_files:
            continue
        motions = []
        for f in bvh_files:
            stem = f.replace(".bvh", "")
            desc = CMU_DESCRIPTIONS.get(stem.replace("_", "_"), "")
            motions.append({"file": stem, "description": desc})
        subjects[subj_id] = {
            "motion_count": len(motions),
            "motions": motions,
        }
    return subjects


def discover_datasets():
    ds = {"mixamo": {"label": "Mixamo (Retargeting)", "characters": {}}}
    for name in CHARACTERS:
        char_dir = MIXAMO_DIR / name
        motions = sorted([f.replace(".bvh", "") for f in os.listdir(char_dir) if f.endswith(".bvh")])
        ds["mixamo"]["characters"][name] = {
            "display_name": name.replace("_m", "").replace("_", " "),
            "group": "B" if name in GROUP_B else "A",
            "motion_count": len(motions),
        }

    for folder, meta in STYLE_CONFIGS.items():
        data_path = STYLE_DATA_DIR / folder
        if not data_path.is_dir():
            continue

        style_names = []
        if meta["config"].is_file():
            with open(meta["config"]) as f:
                cfg = yaml.safe_load(f)
            style_names = [s.lower() for s in cfg.get("style_names", [])]

        bvh_files = sorted([f for f in os.listdir(data_path) if f.endswith(".bvh") and f != "rest.bvh"])
        styles = {}
        for f in bvh_files:
            stem = f.replace(".bvh", "").strip()
            matched_style = None
            for sn in style_names:
                if stem.lower().startswith(sn + "_") or stem.lower() == sn:
                    matched_style = sn
                    break
            if not matched_style:
                matched_style = stem.split("_")[0]
            styles.setdefault(matched_style, []).append(stem)

        n_styles = len(styles)
        ds[folder] = {"label": f"{meta['label']} ({n_styles} styles)", "styles": styles}

    cmu_subjects = discover_cmu()
    if cmu_subjects:
        total_motions = sum(s["motion_count"] for s in cmu_subjects.values())
        ds["cmu_mocap"] = {
            "label": f"CMU MoCap ({len(cmu_subjects)} subjects, {total_motions} motions)",
            "subjects": cmu_subjects,
        }

    return ds

DATASETS = discover_datasets()


def get_test_type(src, dest):
    if (src in GROUP_A and dest in GROUP_A) or (src in GROUP_B and dest in GROUP_B):
        return "intra"
    return "cross"


@app.route("/")
def index():
    return send_from_directory("web_ui", "index.html")


@app.route("/api/datasets")
def list_datasets():
    summary = {}
    for ds_id, ds in DATASETS.items():
        entry = {"label": ds["label"]}
        if "characters" in ds:
            entry["type"] = "retargeting"
            entry["characters"] = [
                {"name": name, **info} for name, info in ds["characters"].items()
            ]
        elif "subjects" in ds:
            entry["type"] = "cmu"
            entry["subjects"] = {
                sid: {"motion_count": s["motion_count"]}
                for sid, s in ds["subjects"].items()
            }
        elif "styles" in ds:
            entry["type"] = "style_transfer"
            entry["styles"] = {
                style: len(clips) for style, clips in ds["styles"].items()
            }
        summary[ds_id] = entry
    return jsonify(summary)


@app.route("/api/characters")
def list_characters():
    chars = []
    for name in CHARACTERS:
        chars.append({
            "name": name,
            "display_name": name.replace("_m", "").replace("_", " "),
            "group": "B" if name in GROUP_B else "A",
        })
    return jsonify(chars)


@app.route("/api/motions/<character>")
def list_motions(character):
    char_dir = MIXAMO_DIR / character
    if not char_dir.is_dir():
        return jsonify({"error": "Character not found"}), 404
    motions = sorted([
        f.replace(".bvh", "")
        for f in os.listdir(char_dir)
        if f.endswith(".bvh")
    ])
    return jsonify(motions)


@app.route("/api/bvh/<character>/<path:motion>")
def get_bvh(character, motion):
    bvh_path = MIXAMO_DIR / character / f"{motion}.bvh"
    if not bvh_path.is_file():
        return jsonify({"error": "BVH not found"}), 404
    return send_file(bvh_path, mimetype="text/plain")


@app.route("/api/style_motions/<dataset>")
def list_style_motions(dataset):
    ds = DATASETS.get(dataset)
    if not ds or "styles" not in ds:
        return jsonify({"error": "Dataset not found"}), 404
    return jsonify(ds["styles"])


@app.route("/api/style_motions/<dataset>/<path:motion>")
def get_style_bvh(dataset, motion):
    ds = DATASETS.get(dataset)
    if not ds or "styles" not in ds:
        return jsonify({"error": "Dataset not found"}), 404
    bvh_path = STYLE_DATA_DIR / dataset / f"{motion}.bvh"
    if not bvh_path.is_file():
        return jsonify({"error": "BVH not found"}), 404
    return send_file(bvh_path, mimetype="text/plain")


@app.route("/api/cmu/subjects")
def list_cmu_subjects():
    ds = DATASETS.get("cmu_mocap")
    if not ds:
        return jsonify({"error": "CMU dataset not found"}), 404
    return jsonify({
        sid: {"motion_count": s["motion_count"]}
        for sid, s in ds["subjects"].items()
    })


@app.route("/api/cmu/motions/<subject>")
def list_cmu_motions(subject):
    ds = DATASETS.get("cmu_mocap")
    if not ds or subject not in ds["subjects"]:
        return jsonify({"error": "Subject not found"}), 404
    return jsonify(ds["subjects"][subject]["motions"])


@app.route("/api/cmu/bvh/<subject>/<motion>")
def get_cmu_bvh(subject, motion):
    bvh_path = CMU_DIR / subject / f"{motion}.bvh"
    if not bvh_path.is_file():
        return jsonify({"error": "BVH not found"}), 404
    return send_file(bvh_path, mimetype="text/plain")


@app.route("/api/models")
def list_models():
    models_dir = BASE_DIR / "web_ui" / "models"
    if not models_dir.is_dir():
        return jsonify([])
    models = sorted([
        {"file": f.name, "url": f"/models/{f.name}", "size_mb": round(f.stat().st_size / 1024 / 1024, 1)}
        for f in models_dir.iterdir()
        if f.suffix.lower() in (".glb", ".gltf")
    ], key=lambda m: m["file"])
    return jsonify(models)


@app.route("/api/retarget", methods=["POST"])
def retarget():
    data = request.json
    src = data.get("source_character")
    dest = data.get("target_character")
    motion = data.get("motion")

    if not all([src, dest, motion]):
        return jsonify({"error": "Missing parameters"}), 400

    src_bvh = MIXAMO_DIR / src / f"{motion}.bvh"
    dest_bvh = MIXAMO_DIR / dest / f"{motion}.bvh"

    if not src_bvh.is_file():
        return jsonify({"error": f"Source BVH not found: {src}/{motion}.bvh"}), 404
    if not dest_bvh.is_file():
        return jsonify({"error": f"Target BVH not found: {dest}/{motion}.bvh"}), 404

    test_type = get_test_type(src, dest)
    job_id = str(uuid.uuid4())[:8]
    output_dir = RESULTS_DIR / job_id
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "result.bvh"

    # eval_single_pair.py prepends "./" to the output path, so we must use
    # a path relative to the retargeting/ working directory
    rel_output = os.path.relpath(output_file, RETARGET_DIR)

    bvh_name = f"{motion}.bvh".replace(" ", "_")
    src_path = f"./datasets/Mixamo/{src}/{bvh_name}"
    dest_path = f"./datasets/Mixamo/{dest}/{bvh_name}"

    cmd = [
        sys.executable, "eval_single_pair.py",
        f"--input_bvh={src_path}",
        f"--target_bvh={dest_path}",
        f"--output_filename={rel_output}",
        f"--test_type={test_type}",
    ]

    try:
        result = subprocess.run(
            cmd, cwd=str(RETARGET_DIR), capture_output=True, text=True, timeout=120
        )
        if result.returncode != 0:
            return jsonify({"error": "Retargeting failed", "details": result.stderr}), 500
    except subprocess.TimeoutExpired:
        return jsonify({"error": "Retargeting timed out"}), 500

    if not output_file.is_file():
        return jsonify({
            "error": "Output file not generated",
            "details": result.stdout + result.stderr
        }), 500

    return jsonify({"job_id": job_id, "status": "complete"})


@app.route("/api/result/<job_id>")
def get_result(job_id):
    result_file = RESULTS_DIR / job_id / "result.bvh"
    if not result_file.is_file():
        return jsonify({"error": "Result not found"}), 404
    return send_file(result_file, mimetype="text/plain")


@app.route("/api/result/<job_id>/download")
def download_result(job_id):
    result_file = RESULTS_DIR / job_id / "result.bvh"
    if not result_file.is_file():
        return jsonify({"error": "Result not found"}), 404
    return send_file(result_file, as_attachment=True, download_name="retargeted.bvh")


@app.route("/api/skin", methods=["POST"])
def skin_motion():
    """Run Blender to produce a GLB with proper skinning weights."""
    data = request.json or {}
    model = data.get("model")
    if not model:
        return jsonify({"error": "No model specified"}), 400

    model_path = MODELS_DIR / f"{model}.glb"
    if not model_path.is_file():
        model_path = MODELS_DIR / f"{model}.fbx"
    if not model_path.is_file():
        return jsonify({"error": f"Model not found: {model}"}), 404

    bvh_path = None
    cache_parts = [model]

    if data.get("job_id"):
        bvh_path = RESULTS_DIR / data["job_id"] / "result.bvh"
        cache_parts.append(f"job_{data['job_id']}")
    elif data.get("character") and data.get("motion"):
        bvh_path = MIXAMO_DIR / data["character"] / f"{data['motion']}.bvh"
        cache_parts.append(f"mix_{data['character']}_{data['motion']}")
    elif data.get("dataset") and data.get("clip"):
        bvh_path = STYLE_DATA_DIR / data["dataset"] / f"{data['clip']}.bvh"
        cache_parts.append(f"style_{data['dataset']}_{data['clip']}")
    elif data.get("cmu_subject") and data.get("cmu_motion"):
        bvh_path = CMU_DIR / data["cmu_subject"] / f"{data['cmu_motion']}.bvh"
        cache_parts.append(f"cmu_{data['cmu_subject']}_{data['cmu_motion']}")

    if not bvh_path or not bvh_path.is_file():
        return jsonify({"error": "BVH file not found"}), 404

    cache_key = hashlib.md5("_".join(cache_parts).encode()).hexdigest()[:12]
    output_glb = SKINNED_DIR / f"{cache_key}.glb"

    if output_glb.is_file():
        return jsonify({"glb_url": f"/api/skinned/{cache_key}.glb"})

    cmd = [
        BLENDER_BIN, "--background", "--python", str(BLENDER_SCRIPT),
        "--",
        f"--model_file={model_path}",
        f"--bvh_file={bvh_path}",
        f"--output_glb={output_glb}",
    ]

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=120
        )
        if result.returncode != 0 or not output_glb.is_file():
            details = (result.stderr or result.stdout)[-800:]
            return jsonify({"error": "Blender skinning failed", "details": details}), 500
    except subprocess.TimeoutExpired:
        return jsonify({"error": "Blender skinning timed out"}), 500
    except FileNotFoundError:
        return jsonify({"error": "Blender not found on system"}), 500

    return jsonify({"glb_url": f"/api/skinned/{cache_key}.glb"})


@app.route("/api/skinned/<filename>")
def get_skinned(filename):
    filepath = SKINNED_DIR / filename
    if not filepath.is_file():
        return jsonify({"error": "Skinned file not found"}), 404
    return send_file(filepath, mimetype="model/gltf-binary")


if __name__ == "__main__":
    print(f"Found {len(CHARACTERS)} Mixamo characters: {', '.join(CHARACTERS)}")
    for ds_id, ds in DATASETS.items():
        if ds_id == "mixamo":
            continue
        if "styles" in ds:
            total = sum(len(v) for v in ds["styles"].values())
            print(f"  {ds['label']}: {total} clips across {len(ds['styles'])} styles")
        elif "subjects" in ds:
            total = sum(s["motion_count"] for s in ds["subjects"].values())
            print(f"  {ds['label']}: {total} motions across {len(ds['subjects'])} subjects")
    app.run(host="0.0.0.0", port=5001, debug=True)
