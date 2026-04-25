#!/usr/bin/env python3
"""Audio Automator — Flask server for batch audiobook processing."""
import os, sys, json, time, glob, logging
from pathlib import Path
from flask import Flask, jsonify, request, send_file, send_from_directory

app = Flask(__name__, static_folder='static', static_url_path='')
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
PRESETS_DIR = BASE_DIR / 'presets'
JOBS_DIR = BASE_DIR / 'jobs'
ROOM_TONE_DIR = BASE_DIR / 'room_tone'
JOBS_DIR.mkdir(exist_ok=True)
ROOM_TONE_DIR.mkdir(exist_ok=True)

from engine import process_batch, preview_file, load_chain

# In-memory job status store
job_statuses = {}

# ============================================================================
# Preset helpers
# ============================================================================
def load_all_presets():
    """Load all preset JSON files, with base inheritance."""
    presets = {}
    raw = {}
    for fpath in sorted(PRESETS_DIR.glob("*.json")):
        with open(fpath) as f:
            data = json.load(f)
            raw[data["key"]] = data

    for key, data in raw.items():
        # Apply base inheritance
        base_key = data.get("base")
        if base_key and base_key in raw:
            merged = raw[base_key].copy()
            merged.update(data)
            merged["name"] = data["name"]
            merged["key"] = data["key"]
            merged["base"] = base_key
            presets[key] = merged
        else:
            presets[key] = data
    return presets


def get_preset(name):
    all_p = load_all_presets()
    return all_p.get(name)

# ============================================================================
# Routes
# ============================================================================
@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/api/presets')
def api_presets():
    all_p = load_all_presets()
    summary = [{"name": p["name"], "key": p["key"],
                "lufs_target": p.get("lufs_target"),
                "rms_target_db": p.get("rms_target_db"),
                "formats": p.get("formats", [])}
               for p in all_p.values()]
    return jsonify(sorted(summary, key=lambda x: x["name"]))

@app.route('/api/presets/<name>')
def api_preset(name):
    preset = get_preset(name)
    if not preset:
        return jsonify({"error": f"Preset '{name}' not found"}), 404
    return jsonify(preset)

@app.route('/api/jobs', methods=['POST'])
def create_job():
    data = request.get_json() or {}
    ts = time.strftime("%Y%m%d_%H%M%S")
    job_id = f"job_{ts}"
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    job_statuses[job_id] = {"status": "idle", "message": "Job created"}

    # Save job config
    with open(job_dir / "config.json", "w") as f:
        json.dump(data, f, indent=2, default=str)

    return jsonify({"job_id": job_id})

@app.route('/api/jobs/<job_id>/files', methods=['POST'])
def add_files(job_id):
    data = request.get_json() or {}
    files = data.get("files", [])
    job_dir = JOBS_DIR / job_id
    if not job_dir.exists():
        return jsonify({"error": "Job not found"}), 404

    # Save file list
    file_list_path = job_dir / "file_list.json"
    existing = []
    if file_list_path.exists():
        with open(file_list_path) as f:
            existing = json.load(f)
    existing.extend(files)
    with open(file_list_path, "w") as f:
        json.dump(existing, f, indent=2)

    return jsonify({"count": len(files), "total": len(existing)})

@app.route('/api/jobs/<job_id>')
def job_status(job_id):
    status = job_statuses.get(job_id, {"status": "unknown"})
    job_dir = JOBS_DIR / job_id
    files = []
    file_list_path = job_dir / "file_list.json"
    if file_list_path.exists():
        with open(file_list_path) as f:
            files = json.load(f)

    manifest = None
    manifest_path = job_dir / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path) as f:
            manifest = json.load(f)

    return jsonify({
        **status,
        "job_id": job_id,
        "files": files,
        "file_count": len(files),
        "manifest": manifest
    })

@app.route('/api/jobs/<job_id>/preview', methods=['POST'])
def preview(job_id):
    data = request.get_json() or {}
    file_idx = data.get("file_index", 0)
    start_secs = data.get("start_secs", 0)
    duration_secs = data.get("duration_secs", 30)

    job_dir = JOBS_DIR / job_id
    file_list_path = job_dir / "file_list.json"
    if not file_list_path.exists():
        return jsonify({"error": "No files in job"}), 400

    with open(file_list_path) as f:
        files = json.load(f)

    if file_idx >= len(files):
        return jsonify({"error": "File index out of range"}), 400

    input_path = files[file_idx]
    config_path = job_dir / "config.json"
    with open(config_path) as f:
        config = json.load(f)

    preset = get_preset(config.get("preset"))
    if not preset:
        return jsonify({"error": "Preset not found"}), 400

    chain_specs = config.get("chain", [])
    room_tone = config.get("room_tone")

    try:
        preview_path = preview_file(
            input_path, preset, chain_specs,
            room_tone_path=room_tone,
            start_secs=start_secs,
            duration_secs=duration_secs
        )
        # Store preview path for streaming
        job_statuses[job_id] = {
            "status": "previewing",
            "preview_path": preview_path,
            "message": f"Preview of file {file_idx + 1} ready"
        }
        return jsonify({
            "message": "Preview ready",
            "preview_url": f"/api/jobs/{job_id}/preview-audio"
        })
    except Exception as e:
        logger.exception("Preview failed")
        return jsonify({"error": str(e)}), 500

@app.route('/api/jobs/<job_id>/preview-audio')
def preview_audio(job_id):
    status = job_statuses.get(job_id, {})
    preview_path = status.get("preview_path")
    if not preview_path or not os.path.isfile(preview_path):
        return jsonify({"error": "No preview available"}), 404
    return send_file(preview_path, mimetype="audio/wav")

@app.route('/api/jobs/<job_id>/process', methods=['POST'])
def process_job(job_id):
    job_dir = JOBS_DIR / job_id
    config_path = job_dir / "config.json"
    file_list_path = job_dir / "file_list.json"

    if not config_path.exists() or not file_list_path.exists():
        return jsonify({"error": "Incomplete job config"}), 400

    with open(config_path) as f:
        config = json.load(f)
    with open(file_list_path) as f:
        files = json.load(f)

    preset = get_preset(config.get("preset"))
    if not preset:
        return jsonify({"error": "Preset not found"}), 400

    chain_specs = config.get("chain", [])
    room_tone = config.get("room_tone")
    book_title = config.get("book_title", "Audio")

    def status_cb(jid, status, idx, total):
        job_statuses[jid] = {
            "status": status,
            "current": idx + 1,
            "total": total,
            "message": f"Processing file {idx + 1} of {total}"
        }

    job_statuses[job_id] = {"status": "processing", "message": "Starting batch..."}

    try:
        manifest = process_batch(
            job_id, files, preset, chain_specs,
            room_tone_path=room_tone,
            book_title=book_title,
            status_callback=status_cb
        )
        job_statuses[job_id] = {
            "status": manifest["job_status"],
            "message": "Batch complete",
            "total_ok": manifest["total_ok"],
            "total_err": manifest["total_err"]
        }
        return jsonify(manifest)
    except Exception as e:
        logger.exception("Batch processing failed")
        job_statuses[job_id] = {"status": "error", "message": str(e)}
        return jsonify({"error": str(e)}), 500

@app.route('/api/jobs/<job_id>/manifest')
def job_manifest(job_id):
    manifest_path = JOBS_DIR / job_id / "manifest.json"
    if not manifest_path.exists():
        return jsonify({"error": "No manifest yet"}), 404
    with open(manifest_path) as f:
        return jsonify(json.load(f))

@app.route('/api/room-tone')
def list_room_tone():
    files = []
    for fpath in sorted(ROOM_TONE_DIR.glob("*.wav")):
        files.append({
            "name": fpath.name,
            "path": str(fpath),
            "size_kb": round(fpath.stat().st_size / 1024, 1)
        })
    return jsonify(files)

# ============================================================================
# Main
# ============================================================================
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 7333))
    print(f"\n  Audio Automator starting → http://localhost:{port}\n")
    app.run(host='0.0.0.0', port=port, debug=True)
