"""Render Level Sequences with Movie Render Queue. Runs INSIDE the Unreal editor:

    python -m replay.unreal.launch render

Reads C:/UE/CanAI_Render/render_request.json (optional):
    {"sequences": ["/Game/US1549/Seq/LS_chip_hudson_delay35_176_188"],   default: everything ue_build made
     "resolution": [1920, 1080], "temporal_samples": 8, "warmup_frames": 240, "format": "png",
     "frames": [150, 153],                                   optional: render only this frame range (sequence frames)
     "variants": [{"name": "noclouds", "cvars": ["r.VolumetricCloud 0"]}]}   optional: one job per variant
                                                             (diagnostics / look tests), frames in <sequence>__<name>/
Frames go to C:/UE/CanAI_Render/Saved/frames/<sequence>/ (outside OneDrive); when the queue finishes, each is encoded to
video_editor/us1549/render/clips/<sequence>.mp4 with ffmpeg (H.264 CRF 16) and the editor is left open.
Status: C:/UE/CanAI_Render/Saved/canai_render.json.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import unreal

REPO = Path(__file__).resolve().parents[2]
PROJECT_DIR = Path("C:/UE/CanAI_Render")
RENDER = REPO / "video_editor" / "us1549" / "render"
STATUS = PROJECT_DIR / "Saved" / "canai_render.json"
# intermediate PNGs stay out of OneDrive (GBs per shot); only the encoded clips/ live in the repo tree
FRAMES = PROJECT_DIR / "Saved" / "frames"
LEVEL = "/Game/US1549/L_US1549"
# max_fps caps the engine tick while rendering: Cesium streams in wall-clock time and MRQ would otherwise outrun it
# prime: render the shot once cheaply (1 sample, frames to frames/_prime) to fill Cesium's disk cache, no encode
DEFAULTS = {"resolution": [1920, 1080], "temporal_samples": 8, "warmup_frames": 240, "format": "png", "max_fps": 12,
            "prime": False}
_keep: dict = {}


def status(**kw):
    s = json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.exists() else {}
    s.update(kw)
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")
    unreal.log(f"[CANAI] render status {kw}")


def encode(seq_name: str, fps: int, first_keep: int = 0) -> str | None:
    frames = FRAMES / seq_name
    pngs = [p for p in sorted(frames.glob("*.png")) if int(p.name.rsplit(".", 2)[1]) >= first_keep]
    if not pngs:
        return None
    out = RENDER / "clips" / f"{seq_name}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    stem = pngs[0].name.rsplit(".", 2)[0]
    cmd = [ffmpeg, "-y", "-framerate", str(fps), "-start_number", pngs[0].name.rsplit(".", 2)[1],
           "-i", str(frames / f"{stem}.%04d.png"), "-c:v", "libx264", "-crf", "16", "-preset", "slow",
           "-pix_fmt", "yuv420p", str(out)]
    subprocess.run(cmd, check=False, capture_output=True)
    return str(out) if out.exists() else None


def on_finished(executor, success):
    clips = [None if prime else encode(n, f, k) for n, f, k, prime in _keep["jobs"]]
    status(done=True, success=bool(success), clips=clips, finished=time.strftime("%Y-%m-%d %H:%M:%S"))


def main():
    req = dict(DEFAULTS)
    rp = PROJECT_DIR / "render_request.json"
    if rp.exists():
        req.update(json.loads(rp.read_text(encoding="utf-8")))
    built = json.loads((PROJECT_DIR / "Saved" / "canai_build.json").read_text(encoding="utf-8"))
    keep_from = {s["path"]: int(s.get("keep_from", 0)) for s in built.get("sequences", [])}
    if "sequences" not in req:
        req["sequences"] = list(keep_from)
    status(started=time.strftime("%Y-%m-%d %H:%M:%S"), done=False, request=req)
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).load_level(LEVEL)
    mrq = unreal.get_editor_subsystem(unreal.MoviePipelineQueueSubsystem)
    queue = mrq.get_queue()
    queue.delete_all_jobs()
    world = unreal.EditorLevelLibrary.get_editor_world()
    geos = [(g.get_actor_label(), g.get_editor_property("origin_longitude"), g.get_editor_property("origin_latitude"),
             g.get_editor_property("origin_height")) for g in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.CesiumGeoreference)]
    status(georeferences=geos)  # must be exactly one, at the Hudson origin
    tilesets = unreal.GameplayStatics.get_all_actors_of_class(world, unreal.Cesium3DTileset)
    info = []
    for t in tilesets:
        if req.get("tile_stats"):
            t.set_editor_property("log_selection_stats", True)
        gref = t.get_editor_property("georeference")
        info.append({"label": t.get_actor_label(), "loc": str(t.get_actor_location()), "hidden": t.is_hidden_ed(),
                     "georeference": gref.get_actor_label() if gref else None,
                     "source": str(t.get_editor_property("tileset_source")), "asset": t.get_editor_property("ion_asset_id")})
    status(tilesets=info)
    _keep["jobs"] = []
    variants = req.get("variants") or [{"name": "", "cvars": []}]
    for path, var in ((p, v) for p in req["sequences"] for v in variants):
        seq = unreal.load_asset(path)
        name = path.rsplit("/", 1)[-1] + (f"__{var['name']}" if var["name"] else "")
        fps = seq.get_display_rate().numerator
        job = queue.allocate_new_job(unreal.MoviePipelineExecutorJob)
        job.sequence = unreal.SoftObjectPath(path)
        job.map = unreal.SoftObjectPath(world.get_path_name())
        job.job_name = name
        cfg = job.get_configuration()
        out = cfg.find_or_add_setting_by_class(unreal.MoviePipelineOutputSetting)
        out_dir = FRAMES / ("_prime" if req["prime"] else name)
        out.output_directory = unreal.DirectoryPath(out_dir.as_posix())
        out.output_resolution = unreal.IntPoint(*req["resolution"])
        out.file_name_format = "frame.{frame_number}"
        first_keep = keep_from.get(path, 0)
        if first_keep and not req.get("frames"):
            # pre-roll frames (tile streaming along the path) are rendered, then dropped at encode
            out.use_custom_playback_range = True
            out.custom_start_frame, out.custom_end_frame = 0, seq.get_playback_end()
        if req.get("frames"):  # frames are counted from the kept window start (keep_from)
            # lead_frames: render this many frames before the range too, so Cesium streams tiles along the camera path
            # (warm-up frames hold the camera still, and MRQ restarts streaming at the shot start); dropped at encode
            lead = int(req.get("lead_frames", 0))
            out.use_custom_playback_range = True
            f0, f1 = first_keep + int(req["frames"][0]), first_keep + int(req["frames"][1])
            out.custom_start_frame = max(0, f0 - lead)
            out.custom_end_frame = f1
            first_keep = f0
        cvars = list(var["cvars"]) + ([f"t.MaxFPS {req['max_fps']}"] if req.get("max_fps") else [])
        if cvars:
            cv = cfg.find_or_add_setting_by_class(unreal.MoviePipelineConsoleVariableSetting)
            cmds = list(cv.get_editor_property("start_console_commands"))
            cv.set_editor_property("start_console_commands", cmds + cvars)
        out.zero_pad_frame_numbers = 4
        cfg.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase)
        cfg.find_or_add_setting_by_class(unreal.MoviePipelineImageSequenceOutput_PNG)
        aa = cfg.find_or_add_setting_by_class(unreal.MoviePipelineAntiAliasingSetting)
        aa.override_anti_aliasing = True
        aa.anti_aliasing_method = unreal.AntiAliasingMethod.AAM_NONE  # temporal samples do the AA and the motion blur
        aa.spatial_sample_count = int(req.get("spatial_samples", 1))  # more wall time per frame for tile streaming
        aa.temporal_sample_count = 1 if req["prime"] else req["temporal_samples"]
        aa.engine_warm_up_count = req["warmup_frames"]  # lets Cesium stream the tiles before frame 0
        aa.render_warm_up_count = 32
        aa.use_camera_cut_for_warm_up = False
        go = cfg.find_or_add_setting_by_class(unreal.MoviePipelineGameOverrideSetting)
        go.cinematic_quality_settings = True
        go.texture_streaming = unreal.MoviePipelineTextureStreamingMethod.DISABLED
        _keep["jobs"].append((name, fps, first_keep, req["prime"]))
    executor = mrq.render_queue_with_executor(unreal.MoviePipelinePIEExecutor)
    executor.on_executor_finished_delegate.add_callable(on_finished)
    _keep["executor"] = executor
    status(queued=[j[0] for j in _keep["jobs"]])
