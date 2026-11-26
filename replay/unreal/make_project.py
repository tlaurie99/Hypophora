"""Create the Unreal render project (plain Python, run outside Unreal).

    python -m replay.unreal.make_project

Creates C:/UE/CanAI_Render (outside OneDrive: Unreal writes tens of GB of cache that OneDrive would sync and lock).
Enables Cesium for Unreal, Python, Movie Render Queue, Water. Unreal's Python gets replay/unreal on its path, so the
build scripts stay in this repo. Secrets (Cesium ion token or Google Maps key) go in C:/UE/CanAI_Render/secrets.json,
never in the repo:
    {"cesium_ion_token": "..."}            Google Photorealistic 3D Tiles via Cesium ion (asset 2275207)
    {"google_maps_key": "..."}             or directly from Google's Map Tiles API
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_DIR = Path("C:/UE/CanAI_Render")
PROJECT = PROJECT_DIR / "CanAI_Render.uproject"
REPO = Path(__file__).resolve().parents[2]
ENGINE = Path("C:/Program Files/Epic Games/UE_5.8")
EDITOR = ENGINE / "Engine/Binaries/Win64/UnrealEditor.exe"

UPROJECT = {
    "FileVersion": 3,
    "EngineAssociation": "5.8",
    "Category": "",
    "Description": "Can AI - US1549 replay renderer",
    "Plugins": [
        {"Name": "CesiumForUnreal", "Enabled": True},
        {"Name": "PythonScriptPlugin", "Enabled": True},
        {"Name": "EditorScriptingUtilities", "Enabled": True},
        {"Name": "MovieRenderPipeline", "Enabled": True},
        {"Name": "Water", "Enabled": True},
        {"Name": "Niagara", "Enabled": True},
        {"Name": "CascadeToNiagaraConverter", "Enabled": True},  # its Python API builds the FX Niagara systems
    ],
}

DEFAULT_ENGINE = f"""[/Script/PythonScriptPlugin.PythonScriptPluginSettings]
+AdditionalPaths=(Path="{(REPO / 'replay' / 'unreal').as_posix()}")
bRemoteExecution=False

[/Script/CesiumRuntime.CesiumRuntimeSettings]
; default 4096 items: too few to keep a city plus a flight path between runs, so every render re-downloaded tiles
MaxCacheItems=200000
RequestsPerCachePrune=1000000

[/Script/EngineSettings.GameMapsSettings]
EditorStartupMap=/Engine/Maps/Templates/OpenWorld

[/Script/Engine.RendererSettings]
r.DynamicGlobalIlluminationMethod=1
r.ReflectionMethod=1
r.Shadow.Virtual.Enable=1
r.AllowStaticLighting=False
r.DefaultFeature.AutoExposure=True
r.DefaultFeature.AutoExposure.ExtendDefaultLuminanceRange=True
r.DefaultFeature.MotionBlur=True
r.SkinCache.CompileShaders=True
r.CustomDepth=3

[/Script/WindowsTargetPlatform.WindowsTargetSettings]
DefaultGraphicsRHI=DefaultGraphicsRHI_DX12
"""


def main():
    (PROJECT_DIR / "Config").mkdir(parents=True, exist_ok=True)
    (PROJECT_DIR / "Content").mkdir(exist_ok=True)
    (PROJECT_DIR / "Scripts").mkdir(exist_ok=True)
    PROJECT.write_text(json.dumps(UPROJECT, indent=2), encoding="utf-8")
    (PROJECT_DIR / "Config" / "DefaultEngine.ini").write_text(DEFAULT_ENGINE, encoding="utf-8")
    (PROJECT_DIR / "Config" / "DefaultGame.ini").write_text("[/Script/EngineSettings.GeneralProjectSettings]\nProjectName=CanAI_Render\n", encoding="utf-8")
    # -ExecutePythonScript wants a path without spaces; the repo path has one, so a 2-line launcher lives here.
    (PROJECT_DIR / "Scripts" / "run_build.py").write_text("import ue_build\nue_build.main()\n", encoding="utf-8")
    (PROJECT_DIR / "Scripts" / "run_render.py").write_text("import ue_render\nue_render.main()\n", encoding="utf-8")
    print(PROJECT)
    print("secrets:", PROJECT_DIR / "secrets.json", "(exists)" if (PROJECT_DIR / "secrets.json").exists() else "(missing)")


if __name__ == "__main__":
    main()
