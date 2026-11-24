"""US Airways 1549 environment: dual engine failure after take-off from LaGuardia (A320, JSBSim).

    env = Env(variant="hudson" | "lga" | "teb", fairness="nodelay" | "delay35", seed=None)

Chip (the agent) commands autopilot SETPOINTS (pitch attitude, course, roll feed-forward) and the flap lever
(branch pid-autopilot). A Beard & McLain successive-loop-closure PID autopilot (common/autopilot.py) turns them into
aileron/elevator commands; the aircraft file's yaw damper handles the rudder. The simplified Airbus "normal law"
(common/fbw.py) is still used for the replayed decision-delay window (real crew's sidestick) and the ground roll.
Everything else is automated: APU start, ditching switch, landing gear, ground spoilers, brakes and nosewheel steering. The env computes NO reward (placeholder 0.0): the
RewardDesigner's wrapper reads `info["reward_inputs"]`. See rl_utils/envs/us1549_env_spec.yaml for the full contract.

Reusable parts live in rl_utils/envs/common/ (JSBSim wrapper, FBW layer, failure injection, human factors, geometry).
"""
from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .common.failure_injection import Apu, EngineOut, apply_failures, update_failures
from .common.autopilot import Autopilot, AutopilotParams, FlareLaw, FlareParams
from .common.fbw import NormalLawParams, SidestickNormalLaw
from .common.geo import FT_TO_M, GeoFrame, RunwayGeom, bearing_deg, corridor_polygon, point_in_polygon, wrap180
from .common.human_factors import ActionDelay, FdrReplay, HumanFactors, ObservationNoise
from .common.route import Route, dubins_route, fdr_route, flyable_heights
from .common.jsbsim_core import DEG, FPS_TO_KT, JsbsimSim, pressure_to_msl_offset_ft
from .common.scenario_io import REPO_ROOT, load_scenario, merged_limits

EPISODE = "us1549"
OUTCOMES = ("success", "overrun", "hard_landing", "crash", "ditched_instead")
VARIANT_OUTCOMES = {
    "hudson": ("success", "hard_landing", "crash"),
    "lga": ("success", "overrun", "hard_landing", "crash", "ditched_instead"),
    "teb": ("success", "overrun", "hard_landing", "crash", "ditched_instead"),
}

# A320 flap lever (0, 1, 2, 3, FULL) -> flap angle in the JSBSim model. CONF 2 = 15 deg flaps (+22 slats on the real
# aircraft; slats are folded into the calibrated lift increment of the derived aircraft file).
FLAP_LEVER_DEG = (0.0, 5.0, 15.0, 20.0, 35.0)
# Max flap-extended speed per lever position, KCAS (A320 VFE: CONF 1 230, CONF 2 200, CONF 3 185, FULL 177). [A] model
# of how the limit is enforced (review B1): the surfaces only extend to the highest position whose VFE is above the
# current CAS (+ VFE_MARGIN_KT), and retract to it on overspeed ("load relief"); the lever keeps the agent's selection.
VFE_KCAS = (math.inf, 230.0, 200.0, 185.0, 177.0)
VFE_MARGIN_KT = 0.0
VFE_HYSTERESIS_KT = 5.0   # review R7: extend to a position only when >= 5 kt below its VFE (retract above VFE) -> no flap cycling
FLAP_DETENT_PERIOD_S = 1.0
GEAR_OK_CONTACTS = {"NOSE_LG", "LEFT_MLG", "RIGHT_MLG", "TAIL_1"}  # contact points that are not structure/engines
MAIN_GEAR = {"LEFT_MLG", "RIGHT_MLG"}
# Runway touchdown gates added after review B4 (2026-11-21). All [A] design assumptions (no NTSB/Airbus pass/fail values):
RUNWAY_PITCH_WINDOW_DEG = (0.0, 13.5)   # [A] >= 0: mains first; <= 13.5: A320 tail-strike pitch with struts extended (review R3; 11.5 rejected soft flares; the model's tail touches at ~16 deg and TAIL_1 contact is gated separately)
RUNWAY_CRAB_MAX_DEG = 15.0              # [A] heading within 15 deg of the runway; beyond this the side load is a hard landing
RUNWAY_CRAB_CRASH_DEG = 45.0            # [A] beyond 45 deg the touchdown is sideways: crash
RUNWAY_GS_MAX_KT = 169.0                # [A] A320 tyre speed rating 195 mph = 169 kt ground speed
RUNWAY_TRACK_MAX_DEG = 5.0              # [A] review round 4 (U1): ground TRACK within 5 deg of the runway at touchdown
MAIN_GEAR_HALF_TRACK_M = 3.7            # A320 main gear half-track (7.59 m track); mains must be on the pavement
# Rollout model (review round 3, T1). The rollout is AUTOMATED (the agent does not control it) and documented as
# idealised. JSBSim's tyre model loses most cornering grip when braked, so a simulated rollout in a crosswind skidded off
# the runway side regardless of how well the aircraft was landed. "kinematic": after a touchdown that passes every gate,
# the automation tracks the centreline (idealised steering) and decelerates at ROLLOUT_DECEL_MPS2 from the touchdown
# ground speed; the stopping point vs the runway end decides stopped-on-runway vs overrun (exit speed and distance past
# the end are computed, then the overrun continues at the same deceleration). "simulated" keeps the JSBSim rollout.
ROLLOUT_MODEL = "kinematic"
ROLLOUT_DECEL_MPS2 = 3.0                # [A] ~A320 autobrake MED target deceleration (no reversers: engines out)
KT_TO_MPS = 0.514444

# Hudson River water region and aim point. [A] ASSUMPTION: approximate polygon from a hand-placed centreline +
# half-widths (lat, lon, half_width_m); accuracy ~ +/-150 m. The scenario yaml has only a TODO for this region; if
# the variant yaml later provides `target.river_centerline`, that wins. Verify against NOAA/OSM shoreline.
DEFAULT_RIVER_CENTERLINE = (
    (40.8700, -73.9400, 500.0),
    (40.8517, -73.9573, 600.0),
    (40.8140, -73.9800, 700.0),
    (40.7855, -73.9970, 700.0),
    (40.7713, -74.0094, 700.0),
    (40.7400, -74.0200, 700.0),
    (40.7050, -74.0260, 900.0),
)
HUDSON_AIM_POINT = {"lat_deg": 40.771328, "lon_deg": -74.005694, "heading_deg": 210.7}  # Sully's touchdown [V]

N_TARGET_SLOTS = 4
TARGET_FEATURES = ("valid", "distance_km", "bearing_rel_deg", "heading_err_deg", "cross_track_m")
HISTORY_LEN = 5            # seconds of history, sampled at 1 Hz
HISTORY_CHANNELS = ("airspeed_kcas", "altitude_msl_ft", "vertical_speed_fpm", "pitch_deg", "roll_deg", "aoa_deg")

# (name, unit, low, high) -- order defines the observation vector. Single source of truth, mirrored in the spec yaml
# (and checked against it by the tests).
CORE_OBS = (
    ("airspeed_kcas", "kt", 0.0, 450.0),
    ("altitude_msl_ft", "ft", -500.0, 6000.0),
    ("altitude_agl_ft", "ft", -500.0, 6000.0),
    ("vertical_speed_fpm", "ft/min", -10000.0, 10000.0),
    ("pitch_deg", "deg", -90.0, 90.0),
    ("roll_deg", "deg", -180.0, 180.0),
    ("heading_sin", "-", -1.0, 1.0),
    ("heading_cos", "-", -1.0, 1.0),
    ("flight_path_deg", "deg", -90.0, 90.0),
    ("aoa_deg", "deg", -30.0, 40.0),
    ("sideslip_deg", "deg", -45.0, 45.0),
    ("roll_rate_dps", "deg/s", -90.0, 90.0),
    ("pitch_rate_dps", "deg/s", -90.0, 90.0),
    ("yaw_rate_dps", "deg/s", -90.0, 90.0),
    ("nz_g", "g", -3.0, 5.0),
    ("groundspeed_kt", "kt", 0.0, 450.0),
    ("flap_lever", "idx", 0.0, 4.0),
    ("flap_pos_deg", "deg", 0.0, 40.0),
    ("gear_pos", "0..1", 0.0, 1.0),
    ("apu_state", "0 off/1 starting/2 online", 0.0, 2.0),
    ("ditching_switch", "0/1", 0.0, 1.0),
    ("elapsed_since_strike_s", "s", 0.0, 900.0),
    ("agent_in_control", "0/1", 0.0, 1.0),
    ("alpha_prot_margin_deg", "deg", -30.0, 30.0),
    ("on_ground", "0/1", 0.0, 1.0),
    ("last_action_pitch", "-", -1.0, 1.0),
    ("last_action_course", "-", -1.0, 1.0),
    ("last_action_flaps", "-", -1.0, 1.0),
    ("last_action_roll_ff", "-", -1.0, 1.0),
    ("ap_course_ref_err_deg", "deg", -180.0, 180.0),   # autopilot course reference (route direction here) minus own track
)
# Action -> autopilot setpoints (branch pid-autopilot). [A] ranges:
#   a[0] pitch:   theta_c = AP_PITCH_RANGE_DEG * a                         (-15 .. +15 deg pitch attitude)
#   a[1] course:  chi_c   = route course here + AP_COURSE_RANGE_DEG * a    (ground track; 0 = follow the route direction;
#                 route course = Route.course_ref_deg: tangent interpolated along the current leg, continuous)
#   a[2] flaps:   lever rate (unchanged)
#   a[3] roll ff: phi_ff  = AP_ROLL_FF_RANGE_DEG * a, added to the course loop's bank command
# The course is relative to the current route leg so the setpoint has no 0/360 wrap and 0 is a sensible default.
AP_PITCH_RANGE_DEG = 15.0
AP_COURSE_RANGE_DEG = 90.0
AP_ROLL_FF_RANGE_DEG = 30.0
N_ACTIONS = 4
# control_mode="sidestick" keeps the pre-autopilot interface for the physics/reward regression tests and scripted pilots:
# a = [stick pitch, stick roll, flap lever rate, (unused)] through the FBW normal law; a 3-wide action is zero-padded.
CONTROL_MODES = ("autopilot", "sidestick")
TARGET_BOUNDS = {
    "valid": (0.0, 1.0),
    "distance_km": (0.0, 100.0),
    "bearing_rel_deg": (-180.0, 180.0),
    "heading_err_deg": (-180.0, 180.0),
    "cross_track_m": (-20000.0, 20000.0),
}
# Goal block (human decision 2026-11-22): ONE goal per cell -- hudson: Sully's aim point, lga: runway 13, teb: runway 19
# (variant yaml target.goal_runway). The reward's distance / alignment / glide terms use the same goal, so the observation
# and the reward never point at different runways. Bounds are sized to the glide range (start is ~5-15 km out).
GOAL_FIELDS = (
    ("goal_distance_km", "km", 0.0, 20.0),
    ("goal_bearing_rel_deg", "deg", -180.0, 180.0),      # bearing to the goal threshold minus own heading
    ("goal_heading_err_deg", "deg", -180.0, 180.0),      # goal landing heading minus own heading
    ("goal_cross_track_m", "m", -3000.0, 3000.0),        # lateral offset from the goal's extended centreline (+ right)
    ("goal_glide_margin_km", "km", -10.0, 10.0),         # AGL x GLIDE_RATIO_REF minus distance to the goal
    # 3D aim (human decision 2026-11-22, v2.3): phase 0 = fly to the final-approach point (FAP), phase 1 (latched once the
    # FAP gate is passed) = fly to the touchdown point. Distances are 3D (horizontal + height difference).
    ("goal_phase", "0/1", 0.0, 1.0),
    ("aim_distance_km", "km", 0.0, 20.0),
    ("aim_bearing_rel_deg", "deg", -180.0, 180.0),
    ("aim_height_err_ft", "ft", -3000.0, 3000.0),       # own AGL minus the aim point's height (+ = above it)
)
# [A] 3D aim geometry (v2.3). FAP on the goal's extended centreline FAP_BEFORE_TD_M before the touchdown point at
# FAP_HEIGHT_FT AGL (~3.5 deg path: a dead-stick approach is steeper than the 3 deg ILS). Touchdown point: runways
# TD_BEYOND_THRESHOLD_M past the landing threshold (touchdown zone), on the surface; hudson: Sully's aim point.
FAP_BEFORE_TD_M = 3000.0
FAP_HEIGHT_FT = 600.0
TD_BEYOND_THRESHOLD_M = 300.0
FAP_GATE_LATERAL_M = 1500.0     # passing the FAP counts only within +-1.5 km of the centreline ...
FAP_GATE_HDG_DEG = 90.0         # ... and moving in the landing direction (|heading error| < 90 deg)

# Waypoint route (human decision 2026-11-23, reward v3; common/route.py). hudson: Sully's FDR track + altitude; runways:
# Dubins path from the agent's start pose to the FAP above, then the straight final; heights fall linearly to 0 at the
# touchdown point. The route advances past a waypoint as soon as it is PASSED (captured or not).
WP_SPACING_M = 1000.0           # [A] one waypoint per km of route
WP_CAPTURE_LATERAL_M = 400.0    # [A] horizontal miss that still counts as captured
WP_CAPTURE_ALT_FT = 300.0       # [A] height error that still counts as captured
WP_TURN_RADIUS_M = 1600.0       # [A] ~35 deg bank at ~205 KCAS (Sully's peak bank 35.5 deg)
WP_PASS_MAX_M = 1500.0          # review B M2: a crossing farther than this from the waypoint does not pass it
WP_FIELDS = (
    ("wp_distance_km", "km", 0.0, 20.0),              # 3D distance to the current waypoint
    ("wp_bearing_rel_deg", "deg", -180.0, 180.0),     # bearing to it minus own heading
    ("wp_height_err_ft", "ft", -3000.0, 3000.0),      # own AGL minus its height (+ = above)
    ("wp_cross_track_m", "m", -3000.0, 3000.0),       # offset from the current leg (+ = right of track)
    ("wp_leg_heading_err_deg", "deg", -180.0, 180.0), # route direction at the waypoint minus own heading
    ("wp_next_distance_km", "km", 0.0, 20.0),         # the waypoint after it
    ("wp_next_bearing_rel_deg", "deg", -180.0, 180.0),
    ("wp_next_height_err_ft", "ft", -3000.0, 3000.0),
    ("wp_next2_distance_km", "km", 0.0, 20.0),        # v3.2 (human, 2026-11-24): and the one after that
    ("wp_next2_bearing_rel_deg", "deg", -180.0, 180.0),
    ("wp_next2_height_err_ft", "ft", -3000.0, 3000.0),
    ("wp_remaining_frac", "-", 0.0, 3.0),             # remaining route / route length at the start
)
_FDR_ROUTE_CACHE: dict = {}


def obs_field_list() -> list[tuple[str, str, float, float]]:
    """Full ordered (name, unit, low, high) list of the observation vector."""
    fields = list(CORE_OBS)
    for k in range(N_TARGET_SLOTS):
        for f in TARGET_FEATURES:
            lo, hi = TARGET_BOUNDS[f]
            fields.append((f"target{k}_{f}", {"valid": "0/1", "distance_km": "km", "cross_track_m": "m"}.get(f, "deg"), lo, hi))
    fields.extend(GOAL_FIELDS)
    fields.extend(WP_FIELDS)
    bounds = {n: (lo, hi) for n, _, lo, hi in CORE_OBS}
    for s in range(1, HISTORY_LEN + 1):
        for ch in HISTORY_CHANNELS:
            lo, hi = bounds[ch]
            fields.append((f"hist{s}s_{ch}", dict((n, u) for n, u, _, _ in CORE_OBS)[ch], lo, hi))
    return fields


class Us1549Env(gym.Env):
    """Gymnasium environment for episode us1549 (see module docstring)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        variant: str,
        fairness: str = "nodelay",
        seed: int | None = None,
        *,
        eval_mode: bool = False,
        control_hz: float = 10.0,
        sim_hz: float = 60.0,
        max_time_s: float = 450.0,
        altitude_mode: str = "fdr_pressure_matched",
        touchdown_pitch_margin_deg: float = 4.0,
        scenario_root: str | Path | None = None,
        aircraft: str = "A320_us1549",
        control_mode: str = "autopilot",
        autopilot_params: AutopilotParams | None = None,
        auto_flare: bool = True,
        flare_params: FlareParams | None = None,
    ):
        super().__init__()
        self.variant_name = variant
        self.fairness = fairness
        self.eval_mode = eval_mode
        self.control_dt = 1.0 / control_hz
        self.sim_dt = 1.0 / sim_hz
        self.n_sub = int(round(sim_hz / control_hz))
        self.max_time_s = max_time_s
        self.altitude_mode = altitude_mode
        self.aircraft = aircraft
        if control_mode not in CONTROL_MODES:
            raise ValueError(f"control_mode={control_mode!r}: expected one of {CONTROL_MODES}")
        self.control_mode = control_mode
        self.autopilot_params = autopilot_params        # None -> AutopilotParams() (tuned gains) at every reset
        # branch pid-autoflare (human, 2026-11-24): below FlareParams.engage_ft the flare law owns the pitch setpoint
        # (the agent's pitch action is ignored) and the bank command is held near wings-level; autopilot mode only
        self.auto_flare = bool(auto_flare) and control_mode == "autopilot"
        self.flare_params = flare_params
        self.flare = FlareLaw(flare_params)
        self._pending_seed = seed

        self.scn, self.var, self.scn_dir = load_scenario(EPISODE, variant, scenario_root)
        self.hf = HumanFactors.from_scenario(self.scn["human_factors"], fairness)
        self.ic = self.scn["initial_conditions"]
        self.limits = self._load_limits(touchdown_pitch_margin_deg)
        self.target_type = self.var["target"]["type"]          # "water" | "runway"
        self.frame = GeoFrame(self.ic["position"]["lat_deg"], self.ic["position"]["lon_deg"])
        self._build_targets()
        self.msl_offset_ft = pressure_to_msl_offset_ft(self.ic["weather"]["altimeter_inhg"])

        gt = self.scn_dir / "ground_truth.parquet"
        self.replay = FdrReplay(gt) if (self.hf.decision_delay_s > 0 and gt.exists()) else None
        if self.hf.decision_delay_s > 0 and self.replay is None:
            raise FileNotFoundError(f"fairness={fairness} needs {gt} for the decision-delay replay")
        self.noise = ObservationNoise(
            self.hf.obs_noise,
            {"airspeed_kt": ["airspeed_kcas"], "altitude_ft": ["altitude_msl_ft", "altitude_agl_ft"]},
        )

        fields = obs_field_list()
        self.obs_names = [f[0] for f in fields]
        low = np.array([f[2] for f in fields], dtype=np.float32)
        high = np.array([f[3] for f in fields], dtype=np.float32)
        self.observation_space = spaces.Box(low, high, dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(N_ACTIONS,), dtype=np.float32)  # [pitch, course, flap lever, roll ff]

        self.sim: JsbsimSim | None = None
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------------------------------------
    # setup helpers
    # ------------------------------------------------------------------------------------------------
    def _load_limits(self, pitch_margin: float) -> dict:
        sc = self.scn["success_criteria"]
        if self.var["variant"] == "hudson":
            base = dict(sc["hudson_ditching"])
        else:
            base = dict(sc["runway_variants"])
        lim = merged_limits(self.var.get("success_criteria"), base)
        lim.setdefault("touchdown_pitch_deg", [9.5, 11.0])
        lim["pitch_window_deg"] = (lim["touchdown_pitch_deg"][0] - pitch_margin, lim["touchdown_pitch_deg"][1] + pitch_margin)
        # [A] severity gates separating hard_landing from crash (no NTSB/Airbus pass/fail values exist; see spec)
        lim.setdefault("crash_vs_fpm", 1500.0)
        lim.setdefault("crash_roll_deg", 30.0)
        lim.setdefault("wings_level_deg_max", 5.0)
        lim.setdefault("touchdown_airspeed_kt_max", 131.25)
        return lim

    def _build_targets(self) -> None:
        """Create the target geometry: runway rectangles (runway variants) or river polygon + aim point (hudson)."""
        self.runways: list[RunwayGeom] = []
        self.river_poly = None
        self.ground_elev_ft = 0.0
        if self.target_type == "water":
            cl = self.var["target"].get("river_centerline") or DEFAULT_RIVER_CENTERLINE
            self.river_poly = corridor_polygon(self.frame, [tuple(p) for p in cl])
            a = HUDSON_AIM_POINT
            self.aim = RunwayGeom("aim", self.frame.to_xy(a["lat_deg"], a["lon_deg"]), a["heading_deg"], 1.0, 1.0)
            self.target_slots = [self.aim]
            self.goal = self.aim
            self.ground_elev_ft = 0.0
        else:
            ap = self.scn["airports"][self.var["target"]["airport"]]
            elevs = []
            for name in self.var["target"]["runways"]:
                r = ap["runways"][str(name)]
                if "threshold_lat_deg" in r:
                    lat, lon, disp_ft = r["threshold_lat_deg"], r["threshold_lon_deg"], 0.0
                else:   # Teterboro: coordinates are the physical runway end; threshold is displaced along the heading
                    lat, lon, disp_ft = r["runway_end_lat_deg"], r["runway_end_lon_deg"], r.get("displaced_threshold_ft", 0.0)
                elev = r.get("threshold_elev_ft", r.get("runway_end_elev_ft", ap["elevation_ft_msl"]))
                elevs.append(elev)
                self.runways.append(RunwayGeom(
                    name=str(name), start_xy=self.frame.to_xy(lat, lon), heading_deg=float(r["heading_true_deg"]),
                    length_m=r["length_ft"] * FT_TO_M, width_m=r["width_ft"] * FT_TO_M,
                    threshold_s_m=disp_ft * FT_TO_M, elevation_ft=elev))
            self.target_slots = list(self.runways)
            goal_name = str(self.var["target"].get("goal_runway", ""))
            match = [r for r in self.runways if r.name == goal_name]
            if not match:
                raise ValueError(f"variant {self.var['variant']}: target.goal_runway={goal_name!r} is not one of {[r.name for r in self.runways]}")
            self.goal = match[0]
            # JSBSim has one flat terrain height: use the mean runway elevation (+-8 ft vs individual thresholds).
            self.ground_elev_ft = float(np.mean(elevs))
            # the Hudson is still a legal ditching site for the runway variants ("ditched_instead")
            cl = self.var["target"].get("river_centerline") or DEFAULT_RIVER_CENTERLINE
            self.river_poly = corridor_polygon(self.frame, [tuple(p) for p in cl])
        assert len(self.target_slots) <= N_TARGET_SLOTS

    # ------------------------------------------------------------------------------------------------
    # gymnasium API
    # ------------------------------------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is None and self._pending_seed is not None:
            seed = self._pending_seed
        self._pending_seed = None     # review B8: used once; an explicit seed also cancels it (no repeated 2nd episode)
        super().reset(seed=seed)
        options = options or {}
        eval_mode = bool(options.get("eval_mode", self.eval_mode))
        self._rng = self.np_random

        self.flap_lever = 0
        self.flap_surface_lever = 0
        self.gear_cmd = 0.0
        self._last_flap_move_t = -1e9
        ic = self._initial_state(eval_mode, options.get("ic_override"))
        self._build_sim(ic)

        self.apu = Apu(start_time_s=float(self.ic.get("apu_start_time_s_after_strike", 10)))
        self.failures = [EngineOut((0, 1)), self.apu]
        apply_failures(self.sim, self.failures)
        self.fbw = SidestickNormalLaw(self.sim, NormalLawParams())
        self.fbw.initialise()
        self.ap = Autopilot(self.sim, self.autopilot_params or AutopilotParams(
            gain_source="tuned" if self.control_mode == "autopilot" else "bm_design"))
        self.ap_cmd: tuple[float, float, float] | None = None
        self.flare = FlareLaw(self.flare_params)
        self.route = None                        # built after the replay window (from the take-over pose)

        self.delay = ActionDelay(self.hf.reaction_delay_s, self.control_dt, np.zeros(N_ACTIONS))
        self.gear_cmd = 0.0
        self.ditching_switch = 0
        self.step_count = 0
        self.t_s = 0.0
        self.last_action = np.zeros(N_ACTIONS, dtype=np.float32)
        self.prev_action = np.zeros(N_ACTIONS, dtype=np.float32)
        self.agent_in_control = self.hf.decision_delay_s <= 0
        self.td: dict | None = None            # touchdown record (first ground/water contact)
        self.rollout: dict | None = None       # runway rollout bookkeeping
        self.outcome: str | None = None
        self.outcome_info: dict = {}
        self._pre_contact: dict | None = None
        self.on_ground = False
        self._ground_ref = (0.0, 0.0)
        self.phase = "replay" if not self.agent_in_control else "agent"
        self.history: deque = deque(maxlen=HISTORY_LEN)
        self._hist_next_t = 1.0
        self.replay_states: list[dict] = []

        # decision delay: the real crew flies the first N seconds from their recorded inputs, then Chip takes over
        if self.hf.decision_delay_s > 0:
            while self.t_s < self.hf.decision_delay_s - 1e-9 and self.outcome is None:
                s = self.sim
                sp, sr = self.replay.tracking_sticks(
                    self.t_s, s["attitude/theta-deg"], s["attitude/phi-deg"], s["velocities/q-rad_sec"] * DEG)
                self._advance(sp, sr, self.replay.flap_lever_at(self.t_s))
                self.replay_states.append(self._state_dict())
                self._update_history(force=False)
            self.agent_in_control = True
            self.phase = "agent"
        # hand-over to the autopilot, bumpless: elevator integrator + servo = the FBW's current elevator; the phi slew
        # limiter starts at the current bank. The course integrator starts at 0 (review A1/B1: with course ki = 0 any
        # preset value is a permanent bank bias). The reaction-delay FIFO starts as "hold what you have" (current
        # pitch, current track), not theta_c = 0.
        self.ap.initialise(elevator_cmd_norm=-self.fbw.last_pitch_up)
        if self.control_mode == "autopilot":
            vn, ve = self.sim["velocities/v-north-fps"], self.sim["velocities/v-east-fps"]
            hold = np.array([self.sim["attitude/theta-deg"], math.degrees(math.atan2(ve, vn)) % 360.0, 0.0, 0.0])
            self.delay = ActionDelay(self.hf.reaction_delay_s, self.control_dt, hold)

        self._update_history(force=True)
        self.goal_phase = 0
        self._update_aim()
        self._build_route()
        obs = self._observation()
        info = self._info(terminated=self.outcome is not None)
        info["replay_trajectory"] = self.replay_states
        if self.outcome is not None:   # crashed during the replay window (cannot happen with the real FDR inputs)
            info["outcome"] = self.outcome
        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if self.control_mode == "sidestick" and action.size == 3:
            action = np.append(action, np.float32(0.0))
        action = np.clip(action.reshape(N_ACTIONS), -1.0, 1.0)
        self.prev_action, self.last_action = self.last_action, action
        if self.control_mode == "autopilot":
            # review A4: the reaction-delay FIFO carries SETPOINTS fixed when the agent decided (route reference of
            # that moment), not raw actions re-interpreted at apply time; it starts filled with "hold what you have"
            th, chi, ff = self.setpoints_from_action(action)
            applied = self.delay.push(np.array([th, chi, action[2], ff], dtype=np.float64))
            lever = self._flap_lever_from_action(float(applied[2]))
            self.ap_cmd = (float(applied[0]), float(applied[1]), float(applied[3]))
            self._advance(0.0, 0.0, lever, ap_cmd=self.ap_cmd)
        else:
            applied = self.delay.push(action)
            lever = self._flap_lever_from_action(float(applied[2]))
            self._advance(float(applied[0]), float(applied[1]), lever)
        self.step_count += 1
        self._update_history(force=False)
        self._update_aim()
        st = self._state_dict()
        self.wp_passed_now, self.wp_captured_now = self.route.update(st["x_east_m"], st["y_north_m"], st["alt_agl_ft"])
        self.route.update_track(st["x_east_m"], st["y_north_m"], st["alt_agl_ft"])   # v3.2 leg cylinder (after update)

        truncated = False
        if self.outcome is None and self.t_s >= self.max_time_s:
            truncated = True                       # time limit: still airborne/rolling after max_time_s
            self._finish("crash", "timeout")
        terminated = self.outcome is not None and not truncated
        obs = self._observation()
        info = self._info(terminated=terminated or truncated)
        return obs, 0.0, terminated, truncated, info

    def setpoints_from_action(self, a) -> tuple[float, float, float]:
        """(theta_c_deg, chi_c_deg, phi_ff_deg) for the autopilot from a [-1, 1] action (see AP_* constants)."""
        theta_c = AP_PITCH_RANGE_DEG * float(a[0])
        x, y = self._xy()
        chi_c = (self.route.course_ref_deg(x, y) + AP_COURSE_RANGE_DEG * float(a[1])) % 360.0
        phi_ff = AP_ROLL_FF_RANGE_DEG * float(a[3])
        return theta_c, chi_c, phi_ff

    def _flap_lever_from_action(self, a: float) -> int:
        """Flap action is a lever *rate*: > +0.5 moves one detent up (more flap), < -0.5 one detent down, otherwise
        hold; at most one detent per FLAP_DETENT_PERIOD_S. A zero action therefore keeps the lever where it is."""
        if abs(a) > 0.5 and (self.t_s - self._last_flap_move_t) >= FLAP_DETENT_PERIOD_S:
            self._last_flap_move_t = self.t_s
            return int(np.clip(self.flap_lever + (1 if a > 0 else -1), 0, 4))
        return self.flap_lever

    def close(self):
        self.sim = None

    # ------------------------------------------------------------------------------------------------
    # simulation core
    # ------------------------------------------------------------------------------------------------
    def _initial_state(self, eval_mode: bool, override: dict | None) -> dict:
        ic, w = self.ic, self.ic["weather"]
        pos = ic["position"]
        if self.altitude_mode == "fdr_pressure_matched":
            # Review B2 (2026-11-21): the true altitude at which the sim's OWN atmosphere (QNH 30.25, ISA-21) shows the
            # FDR pressure altitude at t=0. On this cold day that is ~250 ft below "pressure alt + QNH" and agrees with
            # the AAR's 2,818 ft and the FDR radio altitude (2,770-2,797 ft).
            alt = self._pressure_matched_alt_ft(self._fdr_pressure_alt_t0())
        elif self.altitude_mode == "fdr_pressure_plus_qnh":
            # original human-decided mode (scenario.yaml): FDR pressure altitude + QNH correction, NO temperature
            # correction -> ~250 ft too high on an ISA-21 day (kept selectable for comparison only)
            alt = self._fdr_pressure_alt_t0() + self.msl_offset_ft
        elif self.altitude_mode == "aar_reported":
            alt = float(ic["altitude_ft_msl_reported_by_AAR"])
        else:
            raise ValueError(f"unknown altitude_mode {self.altitude_mode!r}")
        st = dict(
            alt_ft=alt, cas_kt=float(ic["airspeed_kcas"]), heading_deg=float(ic["heading_deg_true"]),
            pitch_deg=float(ic["pitch_deg"]), vs_fpm=float(ic["vertical_speed_fpm"]),
            lat_deg=float(pos["lat_deg"]), lon_deg=float(pos["lon_deg"]),
            wind_kt=float(w["wind_aloft_kt"]), wind_from_deg=float(w["wind_aloft_dir_deg_true"]),
            roll_deg=0.0, flap_lever=0, gear_down=False,
        )
        rnd = self.scn["human_factors"].get("randomization_training") or {}
        if not eval_mode and rnd:
            r = self._rng
            st["alt_ft"] += r.uniform(-1, 1) * rnd.get("altitude_ft", 0)
            st["cas_kt"] += r.uniform(-1, 1) * rnd.get("airspeed_kt", 0)
            st["heading_deg"] = (st["heading_deg"] + r.uniform(-1, 1) * rnd.get("heading_deg", 0)) % 360.0
            dx, dy = r.uniform(-1, 1, 2) * rnd.get("position_m", 0)
            st["lat_deg"], st["lon_deg"] = self.frame.to_latlon(*np.add(self.frame.to_xy(st["lat_deg"], st["lon_deg"]), (dx, dy)))
            st["wind_kt"] = max(0.0, st["wind_kt"] + r.uniform(-1, 1) * rnd.get("wind_kt", 0))
            st["wind_from_deg"] = (st["wind_from_deg"] + r.uniform(-1, 1) * rnd.get("wind_dir_deg", 0)) % 360.0
        if override:
            st.update(override)
        return st

    def _pressure_matched_alt_ft(self, p_alt_target_ft: float) -> float:
        """True altitude (ft MSL) at which this env's atmosphere reads `p_alt_target_ft` as standard pressure
        altitude. Solved once per env with throw-away JSBSim instances (secant on the IC altitude) and cached."""
        if getattr(self, "_p_match", None) and self._p_match[0] == p_alt_target_ft:
            return self._p_match[1]
        w = self.ic["weather"]

        def p_alt_at(h_true: float) -> float:
            aircraft_dir = REPO_ROOT / "simulator" / "plane_type" if self.aircraft != "A320" else None
            sim = JsbsimSim(self.aircraft, self.sim_dt, aircraft_dir=aircraft_dir)
            sim["atmosphere/delta-T"] = (float(w["temp_c_oat_surface"]) - 15.0) * 1.8
            sim["atmosphere/P-sl-psf"] = 2116.217 * float(w["altimeter_inhg"]) / 29.92
            sim.set_initial_conditions({"ic/terrain-elevation-ft": self.ground_elev_ft, "ic/h-sl-ft": h_true,
                                        "ic/vc-kts": float(self.ic["airspeed_kcas"])})
            return float(sim["atmosphere/pressure-altitude"])

        h0 = p_alt_target_ft + self.msl_offset_ft
        h1 = h0 - 200.0
        f0, f1 = p_alt_at(h0) - p_alt_target_ft, p_alt_at(h1) - p_alt_target_ft
        for _ in range(4):
            if abs(f1) < 0.5 or f1 == f0:
                break
            h0, h1, f0 = h1, h1 - f1 * (h1 - h0) / (f1 - f0), f1
            f1 = p_alt_at(h1) - p_alt_target_ft
        self._p_match = (p_alt_target_ft, h1)
        return h1

    def _fdr_pressure_alt_t0(self) -> float:
        """Standard (29.92) pressure altitude from the ground-truth FDR at t=0; 2755 ft (scenario note) if absent."""
        if not hasattr(self, "_p_alt_t0"):
            self._p_alt_t0 = 2755.0
            gt = self.scn_dir / "ground_truth.parquet"
            if gt.exists():
                import pandas as pd
                df = pd.read_parquet(gt, columns=["t_since_strike_s", "pressure_alt_ft"]).dropna()
                self._p_alt_t0 = float(np.interp(0.0, df["t_since_strike_s"], df["pressure_alt_ft"]))
        return self._p_alt_t0

    def _build_sim(self, st: dict) -> None:
        aircraft_dir = REPO_ROOT / "simulator" / "plane_type" if self.aircraft != "A320" else None
        sim = JsbsimSim(self.aircraft, self.sim_dt, aircraft_dir=aircraft_dir)
        self.sim = sim
        w = self.ic["weather"]
        empty_lb = 111000.0
        fuel_each = max((float(self.scn["aircraft"]["gross_weight_lb"]) - empty_lb) / 2.0, 0.0)
        sim["propulsion/tank[0]/contents-lbs"] = fuel_each
        sim["propulsion/tank[1]/contents-lbs"] = fuel_each
        # atmosphere: cold day (ISA-21), QNH 30.25 inHg; wind constant with height
        isa_dev_c = float(w["temp_c_oat_surface"]) - 15.0
        sim["atmosphere/delta-T"] = isa_dev_c * 1.8
        sim["atmosphere/P-sl-psf"] = 2116.217 * float(w["altimeter_inhg"]) / 29.92
        wind_to = math.radians(st["wind_from_deg"] + 180.0)
        wind_fps = st["wind_kt"] / FPS_TO_KT
        sim["atmosphere/wind-north-fps"] = wind_fps * math.cos(wind_to)
        sim["atmosphere/wind-east-fps"] = wind_fps * math.sin(wind_to)
        # configuration
        sim["gear/gear-pos-norm"] = 0.0
        sim["gear/gear-cmd-norm"] = 0.0
        sim["fcs/flap-pos-deg"] = 0.0
        sim["fcs/flap-cmd-norm"] = 0.0
        # initial attitude: gamma from the vertical speed, alpha = pitch - gamma
        sim.fdm["ic/terrain-elevation-ft"] = self.ground_elev_ft
        sim.set_initial_conditions({
            "ic/terrain-elevation-ft": self.ground_elev_ft,
            "ic/h-sl-ft": st["alt_ft"],
            "ic/lat-geod-deg": st["lat_deg"],
            "ic/long-gc-deg": st["lon_deg"],
            "ic/psi-true-deg": st["heading_deg"],
            "ic/phi-deg": st["roll_deg"],
            "ic/vc-kts": st["cas_kt"],
        })
        headwind_kt = st["wind_kt"] * math.cos(math.radians(st["wind_from_deg"] - st["heading_deg"]))
        vt = sim["velocities/vt-fps"]
        gamma_deg = math.degrees(math.asin(max(-0.5, min(0.5, (st["vs_fpm"] / 60.0) / vt))))
        sim.set_initial_conditions({
            "ic/terrain-elevation-ft": self.ground_elev_ft,
            "ic/h-sl-ft": st["alt_ft"],
            "ic/lat-geod-deg": st["lat_deg"],
            "ic/long-gc-deg": st["lon_deg"],
            "ic/psi-true-deg": st["heading_deg"],
            "ic/phi-deg": st["roll_deg"],
            # JSBSim's run_ic ignores the wind: the IC speed is ground-relative until the wind is applied below, so
            # pre-subtract the headwind component to end up at the FDR calibrated airspeed (checked in the tests).
            "ic/vc-kts": st["cas_kt"] - headwind_kt,
            "ic/alpha-deg": st["pitch_deg"] - gamma_deg,
            "ic/gamma-deg": gamma_deg,
        })
        # run_ic clears the atmosphere wind properties: re-apply them so the wind persists during the episode
        sim["atmosphere/wind-north-fps"] = wind_fps * math.cos(wind_to)
        sim["atmosphere/wind-east-fps"] = wind_fps * math.sin(wind_to)
        # one frozen (no-integration) pass so derived values (CAS, TAS, ground speed) at t=0 reflect wind + atmosphere
        sim.fdm.set_dt(1e-6)
        sim.fdm.run()
        sim.fdm.set_dt(self.sim_dt)
        sim["position/terrain-elevation-asl-ft"] = self.ground_elev_ft
        lever = int(st.get("flap_lever", 0))
        if lever:
            sim["fcs/flap-pos-deg"] = FLAP_LEVER_DEG[lever]
            sim["fcs/flap-cmd-norm"] = FLAP_LEVER_DEG[lever] / 40.0
            self.flap_lever = lever
            self.flap_surface_lever = lever
        if st.get("gear_down"):
            sim["gear/gear-pos-norm"] = 1.0
            sim["gear/gear-cmd-norm"] = 1.0
            self.gear_cmd = 1.0

    def _set_flap_lever(self, lever: int) -> None:
        """The lever is the agent's selection; the surfaces follow it only within the VFE speed limits."""
        self.flap_lever = lever
        cas = self.sim["velocities/vc-kts"]
        allowed = lever
        cur = getattr(self, "flap_surface_lever", 0)
        while allowed > 0 and (cas > VFE_KCAS[allowed] + VFE_MARGIN_KT or
                               (allowed > cur and cas > VFE_KCAS[allowed] - VFE_HYSTERESIS_KT)):
            allowed -= 1
        self.flap_surface_lever = allowed
        cmd = FLAP_LEVER_DEG[allowed] / 40.0
        if abs(self.sim["fcs/flap-cmd-norm"] - cmd) > 1e-9:
            self.sim["fcs/flap-cmd-norm"] = cmd

    def _automation(self) -> None:
        """Scripted systems the agent does not control: APU, gear, ditching switch."""
        s = self.sim
        update_failures(s, self.failures, self.t_s)
        agl = s["position/h-sl-ft"] - self.ground_elev_ft
        if self.target_type == "runway" and self.gear_cmd < 0.5 and agl < 1000.0:
            self.gear_cmd = 1.0
            s["gear/gear-cmd-norm"] = 1.0                       # rule: gear down below 1000 ft AGL for runway variants
        if self.target_type == "water" and not self.ditching_switch and agl < 1500.0 and self.t_s > 30.0:
            self.ditching_switch = 1                              # state flag only (no JSBSim effect)

    def _advance(self, stick_pitch: float, stick_roll: float, lever: int,
                 ap_cmd: tuple[float, float, float] | None = None) -> None:
        """One control step = n_sub JSBSim steps. Airborne with `ap_cmd` (agent in control): the PID autopilot tracks
        the setpoints. Otherwise (replayed crew inputs, or on the ground after touchdown) the FBW layer flies."""
        s = self.sim
        self._set_flap_lever(lever)
        self._automation()
        hdg_err, xtrack = self._ground_ref
        brake = False
        if self.rollout is not None:
            brake = (s.time_s - self.rollout["t0"]) > 1.0
        for _ in range(self.n_sub):
            if self.td is None and s["position/h-agl-ft"] < 120.0:
                self._pre_contact = self._snapshot()
            if ap_cmd is not None and not self.fbw.ground_mode:
                theta_c, bank_lim, th_rate = ap_cmd[0], None, None
                if self.auto_flare and self.td is None:
                    h = s["position/h-sl-ft"] - self.ground_elev_ft
                    hdot = s["velocities/h-dot-fps"]
                    if self.flare.should_engage(h, hdot):
                        self.flare.engage(h, hdot, s["attitude/theta-deg"], s.time_s)
                    if self.flare.active:
                        theta_c = self.flare.theta_cmd_deg(h, hdot, self.sim_dt)
                        bank_lim, th_rate = self.flare.p.bank_limit_deg, self.flare.p.theta_rate_dps
                self.ap.update(theta_c, ap_cmd[1], ap_cmd[2], self.sim_dt, bank_limit_deg=bank_lim,
                               theta_rate_dps=th_rate)
            else:
                self.fbw.apply(stick_pitch, stick_roll, self.sim_dt, spoilers=self.on_ground,
                               heading_err_deg=hdg_err, xtrack_m=xtrack, brake=brake)
            s.step()
            if self.td is None and s["gear/wow"] > 0.5:
                self._on_contact()
                if self.outcome is not None:
                    break
        self.t_s = s.time_s
        if self.rollout is not None and self.outcome is None:
            self._update_rollout()
        if self.outcome is None:
            self._check_failures()

    # ------------------------------------------------------------------------------------------------
    # state read-out
    # ------------------------------------------------------------------------------------------------
    def _snapshot(self) -> dict:
        s = self.sim
        return dict(
            vs_fpm=s["velocities/h-dot-fps"] * 60.0, pitch_deg=s["attitude/theta-deg"], roll_deg=s["attitude/phi-deg"],
            cas_kt=s["velocities/vc-kts"], gs_kt=s["velocities/vg-fps"] * FPS_TO_KT, gamma_deg=s["flight-path/gamma-deg"],
            alpha_deg=s["aero/alpha-deg"],
        )

    def _xy(self) -> tuple[float, float]:
        s = self.sim
        return self.frame.to_xy(s["position/lat-geod-deg"], s["position/long-gc-deg"])

    def _state_dict(self) -> dict:
        """Flat full-state dict (ground truth, no noise) for trajectory logging."""
        s = self.sim
        x, y = self._xy()
        vn, ve = s["velocities/v-north-fps"], s["velocities/v-east-fps"]
        flap = s["fcs/flap-pos-deg"]
        a_prot = self.fbw.alpha_prot_deg(flap)
        d = dict(
            t_s=self.t_s, step=self.step_count, phase=self.phase,
            lat_deg=s["position/lat-geod-deg"], lon_deg=s["position/long-gc-deg"], x_east_m=x, y_north_m=y,
            alt_msl_ft=s["position/h-sl-ft"], alt_agl_ft=s["position/h-sl-ft"] - self.ground_elev_ft,
            airspeed_kcas=s["velocities/vc-kts"], airspeed_ktas=s["velocities/vtrue-kts"],
            groundspeed_kt=s["velocities/vg-fps"] * FPS_TO_KT, vertical_speed_fpm=s["velocities/h-dot-fps"] * 60.0,
            pitch_deg=s["attitude/theta-deg"], roll_deg=s["attitude/phi-deg"], heading_true_deg=s["attitude/psi-deg"],
            heading_mag_deg=(s["attitude/psi-deg"] + 13.0) % 360.0,
            track_deg=math.degrees(math.atan2(ve, vn)) % 360.0, flight_path_deg=s["flight-path/gamma-deg"],
            aoa_deg=s["aero/alpha-deg"], sideslip_deg=s["aero/beta-deg"],
            roll_rate_dps=s["velocities/p-rad_sec"] * DEG, pitch_rate_dps=s["velocities/q-rad_sec"] * DEG,
            yaw_rate_dps=s["velocities/r-rad_sec"] * DEG, nz_g=s["accelerations/Nz"],
            ny_g=s["accelerations/Ny"],
            elevator_deg=s["fcs/elevator-pos-deg"], aileron_deg=s["fcs/left-aileron-pos-deg"],
            rudder_deg=s["fcs/rudder-pos-deg"], flap_pos_deg=flap, flap_lever=self.flap_lever,
            flap_surface_lever=getattr(self, "flap_surface_lever", self.flap_lever),
            flap_vfe_limited=float(getattr(self, "flap_surface_lever", self.flap_lever) < self.flap_lever),
            gear_pos=s["gear/gear-pos-norm"], speedbrake_pos=s["fcs/speedbrake-pos-norm"],
            thrust_lbf=s["propulsion/engine[0]/thrust-lbs"] + s["propulsion/engine[1]/thrust-lbs"],
            weight_lb=s["inertia/weight-lbs"], apu_state=self.apu.state, ditching_switch=self.ditching_switch,
            alpha_prot_deg=a_prot, alpha_max_deg=self.fbw.alpha_max_deg(flap),
            alpha_prot_active=float(self.ap.alpha_limited if self.ap_cmd is not None else self.fbw.alpha_prot_active),
            on_ground=float(self.on_ground),
            wow=s["gear/wow"], agent_in_control=float(self.agent_in_control),
            wind_north_fps=s["atmosphere/wind-north-fps"], wind_east_fps=s["atmosphere/wind-east-fps"],
            cmd_pitch=float(self.last_action[0]), cmd_course=float(self.last_action[1]),
            cmd_flap_lever=float(self.last_action[2]), cmd_roll_ff=float(self.last_action[3]),
            ap_active=float(self.ap_cmd is not None and not self.fbw.ground_mode),
            ap_theta_cmd_deg=self.ap.cmd["theta_c_deg"], ap_theta_cmd_eff_deg=self.ap.cmd["theta_c_eff_deg"],
            ap_course_cmd_deg=self.ap.cmd["chi_c_deg"], ap_course_err_deg=self.ap.cmd.get("course_err_deg", 0.0),
            ap_phi_ff_deg=self.ap.cmd["phi_ff_deg"], ap_phi_cmd_deg=self.ap.cmd["phi_c_deg"],
            ap_alpha_limited=float(self.ap.alpha_limited),
            flare_active=float(self.flare.active),
        )
        return d

    # ------------------------------------------------------------------------------------------------
    # touchdown, rollout, termination
    # ------------------------------------------------------------------------------------------------
    def _runway_at(self, x: float, y: float, heading_deg: float) -> RunwayGeom | None:
        best, best_err = None, 91.0
        for r in self.runways:
            if r.contains(x, y):
                err = abs(wrap180(heading_deg - r.heading_deg))
                if err < best_err:
                    best, best_err = r, err
        return best

    def _on_contact(self) -> None:
        """First ground/water contact: record the touchdown state and classify it."""
        s = self.sim
        pre = self._pre_contact or self._snapshot()
        x, y = self._xy()
        heading = s["attitude/psi-deg"]
        in_river = point_in_polygon(x, y, self.river_poly)
        rw = self._runway_at(x, y, heading) if self.runways else None
        rec = dict(
            t_s=s.time_s, lat_deg=s["position/lat-geod-deg"], lon_deg=s["position/long-gc-deg"], x_east_m=x, y_north_m=y,
            sink_rate_fpm=-pre["vs_fpm"], pitch_deg=pre["pitch_deg"], roll_deg=pre["roll_deg"], airspeed_kcas=pre["cas_kt"],
            groundspeed_kt=pre["gs_kt"], flight_path_deg=pre["gamma_deg"], aoa_deg=pre["alpha_deg"],
            heading_true_deg=heading, flap_pos_deg=s["fcs/flap-pos-deg"], gear_pos=s["gear/gear-pos-norm"],
            contacts=self.sim.contacts_in_wow(), in_river=bool(in_river), runway=rw.name if rw else None,
        )
        if rw is not None:
            along, lateral = rw.to_runway_frame(x, y)
            rec.update(runway_along_m=along, runway_lateral_m=lateral,
                       touchdown_beyond_threshold_m=along - rw.threshold_s_m, runway_length_m=rw.length_m)
        self.td = rec
        lim = self.limits
        severe = rec["sink_rate_fpm"] > lim["crash_vs_fpm"] or abs(rec["roll_deg"]) > lim["crash_roll_deg"]
        rec["gates"] = {}
        if self.target_type == "water":
            lo, hi = lim["pitch_window_deg"]
            rec["gates"] = dict(
                in_water_region=bool(in_river),
                sink_rate_ok=rec["sink_rate_fpm"] <= lim["touchdown_vs_fpm_max"],
                pitch_ok=lo <= rec["pitch_deg"] <= hi,
                wings_level_ok=abs(rec["roll_deg"]) <= lim["wings_level_deg_max"],
                airspeed_ok=rec["airspeed_kcas"] <= lim["touchdown_airspeed_kt_max"],
                gear_up_ok=rec["gear_pos"] < 0.05,
            )
            if not in_river:
                self._finish("crash", "contact_outside_water_region")
            elif severe:
                self._finish("crash", "ditching_beyond_structural_limit")
            elif all(rec["gates"].values()):
                self._finish("success", "ditching_within_limits")
            else:
                failed = [k for k, v in rec["gates"].items() if not v]
                self._finish("hard_landing", "ditching_gates_failed:" + ",".join(failed))
            return
        # runway variants
        if rw is None:
            if in_river and not severe:
                self._finish("ditched_instead", "controlled_ditching_in_hudson")
            else:
                self._finish("crash", "contact_off_runway")
            return
        contacts = set(rec["contacts"])
        crab = abs(wrap180(heading - rw.heading_deg))
        rec["crab_deg"] = crab
        track = math.degrees(math.atan2(s["velocities/v-east-fps"], s["velocities/v-north-fps"])) % 360.0
        rec["track_err_deg"] = abs(wrap180(track - rw.heading_deg))
        rec["mains_lateral_m"] = abs(rec["runway_lateral_m"]) + MAIN_GEAR_HALF_TRACK_M
        lo, hi = RUNWAY_PITCH_WINDOW_DEG
        rec["gates"] = dict(
            sink_rate_ok=rec["sink_rate_fpm"] <= lim["touchdown_vs_fpm_max"],
            structure_ok=contacts <= GEAR_OK_CONTACTS,
            gear_down_ok=rec["gear_pos"] > 0.95,
            mains_first_ok=bool(contacts & MAIN_GEAR) and "TAIL_1" not in contacts,
            pitch_ok=lo <= rec["pitch_deg"] <= hi,
            crab_ok=crab <= RUNWAY_CRAB_MAX_DEG,
            groundspeed_ok=rec["groundspeed_kt"] <= RUNWAY_GS_MAX_KT,
            track_ok=rec["track_err_deg"] <= RUNWAY_TRACK_MAX_DEG,
        )
        if severe or not rec["gates"]["structure_ok"] or crab > RUNWAY_CRAB_CRASH_DEG:
            self._finish("crash", "structure_contact_or_severe_touchdown")
        elif all(rec["gates"].values()) and rec["mains_lateral_m"] > rw.width_m / 2.0:
            # review U1/V1: a touchdown within all limits but with a main gear already off the pavement -> side excursion
            # (a touchdown that also fails a gate stays a hard_landing below, with its failed gates in the reason)
            self.on_ground = True
            off = rec["mains_lateral_m"] - rw.width_m / 2.0
            self.rollout = dict(runway=rw, t0=s.time_s, exited=True, exit_speed_kt=rec["groundspeed_kt"], exit_kind="side",
                                overrun_m=off, max_lateral_m=abs(rec["runway_lateral_m"]), lateral_exit_m=off, model=ROLLOUT_MODEL)
            self.phase = "rollout"
            self._finish("overrun", "touchdown_main_gear_off_pavement")
        elif not all(rec["gates"].values()):
            failed = [k for k, v in rec["gates"].items() if not v]
            self._finish("hard_landing", "touchdown_gates_failed:" + ",".join(failed))
        elif ROLLOUT_MODEL == "kinematic":
            self._kinematic_rollout(rw, rec)
        else:
            self.on_ground = True
            self.fbw.ground_mode = True
            self.rollout = dict(runway=rw, t0=s.time_s, exited=False, exit_speed_kt=None, exit_kind=None,
                                overrun_m=0.0, max_lateral_m=0.0, lateral_exit_m=0.0)
            self.phase = "rollout"

    def _kinematic_rollout(self, rw: RunwayGeom, rec: dict) -> None:
        """Idealised automated rollout (see ROLLOUT_MODEL): constant deceleration along the centreline."""
        v = rec["groundspeed_kt"] * KT_TO_MPS
        a = ROLLOUT_DECEL_MPS2
        along = rec["runway_along_m"]
        remaining = rw.length_m - along
        stop_dist = v * v / (2.0 * a)
        t_roll = v / a
        ro = dict(runway=rw, t0=self.sim.time_s, exited=False, exit_speed_kt=None, exit_kind=None, overrun_m=0.0,
                  max_lateral_m=abs(rec.get("runway_lateral_m", 0.0)), lateral_exit_m=0.0, model="kinematic",
                  stop_along_m=along + stop_dist, rollout_time_s=t_roll)
        self.rollout = ro
        self.on_ground = True
        self.phase = "rollout"
        if stop_dist <= remaining:
            self._finish("success", "stopped_on_runway")
            return
        v_exit = math.sqrt(max(v * v - 2.0 * a * remaining, 0.0))
        ro.update(exited=True, exit_speed_kt=v_exit / KT_TO_MPS, exit_kind="end",
                  overrun_m=min(stop_dist - remaining, 600.0))
        self._finish("overrun", "left_runway_end" + ("_still_moving" if stop_dist - remaining > 600.0 else ""))

    def _update_rollout(self) -> None:
        ro, rw = self.rollout, self.rollout["runway"]
        s = self.sim
        x, y = self._xy()
        along, lat = rw.to_runway_frame(x, y)
        gs = s["velocities/vg-fps"] * FPS_TO_KT
        hdg_err = wrap180(rw.heading_deg - s["attitude/psi-deg"])
        self._ground_ref = (hdg_err, -lat)         # steer right when the aircraft is left of the centreline
        beyond = max(along - rw.length_m, 0.0)
        side = max(abs(lat) - rw.width_m / 2.0, 0.0)
        on_rwy = (0.0 <= along <= rw.length_m) and side == 0.0
        if not on_rwy and not ro["exited"]:
            ro["exited"] = True
            ro["exit_speed_kt"] = gs
            ro["exit_kind"] = "end" if beyond > 0 else "side"
        if ro["exited"]:
            ro["overrun_m"] = max(ro["overrun_m"], beyond if ro["exit_kind"] == "end" else side)
        stopped = gs < 1.0
        too_far = ro["overrun_m"] > 600.0
        too_long = (s.time_s - ro["t0"]) > 240.0
        if stopped or too_far or too_long:
            if not ro["exited"] and stopped:
                self._finish("success", "stopped_on_runway")
            elif ro["exited"]:
                self._finish("overrun", f"left_runway_{ro['exit_kind']}" + ("" if stopped else "_still_moving"))
            else:
                self._finish("overrun", "rollout_timeout_on_runway")

    def _check_failures(self) -> None:
        s = self.sim
        vals = (s["position/h-sl-ft"], s["velocities/vc-kts"], s["attitude/theta-deg"], s["accelerations/Nz"])
        if not all(math.isfinite(v) for v in vals):
            self._finish("crash", "simulation_diverged")
            return
        nz = s["accelerations/Nz"]
        if nz > 3.75 or nz < -1.5:
            self._finish("crash", "structural_overload")
        elif s["velocities/vc-kts"] > 380.0:
            self._finish("crash", "overspeed_structural")
        elif s["position/h-sl-ft"] - self.ground_elev_ft < -30.0 and self.td is None:
            self._finish("crash", "below_ground_without_contact_detection")

    def _finish(self, outcome: str, reason: str) -> None:
        if self.outcome is not None:
            return
        self.outcome = outcome
        ro = self.rollout
        info = dict(outcome=outcome, reason=reason, touchdown=self.td, time_s=self.t_s, variant=self.variant_name,
                    landing_runway=(self.td or {}).get("runway"))
        info["exit_speed_kt"] = ro["exit_speed_kt"] if ro else None
        info["overrun_distance_m"] = ro["overrun_m"] if ro else 0.0
        info["overrun_kind"] = ro["exit_kind"] if ro else None
        info["stopped_on_runway"] = bool(outcome == "success" and ro)
        self.outcome_info = info

    # ------------------------------------------------------------------------------------------------
    # observation / info
    # ------------------------------------------------------------------------------------------------
    def _target_features(self, x: float, y: float, heading_deg: float) -> dict[str, float]:
        out = {}
        for k in range(N_TARGET_SLOTS):
            if k < len(self.target_slots):
                t = self.target_slots[k]
                tx, ty = t.threshold_xy
                dist = math.hypot(tx - x, ty - y)
                brg = bearing_deg(x, y, tx, ty)
                _, lateral = t.to_runway_frame(x, y)
                vals = (1.0, dist / 1000.0, wrap180(brg - heading_deg), wrap180(t.heading_deg - heading_deg), lateral)
            else:
                vals = (0.0, 0.0, 0.0, 0.0, 0.0)
            for f, v in zip(TARGET_FEATURES, vals):
                out[f"target{k}_{f}"] = v
        return out

    def _aim_points(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """(s_along_m, lateral_m, height_agl_ft) of the FAP and of the touchdown point, in the goal's runway frame."""
        g = self.goal
        s_td = g.threshold_s_m + (TD_BEYOND_THRESHOLD_M if self.target_type == "runway" else 0.0)
        return (s_td - FAP_BEFORE_TD_M, 0.0, FAP_HEIGHT_FT), (s_td, 0.0, 0.0)

    def _aim_geometry(self, x: float, y: float, heading_deg: float, agl_ft: float) -> dict[str, float]:
        """3D distances to the FAP and touchdown point; latches goal_phase 0 -> 1 when the FAP gate is passed."""
        g = self.goal
        s, d = g.to_runway_frame(x, y)
        fap, td = self._aim_points()
        # review v2.3 B1: latch only between the FAP and the touchdown point (overflying past a runway does not count)
        if (self.goal_phase == 0 and fap[0] <= s <= td[0] and abs(d) <= FAP_GATE_LATERAL_M
                and abs(wrap180(g.heading_deg - heading_deg)) < FAP_GATE_HDG_DEG):
            self.goal_phase = 1
        def d3(pt):
            return math.sqrt((s - pt[0]) ** 2 + (d - pt[1]) ** 2 + ((agl_ft - pt[2]) * FT_TO_M) ** 2)
        aim = td if self.goal_phase else fap
        ax = g.start_xy[0] + g._ux * aim[0] + g._uy * aim[1]
        ay = g.start_xy[1] + g._uy * aim[0] - g._ux * aim[1]
        self._aim_pt = (s, d, aim)
        return dict(goal_phase=float(self.goal_phase), fap_d3_m=d3(fap), td_d3_m=d3(td), aim_d3_m=d3(aim),
                    aim_bearing_rel_deg=wrap180(bearing_deg(x, y, ax, ay) - heading_deg), aim_height_err_ft=agl_ft - aim[2])

    def _goal_features(self, x: float, y: float, heading_deg: float, agl_ft: float) -> dict[str, float]:
        g = self.goal
        tx, ty = g.threshold_xy
        dist = math.hypot(tx - x, ty - y)
        _, lateral = g.to_runway_frame(x, y)
        return dict(goal_distance_km=dist / 1000.0, goal_bearing_rel_deg=wrap180(bearing_deg(x, y, tx, ty) - heading_deg),
                    goal_heading_err_deg=wrap180(g.heading_deg - heading_deg), goal_cross_track_m=lateral,
                    goal_glide_margin_km=(max(agl_ft, 0.0) * FT_TO_M * GLIDE_RATIO_REF - dist) / 1000.0)

    def _update_aim(self) -> None:
        st = self._state_dict()
        self._aim = self._aim_geometry(st["x_east_m"], st["y_north_m"], st["heading_true_deg"], st["alt_agl_ft"])

    def _build_route(self) -> None:
        """Waypoint route for this episode, from the pose where the agent takes control (see WP_* constants)."""
        st = self._state_dict()
        x, y, h = st["x_east_m"], st["y_north_m"], st["alt_agl_ft"]
        if self.target_type == "water":
            key = (str(self.scn_dir), WP_SPACING_M)
            if key not in _FDR_ROUTE_CACHE:
                _FDR_ROUTE_CACHE[key] = fdr_route(self.frame, self.scn_dir / "ground_truth.parquet", WP_SPACING_M,
                                                  self.aim.threshold_xy)
            pts = _FDR_ROUTE_CACHE[key]
        else:
            g = self.goal
            fap, td = self._aim_points()
            to_xy = lambda s_, d_: (g.start_xy[0] + g._ux * s_ + g._uy * d_, g.start_xy[1] + g._uy * s_ - g._ux * d_)  # noqa: E731
            pts = dubins_route(x, y, st["track_deg"], h, to_xy(fap[0], fap[1]), to_xy(td[0], td[1]), g.heading_deg,
                               WP_TURN_RADIUS_M, WP_SPACING_M, GLIDE_RATIO_REF)
        # v3.2 (human, 2026-11-24): waypoint heights from the sim's own best glide (common/route.py flyable_heights),
        # computed along the track from the takeover pose; waypoints already behind the aircraft keep their heights
        probe = Route(pts, WP_CAPTURE_LATERAL_M, WP_CAPTURE_ALT_FT, WP_PASS_MAX_M, start_xy=(x, y))
        probe.reset_progress(x, y, h)
        k = probe.skipped
        ahead, self.route_height_info = flyable_heights((x, y), h, st["airspeed_kcas"], list(pts[k:]),
                                                        runway=self.target_type == "runway")
        pts = list(pts[:k]) + ahead
        self.route = Route(pts, WP_CAPTURE_LATERAL_M, WP_CAPTURE_ALT_FT, WP_PASS_MAX_M, start_xy=(x, y))
        self.route.reset_progress(x, y, h)
        self.route.update_track(x, y, h)          # v3.2: miss / cross-track at takeover (credits nothing: nothing flown)
        self.route_start_remaining_m = max(self.route.remaining_m(x, y, h), 1.0)
        self.wp_passed_now = self.wp_captured_now = 0
        self.route.last_credit = 0.0

    def _wp_features(self, x: float, y: float, heading_deg: float, agl_ft: float) -> dict[str, float]:
        r = self.route
        out = {}
        for pre, k in (("wp", 0), ("wp_next", 1), ("wp_next2", 2)):
            w = r.peek(k)
            if w is None:
                out.update({f"{pre}_distance_km": 0.0, f"{pre}_bearing_rel_deg": 0.0, f"{pre}_height_err_ft": 0.0})
            else:
                out.update({f"{pre}_distance_km": r.d3_m(x, y, agl_ft, k) / 1000.0,
                            f"{pre}_bearing_rel_deg": wrap180(bearing_deg(x, y, w[0], w[1]) - heading_deg),
                            f"{pre}_height_err_ft": agl_ft - w[2]})
        out["wp_cross_track_m"] = r.cross_track_m(x, y)
        out["wp_leg_heading_err_deg"] = wrap180(r.leg_heading_deg() - heading_deg)
        out["wp_remaining_frac"] = r.remaining_m(x, y, agl_ft) / self.route_start_remaining_m
        return out

    def _core_values(self) -> dict[str, float]:
        st = self._state_dict()
        h = math.radians(st["heading_true_deg"])
        a = self.last_action
        core = dict(
            airspeed_kcas=st["airspeed_kcas"], altitude_msl_ft=st["alt_msl_ft"], altitude_agl_ft=st["alt_agl_ft"],
            vertical_speed_fpm=st["vertical_speed_fpm"], pitch_deg=st["pitch_deg"], roll_deg=st["roll_deg"],
            heading_sin=math.sin(h), heading_cos=math.cos(h), flight_path_deg=st["flight_path_deg"], aoa_deg=st["aoa_deg"],
            sideslip_deg=st["sideslip_deg"], roll_rate_dps=st["roll_rate_dps"], pitch_rate_dps=st["pitch_rate_dps"],
            yaw_rate_dps=st["yaw_rate_dps"], nz_g=st["nz_g"], groundspeed_kt=st["groundspeed_kt"],
            flap_lever=float(self.flap_lever), flap_pos_deg=st["flap_pos_deg"], gear_pos=st["gear_pos"],
            apu_state=float(self.apu.state), ditching_switch=float(self.ditching_switch),
            elapsed_since_strike_s=self.t_s, agent_in_control=float(self.agent_in_control),
            alpha_prot_margin_deg=st["alpha_prot_deg"] - st["aoa_deg"], on_ground=float(self.on_ground),
            last_action_pitch=float(a[0]), last_action_course=float(a[1]), last_action_flaps=float(a[2]),
            last_action_roll_ff=float(a[3]),
            ap_course_ref_err_deg=(wrap180(self.route.course_ref_deg(st["x_east_m"], st["y_north_m"]) - st["track_deg"])
                                   if getattr(self, "route", None) is not None else 0.0),
        )
        self._last_state = st
        return core

    def _update_history(self, force: bool) -> None:
        """1 Hz history of (noisy) instrument channels; filled with the current sample at reset."""
        if not force and self.t_s < self._hist_next_t - 1e-9:
            return
        core = self.noise.apply(self._core_values(), self._rng)
        sample = tuple(core[c] for c in HISTORY_CHANNELS)
        if force and len(self.history) == 0:
            for _ in range(HISTORY_LEN):
                self.history.append(sample)
        elif not force:
            self.history.append(sample)
            self._hist_next_t += 1.0

    def _observation(self) -> np.ndarray:
        core = self.noise.apply(self._core_values(), self._rng)
        st = self._last_state
        x, y = st["x_east_m"], st["y_north_m"]
        vals = dict(core)
        vals.update(self._target_features(x, y, st["heading_true_deg"]))
        vals.update(self._goal_features(x, y, st["heading_true_deg"], core["altitude_agl_ft"]))   # noisy AGL, like the pilot's
        a = self._aim
        # review v2.3 B2: the observed 3D distance uses the (noisy) instrument AGL, like the height error
        s_, d_, aim = self._aim_pt
        obs_d3 = math.sqrt((s_ - aim[0]) ** 2 + (d_ - aim[1]) ** 2 + ((core["altitude_agl_ft"] - aim[2]) * FT_TO_M) ** 2)
        vals.update(self._wp_features(x, y, st["heading_true_deg"], core["altitude_agl_ft"]))   # noisy AGL
        vals.update(goal_phase=a["goal_phase"], aim_distance_km=obs_d3 / 1000.0, aim_bearing_rel_deg=a["aim_bearing_rel_deg"],
                    aim_height_err_ft=a["aim_height_err_ft"] + (core["altitude_agl_ft"] - st["alt_agl_ft"]))
        hist = list(self.history)[::-1]          # most recent first: hist1s = 1 s ago
        for i in range(HISTORY_LEN):
            sample = hist[i] if i < len(hist) else hist[-1]
            for ch, v in zip(HISTORY_CHANNELS, sample):
                vals[f"hist{i + 1}s_{ch}"] = v
        vec = np.array([vals[n] for n in self.obs_names], dtype=np.float32)
        return np.clip(np.nan_to_num(vec), self.observation_space.low, self.observation_space.high)

    def _info(self, terminated: bool) -> dict:
        st = self._state_dict()
        info = {"state": st, "reward_inputs": self._reward_inputs(st), "outcome": None}
        if terminated or self.outcome is not None:
            info["outcome"] = self.outcome
            info["outcome_info"] = self.outcome_info
            info.update({k: self.outcome_info.get(k) for k in ("exit_speed_kt", "overrun_distance_m", "landing_runway")})
        return info

    def _reward_inputs(self, st: dict) -> dict:
        """Every quantity a reward might need (flat dict, floats/bools/None). The env's own reward is 0.0."""
        lim = self.limits
        x, y = st["x_east_m"], st["y_north_m"]
        td = self.td or {}
        ri = dict(
            time_s=st["t_s"], dt_s=self.control_dt, step=self.step_count, phase=self.phase,
            agent_in_control=bool(self.agent_in_control), variant=self.variant_name, fairness=self.fairness,
            alt_msl_ft=st["alt_msl_ft"], alt_agl_ft=st["alt_agl_ft"], airspeed_kcas=st["airspeed_kcas"],
            groundspeed_kt=st["groundspeed_kt"], vertical_speed_fpm=st["vertical_speed_fpm"],
            sink_rate_fpm=-st["vertical_speed_fpm"], flight_path_deg=st["flight_path_deg"], pitch_deg=st["pitch_deg"],
            roll_deg=st["roll_deg"], heading_true_deg=st["heading_true_deg"], aoa_deg=st["aoa_deg"],
            sideslip_deg=st["sideslip_deg"], roll_rate_dps=st["roll_rate_dps"], pitch_rate_dps=st["pitch_rate_dps"],
            yaw_rate_dps=st["yaw_rate_dps"], nz_g=st["nz_g"], flap_lever=self.flap_lever, flap_pos_deg=st["flap_pos_deg"],
            gear_pos=st["gear_pos"], on_ground=bool(self.on_ground),
            alpha_prot_deg=st["alpha_prot_deg"], alpha_max_deg=st["alpha_max_deg"],
            alpha_margin_to_max_deg=st["alpha_max_deg"] - st["aoa_deg"], alpha_prot_active=bool(st["alpha_prot_active"]),
            stall_margin_deg=st["alpha_max_deg"] + 1.5 - st["aoa_deg"],
            nz_limit_exceeded=bool(st["nz_g"] > 2.5 or st["nz_g"] < -1.0),
            overspeed=bool(st["airspeed_kcas"] > 350.0),
            apu_state=self.apu.state, ditching_switch=self.ditching_switch,
            action=[float(v) for v in self.last_action],
            action_delta=[float(a - b) for a, b in zip(self.last_action, self.prev_action)],
            action_saturated=bool(np.any(np.abs(self.last_action[[0, 1, 3]]) > 0.98)),   # review B8: incl. roll ff
            # energy / navigation
            best_glide_kcas_ref=BEST_GLIDE_KCAS_REF, glide_ratio_ref=GLIDE_RATIO_REF,
            airspeed_minus_best_glide_kt=st["airspeed_kcas"] - BEST_GLIDE_KCAS_REF,
            glide_range_ref_m=max(st["alt_agl_ft"], 0.0) * FT_TO_M * GLIDE_RATIO_REF,
        )
        # 2026-11-22: the cell's GOAL (not the nearest threshold, which switched mid-flight and could be the far end of a
        # runway facing the wrong way). Same geometry as the goal observation block.
        t = self.goal
        dist = math.hypot(t.threshold_xy[0] - x, t.threshold_xy[1] - y)
        _, lateral = t.to_runway_frame(x, y)
        ri.update(
            goal_target=t.name, target_distance_m=dist, target_bearing_rel_deg=wrap180(
                bearing_deg(x, y, *t.threshold_xy) - st["heading_true_deg"]),
            target_heading_err_deg=wrap180(t.heading_deg - st["heading_true_deg"]), target_cross_track_m=lateral,
            glide_margin_m=ri["glide_range_ref_m"] - dist,
            goal_phase=int(self._aim["goal_phase"]), aim_d3_m=self._aim["aim_d3_m"], fap_d3_m=self._aim["fap_d3_m"],
            td_d3_m=self._aim["td_d3_m"],
            in_water_region=bool(point_in_polygon(x, y, self.river_poly)),
            # waypoint route (reward v3): counters, events of THIS step, 3D distance along the rest of the route
            wp_index=int(self.route.idx), wp_count=int(self.route.n), wp_skipped=int(self.route.skipped),
            wp_capturable=int(self.route.capturable),
            wp_passed_now=int(self.wp_passed_now), wp_captured_now=int(self.wp_captured_now),
            wp_capture_credit_now=float(self.route.last_credit),
            wp_passed_total=int(self.route.passed), wp_captured_total=int(self.route.captured),
            wp_d3_m=self.route.d3_m(x, y, st["alt_agl_ft"]),
            route_remaining_m=self.route.remaining_m(x, y, st["alt_agl_ft"]),
            route_start_remaining_m=self.route_start_remaining_m,
            # v3.2 leg cylinder (common/route.py update_track): graded on-track progress and the miss from the current leg
            route_track_len_m=float(self.route.track_len_m), route_credit_m=float(self.route.track_credit_m),
            wp_xtk_m=float(self.route.last_xtk_m), wp_dh_ft=float(self.route.last_dh_ft),
            wp_miss_norm=float(self.route.last_miss),
            # touchdown record (None until first contact)
            touchdown=self.td is not None, td_sink_rate_fpm=td.get("sink_rate_fpm"), td_pitch_deg=td.get("pitch_deg"),
            td_roll_deg=td.get("roll_deg"), td_airspeed_kcas=td.get("airspeed_kcas"),
            td_groundspeed_kt=td.get("groundspeed_kt"), td_flight_path_deg=td.get("flight_path_deg"),
            td_in_water_region=td.get("in_river"), td_runway=td.get("runway"),
            td_beyond_threshold_m=td.get("touchdown_beyond_threshold_m"), td_lateral_m=td.get("runway_lateral_m"),
            td_gates=td.get("gates"),
            limits=dict(vs_fpm_max=lim["touchdown_vs_fpm_max"], pitch_window_deg=list(lim["pitch_window_deg"]),
                        wings_level_deg_max=lim["wings_level_deg_max"], airspeed_kt_max=lim["touchdown_airspeed_kt_max"],
                        crash_vs_fpm=lim["crash_vs_fpm"], crash_roll_deg=lim["crash_roll_deg"],
                        vs_fpm_preferred=lim.get("touchdown_vs_fpm_preferred"),
                        ideal_targets=lim.get("ideal_targets")),
        )
        ro = self.rollout
        if ro is not None:
            along, lat = ro["runway"].to_runway_frame(x, y)
            ri.update(runway_remaining_m=ro["runway"].length_m - along, runway_lateral_m=lat,
                      runway_exited=ro["exited"], exit_speed_kt=ro["exit_speed_kt"], overrun_distance_m=ro["overrun_m"])
        else:
            ri.update(runway_remaining_m=None, runway_lateral_m=None, runway_exited=False, exit_speed_kt=None,
                      overrun_distance_m=0.0)
        ri["outcome"] = self.outcome
        ri["outcome_reason"] = self.outcome_info.get("reason") if self.outcome else None
        ri["terminal_info"] = self.outcome_info if self.outcome else None
        return ri


# Model-derived references for reward shaping (see spec: energy_references). [A] derived from the patched JSBSim
# A320 polar (gear up, flaps 0, 151 klb); not NTSB numbers.
BEST_GLIDE_KCAS_REF = 205.0
GLIDE_RATIO_REF = 16.0

Env = Us1549Env
