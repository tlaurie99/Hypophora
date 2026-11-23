"""Builds simulator/plane_type/A320_us1549/A320_us1549.xml from JSBSim's stock A320.xml.

Why a derived model (see rl_utils/envs/us1549_env_spec.yaml -> aircraft.fidelity_gaps):
  1. Elevator authority: the stock file cannot trim above alpha ~ 10 deg (CmDe too small for its Cm_alpha).
     Landing/flare/ditching needs alpha ~ 13 deg -> CmDe doubled.
  2. High lift: the stock model has no slats. Sully's survived touchdown (FDR / AAR Table 2: 125 KCAS, flaps 15
     slats 22, 150.8 klb, alpha 12.9 deg) needs CL ~ 2.1; stock gives ~1.45. An alpha-independent
     flap(+slat) lift increment is added so that this FDR touchdown point is reproduced.
  3. Flap travel time: stock is ~3x slower than the FDR (0 -> CONF 2 in ~10 s).
  4. Clean drag polar: stock L/D is only ~8-9 at 190 KCAS; the FDR glide (both engines out, wings level,
     t=110..160 s) implies ~15. The flaps-0/1 columns of CD(alpha) are scaled by CD_CLEAN_SCALE.
  5. Flap drag (review B1, 2026-11-21): the lift increment of (2) came with NO drag, so flaps RAISED L/D to 37-56
     (real aircraft: flaps lower it; FDR CONF 2 glide ~13.3). Added CDflap_us1549 = qS*(CD0f(flap) + KF*CL^2*s(flap))
     calibrated to the FDR CONF 2 glide, and the lift increment now fades out at negative alpha (it gave net lift
     at alpha -27 deg). Calibration: rl_utils/tests/test_us1549_env.py::test_flap_glide_ratios.
Everything else (engine model, geometry, gear, flap/gear drag) is untouched.

Run:  python simulator/plane_type/make_a320_us1549.py
"""
from __future__ import annotations

import re
from pathlib import Path

import jsbsim

HERE = Path(__file__).parent
SRC = Path(jsbsim.__file__).parent / "aircraft" / "A320" / "A320.xml"
DST_DIR = HERE / "A320_us1549"
DST = DST_DIR / "A320_us1549.xml"

CD_CLEAN_SCALE = 0.38  # calibrated against the FDR glide (see tests: test_zero_input_glide_matches_fdr; 0.5 left the zero-input energy sink ~32% above the FDR)

CLFLAP = """
            <function name="aero/coefficient/CLflap_us1549">
                <description>us1549 patch: calibrated slat+flap lift increment (fades out below alpha -2 deg)</description>
                <product>
                    <property>aero/qbar-psf</property>
                    <property>metrics/Sw-sqft</property>
                    <table>
                        <independentVar>aero/alpha-rad</independentVar>
                        <tableData>
                            -0.1400  0.0
                            -0.0350  1.0
                        </tableData>
                    </table>
                    <table>
                        <independentVar>fcs/flap-pos-deg</independentVar>
                        <tableData>
                            0.0   0.00
                            5.0   0.20
                            15.0  0.64
                            20.0  0.70
                            35.0  0.80
                            40.0  0.80
                        </tableData>
                    </table>
                </product>
            </function>
"""


# Flap drag (fix for review B1). CD0F: profile drag added per flap angle; KF: extra induced-drag factor on total CL^2,
# scaled by the same flap schedule (0 when clean, so the calibrated clean polar is untouched).
CD0F = ((0.0, 0.0), (5.0, 0.0030), (15.0, 0.0260), (20.0, 0.0430), (35.0, 0.0900), (40.0, 0.0950))  # CONF 2 calibrated to FDR L/D 13.3 @ 145 kt; others [A] monotone (CONF1 ~16, CONF3 ~11.5, FULL ~9 gear up)
KF = 0.0
# Low-alpha flap drag (review round 2, R2): with the flap lift increment the wing flies at alpha ~1-2 deg at 190 kt, where
# the stock flapped drag column is small, so CONF 2 out-glided clean there (L/D 18.9 vs 17.6). Extra drag per flap angle,
# full at alpha <= 2 deg and faded to 0 at 6 deg (the calibrated CONF 2 / 145 kt point sits at ~6 deg and is unchanged).
CDLOWA_FLAP = ((0.0, 0.0), (5.0, 0.0080), (15.0, 0.0150), (20.0, 0.0180), (35.0, 0.0250), (40.0, 0.0250))
CDFLAP_TMPL = """
            <function name="aero/coefficient/CDflap_us1549">
                <description>us1549 patch: flap profile + induced drag that the lift increment lacked (review B1)</description>
                <product>
                    <property>aero/qbar-psf</property>
                    <property>metrics/Sw-sqft</property>
                    <sum>
                        <table>
                            <independentVar>fcs/flap-pos-deg</independentVar>
                            <tableData>
{cd0}
                            </tableData>
                        </table>
                        <product>
                            <table>
                                <independentVar>fcs/flap-pos-deg</independentVar>
                                <tableData>
{cdlowa}
                                </tableData>
                            </table>
                            <table>
                                <independentVar>aero/alpha-rad</independentVar>
                                <tableData>
                                    0.0349  1.0
                                    0.1047  0.0
                                </tableData>
                            </table>
                        </product>
                        <product>
                            <value>{kf}</value>
                            <property>aero/cl-squared</property>
                            <table>
                                <independentVar>fcs/flap-pos-deg</independentVar>
                                <tableData>
                                    0.0  0.0
                                    5.0  1.0
                                    40.0 1.0
                                </tableData>
                            </table>
                        </product>
                    </sum>
                </product>
            </function>
"""


# Yaw damper gated by weight-on-wheels (review B round 2, R1): the stock damper (-5*beta + 2*r) stays active on the
# ground, so in any crosswind >~4 kt it drove full rudder into the wind and every runway rollout left the runway sideways.
YAW_DAMPER_GATE = """
            <fcs_function name="fcs/yaw-damper-gated">
                <description>us1549 patch: yaw damper off with weight on wheels</description>
                <function>
                    <product>
                        <sum>
                            <property>fcs/yaw-damper-rate</property>
                            <property>fcs/yaw-damper-beta</property>
                        </sum>
                        <difference>
                            <value>1.0</value>
                            <property>gear/wow</property>
                        </difference>
                    </product>
                </function>
            </fcs_function>
"""


def build() -> Path:
    s = SRC.read_text()
    s = s.replace('<fdm_config name="A320-200"', '<fdm_config name="A320_us1549"', 1)
    # 1. elevator authority
    i = s.index('name="aero/coefficient/CmDe"')
    j = s.index("</function>", i)
    block = s[i:j].replace("<value>-1.5000</value>", "<value>-3.0000</value> <!-- us1549 patch: stock -1.5 -->")
    assert block != s[i:j], "CmDe patch did not apply"
    s = s[:i] + block + s[j:]
    # 2. lift increment, inserted right before the elevator lift term
    k = s.index('<function name="aero/coefficient/CLDe">')
    s = s[:k] + CLFLAP.lstrip("\n") + "            " + s[k:]
    # 2b. clean-wing induced drag: stock polar gives L/D ~ 8-9 at 190 KCAS (FDR: ~15). Halve the flaps-0/1 columns.
    i = s.index('name="aero/coefficient/CDalpha"')
    a = s.index("<tableData>", i) + len("<tableData>")
    b = s.index("</tableData>", a)
    rows = []
    for line in s[a:b].strip("\n").split("\n"):
        v = line.split()
        if len(v) == 5:  # alpha, CD(flap 0), CD(flap 1), CD(flap 25), CD(flap 40)
            v[1] = f"{float(v[1]) * CD_CLEAN_SCALE:.4f}"
            v[2] = f"{float(v[2]) * CD_CLEAN_SCALE:.4f}"
            line = "                              " + "\t".join(v)
        rows.append(line)
    s = s[:a] + "\n" + "\n".join(rows) + "\n                          " + s[b:]
    # 2c. flap drag (review B1)
    k = s.index('<function name="aero/coefficient/CDde">')
    cd0 = "\n".join(f"                                {a:5.1f}  {v:.4f}" for a, v in CD0F)
    cdlowa = "\n".join(f"                                    {a:5.1f}  {v:.4f}" for a, v in CDLOWA_FLAP)
    s = s[:k] + CDFLAP_TMPL.format(cd0=cd0, kf=KF, cdlowa=cdlowa).lstrip("\n") + "            " + s[k:]
    # 2d. yaw damper gated by weight on wheels (review round 2, R1)
    i = s.index('<summer name="Rudder Sum">')
    j = s.index("</summer>", i) + len("</summer>")
    old_sum = s[i:j]
    new_sum = old_sum.replace("<input>fcs/yaw-damper-rate</input>", "<input>fcs/yaw-damper-gated</input>")
    new_sum = re.sub(r"\s*<input>fcs/yaw-damper-beta</input>", "", new_sum)
    assert new_sum != old_sum and "yaw-damper-beta" not in new_sum, "yaw damper patch did not apply"
    s = s[:i] + YAW_DAMPER_GATE.strip("\n").lstrip() + "\n\n            " + new_sum + s[j:]
    # 2e. nose-wheel steering authority (review round 3, T1): stock 5 deg max is pedal steering only; the A320 tiller
    #     gives ~75 deg at taxi speed. The env's automated ground law schedules the usable angle on ground speed.
    i = s.index('name="NOSE_LG"')
    j = s.index("</contact>", i)
    blk = s[i:j]
    new_blk = re.sub(r"<max_steer unit=\"DEG\">\s*5\s*</max_steer>", '<max_steer unit="DEG"> 70 </max_steer> <!-- us1549 patch: stock 5 -->', blk)
    assert new_blk != blk, "nose steering patch did not apply"
    s = s[:i] + new_blk + s[j:]
    # 3. flap travel times x0.4
    i = s.index('name="Flaps Control"')
    j = s.index("</kinematic>", i)
    block = re.sub(r"<time>\s*([\d.]+)\s*</time>", lambda m: f"<time> {float(m.group(1)) * 0.4:.2f} </time>", s[i:j])
    s = s[:i] + block + s[j:]
    DST_DIR.mkdir(parents=True, exist_ok=True)
    DST.write_text(s)
    return DST


if __name__ == "__main__":
    print("wrote", build())
