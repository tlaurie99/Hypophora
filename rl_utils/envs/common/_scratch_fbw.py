import math, sys
from rl_utils.envs.common.jsbsim_core import JsbsimSim, DEG
from rl_utils.envs.common.fbw import SidestickNormalLaw

def make(alt=3061, vc=219, theta=10.2, vs=1500, hdg=347.6):
    import os
    sim = JsbsimSim('A320_us1549', 1/60, aircraft_dir=os.path.abspath('simulator/plane_type'))
    sim['propulsion/tank[0]/contents-lbs'] = 20210
    sim['propulsion/tank[1]/contents-lbs'] = 20210
    sim['gear/gear-pos-norm'] = 0; sim['gear/gear-cmd-norm'] = 0
    sim.set_initial_conditions({'ic/terrain-elevation-ft': 0, 'ic/h-sl-ft': alt, 'ic/psi-true-deg': hdg,
        'ic/lat-geod-deg': 40.846376, 'ic/long-gc-deg': -73.87595, 'ic/vc-kts': vc,
        'ic/alpha-deg': 6.5, 'ic/gamma-deg': 3.7})
    for i in range(2):
        sim[f'propulsion/engine[{i}]/set-running'] = 0
    sim['propulsion/cutoff_cmd'] = 1
    sim['fcs/throttle-cmd-norm[0]'] = 0
    sim['fcs/throttle-cmd-norm[1]'] = 0
    return sim

def log(sim, fbw, t):
    print(f"t={t:6.1f} alt={sim['position/h-sl-ft']:7.0f} cas={sim['velocities/vc-kts']:6.1f} vs={sim['velocities/h-dot-fps']*60:7.0f} "
          f"th={sim['attitude/theta-deg']:5.1f} phi={sim['attitude/phi-deg']:6.1f} a={sim['aero/alpha-deg']:5.1f} nz={sim['accelerations/Nz']:5.2f} "
          f"el={sim['fcs/elevator-pos-deg']:6.1f} ail={sim['fcs/left-aileron-pos-deg']:6.1f} psi={sim['attitude/psi-deg']:6.1f} ap={int(fbw.alpha_prot_active)} dbg={[round(x,2) for x in getattr(fbw,'dbg',())]}")

def run(sticks, T=60, every=2.0, **kw):
    sim = make(**kw)
    fbw = SidestickNormalLaw(sim)
    fbw.initialise()
    nxt = 0
    for k in range(int(T * 60)):
        t = k / 60
        sp, sr = sticks(t)
        fbw.apply(sp, sr, 1/60)
        sim.step()
        if t >= nxt:
            log(sim, fbw, t); nxt += every
    return sim

if __name__ == '__main__':
    which = sys.argv[1]
    if which == 'zero':
        run(lambda t: (0, 0), T=120, every=5)
    elif which == 'pitch':
        run(lambda t: (0.5 if 5 < t < 8 else 0, 0), T=20, every=1)
    elif which == 'roll':
        run(lambda t: (0, 0.5 if 3 < t < 6 else 0), T=30, every=1)
