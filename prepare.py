"""Build the compact, position-only input set from the original StarPerf workspace."""
import json
from pathlib import Path
import numpy as np
import h5py

P = Path(__file__).resolve().parent
R = P.parents[1]
D = R/'formal_experiments_and_data/lhpr_topology_routing_robustness'
S = json.loads((D/'manifest.json').read_text())['timeslots']
data = R/'data/ground_demand'
def od(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in ('i','j','weights')}
def pack():
    with h5py.File(R/'data/XML_constellation/Starlink.h5','r') as h:
        for t in sorted(set(S)|{s-1 for s in S}):
            z={'positions':h[f'position/shell1/timeslot{t}'][()].astype(float)}
            if t+1 in S:
                previous=D/f'sources/span_9__stress_1p30/timeslot_{t}'
                if not previous.exists():
                    previous=D.parent/f'lhpr_intent_cutover/previous/{t}'
                with np.load(next((previous/'topologies').glob('*.npz'))) as graph:
                    z['old_edges']=graph['edges']
            if t in S:
                for prefix,path in [('actual',data/f'od_timeslot/timeslot_{t}.npz'),
                                    ('pred',data/f'predictions/issued_at_{t-1}/target_{t}/pred_od.npz')]:
                    z.update({prefix+'_'+k:v for k,v in od(path).items()})
                for stress in ('0p40','0p60','1p30'):
                    cal=json.loads((D/f'calibration/stress_{stress}/timeslot_{t}.json').read_text())
                    z[stress]=cal['offered_load_mbps']
                expected=json.loads((D/f'raw/span_9__stress_1p30/timeslot_{t}.json').read_text())
                z['reference']=np.array([[r[k] for k in ('throughput_mbps','average_hops','average_delay_ms')] for r in expected['rows']])
                z['seconds']=json.loads((D/f'sources/span_9__stress_1p30/timeslot_{t}/report.json').read_text())['scenarios'][f'timeslot_{t}']['methods']['lhr_adaptive']['optimization_seconds']
            np.savez_compressed(P/f'inputs/{t}.npz',**z)
    print('Packed',len(S),'slots')
if __name__=='__main__':
    pack()
