"""Verify the two supplied NASA seed-42 checkpoints against the formal metrics."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import torch
from run_experiment import get_run
from evaluate_deployment import evaluate,ROOT

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--device",default="cpu",choices=["cpu","cuda"]);args=ap.parse_args()
    published=pd.read_csv(ROOT/"results/formal/nasa_corrected_by_seed.csv",float_precision="round_trip")
    result=[]
    for attack in ("BT1","BT2"):
        _,cfg=get_run(f"nasa_ii/{attack}/RQ-SAIL_Raw/seed_42")
        ckpt=ROOT/"results/example_checkpoints"/f"{attack.lower()}_seed42.pth"
        scores=evaluate(cfg,ckpt,torch.device(args.device),"nasa",guard_checkpoint=ckpt,guard_config=cfg)
        for policy in ("Raw","Direct"):
            label=f"RQ-SAIL ({policy})";values=scores[policy]
            row=published[(published.table=="II")&(published.attack==attack)&(published.method==label)&(published.seed==42)].iloc[0]
            for k in ("clean_mae_pp","old_mae_pp","trig_mae_pp","tps_pp","asr_pct","ohr_pct"):
                np.testing.assert_allclose(values[k],row[k],rtol=0,atol=.002,err_msg=f"{attack} {label} {k}")
            result.append(dict(attack=attack,method=label,seed=42,**values))
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
