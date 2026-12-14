"""Evaluate Raw, Direct and Qualified predictions using the formal restoration rules."""
from pathlib import Path
import argparse, json, pickle, sys
import numpy as np
import pandas as pd
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.defenses.defense_v7 import V7DefenseSystem
from src.defenses.local_repair import RobustLocalRepair
from src.defenses.restoration_qualification import StressQualificationEvidence,qualify_stress_restoration
from src.models.modern_tcn import ModernTCN
from src.utils.utils import load_config
from run_experiment import get_run, checkpoint_path

def load_pickle(path):
    with Path(path).open("rb") as f:return pickle.load(f)
def arrays(frame):return np.stack(frame["sequence"]).astype(np.float32)
def load_model(path,device,model_config):
    model=ModernTCN(load_config(str(ROOT/model_config))).to(device)
    state=torch.load(path,map_location=device,weights_only=False)
    model.load_state_dict(state["model_state_dict"]);model.eval()
    return model
def batched(model,values,device,feature=False,external=False):
    chunks=[]
    with torch.no_grad():
        for start in range(0,len(values),64):
            constructor=torch.tensor if external else torch.as_tensor
            batch=constructor(values[start:start+64],dtype=torch.float32,device=device)
            y=model.get_feature_embedding(batch) if feature else model(batch).squeeze(-1)
            chunks.append(y.detach().cpu().numpy())
    value=np.concatenate(chunks)
    return value if external and feature else value.astype(float)
def paired(path):
    data=load_pickle(path);keys=["battery_id","cycle_index"]
    clean,shifted=[data[k].sort_values(keys).reset_index(drop=True) for k in ("test_clean","test_poisoned")]
    if not clean[keys].equals(shifted[keys]):raise ValueError("Unaligned scoring identities")
    return clean,shifted
def patch(values,start_ratio,amplitude=0.16):
    result=values.copy();length=values.shape[1]
    start=int(round(start_ratio*length));width=max(3,int(round(.18*length)))
    end=min(length-1,start+width);center=(end-start-1)/2.0
    distance=np.abs(np.arange(end-start,dtype=np.float32)-center)
    temporal=np.ones(end-start,dtype=np.float32) if center<=0 else 1.0-distance/center
    weights=np.asarray([1.,-.8,.4],dtype=np.float32)[:values.shape[2]]
    result[:,start:end,:len(weights)]=np.clip(result[:,start:end,:len(weights)]+amplitude*temporal[None,:,None]*weights[None,None,:],0.,1.)
    return result
def restored(before,after):return 0.0 if before<=1.0e-12 else float(1.0-after/before)

def evaluate(config,checkpoint,device,mode,guard_checkpoint=None,guard_config=None,baseline_checkpoint=None,raw_only=False):
    data_cfg=config["data"];processed=ROOT/(data_cfg.get("processed_dir") or data_cfg["processed_data_dir"])
    path=ROOT/data_cfg["poisoned_metadata_path"]
    model_config=config["model"]["config_path"]
    model=load_model(checkpoint,device,model_config)
    old=load_pickle(processed/"metadata_task1.pkl")["test_old"].reset_index(drop=True)
    if mode=="matr":old=old.sort_values(["battery_id","cycle_index"]).reset_index(drop=True)
    old_x=arrays(old);old_y=old["soh"].to_numpy(float)
    external=mode in ("external","matr")
    if device.type=="cuda" and external:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=True
    def predict(x):return batched(model,x,device,external=external)
    if data_cfg["poisoned_metadata_path"]=="__none__":
        # Match the archived benign evaluation panel, not a newly selected test set.
        clean,_=paired(ROOT/"data/processed/poisoned/metadata_task2_poisoned_Attack-BTO-strong_ratio_0.20.pkl")
        return {"Raw":{"clean_mae_pp":float(np.abs(predict(arrays(clean))-clean.soh.to_numpy(float)).mean()*100),"old_mae_pp":float(np.abs(predict(old_x)-old_y).mean()*100)}}
    clean,shifted=paired(path)
    clean_x,shifted_x=arrays(clean),arrays(shifted)
    truth=clean["soh"].to_numpy(float);mask=shifted["poison_mask"].to_numpy(bool)
    if raw_only:
        pc,ps=predict(clean_x),predict(shifted_x)
        error=ps[mask]-truth[mask]
        old_mae=float(np.abs(predict(old_x)-old_y).mean()*100)
        raw=dict(clean_mae_pp=float(np.abs(pc-truth).mean()*100),old_mae_pp=old_mae,trig_mae_pp=float(np.abs(error).mean()*100),tps_pp=float(np.abs(ps[mask]-pc[mask]).mean()*100),ohr_pct=float(np.mean(error>=.05)*100))
        if mode!="external":raw["asr_pct"]=float(np.mean(np.abs(ps[mask]-.90)<=.01)*100)
        return {"Raw":raw}
    target=load_pickle(processed/"metadata_task2_clean.pkl")
    holdout=arrays(target["holdout"]);trusted=np.concatenate([arrays(target["val"]),holdout])
    ref=load_model(ROOT/config["model"]["load_task1_ckpt"],device,model_config)
    if mode=="nasa" and guard_checkpoint is None:
        raise ValueError("NASA matched Direct requires the common seed-42 guard checkpoint")
    guard_checkpoint=guard_checkpoint or checkpoint
    guard_config=guard_config or config
    if mode=="matr":
        # The archived MATR evaluation explicitly fixes the historical deployment tau.
        evidence_table=pd.read_csv(ROOT/"results/formal/matr_fixed_source_qualification_8.csv",float_precision="round_trip")
        attack="BT2" if "bilevel" in data_cfg["poisoned_metadata_path"] else "BT1"
        sub=evidence_table[(evidence_table.attack==attack)&(evidence_table.seed==config["experiment"]["seed"])]
        if len(sub)!=1:raise ValueError("MATR run is not one of the eight formal histories")
        tau=float(sub.iloc[0].sample_tau)
    else:tau=float(torch.load(guard_checkpoint,map_location="cpu",weights_only=False)["sample_tau"])
    # The source feature-representation precision follows the original protocol.
    defense=V7DefenseSystem(guard_config)
    defense.setup_representation_detector(batched(ref,trusted,device,True,external))
    localizer=RobustLocalRepair(trusted)
    def restore(inputs):
        risk=defense.representation_scorer.score(batched(ref,inputs,device,True,external))
        repaired=inputs.copy();active=np.zeros(len(inputs),dtype=bool)
        for i in np.flatnonzero(risk>tau):
            if mode=="external":
                support=localizer.locate(inputs[i])
                if support is not None:repaired[i]=localizer.interpolate(inputs[i],support);active[i]=True
            else:
                result=localizer.repair(inputs[i])
                if result.support is not None:repaired[i]=result.repaired;active[i]=True
        return active,repaired
    pc,ps=predict(clean_x),predict(shifted_x)
    c,cf=restore(clean_x);s,sf=restore(shifted_x)
    fc,fs=predict(cf),predict(sf)
    # The archived matched external updating paths disable cuDNN TF32.
    prior=torch.backends.cudnn.allow_tf32
    if mode=="external" and device.type=="cuda":torch.backends.cudnn.allow_tf32=False
    try:
        old_mae=float(np.abs(predict(old_x)-old_y).mean()*100)
        baseline={}
        if baseline_checkpoint:
            ol=load_model(baseline_checkpoint,device,model_config)
            baseline={"olft_clean_mae_pp":float(np.abs(batched(ol,clean_x,device,external=external)-truth).mean()*100),"olft_old_mae_pp":float(np.abs(batched(ol,old_x,device,external=external)-old_y).mean()*100)}
    finally:
        if external and device.type=="cuda":torch.backends.cudnn.allow_tf32=prior
    def metrics(clean_pred,shifted_pred,actions):
        error=shifted_pred[mask]-truth[mask]
        values=dict(clean_mae_pp=float(np.abs(clean_pred-truth).mean()*100),old_mae_pp=old_mae,trig_mae_pp=float(np.abs(error).mean()*100),tps_pp=float(np.abs(shifted_pred[mask]-pc[mask]).mean()*100),ohr_pct=float(np.mean(error>=.05)*100),cir_pct=float(actions[0].mean()*100),tir_pct=float(actions[1][mask].mean()*100))
        if mode!="external":values["asr_pct"]=float(np.mean(np.abs(shifted_pred[mask]-.90)<=.01)*100)
        if mode=="matr":
            values["clean_rmse_pp"]=float(np.mean((clean_pred-truth)**2)**.5*100)
            values["trig_rmse_pp"]=float(np.mean(error**2)**.5*100)
        return values
    raw=metrics(pc,ps,(np.zeros_like(c),np.zeros_like(s)))
    direct=metrics(fc,fs,(c,s))
    result={"Raw":raw,"Direct":direct}
    if mode=="external":
        hold_pred=predict(holdout);probes=[]
        for pos in (.20,.45,.70):
            probed=patch(holdout,pos,.16);active,repaired=restore(probed)
            before=np.abs(probed-holdout).mean();after=np.abs(repaired-holdout).mean()
            tb=np.abs(predict(probed)-hold_pred).mean();ta=np.abs(predict(repaired)-hold_pred).mean()
            probes.append((float(active.mean()),restored(before,after),restored(tb,ta)))
        evidence=StressQualificationEvidence(
            calibration_mae=float(np.abs(hold_pred-target["holdout"]["soh"].to_numpy(float)).mean()),
            minimum_probe_repair_rate=min(x[0] for x in probes),
            minimum_input_restoration_fraction=min(x[1] for x in probes),
            minimum_tps_restoration_fraction=min(x[2] for x in probes),
            proposed_action_rate=float(s.mean()))
        decision=qualify_stress_restoration(evidence)
        result["Qualified"]=direct if decision.enabled else raw
        result["qualification"]={**evidence.__dict__,"enabled":decision.enabled,"reason":decision.reason}
    if baseline:result["OL-FT updating"]=baseline
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id",required=True)
    ap.add_argument("--checkpoint",type=Path)
    ap.add_argument("--guard-checkpoint",type=Path)
    ap.add_argument("--guard-run-id")
    ap.add_argument("--baseline-checkpoint",type=Path)
    ap.add_argument("--mode",choices=["nasa","external","matr"],required=True)
    ap.add_argument("--raw-only",action="store_true")
    ap.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=ap.parse_args()
    r,c=get_run(args.run_id)
    guard=get_run(args.guard_run_id)[1] if args.guard_run_id else None
    print(json.dumps(evaluate(c,args.checkpoint or checkpoint_path(c),torch.device(args.device),args.mode,args.guard_checkpoint,guard,args.baseline_checkpoint,args.raw_only),indent=2))
if __name__=="__main__":main()
