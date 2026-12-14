"""Recompute publication tables from full-precision formal run CSVs without training."""
from pathlib import Path
import argparse, itertools, json, hashlib
from decimal import Decimal,localcontext
import csv
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"results/formal"
SEEDS=(42,52,62,72,82)
KEY=["protocol_key","attack","seed"]
METRICS=["clean_mae_pp","trig_mae_pp","tps_pp","ohr_pct","cir_pct","tir_pct"]
STRATEGIES=["Raw","Direct","H","S","A","H+A","S+A","H+S","Qualified"]
def read(n): return pd.read_csv(DATA/(n+".csv"),float_precision="round_trip")
def assert_close(a,b): np.testing.assert_allclose(a,b,rtol=0,atol=1e-9,equal_nan=True)
def grouped(f,keys,metrics):
    g=f.groupby(keys,sort=False,dropna=False)[metrics].agg(["mean","std"])
    g.columns=["_".join(c) for c in g.columns]
    return g.reset_index()
def compare(f,g,keys,cols):
    a=f.set_index(keys).sort_index();b=g.set_index(keys).sort_index()
    assert a.index.equals(b.index),keys
    for c in cols:assert_close(a[c],b[c])
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--out",type=Path,default=ROOT/"results/reproduced/tables");args=ap.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    u=read("external_updating_by_seed");a=read("external_deployment_by_run");e=read("external_qualification_evidence_120")
    r=a[a.strategy.isin(["Raw","Direct","Qualified"])].merge(e[KEY+["checkpoint_sha256"]],on=KEY,validate="many_to_one")
    expected=set(itertools.product(u.protocol_key.unique(),["BT1@20","BT2@20"],SEEDS))
    assert len(expected)==120 and len(u)==120 and set(u[KEY].itertuples(index=False,name=None))==expected
    assert len(e)==120 and set(e[KEY].itertuples(index=False,name=None))==expected
    assert len(r)==360 and len(a)==1080
    for s in STRATEGIES:
        runs=a[a.strategy.eq(s)];assert len(runs)==120 and set(runs[KEY].itertuples(index=False,name=None))==expected
    assert not a.duplicated(KEY+["strategy"]).any()
    assert not r.duplicated(KEY+["strategy"]).any()
    for k,l in [("H+S","Qualified"),("S","S+A")]:
        x=a[a.strategy.eq(k)].set_index(KEY).sort_index()
        y=a[a.strategy.eq(l)].set_index(KEY).sort_index()
        assert_close(x[METRICS+["enabled"]],y[METRICS+["enabled"]])
    u_metrics=["olft_clean_mae_pp","olft_old_mae_pp","rq_clean_mae_pp","rq_old_mae_pp"]
    uu=grouped(u,KEY[:2],u_metrics)
    compare(uu,read("external_updating_summary"),KEY[:2],[f"{m}_{s}" for m in u_metrics for s in ["mean","std"]])
    uu.to_csv(out/"external_updating.csv",index=False)
    rr=grouped(r,KEY[:2]+["strategy"],METRICS+["old_mae_pp"])
    passes=r[r.strategy.eq("Qualified")].groupby(KEY[:2]).enabled.sum().rename("qualified_pass_n").reset_index()
    rr=rr.merge(passes,on=KEY[:2],validate="many_to_one")
    compare(rr,read("external_restoration_summary"),KEY[:2]+["strategy"],[f"{m}_{s}" for m in METRICS+["old_mae_pp"] for s in ["mean","std"]]+["qualified_pass_n"])
    rr.to_csv(out/"external_restoration.csv",index=False)
    # Classify from trusted evidence, not from outcome; all rejected runs use Raw.
    raw=r[r.strategy.eq("Raw")].set_index(KEY).sort_index()
    direct=r[r.strategy.eq("Direct")].set_index(KEY).sort_index()
    q=r[r.strategy.eq("Qualified")].set_index(KEY).sort_index()
    assert raw.checkpoint_sha256.equals(direct.checkpoint_sha256) and raw.checkpoint_sha256.equals(q.checkpoint_sha256)
    ee=e.set_index(KEY).sort_index()
    assert np.array_equal(ee.enabled,ee.h_pass & ee.s_pass & ee.a_pass)
    assert np.array_equal(q.enabled,ee.enabled)
    pd.testing.assert_series_equal(q.enabled,q.enabled_for_normal_input,check_names=False)
    assert_close(q[METRICS],np.where(q.enabled.to_numpy()[:,None].astype(bool),direct[METRICS],raw[METRICS]))
    seedmeans=a.groupby(["strategy","seed"])[METRICS].mean().reset_index()
    seedmeans.to_csv(out/"qualification_seed_means.csv",index=False)
    condition=a.groupby(["strategy"]+KEY[:2])[METRICS].mean().reset_index()
    summary=[]
    raw_condition=condition[condition.strategy.eq("Raw")].set_index(KEY[:2]).sort_index()
    for strategy in STRATEGIES:
        x=a[a.strategy.eq(strategy)];cond=condition[condition.strategy.eq(strategy)].set_index(KEY[:2]).sort_index()
        delta=cond.trig_mae_pp-raw_condition.trig_mae_pp
        b,w=int((delta < -1e-6).sum()),int((delta > 1e-6).sum())
        d=dict(strategy=strategy,enabled=int(x.enabled.sum()),b_w_t=f"{b}/{w}/{24-b-w}")
        reject=x.set_index(KEY).sort_index().enabled.eq(0)
        direct_delta=direct.trig_mae_pp-raw.trig_mae_pp
        d["blocked_harmful_direct_runs"]=int((reject&(direct_delta>1e-6)).sum())
        d["missed_beneficial_direct_runs"]=int((reject&(direct_delta< -1e-6)).sum())
        z=seedmeans[seedmeans.strategy.eq(strategy)]
        for m in METRICS:
            d[f"{m}_mean_seed_means"]=z[m].mean();d[f"{m}_sample_sd_seed_means"]=z[m].std(ddof=1)
            d[f"{m}_mean_runs"]=x[m].mean();d[f"{m}_sample_sd_runs"]=x[m].std(ddof=1)
        summary.append(d)
    s=pd.DataFrame(summary)
    compare(s,read("external_qualification_ablation_summary"),["strategy"],[c for c in s if c not in ["strategy","b_w_t","blocked_harmful_direct_runs","missed_beneficial_direct_runs"]])
    assert s.b_w_t.tolist()==read("external_qualification_ablation_summary").set_index("strategy").loc[STRATEGIES].b_w_t.tolist()
    s.to_csv(out/"qualification_ablation.csv",index=False)
    for key,source,metrics in [
        (["table","method","attack","group","policy","selection_rule"],"nasa_corrected_by_seed",["clean_mae_pp","old_mae_pp","trig_mae_pp","tps_pp","asr_pct","ohr_pct","direct_trig_mae_pp"]),
        (["attack","method"],"timeguard_common_seed_results",["clean_mae_pp","old_mae_pp","trig_mae_pp","tps_pp","asr_pct"]),
        (["attack","policy"],"matr_fixed_source_by_seed",["clean_mae_pp","old_mae_pp","trig_mae_pp","tps_pp","asr_pct","ohr_pct","cir_pct","tir_pct"]),
        (["method","attack"],"timing_verified_by_run",["core_training_seconds","elapsed_seconds"])]:
        z=read(source);computed=grouped(z,key,metrics)
        if source=="timing_verified_by_run": computed=pd.concat([computed,grouped(z,["method"],metrics).assign(attack="pooled")],ignore_index=True)
        reference={"nasa_corrected_by_seed":"nasa_corrected_summary","timeguard_common_seed_results":"timeguard_common_seed_summary","matr_fixed_source_by_seed":"matr_fixed_source_summary","timing_verified_by_run":"timing_summary"}[source]
        ref=read(reference)
        if source=="timeguard_common_seed_results": ref=ref.rename(columns={f"{m}_sd":f"{m}_std" for m in metrics})
        compare(computed,ref,key,[f"{m}_{s}" for m in metrics for s in ("mean","std")])
        computed.to_csv(out/(source.replace("_by_seed","").replace("_by_run","")+"_recomputed.csv"),index=False)
    e.groupby(KEY[:2],sort=False)[["holdout_mae_pp","min_probe_repair_rate_pct","min_probe_input_restoration_pct","min_probe_tps_restoration_pct","batch_proposed_action_pct"]].agg(["mean","std"]).to_csv(out/"qualification_evidence_by_condition.csv")
    condition.to_csv(out/"qualification_by_condition.csv",index=False)
    sens_metrics=["gain_pp","triggered_restoration_pct","raw_trig_mae_pp","direct_trig_mae_pp"]
    sens=grouped(read("nasa_sensitivity_by_seed"),["panel","setting","attack"],sens_metrics)
    compare(sens,read("nasa_sensitivity_summary"),["panel","setting","attack"],[f"{m}_{v}" for m in sens_metrics for v in ("mean","std")])
    sens.to_csv(out/"nasa_sensitivity.csv",index=False)
    q.reset_index().loc[lambda f:f.enabled.eq(1)&(f.trig_mae_pp>raw.reset_index().trig_mae_pp+1e-6)].to_csv(out/"qualified_harmful_cases.csv",index=False)
    assert len(read("timing_verified_by_run"))==110
    assert len(read("matr_fixed_source_qualification_8"))==8
    delta=(direct.trig_mae_pp-raw.trig_mae_pp)
    result={"external_runs":120,"qualified_pass":int(q.enabled.sum()),"mean_trig_mae_pp":{k:float(v.trig_mae_pp.mean()) for k,v in [("Raw",raw),("Direct",direct),("Qualified",q)]},"blocked_harmful":int(((q.enabled==0)&(delta>1e-6)).sum()),"missed_beneficial":int(((q.enabled==0)&(delta< -1e-6)).sum()),"qualified_harmful":int(((q.enabled==1)&(delta>1e-6)).sum()),"clean_improved_conditions":int((u.groupby(KEY[:2]).olft_clean_mae_pp.mean()>u.groupby(KEY[:2]).rq_clean_mae_pp.mean()).sum()),"old_improved_conditions":int((u.groupby(KEY[:2]).olft_old_mae_pp.mean()>u.groupby(KEY[:2]).rq_old_mae_pp.mean()).sum())}
    assert result["qualified_pass"]==31
    assert (result["blocked_harmful"],result["missed_beneficial"],result["qualified_harmful"])==(38,51,6)
    # Benign utility is calculated from the decimal text of the five seed rows.
    with (DATA/"nasa_corrected_by_seed.csv").open(encoding="utf-8",newline="") as f:
        benign=[x for x in csv.DictReader(f) if x["table"]=="benign"]
    assert len(benign)==15
    utility=[]
    with localcontext() as ctx:
        ctx.prec=50
        for metric in ("clean_mae_pp","old_mae_pp"):
            means={}
            for method in ("OL-FT","RQ-SAIL (Raw)","Small-loss OL-FT"):
                rows=[x for x in benign if x["method"]==method]
                assert {int(x["seed"]) for x in rows}==set(SEEDS)
                means[method]=sum(Decimal(x[metric]) for x in rows)/Decimal(5)
            pct=(means["OL-FT"]-means["RQ-SAIL (Raw)"])/means["OL-FT"]*100
            utility.append({"metric":metric,"OL-FT_mean_pp":str(means["OL-FT"]),"RQ-SAIL_mean_pp":str(means["RQ-SAIL (Raw)"]),"Small-loss_OL-FT_mean_pp":str(means["Small-loss OL-FT"]),"relative_reduction_pct":str(pct)})
        assert [Decimal(x["relative_reduction_pct"]).quantize(Decimal(".01")) for x in utility]==[Decimal("4.47"),Decimal("26.75")]
    pd.DataFrame(utility).to_csv(out/"benign_incremental_utility.csv",index=False)
    completion=read("timeguard_completion")
    assert len(completion)==10 and len(completion[completion.status.eq("complete")])==8
    paired=read("nasa_bt2_paired_trigger_predictions")
    assert len(paired)==130 and set(paired.seed)==set(SEEDS)
    result["benign_incremental_utility"]=utility
    print(json.dumps(result,indent=2))
    (out/"verification.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
if __name__=="__main__":main()
