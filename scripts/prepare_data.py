"""Print/execute the data preparation commands for the selected formal protocol."""
from pathlib import Path
import argparse,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
SPECS={
 "nasa":("nasa","nasa_preprocess.yaml","configs/attack/backdoor.yaml","configs/train/task1_baseline.yaml"),
 "xjtu":("xjtu","xjtu_preprocess_v1.yaml","configs/attack/backdoor_xjtu_v1.yaml","configs/train/task1_baseline_xjtu_v1.yaml"),
 "oxford_v4":("oxford","oxford_preprocess_v4.yaml","configs/attack/backdoor_oxford_v4_representative.yaml","configs/train/task1_baseline_oxford_v4.yaml"),
 "tju-ncm_temperature":("tju_raw_timeseries","tju_raw_ncm_temperature_v2.yaml","configs/attack/backdoor_tju_raw_ncm_temperature_v2_strict5seed_v1.yaml","configs/train/task1_baseline_tju_raw_ncm_temperature_v2_strict5seed_v1.yaml"),
 "matr":("matr_severson","matr_severson_batch_shift_pilot_v1.yaml","configs/attack/backdoor_matr_v3_confirmatory.yaml","configs/train/task1_baseline_matr_v3_confirmatory.yaml")
}
for key,pre,script in [
 ("calce_vi","calce_preprocess_qc_v3.yaml","calce"),("hust_vi","hust_preprocess_v2.yaml","hust"),
 ("mic_hot","mic_raw_temp_hot_v2.yaml","mic_raw_timeseries"),("mic_cold","mic_raw_temp_cold_v2.yaml","mic_raw_timeseries"),
 ("mic_dod","mic_raw_dod_v2.yaml","mic_raw_timeseries"),("mic_drive","mic_raw_protocol_drive_v2.yaml","mic_raw_timeseries"),
 ("tju_nca_temp","tju_raw_nca_temperature_v2.yaml","tju_raw_timeseries"),
 ("tju_ncm_to_nca","tju_raw_timeseries_ncm_to_nca_v3.yaml","tju_raw_timeseries"),
 ("tju_nca_to_ncm","tju_raw_timeseries_nca_to_ncm_v3.yaml","tju_raw_timeseries")]:
    SPECS[key]=(script,pre,f"configs/v2_external_full/attack/{key}.yaml",f"configs/v2_external_full/task1/{key}.yaml")

def commands(protocol,seed,stage):
    script,pre,attack,source=SPECS[protocol]
    fixed_seed=42 if protocol in ["nasa","xjtu"] else seed
    result=[]
    if stage in ("preprocess","all"):
        command=[f"scripts/02_preprocess_{script}.py"]
        if protocol!="nasa":command+=["--config",f"configs/data/{pre}"]
        if protocol=="oxford_v4":command+=["--protocol-seed",str(seed)]
        result.append(command)
        if protocol in ("calce_vi","hust_vi"):
            old,new=("calce_qc_v3","calce_qc_vi_v4") if protocol=="calce_vi" else ("hust_v2","hust_vi_v3")
            result.append(["scripts/56_prepare_valid_channel_views.py","--source",f"data/processed_{old}","--output",f"data/processed_{new}"])
    if stage=="source":
        result.append(["scripts/03_train_task1_baseline.py","--config",source,"--seed-override",str(fixed_seed)])
    if stage in ("attack","all"):
        result.append(["scripts/04_build_task2_poison.py","--config",attack,"--seed-override",str(fixed_seed)])
        if protocol=="nasa":
            for n in ("backdoor_attackb_nasa.yaml","backdoor_ltbr_t2_nasa.yaml"):
                result.append(["scripts/04_build_task2_poison.py","--config",f"configs/attack/{n}","--seed-override","42"])
    return result
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--protocol",choices=sorted(SPECS),required=True)
    ap.add_argument("--seed",type=int,choices=[42,52,62,72,82],default=42)
    ap.add_argument("--stage",choices=["preprocess","source","attack","all"],default="all")
    ap.add_argument("--execute",action="store_true",help="Run commands; default only displays them")
    args=ap.parse_args()
    if args.protocol=="matr" and args.seed==42:ap.error("The formal MATR confirmatory seeds are 52, 62, 72, 82")
    if args.execute and args.stage=="source":
        ap.error("Exact paper reproduction uses the fixed source attachment. Run the displayed source-training command separately for independent retraining.")
    for command in commands(args.protocol,args.seed,args.stage):
        for i in (0,):
            assert (ROOT/command[i]).is_file()
        if "--config" in command:assert (ROOT/command[command.index("--config")+1]).is_file()
        print("python "+" ".join(command))
        if args.execute:subprocess.run([sys.executable,*command],cwd=ROOT,check=True)
if __name__=="__main__":main()
