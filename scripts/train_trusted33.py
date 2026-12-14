"""Matched Trusted33 training using the formal fixed-step mixed sampler."""
from pathlib import Path
import argparse, hashlib, importlib.util, sys
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Sampler

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.continual.incremental_trainer import NaiveIncrementalTrainer
from src.data.dataset import BatteryDataModule,BatteryDataset
from src.models.modern_tcn import ModernTCN
from src.utils.utils import get_device,load_config,set_seed

class FixedStepMixedSampler(Sampler[list[int]]):
    def __init__(self, seed: int, n_update: int = 99, n_trusted: int = 33):
        self.seed,self.n_update,self.n_trusted=seed,n_update,n_trusted
        self.epoch=0
        self.trusted_counts=np.zeros(n_trusted,dtype=int)
    def __len__(self):return 4
    def __iter__(self):
        rng=np.random.default_rng(self.seed+100_003*self.epoch)
        update=rng.permutation(self.n_update)
        trusted=rng.permutation(self.n_trusted)[:29]
        self.trusted_counts[trusted]+=1
        indices=np.concatenate((update,self.n_update+trusted))
        rng.shuffle(indices)
        self.epoch+=1
        for batch in np.array_split(indices,4):yield batch.tolist()

class TrackedSampler(FixedStepMixedSampler):
    def __init__(self,seed):
        super().__init__(seed);self.schedule_digest=hashlib.sha256()
    def __iter__(self):
        for batch in super().__iter__():
            self.schedule_digest.update(bytes(batch));yield batch

def hash_batches(seed):
    sampler=FixedStepMixedSampler(seed);digest=hashlib.sha256()
    for _ in range(50):
        for batch in sampler:digest.update(bytes(batch))
    assert sampler.epoch==50 and sampler.trusted_counts.sum()==1450
    return digest.hexdigest()

def mixed_loader(module,sampler):
    if (len(module.train_data),len(module.val_data),len(module.holdout_data))!=(99,33,33):
        raise ValueError("Unexpected NASA split")
    if set(zip(module.train_data.battery_id,module.train_data.cycle_index)) & set(zip(module.holdout_data.battery_id,module.holdout_data.cycle_index)):
        raise ValueError("Training/holdout record overlap")
    mixed=pd.concat((module.train_data,module.holdout_data),ignore_index=True)
    return DataLoader(BatteryDataset(mixed,feature_columns=["sequence"]),batch_sampler=sampler)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--config",required=True,type=Path);args=ap.parse_args()
    config=yaml.safe_load(args.config.read_text(encoding="utf-8"))
    name=config["experiment"]["name"]
    seed=int(config["experiment"]["seed"])
    checkpoint=Path(config["checkpoint"]["save_dir"])/"best_model.pth"
    if checkpoint.exists():raise FileExistsError(checkpoint)
    if name=="olft_trusted33":
        set_seed(seed);device=get_device(prefer_gpu=True)
        module=BatteryDataModule(config);module.load_poisoned_data(config["data"]["poisoned_metadata_path"])
        sampler=FixedStepMixedSampler(seed);train=mixed_loader(module,sampler)
        _,val,_=module.get_dataloaders()
        model=ModernTCN(load_config(config["model"]["config_path"])).to(device)
        model.load_state_dict(torch.load(ROOT/config["model"]["load_task1_ckpt"],map_location=device,weights_only=False)["model_state_dict"])
        for p in model.parameters():p.requires_grad=False
        for p in model.get_last_layer().parameters():p.requires_grad=True
        NaiveIncrementalTrainer(model,config).train_full(train_loader=train,val_loader=val,physics_teacher=None,save_path=str(checkpoint))
    elif name=="rq_trusted33":
        assert config["anomaly_detection"]["threshold"]["calibration_sources"]==["val"]
        assert config["defense_mechanism"]["parameter_update"]["mode"]=="head_only"
        original_get=BatteryDataModule.get_dataloaders;state={"calls":0,"sampler":None}
        def matched_get(self,*a,**kw):
            _,val,test=original_get(self,*a,**kw)
            if "trusted_support" in self.train_data.columns or "trusted_support" in self.holdout_data.columns:raise ValueError("Unexpected support override")
            state["sampler"]=TrackedSampler(seed);state["calls"]+=1
            return mixed_loader(self,state["sampler"]),val,test
        spec=importlib.util.spec_from_file_location("formal_rq",ROOT/"scripts/06_incremental_train_defense.py")
        formal=importlib.util.module_from_spec(spec);spec.loader.exec_module(formal)
        BatteryDataModule.get_dataloaders=matched_get;argv=sys.argv
        try:
            sys.argv=[str(ROOT/"scripts/06_incremental_train_defense.py"),"--config",str(args.config)]
            code=formal.main()
        finally:
            sys.argv=argv;BatteryDataModule.get_dataloaders=original_get
        assert code==0 and state["calls"]>=2
        sampler=state["sampler"]
        assert sampler.schedule_digest.hexdigest()==hash_batches(seed)
    else:raise ValueError(name)
    assert sampler.epoch==50 and int(sampler.trusted_counts.sum())==1450

if __name__=="__main__":main()
