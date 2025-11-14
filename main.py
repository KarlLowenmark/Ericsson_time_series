# -*- coding: utf-8 -*-
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from transformers import set_seed

from src.data_loading import load_modality_from_hf, to_ttm_inputs
from src.training import zeroshot_eval, fewshot_finetune_eval

SEED = 42
set_seed(SEED)

def main():
       # Context length, Or Length of the history.
    # Currently supported values are: 512/1024/1536 for Granite-TTM-R2 and Research-Use-TTM-R2, and 512/1024 for Granite-TTM-R1
    CONTEXT_LENGTH = 512

    # Granite-TTM-R2 supports forecast length upto 720 and Granite-TTM-R1 supports forecast length upto 96
    #PREDICTION_LENGTH = 96
    PREDICTION_LENGTH = 16

    # TTM Model path. The default model path is Granite-R2. Below, you can choose other TTM releases.
    TTM_MODEL_PATH = "ibm-granite/granite-timeseries-ttm-r2"
    # TTM_MODEL_PATH = "ibm-granite/granite-timeseries-ttm-r1"
    # TTM_MODEL_PATH = "ibm-research/ttm-research-r2"

    # Results dir
    OUT_DIR = "ttm_finetuned_models/"

    modalities = ["DLPRB", "DLThpTime",  "DLThpVol",  "MR_number"]
    print("Loading DLPRB")
    DLPRB_train, DLPRB_test = load_modality_from_hf("DLPRB")
    print("Loading DLThpTime")
    DLThpTime_train, DLThpTime_test = load_modality_from_hf("DLThpTime")
    print("Loading DLThpVol")
    DLThpVol_train, DLThpVol_test = load_modality_from_hf("DLThpVol")
    print("Loading MR_number")
    MR_number_train, MR_number_test = load_modality_from_hf("MR_number")
    
    all_train = pd.concat([DLPRB_train, DLThpTime_train, DLThpVol_train, MR_number_train], axis=1)
    all_train = all_train.loc[:,~all_train.columns.duplicated()].copy()
    
    column_specifiers = to_ttm_inputs(all_train)
    

    TARGET_DATASET = "all_train"
    PREDICTION_LENGTH = 64
    zeroshot_eval(
        data= all_train, TARGET_DATASET=TARGET_DATASET, column_specifiers = column_specifiers, save_dir = OUT_DIR, TTM_MODEL_PATH = TTM_MODEL_PATH,
        context_length=CONTEXT_LENGTH, forecast_length=PREDICTION_LENGTH, batch_size=16, channels = [5, 105, 205, 305]
    )
    
    PREDICTION_LENGTH = 32
    _ = fewshot_finetune_eval(
        data = all_train,
        TARGET_DATASET=TARGET_DATASET,
        column_specifiers = column_specifiers,
        context_length=CONTEXT_LENGTH,
        forecast_length=PREDICTION_LENGTH,
        batch_size=64,
        save_dir = OUT_DIR,
        fewshot_percent=100,
        learning_rate=0.001,
        TTM_MODEL_PATH = TTM_MODEL_PATH,
        channels = [5, 75],
        num_epochs=1,
    )

    
    for modality, mod_dataset in zip(modalities, [DLPRB_train, DLThpTime_train, DLThpVol_train, MR_number_train]):
    
        column_specifiers = to_ttm_inputs(mod_dataset)
        
        
        TARGET_DATASET = modality
        PREDICTION_LENGTH = 64
        zeroshot_eval(
            data= mod_dataset, TARGET_DATASET=TARGET_DATASET, save_dir = OUT_DIR, TTM_MODEL_PATH = TTM_MODEL_PATH, context_length=CONTEXT_LENGTH, forecast_length=PREDICTION_LENGTH, batch_size=16, channels = [5]
        )
        PREDICTION_LENGTH = 32
        _ = fewshot_finetune_eval(
            data = mod_dataset,
            column_specifiers = column_specifiers,
            TARGET_DATASET=TARGET_DATASET,
            context_length=CONTEXT_LENGTH,
            forecast_length=PREDICTION_LENGTH,
            save_dir = OUT_DIR,
            batch_size=64,
            fewshot_percent=100,
            learning_rate=0.001,
            TTM_MODEL_PATH = TTM_MODEL_PATH,
            channels = [5, 75],
            num_epochs=1,
        )

if __name__ == "__main__":
    main()
