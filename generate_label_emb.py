
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)
import json
from interpret import experiment
import optuna
from optuna.integration import PyTorchLightningPruningCallback
from torch.optim import Adam
from torchmetrics import Accuracy, F1Score
from functools import partial
import lightning.pytorch as pl
import einops
from cli import parse_args
from interpret.utils import ensure_directory_exists
from models.dict_att import DictionaryAutoEncoder, DicAttnModule, SparsePLMICD, SPINEAutoEncoder
from data import get_original_datasets, print_gpu_memory_usage, print_memory_usage, get_n_classes
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from models.dict_att_pretrained import DicAttnModulePretrained, SparsePLMICDPreTrained, load_plm_icd
from dictionary_learning.dictionary import Dictionary
from src.models.plm_icd import PLMICD
from src.models.laat import LabelAttention
from train_dict import get_hyperparameters, save_hyperparameters, load_dictionary, get_dictionary_paths
from models.label_dict_att import LabelDictionaryAttentionSimple, LabelDictionaryAttentionLabelByPhi, LabelDictionaryAttentionLabelByPhiPooled, DictionaryClassifierHead
from src.data.transform import Transform
# for generation of dictionary label embeddings using dictionary
import nltk 
import re
import einops
from einops import rearrange
nltk.download('punkt')  # For tokenization
nltk.download('stopwords')  # For stop words
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from interpret.utils import convert_to_str
from data import get_transforms
import pandas as pd 
from pyhealth.medcode import InnerMap
def no_whitespace(word):
    return re.sub(r"\s+", "", word)

# load ICD code descriptions

def inverse_transform_from_indices(indices : torch.Tensor, label_transform):
    return [label_transform.index2target[int(i)] for i in indices]

def load_ICD9_explanations(dataset):
    path = ""
    df = None
    if dataset == "mimiciii_clean":
        path="/home/johnwu3/MIMIC_DictionaryLearning/medical-coding-reproducibility/figs/data/ICD9_descriptions"
        df = pd.read_csv(path, delimiter='\t')
        df.set_index('@', inplace=True)
   
    else: 
        df_path1 = "/home/johnwu3/MIMIC_DictionaryLearning/medical-coding-reproducibility/figs/data/d_icd_diagnoses.csv"
        df_path2 = "/home/johnwu3/MIMIC_DictionaryLearning/medical-coding-reproducibility/figs/data/d_icd_procedures.csv"
        df1 = pd.read_csv(df_path1)
        df2 = pd.read_csv(df_path2)
        df = pd.concat([df1, df2])
    return df

def convert_str_to_indices(str_tokens, text_transform : Transform):
    return text_transform.tokenizer.batch_transform(str_tokens) 


def create_ICD_dictionary_mimic3(n_classes, label_transform, text_transform, df):
    stop_words = set(stopwords.words('english'))
    ICD9_idx_to_desc = {}
    nMissing = 0
    icd9proc = InnerMap.load("ICD9PROC")
    for i in range(n_classes):
        key = inverse_transform_from_indices(torch.tensor([i]), label_transform)[0]
        if key in df.index:
            ICD9_description = df.loc[key]['ICD9 Hierarchy Root']
            filtered_desc_tokens = [no_whitespace(word.lower()) for word in word_tokenize(ICD9_description) if not word in stop_words]
            # we need to tokenize the description
            filtered_desc_tokens = [token for token in filtered_desc_tokens if re.search(r'[a-zA-Z]', token)]
            if i % 1000 == 0:
                print(key)
                print(filtered_desc_tokens)
            filtered_desc_tokens = [text_transform.tokenizer.encode(token)[1:-1] for token in filtered_desc_tokens] 
            filtered_desc_tokens = [item for sublist in filtered_desc_tokens for item in sublist]
            # print("Reconverted:", convert_to_str(filtered_desc_tokens, text_transform))
            ICD9_idx_to_desc[i] = filtered_desc_tokens
        else:
            ICD9_idx_to_desc[i] = text_transform.tokenizer.encode("None")[1:-1]
            nMissing+=1

    print("# Missing ICD9 codes:", nMissing)
    return ICD9_idx_to_desc

def create_ICD_dictionary(n_classes, label_transform, text_transform, dataset):
    stop_words = set(stopwords.words('english'))
    ICD9_idx_to_desc = {}
    nMissing = 0

    conversion_procedures = None
    conversion_diag = None
    if dataset == "mimiciv_icd9" or dataset == "mimiciii_clean":
        conversion_procedures = InnerMap.load("ICD9PROC")
        conversion_diag = InnerMap.load("ICD9CM")
    elif dataset == "mimiciv_icd10":
        conversion_procedures = InnerMap.load("ICD10PROC")
        conversion_diag = InnerMap.load("ICD10CM")

    for i in range(n_classes):
        key = inverse_transform_from_indices(torch.tensor([i]), label_transform)[0]
        if key in conversion_procedures:
            ICD9_description = conversion_procedures.lookup(key)
            filtered_desc_tokens = [no_whitespace(word.lower()) for word in word_tokenize(ICD9_description) if not word in stop_words]
            # we need to tokenize the description
            filtered_desc_tokens = [token for token in filtered_desc_tokens if re.search(r'[a-zA-Z]', token)]
            if i % 1000 == 0:
                print(key)
                print(filtered_desc_tokens)
            filtered_desc_tokens = [text_transform.tokenizer.encode(token)[1:-1] for token in filtered_desc_tokens] 
            filtered_desc_tokens = [item for sublist in filtered_desc_tokens for item in sublist]
            # print("Reconverted:", convert_to_str(filtered_desc_tokens, text_transform))
            ICD9_idx_to_desc[i] = filtered_desc_tokens
        elif key in conversion_diag:
            ICD9_description = conversion_diag.lookup(key)
            filtered_desc_tokens = [no_whitespace(word.lower()) for word in word_tokenize(ICD9_description) if not word in stop_words]
            # we need to tokenize the description
            filtered_desc_tokens = [token for token in filtered_desc_tokens if re.search(r'[a-zA-Z]', token)]
            if i % 1000 == 0:
                print(key)
                print(filtered_desc_tokens)
            filtered_desc_tokens = [text_transform.tokenizer.encode(token)[1:-1] for token in filtered_desc_tokens] 
            filtered_desc_tokens = [item for sublist in filtered_desc_tokens for item in sublist]
            # print("Reconverted:", convert_to_str(filtered_desc_tokens, text_transform))
            ICD9_idx_to_desc[i] = filtered_desc_tokens
        else:
            ICD9_idx_to_desc[i] = text_transform.tokenizer.encode("None")[1:-1]
            nMissing+=1
        return ICD9_idx_to_desc


def convert_to_dictionary_embeddings(ICD9_idx_to_desc, plm_icd : PLMICD, dictionary : DictionaryAutoEncoder, device, dict_type="L1"):
    # convert the descriptions to embeddings
    ICD9_desc_to_emb = {}
    for i in range (len(ICD9_idx_to_desc.keys())):
        tokens = torch.tensor([ICD9_idx_to_desc[i]]).to(device)
        # print(plm_icd.parameters()[0].device)
        b,l = tokens.shape
        

        ICD9_desc_to_emb[i] = plm_icd.get_hidden_output(tokens.view(1,1,-1))
        if dict_type == "TOPK":
            ICD9_desc_to_emb[i] = ICD9_desc_to_emb[i].squeeze().squeeze()
        print("DEBUG:", ICD9_desc_to_emb[i].shape)
        ICD9_desc_to_emb[i] = dictionary.encode(ICD9_desc_to_emb[i])
        if dict_type == "TOPK":
            ICD9_desc_to_emb[i] = ICD9_desc_to_emb[i].unsqueeze(0).unsqueeze(0)
        ICD9_desc_to_emb[i] = rearrange(ICD9_desc_to_emb[i], "b l c f -> (b l c) f").cpu().detach()
    return ICD9_desc_to_emb

# to aggregate teh embeddings into a matrix
def aggregate(icd_emb_dict, type="none"):
    aggregated_vectors = []
    for i in range(len(icd_emb_dict.keys())):
        if type == "max":
            aggregated_vectors.append(torch.max(icd_emb_dict[i], dim=0).values.unsqueeze(0))
        elif type == "mean":
            aggregated_vectors.append(torch.mean(icd_emb_dict[i], dim=0).unsqueeze(0))
        else:
            aggregated_vectors.append(icd_emb_dict[i])
    return torch.cat(aggregated_vectors, dim=0)
        # icd_emb_dict[i] = torch.mean(icd_emb_dict[i], dim=0)



if __name__ == "__main__":
    # Parse arguments from centralized CLI
    args = parse_args()
    
    d_mlp = 768
    n_classes = get_n_classes(args.dataset)
    
    print(f"d_mlp: {d_mlp}")
    print(f"gpu: {args.gpu_id}")
    print(f"dataset: {args.dataset}")
    print(f"n_classes: {n_classes}")
    print(f"use_finetuned_model: {args.use_ft_wts}")
    print(f"dictionary_trained: {args.pretrained_dict}")
    print(f"dictionary_type: {args.type}")

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    experiment_directory = os.path.join("experiments", "dict_att", args.dataset)
    dictionary, params = load_dictionary(
        args.dataset, 
        args.type, 
        args.alpha, 
        args.use_ft_wts, 
        args.dict_epochs
    )
    dictionary = dictionary.to(device)
    
    label_directory = os.path.join("experiments", "dict_att", args.dataset, "label_embeddings")
    ensure_directory_exists(label_directory)

    plm_path = "RoBERTa-base-PM-M3-Voc-hf"
    plm_icd = load_plm_icd(plm_path, args.dataset, n_classes, device, args.use_ft_wts)

    text_transform, label_transform = get_transforms(args.dataset)
    print("Processing CODES!")
    icd_dict = create_ICD_dictionary(n_classes, label_transform, text_transform, args.dataset)
    icd_sparse_emb = convert_to_dictionary_embeddings(icd_dict, plm_icd, dictionary, device, args.type)
    
    aggregated_icd_sparse_emb_mean = aggregate(icd_sparse_emb, type="mean")
    print("Aggregated ICD Sparse Emb Mean:", aggregated_icd_sparse_emb_mean.mean())
    print("Aggregated ICD Sparse Emb Mean Max:", aggregated_icd_sparse_emb_mean.max())
    print("Aggregated ICD Emb min:", aggregated_icd_sparse_emb_mean.min())
    
    aggregated_icd_sparse_emb_max = aggregate(icd_sparse_emb, type="max")
    print("Aggregated ICD Sparse Emb Max Mean:", aggregated_icd_sparse_emb_max.mean())
    print("Aggregated ICD Sparse Emb Max Max:", aggregated_icd_sparse_emb_max.max())
    print("Aggregated ICD Emb min:", aggregated_icd_sparse_emb_max.min())

    torch.save(
        aggregated_icd_sparse_emb_mean, 
        os.path.join(label_directory, f"alpha_{args.alpha}_{args.type}_ft_{args.use_ft_wts}_icd_emb_mean.pt")
    )
    torch.save(
        aggregated_icd_sparse_emb_max, 
        os.path.join(label_directory, f"alpha_{args.alpha}_{args.type}_ft_{args.use_ft_wts}_icd_emb_max.pt")
    )
    print("Save Success!")