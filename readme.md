
# DILA: Dictionary Label Attention for Mechanistic Interpretability in High-dimensional Multi-label Medical Coding Prediction

[Paper](https://arxiv.org/abs/2409.10504)

## Prerequisites

All requirements to run this project, including the dataset, can be found [here](https://github.com/JoakimEdin/medical-coding-reproducibility) in Joakim's reproducibility study. Please follow their step by step guide entirely to get all requirements, PLM-ICD, and also the MIMIC-III clean dataset. This was a project jerry-rigged on top of that repository.


Please note: **Using LLMs requires a much more recent version of HuggingFace transformers, meaning you'll need to have 2 environments. 1 for training DILA, and the other for running a large language model for auto-interpretability. I was previously working on a MIMIC-III medical coding dataloader [here](https://github.com/jhnwu3/MIMIC_ICD_Coding) , but this code doesn't support this in its training pipeline. **

Personal note: Honestly, it's definitely a pain to reproduce this work, but if you already have an ICD coding pipeline setup, simply look towards the training files, and if you can, simply supplant the loaded dataset we're using with your own. There's challenges in reproducing the original reproducibility work, mostly because we use PyTorch lightning and there's things underneath the hood that are different than the existing reproducibility study for PLM-ICD (meaning our training setup might be suboptimal).

## Training DILA

To train DILA, please follow the following steps:

1. python3 train_dict.py
   1. This trains the sparse autoencoder on their exissting fine-tuned RoBERTa model in the ICD coding task
2. python3 generate_label_emb.py
   1. This generates the label embeddings used in DILA in the globally interpretable projection matrix.
3. python3 train_dila.py
   1. This trains the dila module


## Running  Auto-interpretability

1. python3 generate_dictionary_contexts.py
   1. This samples the dictionary contexts with the trained sparse autoencoder of choice.
2. python3 generate_feature_summaries.py
   1. This runs the LLM pipeline with autointerpret, summarizing each dictionary feature's contexts.


## Human Evaluation

We have our scripts used to generate the human evaluation experiments in:

    generate_human_eval.py, generate_global_eval.py

We also offer some jupyter notebooks human_eval_metrics.ipynb and metrics.ipynb that showcase the metrics that were computed. A list of feature summaries has also been put into the features/ folder to show


## Apology for not making the pipeline fully reproducible,

I'm leaving the code here for now, for those who just want to use or see the PyTorch module and training in their own pipeline. But, if people are interested, please email me at johnwu3@illinois.edu and I will get around to streamlining the training process such that it can be reproduced end-to-end as long as someone has access to MIMIC.
