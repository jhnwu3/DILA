import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)
import optuna
import pprint
from optuna.integration import PyTorchLightningPruningCallback
from torch.optim import Adam
from torchmetrics import Accuracy, F1Score
from functools import partial
from lightning.pytorch.loggers import NeptuneLogger
import lightning.pytorch as pl
from cli import parse_args
from interpret.utils import ensure_directory_exists
from models.dict_att import DictionaryAutoEncoder, SPINEAutoEncoder, TopKSparseAutoencoder
from data import get_original_datasets, print_gpu_memory_usage, print_memory_usage, get_n_classes
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from models.dict_att_pretrained import load_plm_icd
from dictionary_learning.dictionary import Dictionary
from src.models.plm_icd import PLMICD
from train_dict import get_hyperparameters, save_hyperparameters, load_dictionary, get_dictionary_paths
from models.label_dict_att import DictionaryLabelAttention, LabelAttentionHydra, LabelDictionaryAttentionSimple, LabelDictionaryAttentionLabelByPhi, LabelDictionaryAttentionLabelByPhiPooled, DictionaryClassifierHead, LabelDictionaryAttention, DictionaryClassifierHeadNonlinear, LabelAttention
from src.utils.seed import set_seed
# Add the parent directory of "scripts" to the module search path



def objective(trial : optuna.trial.Trial, 
              n_classes, 
              train_loader, 
              val_loader, 
              gpu,
              experiment_directory,
              dataset,
              classifier_head_type,
              dictionary,
              dictionary_size,
              plm):


    # get logger
    hidden_size = 768 # this is hardcoded for now, but you should get this from the plm.
    projection_size = trial.suggest_int("projection_size", 768, dictionary_size) # project to a lower dimension?
    lr = trial.suggest_loguniform("lr", 1e-6, 1e-1) # learning rate
    recon_lambda = trial.suggest_loguniform("recon_lambda", 1e-6, 0.01) # reconstruction loss lambda
    logs_dir = os.path.join(experiment_directory, "logs", classifier_head_type)
    ensure_directory_exists(logs_dir)
    filename = f"{classifier_head_type}_dict_att_lr_{lr}_projection_size_{projection_size}"
    logger = TensorBoardLogger(save_dir=logs_dir,
                               name=filename)
    
    print(f"Trial Started Using Hyperparameters: projection_size: {projection_size}, lr: {lr}, recon_lambda: {recon_lambda}")
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(experiment_directory, "chkpts"),
        filename= filename + "_t" +str(trial.number),
        save_top_k=1,  # Save all checkpoints
        monitor='val_f1_macro',
        mode='max'
    )
    # Create an instance of the module with the desired classifier head type
    model = SparsePLMICDClassifierModule(plm= plm,
                                        classifier_head_type=classifier_head_type, 
                                        dictionary=dictionary, 
                                        dictionary_size = dictionary_size, 
                                        projection_size = projection_size,
                                        hidden_size= hidden_size, 
                                        num_classes = int(n_classes),
                                        dataset= dataset, 
                                        lr= lr,
                                        recon_lambda = recon_lambda)


    # Create a PyTorch Lightning Trainer, validate very 0.99
    trainer = pl.Trainer(logger=logger,
                         max_epochs=3, 
                         val_check_interval=0.99, 
                         devices=[gpu],
                         callbacks=[checkpoint_callback,
                             PyTorchLightningPruningCallback(trial, monitor="val_macro_f1")])

    # Train the model
    trainer.fit(model, train_loader, val_loader)
    
    # Retrieve the validation macro F1 score from the callback_metrics
    val_micro_f1 = trainer.callback_metrics["val_micro_f1"].item()
    return val_micro_f1


def micro_f1_score(y_pred, y_true, num_classes=3681, threshold=0.5):
    """
    Compute the macro F1 score for multi-label classification.
    
    Args:
        y_pred (torch.Tensor): Predicted probabilities or scores of shape (batch_size, num_classes).
        y_true (torch.Tensor): True labels of shape (batch_size, num_classes).
        num_classes (int): Number of classes.
        threshold (float): Threshold value for converting probabilities to binary predictions.
    
    Returns:
        float: Macro F1 score.
    """
    y_pred = (y_pred > threshold).float()
    
    true_positives = torch.sum(y_pred * y_true)
    predicted_positives = torch.sum(y_pred)
    actual_positives = torch.sum(y_true)
    precision = true_positives / (predicted_positives + 1e-7)
    recall = true_positives / (actual_positives + 1e-7)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-7)
    
    return f1_scores.item()


class SparsePLMICDClassifierModule(pl.LightningModule):
    def __init__(self, plm, 
                 classifier_head_type, 
                 dictionary, 
                 dictionary_size,
                 projection_size, 
                 hidden_size, 
                 num_classes, 
                 dataset, 
                 lr, 
                 recon_lambda,
                 freeze_plm=False,
                 freeze_dictionary=False,
                 use_scheduler= False,
                 path_to_icd_memory: str = None,
                 new_l1_coeff=None):
        super().__init__()
        self.plm = plm
        self.classifier_head_type = classifier_head_type
        self.dictionary = dictionary

        if new_l1_coeff:
            self.dictionary.l1_coeff = new_l1_coeff
            print("Changed L1_Coeff:", self.dictionary.l1_coeff)
        self.dataset = dataset
        self.lr = lr
        self.recon_lambda = recon_lambda
        self.warmup_steps = 2000
        self.use_scheduler = use_scheduler
        if freeze_dictionary:
            for param in self.dictionary.parameters():
                param.requires_grad_ = False

        if classifier_head_type == "dla": # dictionary label attention, there were other modules that I went through, but this is the one that panned out.
            self.classifier_head = DictionaryLabelAttention(self.dictionary, hidden_size, dictionary_size, projection_size, num_classes, path_to_icd_memory)
        else:
            raise ValueError("Invalid classifier head type")
        
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.micro_f1 = F1Score(num_labels=num_classes, average='micro', task="multilabel")
        self.macro_f1 = F1Score(num_labels=num_classes, average='macro', task="multilabel")
        if freeze_plm:
            for param in self.plm.parameters():
                param.requires_grad_ = False
        self.val_outputs = {"labels" : [], "predictions" : []}
        self.test_outputs = {"labels" : [], "predictions" : []}

    def forward(self, input_ids, attention_mask=None):
        batch_size, num_chunks, chunk_size = input_ids.size()
        outputs = self.plm(
            input_ids.view(-1, chunk_size),
            attention_mask=attention_mask.view(-1, chunk_size)
            if attention_mask is not None
            else None,
            return_dict=False,
        )
        
        hidden_output = outputs[0].view(batch_size, num_chunks * chunk_size, -1)
        # reshape back into batch size
        logits, aenc_loss_dict = self.classifier_head(hidden_output)
        # maybe add a false negative loss term later
        return logits, aenc_loss_dict
    
    def training_step(self, batch, batch_idx):
        input_ids, labels, attention_mask = batch.data, batch.targets, batch.attention_mask
        logits, aenc_loss_dict = self(input_ids, attention_mask)
        loss = self.loss_fn(logits, labels)
        if self.use_scheduler:
            self.lr_schedulers().step()
            current_lr = self.trainer.lr_scheduler_configs[0].scheduler.get_last_lr()[0]
            self.log("lr", current_lr, prog_bar=True, logger=True)
            
        self.log("classification_loss", loss.item(), prog_bar=True)
        loss += self.recon_lambda * aenc_loss_dict["loss"]
        self.log("train_loss", loss, prog_bar=True)
        self.log("my_micro_f1", micro_f1_score(torch.sigmoid(logits), labels), prog_bar=True)
        self.log("aenc_loss:", aenc_loss_dict["loss"].item(), prog_bar=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        input_ids, labels, attention_mask = batch.data, batch.targets, batch.attention_mask
        logits, aenc_loss_dict = self(input_ids, attention_mask)
        loss = self.loss_fn(logits, labels).item()
        
        self.log("val_loss", loss)
        self.log("val_aenc_loss", aenc_loss_dict["loss"].item())  
        self.val_outputs["labels"].append(labels)
        self.val_outputs["predictions"].append(torch.sigmoid(logits).cpu().detach())
        return loss
    
    def test_step(self, batch, batch_idx):
        input_ids, labels, attention_mask = batch.data, batch.targets, batch.attention_mask
        logits, _ = self(input_ids, attention_mask)
        self.test_outputs["labels"].append(labels)
        self.test_outputs["predictions"].append(torch.sigmoid(logits).cpu().detach())
        
    def on_validation_epoch_end(self):
        from pyhealth.metrics import multilabel_metrics_fn
        y_true = torch.cat(self.val_outputs["labels"], dim=0).cpu().numpy()
        y_prob = torch.cat(self.val_outputs["predictions"], dim=0).cpu().numpy()
        metrics = multilabel_metrics_fn(y_true, y_prob, metrics=["accuracy", "f1_macro", "f1_micro", "f1_weighted"], threshold=0.3)
        for key, val in metrics.items():
            self.log(f"val_{key}", val, prog_bar=True)
        self.val_outputs = {"labels" : [], "predictions" : []}

    def on_test_epoch_end(self):
        from pyhealth.metrics import multilabel_metrics_fn
        y_true = torch.cat(self.test_outputs["labels"], dim=0).cpu().numpy()
        y_prob = torch.cat(self.test_outputs["predictions"], dim=0).cpu().numpy()
        metrics = multilabel_metrics_fn(y_true, y_prob, metrics=["accuracy", "f1_macro", "f1_micro", "f1_weighted"], threshold=0.3)
        for key, val in metrics.items():
            self.log(f"test_{key}", val, prog_bar=True)
        self.test_outputs = {"labels" : [], "predictions" : []}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        def warmup_lambda(current_step):
            if current_step < self.warmup_steps:
                return float(current_step) / float(max(1, self.warmup_steps))
            return 1.0

        warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_lambda)
        schedulers = [
            {
                'scheduler': warmup_scheduler,
                'interval': 'step',
                'frequency': 1,
            }
            # {
            #     'scheduler': cosine_scheduler,
            #     'interval': 'step',
            #     'frequency': 1,
            # },
        ]

        return [optimizer], schedulers
    
    def get_hidden_output(
        self,
        input_ids=None,
        attention_mask=None,
    ):
        r"""
        input_ids (torch.LongTensor of shape (batch_size, num_chunks, chunk_size))
        """

        batch_size, num_chunks, chunk_size = input_ids.size()
        outputs = self.plm(
            input_ids.view(-1, chunk_size),
            attention_mask=attention_mask.view(-1, chunk_size)
            if attention_mask is not None
            else None,
            return_dict=False,
        )

        hidden_output = outputs[0].view(batch_size, num_chunks, chunk_size, -1)
        return hidden_output.detach()
    
    def get_reconstructed_logits(self, reconstructed_hidden_outputs):
        logits, _ = self.classifier_head(reconstructed_hidden_outputs)
        return logits
    
    def get_ablated_f_probs(self, reconstructed_hidden_outputs, f_ablate, icd_idx, use_precise=True):
        logits, _ = self.classifier_head.forward_ablated(reconstructed_hidden_outputs, f_ablate, icd_idx, use_precise)
        return logits
    
    def get_modified_forward(self, reconstructed_hidden_outputs, addition_mask = None, multiply_mask = None):
        logits, _ = self.classifier_head.forward_modified(reconstructed_hidden_outputs, addition_mask, multiply_mask)
        return logits


if __name__ == "__main__":
    # get command line arguments
    args = parse_args()
    gpu = args.gpu_id
    dataset = args.dataset
    n_classes = get_n_classes(dataset)
    print("n_classes:", n_classes, "type:", type(n_classes))
    classifier_head_type = args.classifier
    print("TRAINING WITH:", classifier_head_type)
    use_finetuned_model = args.use_ft_wts
    dictionary_trained = args.pretrained_dict
    finetune_batchsize = args.ft_batchsize
    hyperparameter_tune = args.optuna
    dictionary_type = args.type
    num_epochs = args.epochs
    dict_epochs = args.dict_epochs
    freeze_plm = args.freeze_plm_icd
    freeze_dict = args.freeze_dict
    use_lr_scheduler = args.scheduler
    alpha = args.alpha# manually set alpha
    run_id = args.run_id
    seed = args.seed()
    
    set_seed(seed)

    variables = {
        "run_id": run_id,
        "alpha": alpha,
        "gpu": gpu,
        "dataset": dataset, 
        "n_classes": n_classes,
        "n_classes_type": type(n_classes),
        "classifier_head_type": classifier_head_type,
        "use_finetuned_model": use_finetuned_model,
        "dictionary_trained": dictionary_trained,
        "finetune_batchsize": finetune_batchsize,
        "hyperparameter_tune": hyperparameter_tune,
        "dictionary_type": dictionary_type,
        "num_epochs": num_epochs,
        "freeze_plm": freeze_plm,
        "freeze_dictionary": freeze_dict,
        "use_scheduler": use_lr_scheduler,
        "seed": seed
    }
    pprint.pprint(variables)

    plm_path="RoBERTa-base-PM-M3-Voc-hf"
    experiment_directory = os.path.join("experiments", "dict_att", dataset)
    classifier_directory = os.path.join(experiment_directory, classifier_head_type)
    ensure_directory_exists(experiment_directory)
    ensure_directory_exists(os.path.join(experiment_directory, "chkpts"))
    if gpu < 0:
        print("Using CPU!")
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    plm_icd = load_plm_icd(plm_path, dataset,  n_classes, device, use_finetuned_model)
    plm = plm_icd.roberta

    dictionary_hyperparameters = None 
    d_mlp = 768
    if dictionary_trained: # load dictionary 
        dictionary, dictionary_hyperparameters = load_dictionary(dataset, dictionary_type, alpha, use_finetuned_model, dict_epochs)
    else: # use a vanilla untrained
        print("Using Random Dictionary!")
        dictionary_hyperparameters = {"alpha" : alpha}
        dictionary_size = dictionary_hyperparameters["alpha"] * d_mlp
        if dictionary_type == "SPINE":
            dictionary_hyperparameters["asl"] = 1
            dictionary_hyperparameters["psl"] = 1
            dictionary = SPINEAutoEncoder(d_mlp=d_mlp, d_hidden=dictionary_size, asl_coeff=dictionary_hyperparameters["asl"], psl_coeff=dictionary_hyperparameters["psl"])
        elif dictionary_type == "TOPK":
            dictionary_hyperparameters["k"] = 10
            dictionary = TopKSparseAutoencoder(d_mlp, dictionary_size, dictionary_hyperparameters["k"])
        else:
            dictionary_hyperparameters["l1_coeff"] = 1e-3
            dictionary_hyperparameters["l2_coeff"] = 0
            dictionary = DictionaryAutoEncoder(d_mlp=d_mlp, d_hidden=dictionary_size, l1_coeff=dictionary_hyperparameters["l1_coeff"], l2_coeff=dictionary_hyperparameters["l2_coeff"])

    train_loader, val_loader, test_loader = get_original_datasets(dataset, batch_size=finetune_batchsize)
    dictionary_size = dictionary_hyperparameters["alpha"] * d_mlp
    print("Dictionary Size:", dictionary_size)

    best_hyperparameters = {}
    if hyperparameter_tune:
        pruner = optuna.pruners.MedianPruner() 
        study = optuna.create_study(direction="maximize", pruner=pruner)
        objective = partial(objective, 
                        n_classes = n_classes, 
                        train_loader = train_loader, 
                        val_loader = val_loader, 
                        gpu = gpu,
                        experiment_directory = experiment_directory,
                        dataset = dataset,
                        classifier_head_type = classifier_head_type,
                        dictionary = dictionary,
                        dictionary_size = dictionary_size,
                        plm = plm)

        # 20 quick trains
        study.optimize(objective, 20) # 10 different hyperparameters to try out

        # get the best hyperparameters and train again.
        print("Best trial:")
        trial = study.best_trial
        best_hyperparameters = study.best_trial.params
        print("Best hyperparameters:", best_hyperparameters)
        print("Saving trials hyperparameter to dataframe.")
        df = study.trials_dataframe()
        trials_dataframe = os.path.join(experiment_directory, "chkpts", f"{classifier_head_type}_trials.csv")
        df.to_csv(trials_dataframe, index=False)
    else: # TUNE here for fast runs
        if classifier_head_type == "lda":
            best_hyperparameters = {
                "projection_size": 768,
                "lr": args.lr,
                "recon_lambda": 1e-6,
                "epochs": num_epochs
            }
        elif classifier_head_type == "dictionary_classifier":
            best_hyperparameters = {
                "projection_size": 768,
                "lr": args.lr,
                "recon_lambda": 1e-6,
                "epochs": num_epochs
            }
        elif classifier_head_type == "simple":
            best_hyperparameters = {
                'projection_size': 768, 'lr': 3.60212553275904e-05, 'recon_lambda': 2.692159868424216e-06, 'epochs': num_epochs
            }
        elif classifier_head_type == "la":
            best_hyperparameters = {
                "projection_size": 768,
                "lr": args.lr,
                "recon_lambda": 1e-6,
                "epochs": num_epochs
            }
        else:
            best_hyperparameters = {
                "projection_size": 768,
                "lr": args.lr,
                "recon_lambda": 1e-8,
                "epochs": num_epochs,
                "new_l1_coeff" : args.l1()
            }

    for key, val in dictionary_hyperparameters.items():
        best_hyperparameters[f"dict:{key}"] = val

    projection_size = best_hyperparameters["projection_size"] # 
    lr = best_hyperparameters["lr"]
    print("Using learning rate:", lr)
    recon_lambda = best_hyperparameters["recon_lambda"]
    if classifier_head_type == "L1":
        new_l1_coeff = best_hyperparameters["new_l1_coeff"]
    else:
        new_l1_coeff = None
    # save hyperparameters
    print("Saving hyperparameters:", best_hyperparameters)
    final_model_hyperparameters_path = os.path.join(experiment_directory, "chkpts", f"final_{classifier_head_type}_hyperparameters_E{num_epochs}.json")
    save_hyperparameters(hyperparameters= best_hyperparameters, path=final_model_hyperparameters_path)


    if freeze_plm:
        print("Freezing PLM Weights!")

    label_directory = os.path.join("experiments", "dict_att", dataset, "label_embeddings")
    label_emb_path = os.path.join(label_directory, f"alpha_{alpha}_{dictionary_type}_ft_{use_finetuned_model}_icd_emb_mean.pt")

    # Create a PyTorch Lightning Trainer, validate very 0.99
    model = SparsePLMICDClassifierModule(plm= plm,
                                            classifier_head_type=classifier_head_type, 
                                            dictionary=dictionary, 
                                            dictionary_size = dictionary_size, 
                                            projection_size= projection_size, 
                                            hidden_size=768,
                                            num_classes = n_classes,
                                            dataset= dataset, 
                                            lr= lr,
                                            recon_lambda=recon_lambda,
                                            freeze_plm = freeze_plm,
                                            freeze_dictionary = freeze_dict,
                                            use_scheduler= use_lr_scheduler,
                                            path_to_icd_memory= label_emb_path,
                                            new_l1_coeff = new_l1_coeff)



    logs_dir = os.path.join(experiment_directory, "logs", classifier_head_type)
    ensure_directory_exists(logs_dir)   

    tags = ["training"]
    for key, value in variables.items():
        print(key, ":", value)
        if type(value) is bool: 
            if value:
                tags.append(key)
        elif type(value) is int:
            tags.append(f"{key}_{value}")
        elif type(value) is str:
            tags.append(value)


    neptune_logger = NeptuneLogger(
        api_key="",  # replace with your own
        project="johnwu3/DebugCodeDL",  # format "workspace-name/project-name"
        tags=tags
    )
    neptune_logger.log_hyperparams(best_hyperparameters)

    filename = f"{classifier_head_type}_dict_att_lr_{lr}_hidden_size_{projection_size}_rl{recon_lambda}_E{num_epochs}_ft{use_finetuned_model}_freeze{freeze_plm}"
        # logger = TensorBoardLogger(save_dir=logs_dir,
    #                             name=filename)
    chkpt_dir = os.path.join(experiment_directory, "chkpts", classifier_head_type)
    ensure_directory_exists(chkpt_dir)

    checkpoint_callback = ModelCheckpoint(
            dirpath=chkpt_dir,
            filename=filename,
            save_top_k=1,  # Save all checkpoints
            monitor='val_f1_micro',
            mode='max'
        )

    trainer = pl.Trainer(logger=neptune_logger,
                        max_epochs=num_epochs, 
                        val_check_interval=0.99, 
                        devices=[gpu],
                        callbacks=[checkpoint_callback])
    
    if args.ddp:
        trainer = pl.Trainer(logger=neptune_logger,
                            strategy='ddp',
                            max_epochs=num_epochs, 
                            val_check_interval=0.99, 
                            accelerator='gpu',
                            devices=1,
                            callbacks=[checkpoint_callback])

    # train the initial model
    model_name = f"{classifier_head_type}_dict_{dictionary_type}_att_lr_{lr}_hidden_size_{projection_size}_rl{recon_lambda}_E{num_epochs}_ft{use_finetuned_model}_freeze_{freeze_plm}_R{run_id}.ckpt"
    trainer.fit(model, train_loader, val_loader)
    trainer.save_checkpoint(os.path.join(chkpt_dir, model_name))

    # Test the final model
    trainer.test(model, test_loader)


    # save best lightning module

    


    # checkpoint_callback = ModelCheckpoint(
    #             dirpath=f'experiments/{dataset}/chkpts',
    #             filename='{epoch}-{val_loss:.2f}-{val_micro_f1:.2f}-{val_macro_f1:.2f}-' + classifier_head_type,
    #             save_top_k=3,
    #             monitor='val_macro_f1',
    #             mode='min',
    #             period=1,
    #             save_last=True,
    #         )
