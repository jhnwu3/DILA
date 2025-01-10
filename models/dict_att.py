import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from transformers import RobertaModel, AutoConfig
from scripts.data import get_original_datasets
from src.models.modules.attention import LabelAttention


def init_weights(m):
    if isinstance(m, nn.Linear):
        init.kaiming_uniform_(m.weight, nonlinearity='relu')


class TopKSparseAutoencoder(nn.Module):
    def __init__(self, input_dim, encoding_dim, k):
        super(TopKSparseAutoencoder, self).__init__()
        self.encoder = nn.Linear(input_dim, encoding_dim)
        self.decoder = nn.Linear(encoding_dim, input_dim)
        self.k = k
        self.d_mlp = input_dim
        self.d_hidden = encoding_dim

    def encode(self, x):
        encoded = self.encoder(x)
        # Apply top-k sparsity
        print("DEBUG ENCODED:", encoded.shape)
        values, indices = torch.topk(torch.abs(encoded), k=self.k, dim=1)
        mask = torch.zeros_like(encoded).scatter_(1, indices, 1.0)
        encoded_sparse = encoded * mask
        return encoded_sparse

    def decode(self, encoded_sparse):
        return self.decoder(encoded_sparse)

    def forward(self, x, denoising=False, std = None):
        # 0 mean denoising 
        noise = 0
        if denoising:
            noise = torch.normal(0, std, size=x.size()).to(x.device)

        f = self.encode(x + noise) 
        x_reconstruct = self.decode(f)
        recon_loss = (x_reconstruct - x).pow(2).sum(-1).mean(0)
        loss = {"loss": recon_loss}
        return f, x, loss

# need to make sure to enforce positive activations in sparse autoencoding
class SPINEAutoEncoder(nn.Module):
    def __init__(self, d_mlp, d_hidden, asl_coeff, psl_coeff, sparsity_target=0.005):
        super().__init__()

        self.encoder = nn.Linear(d_mlp, d_hidden)
        self.decoder = nn.Linear(d_hidden, d_mlp)
        self.apply(init_weights)  # Initialize weights with Kaiming uniform 

        self.d_mlp = d_mlp
        self.d_hidden = d_hidden
        self.asl_coeff = asl_coeff
        self.psl_coeff = psl_coeff
        self.sparsity_target = sparsity_target
    
    # acts: N x f 
    # average of the batch's activations for each activation
    # clamp the values to be positive
    # square them and sum them up. 
    # this guy makes the f values small 
    def average_sparsity_loss(self, acts):
        # clamp all values to be positive
        return (acts.mean(0) - self.sparsity_target).clamp(min=0).pow(2).sum()
    
    # this guy here enforces sparsity of f.
    def partial_sparsity_loss(self, acts):
        return (acts * (1- acts)).sum(1).mean()
    #
    def encode(self, x):
        return F.relu(self.encoder(x)).clamp(max=1) # cap-relu, just a relu function capped at 1.

    def decode(self, f):
        return self.decoder(f)

    # Spine Training
    def forward(self, x, denoising=False, std = None):
        
        
        # 0 mean denoising 
        noise = 0
        if denoising:
            noise = torch.normal(0, std, size=x.size()).to(x.device)
        # cap the activations at 1
        acts = self.encode(x + noise)
        x_reconstruct = self.decode(acts)

        l2_loss = (x_reconstruct.float() - x.float()).pow(2).sum(-1).mean(0)

        # l1_loss = self.l1_coeff * (acts.float().abs().sum())
        asl_loss = self.average_sparsity_loss(acts)
        psl_loss = self.partial_sparsity_loss(acts)
        l1_loss = self.asl_coeff * self.average_sparsity_loss(acts) + self.psl_coeff * self.partial_sparsity_loss(acts)
        loss = l2_loss + l1_loss 
        loss = {"loss" : loss,
                "l1_loss" : l1_loss,
                "asl_loss" : asl_loss,
                "psl-loss" : psl_loss,
                "recon_loss" : l2_loss
                }
        return acts, x_reconstruct, loss
    
    def get_dictionary_value(self, id):
        return self.decoder.weight.T[id]
    
    def get_dictionary_matrix(self):
        return self.decoder.weight.T



class DictionaryAutoEncoder(nn.Module):
    def __init__(self, d_mlp, d_hidden, l1_coeff, l2_coeff,  dtype=torch.float16):
        super(DictionaryAutoEncoder, self).__init__()

        # self.W_enc = nn.Parameter(torch.empty(d_mlp, d_hidden))
        # self.W_dec = nn.Parameter(torch.empty(d_hidden, d_mlp))
        # self.b_enc = nn.Parameter(torch.zeros(d_hidden))
        # self.b_dec = nn.Parameter(torch.zeros(d_mlp))

        self.encoder = nn.Linear(d_mlp, d_hidden)
        self.decoder = nn.Linear(d_hidden, d_mlp)
        self.dict_size = d_hidden
        self.apply(init_weights)  # Initialize weights with Kaiming uniform and convert to float16

        self.d_mlp = d_mlp
        self.dict_size = d_hidden
        self.d_hidden = d_hidden
        self.l1_coeff = l1_coeff
        self.l2_coeff = l2_coeff

    def encode(self, x):
        return F.relu(self.encoder(x))

    def decode(self, f):
        return self.decoder(f)

    def forward(self, x, denoising=False, std = None):
        noise = 0
        if denoising:
            noise = torch.normal(0, std, size=x.size()).to(x.device)

        acts = self.encode(x + noise)
        x_reconstruct = self.decode(acts)

        recon_loss = (x_reconstruct - x).pow(2).sum(-1).mean(0)
        l1_loss = self.l1_coeff * acts.abs().sum().mean(0)
        l2_loss = self.l2_coeff * acts.square().sum().mean(0) # average over the batch
        loss = recon_loss + l1_loss + l2_loss # reconstruction + elastic net loss regularizationt erms
        loss = {"loss" : loss,
                "l1_loss" : l1_loss,
                "l2_loss" : l2_loss,
                "recon_loss" : recon_loss}
        
        return acts, x_reconstruct, loss

    def get_dictionary_value(self, id):
        return self.decoder.weight.T[id]
    
    def get_dictionary_matrix(self):
        return self.decoder.weight.T
    
    

class DicAttnModule(nn.Module):
    def __init__(self, input_dim, dict_size, l1_coeff, l2_coeff):
        super(DicAttnModule, self).__init__()
        self.input_dim = input_dim
        self.dict_size = dict_size
        
        self.dictionary = DictionaryAutoEncoder(input_dim, dict_size, l1_coeff, l2_coeff)
        self.W_D = nn.Parameter(torch.randn(dict_size))
        self.W_phi = nn.Linear(dict_size, dict_size) # dictionary feature projection
        self.W_scale = nn.Parameter(torch.randn(dict_size, dict_size))
        
        self.reset_parameters()
        
    def reset_parameters(self):
        init.kaiming_uniform_(self.W_phi.weight, nonlinearity='relu')  # Apply Kaiming initialization to W_phi
        init.kaiming_uniform_(self.W_scale, nonlinearity='relu')  # Apply Kaiming initialization to W_scale
        
    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        
        # Normalize the input
        x_norm = F.normalize(x, dim=-1)
        # Solve the sparse coding problem
        phi, other_loss_terms = self.sparse_coding(x_norm, self.dictionary)
      
        # print("x:",x.shape)
        # print("phi:", phi.shape)
        # print("W_D:", self.W_D.shape)
        # print("dict:", self.dictionary.get_dictionary_matrix().shape)
        # Transform the dictionary and sparse representation
        V = self.dictionary.get_dictionary_matrix() * self.W_D.view(-1,1)
        phi_transformed = self.W_phi(phi)
        
        # Compute the attention weights
        attention_weights = F.softmax(torch.matmul(phi_transformed, self.W_scale), dim=-1)
        
        # Compute the attention output
        attention_output = torch.matmul(attention_weights, V)
        
        return attention_output, other_loss_terms
    
    def sparse_coding(self, x, dictionary):
        # Solve the sparse coding problem using iterative methods like ISTA or FISTA
        # Here, we use a simplified version for demonstration purposes
        b, s, d = x.size()
        phi, _, loss = dictionary(x.view(-1, d))
        
        # reshape back into batch size
        phi = phi.view(b,s,-1)
        return phi, loss


class SparsePLMICD(nn.Module):
    def __init__(self, num_classes: int, model_path: str, alpha : int, l1_coeff : float, l2_coeff : float, **kwargs):
        super().__init__()

        self.num_classes = num_classes
        self.model_path = model_path
        self.config = AutoConfig.from_pretrained(
            model_path, num_labels=num_classes, finetuning_task=None
        )
        self.roberta = RobertaModel(
            self.config, add_pooling_layer=False
        ).from_pretrained(model_path, config=self.config)

        self.dictionary_attention = DicAttnModule(input_dim = self.config.hidden_size, 
                                                    dict_size= self.config.hidden_size * alpha,
                                                    l1_coeff=l1_coeff,
                                                    l2_coeff=l2_coeff)

        self.attention = LabelAttention(
            input_size=self.config.hidden_size,
            projection_size=self.config.hidden_size,
            num_classes=num_classes
        )
        self.loss = torch.nn.functional.binary_cross_entropy_with_logits

    def get_loss(self, logits, targets):
        return self.loss(logits, targets)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
    ):
        r"""
        input_ids (torch.LongTensor of shape (batch_size, num_chunks, chunk_size))
        labels (:obj:`torch.LongTensor` of shape :obj:`(batch_size, num_labels)`, `optional`):
        """

        batch_size, num_chunks, chunk_size = input_ids.size()
        outputs = self.roberta(
            input_ids.view(-1, chunk_size),
            attention_mask=attention_mask.view(-1, chunk_size)
            if attention_mask is not None
            else None,
            return_dict=False,
        )

        hidden_output = outputs[0].view(batch_size, num_chunks * chunk_size, -1)
        hidden_output, loss = self.dictionary_attention(hidden_output)
        logits = self.attention(hidden_output)
        return logits, loss

    def get_hidden_output(
        self,
        input_ids=None,
        attention_mask=None,
    ):
        r"""
        input_ids (torch.LongTensor of shape (batch_size, num_chunks, chunk_size))
        labels (:obj:`torch.LongTensor` of shape :obj:`(batch_size, num_labels)`, `optional`):
        """

        batch_size, num_chunks, chunk_size = input_ids.size()
        outputs = self.roberta(
            input_ids.view(-1, chunk_size),
            attention_mask=attention_mask.view(-1, chunk_size)
            if attention_mask is not None
            else None,
            return_dict=False,
        )

        hidden_output = outputs[0].view(batch_size, num_chunks, chunk_size, -1)
        hidden_output = self.dictionary_attention(hidden_output)
        return hidden_output.detach()
    
    def get_reconstructed_logits(self, reconstructed_hidden_outputs):
        logits = self.attention(reconstructed_hidden_outputs).detach()
        return logits



if __name__ == "__main__":
    


    # initialize random torch tensor of size (b x s x d)
    b = 2
    s = 4
    d = 8 
    x = torch.randn(b, s, d)
    
    # initialize the dictionary attention module
    output_dim = d
    dict_size = d * 8 # what is the right size for the dictionary?
    dict_att = DicAttnModule(d, dict_size, l1_coeff=0.2, l2_coeff=0.2)
    attn_out, loss_terms = dict_att(x)
    print(attn_out.shape)
    print(loss_terms.shape)
    print("loss_terms:", loss_terms)    
    
    dataset = "mimiciv_icd9"
    n_classes = {"mimiciii_clean" : 3681, "mimiciv_icd9": 6150, "mimiciv_icd10" : 7942}
    n_classes = n_classes["mimiciv_icd9"]
    plm_path="RoBERTa-base-PM-M3-Voc-hf"
    alpha = 8
    l1_coeff = 0.2
    l2_coeff = 0.2
    train_loader, val_loader, test_loader = get_original_datasets(dataset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SparsePLMICD(n_classes, plm_path, alpha, l1_coeff, l2_coeff).to(device)
    for batch in train_loader:
        data, targets, attention_mask = batch.data, batch.targets, batch.attention_mask
        logits, sparse_loss = model(data.to(device), attention_mask.to(device))
        loss = model.get_loss(logits, targets.to(device))
        logits = torch.sigmoid(logits)
        print("logits:", logits.shape)
        print("loss:", loss)
        print("Sparse Loss:", sparse_loss)
        break
        