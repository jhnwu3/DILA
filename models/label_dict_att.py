import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from transformers import RobertaModel, AutoConfig
from scripts.data import get_original_datasets
from models.dict_att_pretrained import DictionaryAutoEncoder
from src.models.modules.attention import LabelAttention
from einops import rearrange


class LabelAttention(nn.Module):
    def __init__(self, input_size: int, projection_size: int, num_classes: int):
        super().__init__()
        self.first_linear = nn.Linear(input_size, projection_size, bias=False)
        self.second_linear = nn.Linear(projection_size, num_classes, bias=False)
        self.third_linear = nn.Linear(input_size, num_classes)
        self.attn = None
        self._init_weights(mean=0.0, std=0.03)

    def compute_attention_weights(self, x):
        weights = torch.tanh(self.first_linear(x))
        att_weights = self.second_linear(weights)
        att_weights = torch.nn.functional.softmax(att_weights, dim=1)
        self.attn = att_weights
        return att_weights
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """LAAT attention mechanism

        Args:
            x (torch.Tensor): [batch_size, seq_len, input_size]

        Returns:
            torch.Tensor: [batch_size, num_classes]
        """
        weights = torch.tanh(self.first_linear(x))
        att_weights = self.second_linear(weights)
        att_weights = torch.nn.functional.softmax(att_weights, dim=1).transpose(1, 2)
        weighted_output = att_weights @ x
        self.attn = att_weights
        return (
            self.third_linear.weight.mul(weighted_output)
            .sum(dim=2)
            .add(self.third_linear.bias)
        ), {'loss': torch.tensor(0).to(x.device)}

    def _init_weights(self, mean: float = 0.0, std: float = 0.03) -> None:
        """
        Initialise the weights

        Args:
            mean (float, optional): Mean of the normal distribution. Defaults to 0.0.
            std (float, optional): Standard deviation of the normal distribution. Defaults to 0.03.
        """

        torch.nn.init.normal_(self.first_linear.weight, mean, std)
        torch.nn.init.normal_(self.second_linear.weight, mean, std)
        torch.nn.init.normal_(self.third_linear.weight, mean, std)

# One dictionary attention head
class DictionaryLabelAttention(nn.Module):
    #  ICD memory should be 1 x c x f in size, save in a torch tensor
    def __init__(self,dictionary : DictionaryAutoEncoder, input_size : int, dictionary_size, projection_size: int, num_classes: int, path_to_icd_memory : str, debug=False):
        super().__init__()

        self.dictionary = dictionary 
        self.dictionary_size = dictionary_size
        self.projection_size = projection_size 
        self.path_to_icd_memory = path_to_icd_memory
        self.icd_memory = nn.Parameter(torch.zeros(1, num_classes, dictionary_size))
        self.attn = None
        if not debug:
            icd_memory = torch.load(path_to_icd_memory)
            icd_memory = icd_memory.unsqueeze(0)
            self.icd_memory = nn.Parameter(icd_memory)
        else:
            self.icd_memory = nn.Parameter(torch.zeros(1, num_classes, dictionary_size))
        self.third_linear = nn.Linear(input_size, num_classes)

    def compute_dictionary_attention(self, x):
        b,s,d = x.size()
        f, x_recon, aenc_loss_dict = self.dictionary(rearrange(x, 'b s d -> (b s) d'))
        f = f.view(b,s,-1) # should be b x s x f
        attention = f @ self.icd_memory.transpose(1,2).to(f.device) # b x s x f * 1 x f x c -> b x s x c 
        attention = torch.nn.functional.softmax(attention, dim=1)
        return attention, aenc_loss_dict

    def compute_modified_dictionary_attention(self, x, addition_mask=None, multiply_mask= None):
        b,s,d = x.size()
        f, x_recon, aenc_loss_dict = self.dictionary(rearrange(x, 'b s d -> (b s) d'))
        f = f.view(b,s,-1) # should be b x s x f
        modified_icd_memory = self.icd_memory
        if multiply_mask is not None:
            modified_icd_memory = self.icd_memory * multiply_mask
        if addition_mask is not None:
            modified_icd_memory = self.icd_memory + addition_mask
        attention = f @ modified_icd_memory.transpose(1,2).to(f.device) # b x s x f * 1 x f x c -> b x s x c 
        attention = torch.nn.functional.softmax(attention, dim=1)
        return attention, aenc_loss_dict

    def compute_dictionary_attention_ablated(self, x, f_ablate, icd_idx, use_precise=True):
        b,s,d = x.size()
        f, x_recon, aenc_loss_dict = self.dictionary(rearrange(x, 'b s d -> (b s) d'))
        f = f.view(b,s,-1)
       
        # iteratively go through each batch with a different icd_matrix effectively
        icd_matrices = []
        if use_precise:
            # Create a mask tensor for zeroing out the intersecting weights
            mask = torch.ones_like(self.icd_memory.transpose(1, 2))
            mask[:, f_ablate, icd_idx] = 0
            
            # Apply the mask to the icd_memory tensor
            icd_matrices = self.icd_memory.transpose(1, 2).to(f.device) * mask
        else:
            # Create a mask tensor for zeroing out the class memory vector
            mask = torch.ones_like(self.icd_memory.transpose(1, 2))
            mask[:, :, icd_idx] = 0
            
            # Apply the mask to the icd_memory tensor
            icd_matrices = self.icd_memory.transpose(1, 2).to(f.device) * mask

        attention = f @ icd_matrices
        attention = torch.nn.functional.softmax(attention, dim=1)
        return attention, aenc_loss_dict

    # f_ablate are the indices of dictionary features we want to remove for the specific ICD code
    # NOTE THIS ONLY WORKS WITH BATCH SIZE 1 RIGHT NOW, BECAUSE I WAS LAZY! AND I DIDNT NEED IT RUN SUPER FAST!
    def forward_ablated(self, x, f_ablate, icd_idx, use_precise=True):
        # get attention weights with label attention
        dictionary_attn_weights, aenc_loss_dict = self.compute_dictionary_attention_ablated(x, f_ablate, icd_idx, use_precise)
        # combine the two attentions
        combined_attn = dictionary_attn_weights
        combined_attn = combined_attn.transpose(1,2)
        x = combined_attn @ x 
        return (
            self.third_linear.weight.mul(x)
            .sum(dim=2)
            .add(self.third_linear.bias)
        ), aenc_loss_dict


    def forward_modified(self, x, addition_mask=None, multiply_mask= None):
        # get attention weights with label attention
        dictionary_attn_weights, aenc_loss_dict = self.compute_modified_dictionary_attention(x, addition_mask, multiply_mask)
        # combine the two attentions
        combined_attn = dictionary_attn_weights
        combined_attn = combined_attn.transpose(1,2)
        self.attn = combined_attn
        x = combined_attn @ x 
        return (
            self.third_linear.weight.mul(x)
            .sum(dim=2)
            .add(self.third_linear.bias)
        ), aenc_loss_dict


    def forward(self, x):
        # get attention weights with label attention
        dictionary_attn_weights, aenc_loss_dict = self.compute_dictionary_attention(x)
        # combine the two attentions
        combined_attn = dictionary_attn_weights
        combined_attn = combined_attn.transpose(1,2)
        self.attn = combined_attn
        x = combined_attn @ x 
        return (
            self.third_linear.weight.mul(x)
            .sum(dim=2)
            .add(self.third_linear.bias)
        ), aenc_loss_dict
        # get attention weights with dictionary attention


# Two heads, a dictionary attention head and a label attention head
class LabelAttentionHydra(nn.Module):
    #  ICD memory should be 1 x c x f in size, save in a torch tensor
    def __init__(self,dictionary : DictionaryAutoEncoder, input_size : int, dictionary_size, projection_size: int, num_classes: int, path_to_icd_memory : str, debug=False):
        super().__init__()
        self.label_attention = LabelAttention(input_size, projection_size, num_classes)
        self.dictionary = dictionary 
        self.dictionary_size = dictionary_size
        self.projection_size = projection_size 
        self.path_to_icd_memory = path_to_icd_memory
        if not debug:
            icd_memory = torch.load(path_to_icd_memory)
            icd_memory = icd_memory.unsqueeze(0)
            self.icd_memory = nn.Parameter(icd_memory)
        else:
            self.icd_memory = nn.Parameter(torch.zeros(1, num_classes, dictionary_size))
        self.third_linear = nn.Linear(input_size, num_classes)

    def compute_dictionary_attention(self, x):
        b,s,d = x.size()
        f, x_recon, aenc_loss_dict = self.dictionary(rearrange(x, 'b s d -> (b s) d'))
        f = f.view(b,s,-1) # should be b x s x f
        attention = f @ self.icd_memory.transpose(1,2).to(f.device) # b x s x f * 1 x f x c -> b x s x c 
        attention = torch.nn.functional.softmax(attention, dim=1)
        return attention, aenc_loss_dict

    def forward(self, x):
        # get attention weights with label attention
        
        label_attn_weights = self.label_attention.compute_attention_weights(x)
        dictionary_attn_weights, aenc_loss_dict = self.compute_dictionary_attention(x)
        # combine the two attentions
        combined_attn = label_attn_weights + dictionary_attn_weights
        combined_attn = combined_attn.transpose(1,2)
        x = combined_attn @ x 
        print("x:", x.shape)
        print("third linear_out:", self.third_linear.weight.shape)
        print("third linear weight out:", self.third_linear.weight.mul(x).shape)
        return (
            self.third_linear.weight.mul(x)
            .sum(dim=2)
            .add(self.third_linear.bias)
        ), aenc_loss_dict
        # get attention weights with dictionary attention



# Simplest form of dictionary incorporation, just use the dictionary features as the input to the attention mechanism
class LabelDictionaryAttentionSimple(nn.Module):
    def __init__(self, dictionary : DictionaryAutoEncoder, dictionary_size: int, projection_size: int, hidden_size : int,  num_classes: int):
        super().__init__()
        self.dictionary = dictionary
        self.first_linear = nn.Linear(dictionary_size, projection_size, bias=False)
        self.second_linear = nn.Linear(projection_size, num_classes, bias=False)
        self.third_linear = nn.Linear(hidden_size, num_classes) # hardcoded hidden size
        self.attn = None
        self._init_weights(mean=0.0, std=0.03)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """LAAT attention mechanism

        Args:
            x (torch.Tensor): [batch_size, seq_len, input_size]

        Returns:
            torch.Tensor: [batch_size, num_classes]
        """

        b,s,d = x.size()
        f, x_recon, aenc_loss_dict = self.dictionary(rearrange(x, 'b s d -> (b s) d'))
        f = f.view(b,s,-1) 
        # s x f -> s x h 
        weights = torch.tanh(self.first_linear(f))
        # s x h -> s x c 
        att_weights = self.second_linear(weights)
        att_weights = torch.nn.functional.softmax(att_weights, dim=1).transpose(1, 2)
        # c x s * s x d -> c x d
        weighted_output = att_weights @ x
        self.attn = att_weights
        # c x d -> c
        return (
            self.third_linear.weight.mul(weighted_output)
            .sum(dim=2)
            .add(self.third_linear.bias)
        ), aenc_loss_dict

    def _init_weights(self, mean: float = 0.0, std: float = 0.03) -> None:
        """
        Initialise the weights

        Args:
            mean (float, optional): Mean of the normal distribution. Defaults to 0.0.
            std (float, optional): Standard deviation of the normal distribution. Defaults to 0.03.
        """

        torch.nn.init.normal_(self.first_linear.weight, mean, std)
        torch.nn.init.normal_(self.second_linear.weight, mean, std)
        torch.nn.init.normal_(self.third_linear.weight, mean, std)

 

# X -> sample of thousands of tokens
# [A,B,C,D]
# [X, A] -> 0/1
#  [X, B] -> 0/1
# [X, A,B,C,D] -> [0/1, 0/1, 0/1, 0/1 ..... ,] ~ 15 codes out of 6,000
# X in R^(s x d), s is sequence length
# s x d -> f clusters -> f x c (c - # multilabel classes (codes))  
# My Label Dictionary Attention Attempt
class LabelDictionaryAttention(nn.Module):
    def __init__(self, dictionary : DictionaryAutoEncoder, dictionary_size: int, hidden_size : int,  num_classes: int):
        super().__init__()
        self.dictionary = dictionary
        self.dict_projection = nn.Linear(dictionary_size, num_classes, bias=True)
        self.third_linear = nn.Linear(hidden_size, num_classes) # hardcoded hidden size
        self.attn = None
        self._init_weights(mean=0.0, std=0.03)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """LAAT attention mechanism

        Args:
            x (torch.Tensor): [batch_size, seq_len, input_size]

        Returns:
            torch.Tensor: [batch_size, num_classes]
        """

        b,s,d = x.size()
        f, x_recon, aenc_loss_dict = self.dictionary(rearrange(x, 'b s d -> (b s) d'))
        f = f.view(b,s,-1) 
        # s x f -> s x c
        # weight matrix now interpretable about dictionary features -> Relu makes wts more interpretable
        att_weights = torch.relu(self.dict_projection(f)) # simple projection from dictionary features to codes. Weight matrix ideally would be interpretable about dictionary features.
        # s x h -> s x c 
        att_weights = torch.nn.functional.softmax(att_weights, dim=1).transpose(1, 2)
        # c x s * s x d -> c x d
        weighted_output = att_weights @ x
        self.attn = att_weights
        # c x d -> c
        return (
            self.third_linear.weight.mul(weighted_output)
            .sum(dim=2)
            .add(self.third_linear.bias)
        ), aenc_loss_dict

    def _init_weights(self, mean: float = 0.0, std: float = 0.03) -> None:
        """
        Initialise the weights

        Args:
            mean (float, optional): Mean of the normal distribution. Defaults to 0.0.
            std (float, optional): Standard deviation of the normal distribution. Defaults to 0.03.
        """

        torch.nn.init.normal_(self.dict_projection.weight, mean, std)
        torch.nn.init.normal_(self.third_linear.weight, mean, std)



# Downside of this idea is that it is computationally very expensive with the 6144 x 6144 matrix multiplication
class LabelDictionaryAttentionLabelByPhi(nn.Module):
    def __init__(self, dictionary : DictionaryAutoEncoder, dictionary_size: int, hidden_size: int, num_classes: int):
        super().__init__()
        self.dictionary = dictionary
        self.W_q = nn.Linear(dictionary_size, dictionary_size, bias=False)
        self.W_k = nn.Linear(dictionary_size, dictionary_size, bias=False)
        self.class_projection = nn.Linear(dictionary_size, num_classes)
        
        self.third_linear = nn.Linear(hidden_size, num_classes) # hidden size to 768
        self.attn = None
        self._init_weights(mean=0.0, std=0.03)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """LAAT attention mechanism

        Args:
            x (torch.Tensor): [batch_size, seq_len, input_size]

        Returns:
            torch.Tensor: [batch_size, num_classes]
        """
        b,s,d = x.size()
        f, x_recon, aenc_loss_dict = self.dictionary(rearrange(x, 'b s d -> (b s) d'))
        f = f.view(b,s,-1) 
        Q = self.W_q(f) # s x k 
        K = self.W_k(f) # s x k

        
        QK = torch.matmul(Q.transpose(1, 2), K) # k x k 
        att_weights = torch.softmax(self.class_projection(QK), dim=1).transpose(1,2) # k x k -> k x c -> c x k 
        weighted_output = att_weights @ self.dictionary.get_dictionary_matrix() # c x k * k x d -> c x d
        self.attn = att_weights
        return (
            self.third_linear.weight.mul(weighted_output)
            .sum(dim=2)
            .add(self.third_linear.bias)
        ), aenc_loss_dict

    def _init_weights(self, mean: float = 0.0, std: float = 0.03) -> None:
        """
        Initialise the weights

        Args:
            mean (float, optional): Mean of the normal distribution. Defaults to 0.0.
            std (float, optional): Standard deviation of the normal distribution. Defaults to 0.03.
        """

        torch.nn.init.normal_(self.W_q.weight, mean, std)
        torch.nn.init.normal_(self.W_k.weight, mean, std)
        torch.nn.init.normal_(self.third_linear.weight, mean, std)



# Downside of this idea is that it is computationally very expensive with the 6144 x 6144 matrix multiplication
class LabelDictionaryAttentionLabelByPhiPooled(nn.Module):
    def __init__(self, dictionary : DictionaryAutoEncoder, dictionary_size: int, hidden_size: int, num_classes: int):
        super().__init__()
        self.dictionary = dictionary
        self.W_q = nn.Linear(dictionary_size, dictionary_size, bias=False)
        self.W_k = nn.Linear(dictionary_size, dictionary_size, bias=False)
        self.class_projection = nn.Linear(dictionary_size, num_classes)
        
        self.third_linear = nn.Linear(hidden_size, num_classes)
        self.attn = None
        self._init_weights(mean=0.0, std=0.03)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """LAAT attention mechanism

        Args:
            x (torch.Tensor): [batch_size, seq_len, input_size]

        Returns:
            torch.Tensor: [batch_size, num_classes]
        """

        b, s, d = x.size()
        f, x_recon, aenc_loss_dict = self.dictionary(rearrange(x, 'b s d -> (b s) d'))
        # reshape back into batch size
        f = f.view(b,s,-1) #
        f = torch.max(f, dim=1).values
        Q = self.W_q(f).unsqueeze(1) # 1 x k 
        K = self.W_k(f).unsqueeze(1) # 1 x k

        QK = torch.matmul(Q.transpose(1, 2), K) # k x k 
        att_weights = torch.softmax(self.class_projection(QK), dim=1).transpose(1,2) # k x k -> k x c -> c x k 
        weighted_output = att_weights @ self.dictionary.get_dictionary_matrix() # c x k * k x d -> c x d
        self.attn = att_weights
        return (
            self.third_linear.weight.mul(weighted_output)
            .sum(dim=2)
            .add(self.third_linear.bias)
        ), aenc_loss_dict

    def _init_weights(self, mean: float = 0.0, std: float = 0.03) -> None:
        """
        Initialise the weights

        Args:
            mean (float, optional): Mean of the normal distribution. Defaults to 0.0.
            std (float, optional): Standard deviation of the normal distribution. Defaults to 0.03.
        """

        torch.nn.init.normal_(self.W_q.weight, mean, std)
        torch.nn.init.normal_(self.W_k.weight, mean, std)
        torch.nn.init.normal_(self.third_linear.weight, mean, std)



# Downside of this idea is that it underfits
class DictionaryClassifierHead(nn.Module):
    def __init__(self, dictionary : DictionaryAutoEncoder, dictionary_size: int, num_classes: int):
        super().__init__()
        self.dictionary = dictionary
        
        self.third_linear = nn.Linear(dictionary_size, num_classes)
        self.attn = None
        self._init_weights(mean=0.0, std=0.03)

    def get_classifier_weights(self):
        return self.third_linear.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """LAAT attention mechanism

        Args:
            x (torch.Tensor): [batch_size, seq_len, input_size]

        Returns:
            torch.Tensor: [batch_size, num_classes]
        """
        b,s,d = x.size()
        f, x_recon, aenc_loss_dict = self.dictionary(rearrange(x, 'b s d -> (b s) d'))
        f = f.view(b,s,-1)
        f = torch.max(f, dim=1).values # B x 1 x d
        return self.third_linear(f), aenc_loss_dict

    def _init_weights(self, mean: float = 0.0, std: float = 0.03) -> None:
        """
        Initialise the weights

        Args:
            mean (float, optional): Mean of the normal distribution. Defaults to 0.0.
            std (float, optional): Standard deviation of the normal distribution. Defaults to 0.03.
        """

        torch.nn.init.normal_(self.third_linear.weight, mean, std)



# Do some nonlinear projection
class DictionaryClassifierHeadNonlinear(nn.Module):
    def __init__(self, dictionary : DictionaryAutoEncoder, dictionary_size: int, num_classes: int):
        super().__init__()
        self.dictionary = dictionary
        
        self.second_linear = nn.Linear(dictionary_size, dictionary_size)
        self.third_linear = nn.Linear(dictionary_size, num_classes)
        self.attn = None
        self._init_weights(mean=0.0, std=0.03)

    def get_classifier_weights(self):
        return self.third_linear.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """LAAT attention mechanism

        Args:
            x (torch.Tensor): [batch_size, seq_len, input_size]

        Returns:
            torch.Tensor: [batch_size, num_classes]
        """
        b,s,d = x.size()
        f, x_recon, aenc_loss_dict = self.dictionary(rearrange(x, 'b s d -> (b s) d'))
        f = f.view(b,s,-1)
    
        f = torch.max(f, dim=1).values # B x 1 x d
        f = torch.tanh(self.second_linear(f)) # "f by f" relationship matrix. 
        return self.third_linear(f), aenc_loss_dict

    def _init_weights(self, mean: float = 0.0, std: float = 0.03) -> None:
        """
        Initialise the weights

        Args:
            mean (float, optional): Mean of the normal distribution. Defaults to 0.0.
            std (float, optional): Standard deviation of the normal distribution. Defaults to 0.03.
        """
        torch.nn.init.normal_(self.second_linear.weight, mean, std)
        torch.nn.init.normal_(self.third_linear.weight, mean, std)




# # Experiment 1 idea, straight up just use the pre-trained dictionary autoencoder with label attention
# # Let us just use the pre-trained PLM-ICD weights and see what happens
# class SparsePLMICDPreTrainedLabelAttention(nn.Module):
#     def __init__(self, plm, classifier_head):
#         super().__init__()

#         self.roberta = plm
#         self.attention = classifier_head
#         self.loss = torch.nn.functional.binary_cross_entropy_with_logits

#     def get_loss(self, logits, targets):
#         return self.loss(logits, targets)

#     def forward(
#         self,
#         input_ids=None,
#         attention_mask=None,
#     ):
#         r"""
#         input_ids (torch.LongTensor of shape (batch_size, num_chunks, chunk_size))
#         labels (:obj:`torch.LongTensor` of shape :obj:`(batch_size, num_labels)`, `optional`):
#         """

#         batch_size, num_chunks, chunk_size = input_ids.size()
#         outputs = self.roberta(
#             input_ids.view(-1, chunk_size),
#             attention_mask=attention_mask.view(-1, chunk_size)
#             if attention_mask is not None
#             else None,
#             return_dict=False,
#         )

#         hidden_output = outputs[0].view(batch_size, num_chunks * chunk_size, -1)
#         hidden_output, loss = self.dictionary(hidden_output)
#         logits = self.attention(hidden_output)
#         return logits, loss

    


# For testing!
if __name__ == "__main__":
    
    # Initialize random torch tensor of size (b x s x d)
    b = 2
    s = 4
    d = 768
    x = torch.randn(b, s, d)
    
    # Initialize the dictionary attention module
    output_dim = d
    dict_size = d * 8  # Adjust the dictionary size as needed
    num_classes = 10  # Set the number of classes
    projection_size = d
    # Test LabelDictionaryAttentionSimple
    print("Testing LabelDictionaryAttentionSimple")
    dictionary = DictionaryAutoEncoder(d, dict_size, l1_coeff=0.2, l2_coeff=0.2)
    dict_att_simple = LabelDictionaryAttentionSimple(dictionary, dict_size, projection_size, output_dim, num_classes)
    attn_out, aenc_loss_dict = dict_att_simple(x)
    print("Output shape:", attn_out.shape)
    print("AutoEncoder Loss Dictionary:", aenc_loss_dict)
    print("---")

    print("Testing LabelDictionaryAttentionSimple")
    dictionary = DictionaryAutoEncoder(d, dict_size, l1_coeff=0.2, l2_coeff=0.2)
    dict_att_simple = LabelDictionaryAttention(dictionary, dict_size, output_dim, num_classes)
    attn_out, aenc_loss_dict = dict_att_simple(x)
    print("Output shape:", attn_out.shape)
    print("AutoEncoder Loss Dictionary:", aenc_loss_dict)
    print("---")
    
    # Test LabelDictionaryAttentionLabelByPhi
    print("Testing LabelDictionaryAttentionLabelByPhi")
    dict_att_label_by_phi = LabelDictionaryAttentionLabelByPhi(dictionary, dict_size, output_dim, num_classes)
    attn_out, aenc_loss_dict = dict_att_label_by_phi(x)
    print("Output shape:", attn_out.shape)
    print("AutoEncoder Loss Dictionary:", aenc_loss_dict)
    print("---")
    
    # Test LabelDictionaryAttentionLabelByPhiPooled
    print("Testing LabelDictionaryAttentionLabelByPhiPooled")
    dict_att_label_by_phi_pooled = LabelDictionaryAttentionLabelByPhiPooled(dictionary, dict_size, output_dim, num_classes)
    attn_out, aenc_loss_dict = dict_att_label_by_phi_pooled(x)
    print("Output shape:", attn_out.shape)
    print("AutoEncoder Loss Dictionary:", aenc_loss_dict)
    print("---")
    
    # Test DictionaryClassifierHead
    print("Testing DictionaryClassifierHead")
    dict_classifier_head = DictionaryClassifierHead(dictionary, dict_size, num_classes)
    classifier_out, aenc_loss_dict = dict_classifier_head(x)
    print("Output shape:", classifier_out.shape)
    print("AutoEncoder Loss Dictionary:", aenc_loss_dict)
    print("---")

    # Test LabelAttentionHydra def __init__(self,dictionary : DictionaryAutoEncoder, input_size : int, dictionary_size, projection_size: int, num_classes: int, path_to_icd_memory : str, debug=False):
    print("Testing Label Attention Hydra")
    dict_classifier_head = LabelAttentionHydra(dictionary, output_dim, dict_size, projection_size, num_classes, path_to_icd_memory="", debug=True)
    classifier_out, aenc_loss_dict = dict_classifier_head(x)
    print("Output shape:", classifier_out.shape)
    print("AutoEncoder Loss Dictionary:", aenc_loss_dict)
    print("---")

    print("Testing DMA")
    dict_classifier_head = DictionaryMemoryAttention(dictionary, output_dim, dict_size, projection_size, num_classes, path_to_icd_memory="", debug=True)
    classifier_out, aenc_loss_dict = dict_classifier_head(x)
    print("Output shape:", classifier_out.shape)
    print("AutoEncoder Loss Dictionary:", aenc_loss_dict)
    print("---")