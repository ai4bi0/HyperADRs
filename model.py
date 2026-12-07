import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HypergraphConv
from Utils.utils_ import reset
import numpy as np

# Constants and device selection
EPS = 1e-15
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def build_duplicate_query_mask(
    query_part1_ids: torch.Tensor,
    query_part2_ids: torch.Tensor,
    *,
    include_self: bool = False,
) -> torch.Tensor:
    """Return a [B, B] Boolean mask for identical ordered context pairs."""
    if not torch.is_tensor(query_part1_ids):
        query_part1_ids = torch.as_tensor(query_part1_ids)
    if not torch.is_tensor(query_part2_ids):
        query_part2_ids = torch.as_tensor(query_part2_ids)

    if query_part2_ids.device != query_part1_ids.device:
        query_part2_ids = query_part2_ids.to(device=query_part1_ids.device)

    q1 = query_part1_ids.to(dtype=torch.long).view(-1)
    q2 = query_part2_ids.to(dtype=torch.long).view(-1)
    
    if q1.shape[0] != q2.shape[0]:
        raise ValueError("query_part1_ids and query_part2_ids must have same batch size")

    same_q1 = q1.unsqueeze(1).eq(q1.unsqueeze(0))
    same_q2 = q2.unsqueeze(1).eq(q2.unsqueeze(0))
    mask = same_q1 & same_q2

    if not include_self:
        bsz = q1.shape[0]
        # Keep each context eligible to match itself.
        mask = mask & (~torch.eye(bsz, device=q1.device, dtype=torch.bool))

    return mask


# Context encoding
class ContextEncoder(nn.Module):
    """Encode an ordered pair of entity embeddings into a context vector.

    For gene prediction, the two inputs are the drug and ADR embeddings.
    """
    def __init__(self, embed_dim: int, cond_dim: int):
        super(ContextEncoder, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, cond_dim)
        )
        self._reset_parameters()

    def _reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, e1_embs: torch.Tensor, e3_embs: torch.Tensor) -> torch.Tensor:
        query_input = torch.cat([e1_embs, e3_embs], dim=1)
        return self.mlp(query_input)


class FeatureWiseLinearModulationLayer(nn.Module):
    """Apply context-dependent feature-wise scaling and shifting."""

    def __init__(self, embed_dim, cond_dim, ln=True):
        super().__init__()
        self.gamma = nn.Linear(cond_dim, embed_dim)
        self.beta  = nn.Linear(cond_dim, embed_dim)
        self.ln    = nn.LayerNorm(embed_dim) if ln else nn.Identity()
        self.reset()

    def reset(self):
        for m in [self.gamma, self.beta]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, h, z_q):
        γ = self.gamma(z_q).unsqueeze(1)   
        β = self.beta(z_q).unsqueeze(1)                   
        out = γ * h + β
        out = self.ln(out)
        return out + h                                    


class ContextualizationNetwork(nn.Module):
    """Stack modulation layers and project into the context embedding space."""

    def __init__(self, embed_dim, cond_dim, num_layers=3, ln=True):
        super().__init__()
        self.layers = nn.ModuleList([
            FeatureWiseLinearModulationLayer(embed_dim, cond_dim, ln=ln) for _ in range(num_layers)
        ])
        self.proj   = nn.Linear(embed_dim, cond_dim)  
        nn.init.xavier_uniform_(self.proj.weight); nn.init.zeros_(self.proj.bias)

    def forward(self, candidate_embs, query_vectors_zq):
        B, E = candidate_embs.shape
        h = candidate_embs.unsqueeze(0).expand(B, -1, -1)  

        for layer in self.layers:
            h = layer(h, query_vectors_zq)                 

        return self.proj(h)                                


# --------------------------------------------------------------------------- #
# B. Context-aware contrastive loss
# --------------------------------------------------------------------------- #

def context_aware_contrastive_loss(
        model,
        query_part1_ids: torch.Tensor,
        query_part2_ids: torch.Tensor,
        answer_ids: torch.Tensor,
        entity_embeddings: torch.Tensor,
        temperature: float = 0.07
) -> torch.Tensor:
    """Compute the bidirectional context-aware contrastive loss with duplicate masking."""
    dev = entity_embeddings.device

    # Place the IDs on the embedding device.
    if not torch.is_tensor(query_part1_ids):
        query_part1_ids = torch.as_tensor(query_part1_ids, device=dev)
    else:
        query_part1_ids = query_part1_ids.to(device=dev)
        
    if not torch.is_tensor(query_part2_ids):
        query_part2_ids = torch.as_tensor(query_part2_ids, device=dev)
    else:
        query_part2_ids = query_part2_ids.to(device=dev)
        
    if not torch.is_tensor(answer_ids):
        answer_ids = torch.as_tensor(answer_ids, device=dev)
    else:
        answer_ids = answer_ids.to(device=dev)

    query_part1_ids = query_part1_ids.to(dtype=torch.long).view(-1)
    query_part2_ids = query_part2_ids.to(dtype=torch.long).view(-1)
    answer_ids = answer_ids.to(dtype=torch.long).view(-1)

    batch_size = int(query_part1_ids.shape[0])
    if batch_size == 0:
        return torch.tensor(0.0, device=dev)

    # Encode the two context entities to obtain z_q for each example.
    query_e1_embs = entity_embeddings[query_part1_ids]
    query_e3_embs = entity_embeddings[query_part2_ids]
    query_vectors_zq = model.query_encoder(query_e1_embs, query_e3_embs)  

    # Use the matching target entities as the in-batch candidates.
    candidate_embs = entity_embeddings[answer_ids]  

    # Contextualize each candidate under every context in the batch.
    conditional_embs = model.conditional_entity_encoder(candidate_embs, query_vectors_zq)

    # Compute pairwise cosine similarity scores.
    query_vectors_zq = F.normalize(query_vectors_zq, p=2, dim=1)
    conditional_embs = F.normalize(conditional_embs, p=2, dim=2)
    score_matrix = torch.einsum("bd,bjd->bj", query_vectors_zq, conditional_embs)

    scaled_scores = score_matrix / temperature

    # Duplicate masking
    
    # Mask duplicate contexts, which may match several valid target entities.
    dup_query_mask = build_duplicate_query_mask(query_part1_ids, query_part2_ids, include_self=False)
    
    # Mask repeated targets so duplicate positives stay out of the negative set.
    dup_answer_mask = (answer_ids.unsqueeze(0) == answer_ids.unsqueeze(1))
    dup_answer_mask.fill_diagonal_(False)
    
    # Combine the duplicate masks.
    final_mask = dup_query_mask | dup_answer_mask
    
    # Exclude false-negative scores.
    scaled_scores = scaled_scores.masked_fill(final_mask, -1e9)
    
    # End duplicate masking.

    # Each diagonal position pairs a context with its matching target.
    targets = torch.arange(batch_size, device=dev)

    # Compute the bidirectional InfoNCE loss.
    # Use the masked score matrix in the forward direction and its transpose in the reverse direction.
    loss1 = F.cross_entropy(scaled_scores, targets)
    loss2 = F.cross_entropy(scaled_scores.T, targets)
    loss = (loss1 + loss2) / 2

    return loss


class MultiRelationAttentionPruner(nn.Module):
    def __init__(self, drug_dim, gene_dim, adr_dim, hidden_dim=128, threshold=0.2):
        super(MultiRelationAttentionPruner, self).__init__()
        self.hidden_dim = hidden_dim
        self.threshold = threshold

        self.drug_proj = nn.Sequential(
            nn.Linear(drug_dim, hidden_dim),
            nn.ReLU()  
        )

        self.gene_proj = nn.Sequential(
            nn.Linear(gene_dim, hidden_dim),
            nn.ReLU()
        )

        self.adr_proj = nn.Sequential(
            nn.Linear(adr_dim, hidden_dim),
            nn.ReLU()
        )

        self.W_I = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_J = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, drug_fea, gene_fea, adr_fea, edge_index):
        drug_proj = self.drug_proj(drug_fea)
        gene_proj = self.gene_proj(gene_fea)
        adr_proj = self.adr_proj(adr_fea)

        all_nodes = torch.cat([drug_proj, gene_proj, adr_proj], dim=0)

        if isinstance(edge_index, (torch.Tensor, np.ndarray)):
            edge_index = np.array(edge_index).T.tolist()

        pruned_edges = []
        for i, j in edge_index:
            h_i = all_nodes[i]
            h_j = all_nodes[j]
            q = self.W_I(h_i)
            k = self.W_J(h_j)
            score = torch.tanh(torch.dot(q, k) / (self.hidden_dim ** 0.5))

            if score.item() > self.threshold:
                pruned_edges.append((i, j))

        return np.array(pruned_edges).reshape(-1, 2)


class HgnnEncoder(nn.Module):
    """Encode entity representations with hypergraph convolutions."""
    def __init__(self, in_channels, dim_1):
        super(HgnnEncoder, self).__init__()
        self.conv1 = HypergraphConv(in_channels, dim_1 // 2)
        self.conv2 = HypergraphConv(dim_1 // 2, dim_1 // 4)
        self.conv3 = HypergraphConv(dim_1 // 2, dim_1 // 4)
        self.ln1 = nn.LayerNorm(dim_1 // 2)
        self.ln2 = nn.LayerNorm(dim_1 // 2)
        self.ln3 = nn.LayerNorm(dim_1 // 4)
        self.reset_parameters()
        
    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, edge):
        x_res = self.conv1(x, edge)
        x = torch.relu(x_res)

        x_res = self.conv2(x, edge)
        x = torch.relu(x_res)
        return x


class BioEncoder(nn.Module):
    """Project each entity type into a shared feature space."""
    def __init__(self, dim_drug, dim_gene, dim_adr, encoder_output_dim):
        super(BioEncoder, self).__init__()

        self.fc_drug = nn.Linear(dim_drug, encoder_output_dim)
        self.bn_drug = nn.BatchNorm1d(encoder_output_dim)

        self.fc_gene = nn.Linear(dim_gene, encoder_output_dim)
        self.bn_gene = nn.BatchNorm1d(encoder_output_dim)

        self.fc_adr = nn.Linear(dim_adr, encoder_output_dim)
        self.bn_adr = nn.BatchNorm1d(encoder_output_dim)

        self.act = nn.ReLU()
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, drug_feature, gene_feature, adr_feature):
        x_drug = self.act(self.bn_drug(self.fc_drug(drug_feature)))
        x_gene = self.act(self.bn_gene(self.fc_gene(gene_feature)))
        x_adr = self.act(self.bn_adr(self.fc_adr(adr_feature)))
        return x_drug, x_gene, x_adr


class Decoder(nn.Module):
    """Decode a drug-gene-ADR triplet into an association probability."""
    def __init__(self, decoder_input_dim):
        super(Decoder, self).__init__()
        self.fc1 = nn.Linear(decoder_input_dim, decoder_input_dim // 2)
        self.batch_norm1 = nn.BatchNorm1d(decoder_input_dim // 2)
        self.fc2 = nn.Linear(decoder_input_dim // 2, decoder_input_dim // 4)
        self.batch_norm2 = nn.BatchNorm1d(decoder_input_dim // 4)
        self.fc3 = nn.Linear(decoder_input_dim // 4, 1)
        self.dropout = nn.Dropout(0.4)
        self.act = nn.ReLU()
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, graph_embed, drug_id, gene_id, adr_id):
        concatenated_features = torch.cat((graph_embed[drug_id, :], graph_embed[gene_id, :], graph_embed[adr_id, :]), dim=1)
        x = self.act(self.fc1(concatenated_features))
        x = self.batch_norm1(x)
        x = self.dropout(x)
        x = self.act(self.fc2(x))
        x = self.batch_norm2(x)
        x = self.dropout(x)
        x = self.fc3(x)

        return torch.sigmoid(x.squeeze(dim=1))


class HGNN(torch.nn.Module):
    """Hypergraph neural network for drug-gene-ADR association prediction."""
    def __init__(self, bio_encoder, graph_encoder, decoder, out_channels, tau=0.07, replace_dims=None, loss_type=None):
        super(HGNN, self).__init__()
        self.bio_encoder = bio_encoder
        self.graph_encoder = graph_encoder
        self.decoder = decoder
        self.replace_dims = replace_dims if replace_dims else []
        self.loss_type = loss_type if loss_type else []
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1.0 / 0.07))
        self.fc_layers = nn.Linear(256, 128)
        self.weight = nn.Parameter(torch.Tensor(out_channels, out_channels))
        nn.init.xavier_uniform_(self.weight)
        
        if "cl" in self.loss_type:
            graph_embed_dim = out_channels
            cond_dim = graph_embed_dim // 2
            self.query_encoder = ContextEncoder(graph_embed_dim, cond_dim).to(device)
            self.conditional_entity_encoder = ContextualizationNetwork(
                embed_dim=graph_embed_dim,
                cond_dim=cond_dim,
                num_layers=2,  
                ln=False
            ).to(device)
            
        self.reset_parameters()
        

    def reset_parameters(self):
        reset(self.bio_encoder)
        reset(self.graph_encoder)
        reset(self.decoder)
        
    def discriminate(self, z, summary, sigmoid=True):
        value = torch.matmul(z, torch.matmul(self.weight, summary))
        return torch.sigmoid(value) if sigmoid else value

    def dgi_loss(self, pos_z, summary, neg_z_list):
        pos_loss = -torch.log(self.discriminate(pos_z, summary) + EPS).mean()
        neg_loss = 0
        for neg_z in neg_z_list:
            neg_loss += -torch.log(1 - self.discriminate(neg_z, summary) + EPS).mean()
        return pos_loss + neg_loss

    def forward(self, drug_feature, gene_feature, adr_feature, edge_pos, edge_neg, drug_id, gene_id, adr_id, pos_drugid, pos_geneid, pos_adrid):
        x_dru, x_gene, x_adr = self.bio_encoder(drug_feature, gene_feature, adr_feature)
        embed = torch.cat((x_dru, x_gene, x_adr), 0)
        
        graph_embed_pos = self.graph_encoder(embed, edge_pos)
        res = self.decoder(graph_embed_pos, drug_id, gene_id, adr_id)
        
        CL_loss = torch.tensor(0.0, device=device)

        if "cl" in self.loss_type and len(pos_drugid) > 0:
            def contrastive_loss_for(query_head_ids, query_tail_ids, answer_ids):
                return context_aware_contrastive_loss(
                    self, query_head_ids, query_tail_ids, answer_ids,
                    entity_embeddings=graph_embed_pos, temperature=0.3
                )

            loss_gene = contrastive_loss_for(pos_drugid, pos_adrid, pos_geneid) 
            loss_drug = contrastive_loss_for(pos_geneid, pos_adrid, pos_drugid) 
            loss_adr = contrastive_loss_for(pos_drugid, pos_geneid, pos_adrid)  
            CL_loss = (loss_gene + loss_drug + loss_adr) / 3
            

        # Compute MRR and collect candidate ranks for Hit@K.
        mrr = torch.tensor(0.0, device=device)
        all_ranks = [] 
        if self.replace_dims is not None and pos_drugid is not None and pos_geneid is not None and pos_adrid is not None and len(pos_drugid) > 0:
            total_samples = len(pos_drugid)
            unique_drug_ids = torch.arange(0, len(x_dru)).to(device)
            if self.replace_dims == ["gene"]:
                unique_gene_ids = torch.arange(len(x_dru), len(x_dru) + 384).to(device)
            else:
                unique_gene_ids = torch.arange(len(x_dru), len(x_dru) + len(x_gene)).to(device)
                
            adr_start = len(x_dru) + len(x_gene)
            original_adr_count = 187  
            adr_end = adr_start + original_adr_count
            unique_adr_ids = torch.arange(adr_start, min(adr_end, len(x_dru) + len(x_gene) + len(x_adr))).to(device)

            if not isinstance(pos_drugid, torch.Tensor):
                pos_drugid = torch.tensor(pos_drugid, device=device)
            if not isinstance(pos_geneid, torch.Tensor):
                pos_geneid = torch.tensor(pos_geneid, device=device)
            if not isinstance(pos_adrid, torch.Tensor):
                pos_adrid = torch.tensor(pos_adrid, device=device)

            if self.replace_dims == ["drug"] and len(unique_drug_ids) > 1:
                batch_gene_ids = pos_geneid.unsqueeze(1).expand(-1, len(unique_drug_ids))
                batch_adr_ids = pos_adrid.unsqueeze(1).expand(-1, len(unique_drug_ids))
                batch_drug_ids = unique_drug_ids.unsqueeze(0).expand(total_samples, -1)

                flat_drug_ids = batch_drug_ids.reshape(-1)
                flat_gene_ids = batch_gene_ids.reshape(-1)
                flat_adr_ids = batch_adr_ids.reshape(-1)

                flat_scores = self.decoder(graph_embed_pos, flat_drug_ids, flat_gene_ids, flat_adr_ids)
                scores = flat_scores.reshape(total_samples, -1)

                sorted_indices = torch.argsort(scores, dim=1, descending=True)
                drug_id_matrix = unique_drug_ids.unsqueeze(0).expand(total_samples, -1)
                sorted_drug_ids = torch.gather(drug_id_matrix, 1, sorted_indices)
                target_drug_ids = pos_drugid.unsqueeze(1).expand(-1, len(unique_drug_ids))

                ranks = (sorted_drug_ids == target_drug_ids).nonzero(as_tuple=True)[1] + 1
                all_ranks.extend(ranks.cpu().numpy().tolist())
                reciprocal_ranks = 1.0 / ranks.float()
                mrr = reciprocal_ranks.mean()

            elif self.replace_dims == ["gene"] and len(unique_gene_ids) > 1:
                batch_drug_ids = pos_drugid.unsqueeze(1).expand(-1, len(unique_gene_ids))
                batch_adr_ids = pos_adrid.unsqueeze(1).expand(-1, len(unique_gene_ids))
                batch_gene_ids = unique_gene_ids.unsqueeze(0).expand(total_samples, -1)

                flat_drug_ids = batch_drug_ids.reshape(-1)
                flat_gene_ids = batch_gene_ids.reshape(-1)
                flat_adr_ids = batch_adr_ids.reshape(-1)

                flat_scores = self.decoder(graph_embed_pos, flat_drug_ids, flat_gene_ids, flat_adr_ids)
                scores = flat_scores.reshape(total_samples, -1)

                sorted_indices = torch.argsort(scores, dim=1, descending=True)
                gene_id_matrix = unique_gene_ids.unsqueeze(0).expand(total_samples, -1)
                sorted_gene_ids = torch.gather(gene_id_matrix, 1, sorted_indices)
                target_gene_ids = pos_geneid.unsqueeze(1).expand(-1, len(unique_gene_ids))

                ranks = (sorted_gene_ids == target_gene_ids).nonzero(as_tuple=True)[1] + 1
                all_ranks.extend(ranks.cpu().numpy().tolist())
                reciprocal_ranks = 1.0 / ranks.float()
                mrr = reciprocal_ranks.mean()

            elif self.replace_dims == ["adr"] and len(unique_adr_ids) > 1:
                batch_drug_ids = pos_drugid.unsqueeze(1).expand(-1, len(unique_adr_ids))
                batch_gene_ids = pos_geneid.unsqueeze(1).expand(-1, len(unique_adr_ids))
                batch_adr_ids = unique_adr_ids.unsqueeze(0).expand(total_samples, -1)

                flat_drug_ids = batch_drug_ids.reshape(-1)
                flat_gene_ids = batch_gene_ids.reshape(-1)
                flat_adr_ids = batch_adr_ids.reshape(-1)

                flat_scores = self.decoder(graph_embed_pos, flat_drug_ids, flat_gene_ids, flat_adr_ids)
                scores = flat_scores.reshape(total_samples, -1)

                sorted_indices = torch.argsort(scores, dim=1, descending=True)
                adr_id_matrix = unique_adr_ids.unsqueeze(0).expand(total_samples, -1)
                sorted_adr_ids = torch.gather(adr_id_matrix, 1, sorted_indices)
                target_adr_ids = pos_adrid.unsqueeze(1).expand(-1, len(unique_adr_ids))

                ranks = (sorted_adr_ids == target_adr_ids).nonzero(as_tuple=True)[1] + 1
                all_ranks.extend(ranks.cpu().numpy().tolist())
                reciprocal_ranks = 1.0 / ranks.float()
                mrr = reciprocal_ranks.mean()

        return res, CL_loss, mrr, all_ranks
