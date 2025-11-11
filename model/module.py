from transformers import (
    T5ForConditionalGeneration,
    LogitsProcessorList,
    MinLengthLogitsProcessor,
    NoBadWordsLogitsProcessor,
    HammingDiversityLogitsProcessor,
    RepetitionPenaltyLogitsProcessor,
    BeamSearchScorer,
    MaxLengthCriteria,
    StoppingCriteriaList,
)
from transformers.modeling_outputs import BaseModelOutput
import torch.nn as nn
import torch
import numpy as np
import scipy.sparse as sp
from scipy.sparse import csr_matrix, lil_matrix
import pickle
import os
import openai
import torch.nn.functional as F


class Solomon(T5ForConditionalGeneration):
    def __init__(self, config):
        super().__init__(config)
        
    def init_profile_adapter(self, profile_embeddings, dropout_p=0.05, use_input_ln=True):
        profile_dim = len(next(iter(profile_embeddings.values())))
        target_dim = self.shared.weight.size(1)
        
        self.input_norm = nn.LayerNorm(profile_dim) if use_input_ln else nn.Identity()
        self.proj = nn.Linear(profile_dim, target_dim, bias=True)
        self.out_norm = nn.LayerNorm(target_dim)
        self.dropout = nn.Dropout(p=dropout_p)
        
        # Move to device
        self.input_norm = self.input_norm.to(self.shared.weight.device)
        self.proj = self.proj.to(self.shared.weight.device)
        self.out_norm = self.out_norm.to(self.shared.weight.device)
        self.dropout = self.dropout.to(self.shared.weight.device)

    def _initialize_embeddings_with_profile(self, embedding_layer, profile_embeddings, sigma):
        torch.nn.init.normal_(embedding_layer.weight, mean=0, std=sigma)
        
        with torch.no_grad():
            for entity_id, embedding in profile_embeddings.items():
                if entity_id < self.user_num + self.item_num + 1:
                    profile_tensor = torch.from_numpy(embedding).float().unsqueeze(0).to(embedding_layer.weight.device)
                    # Apply profile adapter layers
                    x = self.input_norm(profile_tensor)
                    x = self.proj(x)
                    x = self.out_norm(x)
                    adapted = self.dropout(x).squeeze(0)
                    embedding_layer.weight.data[entity_id] = adapted
        
    def init_interaction_graph_embeddings(self, alpha, sigma, L, training_exp_data, user_num, item_num):
        self.user_num, self.item_num = user_num, item_num
        self.alpha = alpha
        self.L = L
        
        self.user_item_embeddings = nn.Embedding(user_num+item_num+1, self.shared.weight.size(1), padding_idx=0)
        torch.nn.init.normal_(self.user_item_embeddings.weight, mean=0, std=sigma)

        ui_adj = self.__create_sparse_interaction_graph(training_exp_data)
        norm_adj = self.normalize_graph_mat(ui_adj)
        self.sparse_norm_adj = self.convert_sparse_mat_to_tensor(norm_adj).cuda()

    def init_refined_semantic_graph_embeddings(self, beta, sigma, L, refined_semantic_graph_path, profile_embeddings):
        self.beta = beta
        self.semantic_L = L
        
        self.semantic_embeddings = nn.Embedding(self.user_num+self.item_num+1, self.shared.weight.size(1), padding_idx=0)
        self._initialize_embeddings_with_profile(self.semantic_embeddings, profile_embeddings, sigma)

        matrix = self.__create_sparse_refined_semantic_graph(refined_semantic_graph_path)
        matrix = self.convert_to_cosine_graph(matrix, profile_embeddings)

        norm_matrix = self.normalize_graph_mat(matrix)
        self.sparse_norm_semantic_adj = self.convert_sparse_mat_to_tensor(norm_matrix).cuda()
        
        return True

    def init_prompt(self, task_num, prompts_per_task, device):
        emsize = self.shared.weight.size(1)
        self.prompts_per_task = prompts_per_task
        self.model_device = device
        self.prompt_embeddings = nn.Embedding(task_num * prompts_per_task, emsize)

        self.whole_word_embeddings = nn.Embedding(self.config.n_positions, emsize)  # sequence length
        self.prompt_offset = torch.arange(prompts_per_task).to(self.model_device)

    def __create_sparse_interaction_graph(self, records, self_connection=False):
        n_nodes = self.user_num + self.item_num + 1
        row_idx = [pair['user'] for pair in records]
        col_idx = [pair['item'] for pair in records]
        user_np = np.array(row_idx)
        item_np = np.array(col_idx)
        ratings = np.ones_like(user_np, dtype=np.float32)
        tmp_adj = sp.csr_matrix((ratings, (user_np, item_np + self.user_num)), shape=(n_nodes, n_nodes), dtype=np.float32)
        adj_mat = tmp_adj + tmp_adj.T
        if self_connection:
            adj_mat += sp.eye(n_nodes)
        return adj_mat

    def __create_sparse_refined_semantic_graph(self, refined_semantic_graph_path):
        data = np.load(refined_semantic_graph_path)
        matrix = csr_matrix((data['data'], data['indices'], data['indptr']), 
                           shape=tuple(data['shape']))
        
        expected_size = self.user_num + self.item_num + 1
        if matrix.shape[0] != expected_size:
            if matrix.shape[0] > expected_size:
                matrix = matrix[:expected_size, :expected_size]
            else:
                padded_matrix = lil_matrix((expected_size, expected_size))
                padded_matrix[:matrix.shape[0], :matrix.shape[1]] = matrix
                matrix = padded_matrix.tocsr()
        
        return matrix

    def convert_to_cosine_graph(self, matrix, profile_embeddings):
        n_nodes = self.user_num + self.item_num + 1
        
        coo_matrix = matrix.tocoo()
        connected_pairs = set()
        for i, j in zip(coo_matrix.row, coo_matrix.col):
            if i != j:
                connected_pairs.add((i, j))
        
        if not connected_pairs:
            return sp.csr_matrix((n_nodes, n_nodes), dtype=np.float32)
        
        embedding_dim = len(next(iter(profile_embeddings.values())))
        embedding_matrix = np.zeros((n_nodes, embedding_dim), dtype=np.float32)
        
        for entity_id, embedding in profile_embeddings.items():
            if entity_id < n_nodes:
                embedding_matrix[entity_id] = embedding[:embedding_dim]
        
        embedding_tensor = torch.from_numpy(embedding_matrix).float()
        embedding_norm = F.normalize(embedding_tensor, p=2, dim=1)
        similarity_matrix = torch.mm(embedding_norm, embedding_norm.t()).numpy()
        
        row_idx = []
        col_idx = []
        similarities = []
        
        for i, j in connected_pairs:
            if (i < len(embedding_matrix) and j < len(embedding_matrix) and 
                np.any(embedding_matrix[i] != 0) and np.any(embedding_matrix[j] != 0)):
                similarity = similarity_matrix[i, j]
                if similarity > 0:
                    row_idx.append(i)
                    col_idx.append(j)
                    similarities.append(float(similarity))
        
        if not similarities:
            matrix.data = np.ones_like(matrix.data)
            return matrix
        
        cosine_matrix = sp.csr_matrix((similarities, (row_idx, col_idx)), 
                                    shape=(n_nodes, n_nodes), dtype=np.float32)
        cosine_matrix = cosine_matrix + cosine_matrix.T
        
        return cosine_matrix

    def normalize_graph_mat(self, adj_mat):
        shape = adj_mat.get_shape()
        rowsum = np.array(adj_mat.sum(1))
        rowsum[rowsum==0] = 1e-9
        if shape[0] == shape[1]:
            d_inv = np.power(rowsum, -0.5).flatten()
            d_inv[np.isinf(d_inv)] = 0.
            d_mat_inv = sp.diags(d_inv)
            norm_adj_tmp = d_mat_inv.dot(adj_mat)
            norm_adj_mat = norm_adj_tmp.dot(d_mat_inv)
        else:
            d_inv = np.power(rowsum, -1).flatten()
            d_inv[np.isinf(d_inv)] = 0.
            d_mat_inv = sp.diags(d_inv)
            norm_adj_mat = d_mat_inv.dot(adj_mat)
        return norm_adj_mat

    def convert_sparse_mat_to_tensor(self, X):
        coo = X.tocoo()
        i = torch.LongTensor(np.array([coo.row, coo.col]))
        v = torch.from_numpy(coo.data).float()
        return torch.sparse_coo_tensor(i, v, coo.shape)

    def interaction_graph_convolution(self, num_layers):
        # Perform graph convolution on interaction graph
        ego_embeddings = self.user_item_embeddings.weight
        all_embeddings = [ego_embeddings]
        for k in range(num_layers):
            ego_embeddings = torch.sparse.mm(self.sparse_norm_adj, ego_embeddings)
            all_embeddings += [ego_embeddings]
        all_embeddings = torch.stack(all_embeddings, dim=1)
        all_embeddings = torch.mean(all_embeddings, dim=1)
        return all_embeddings

    def semantic_graph_convolution(self, num_layers):
        # Perform graph convolution on refined semantic graph
        ego_embeddings = self.semantic_embeddings.weight
        all_embeddings = [ego_embeddings]
        for k in range(num_layers):
            ego_embeddings = torch.sparse.mm(self.sparse_norm_semantic_adj, ego_embeddings)
            all_embeddings += [ego_embeddings]
        all_embeddings = torch.stack(all_embeddings, dim=1)
        all_embeddings = torch.mean(all_embeddings, dim=1)
        return all_embeddings
    
    def input_plus_whole_word(self, input_ids, whole_word_ids):
        # Basic text embedding with whole word embeddings
        text_emb = self.shared(input_ids)  # (batch_size, src_len, emsize)
        # Clamp indices to valid range for whole_word_embeddings
        max_pos = self.config.n_positions - 1
        whole_word_ids = torch.clamp(whole_word_ids, min=0, max=max_pos)
        whole_word_emb = self.whole_word_embeddings(whole_word_ids)
        text_emb_plus = text_emb + whole_word_emb * self.alpha
        return text_emb_plus

    def input_plus_fusion_aware_whole_word(self, input_ids, whole_word_ids):
        # Fuse text embeddings with both interaction and semantic graph information
        text_emb = self.shared(input_ids)  # (batch_size, src_len, emsize)
        
        # Get graph-aware embeddings
        interaction_all = self.interaction_graph_convolution(self.L)
        semantic_all = self.semantic_graph_convolution(self.semantic_L)
        max_node_index = self.user_num + self.item_num
        whole_word_ids = torch.clamp(whole_word_ids, min=0, max=max_node_index)
        interaction_emb = interaction_all[whole_word_ids]
        semantic_emb = semantic_all[whole_word_ids]
        
        # Combine all embeddings
        text_emb_plus = text_emb + interaction_emb * self.alpha + semantic_emb * self.beta
        return text_emb_plus

    def append_prompt(self, task_id, input_ids, whole_word_ids, attention_mask, user_ids=None):
        batch_size = task_id.size(0)

        task_ids = (task_id * self.prompts_per_task).unsqueeze(1) + self.prompt_offset.repeat(batch_size, 1)
        prompt = self.prompt_embeddings(task_ids)  # (batch_size, prompts_per_task, input_size)

        if task_id[0] == 1:
            text_emb_plus = self.input_plus_whole_word(input_ids, whole_word_ids)
        else:
            text_emb_plus = self.input_plus_fusion_aware_whole_word(input_ids, whole_word_ids)
        input_emb = torch.cat([prompt, text_emb_plus], 1)  # (batch_size, src_total_len, emsize)
        # mask
        prompt_pad = torch.ones((batch_size, self.prompts_per_task), dtype=torch.int64).to(self.model_device)
        input_mask = torch.cat([prompt_pad, attention_mask], 1)  # (batch_size, src_total_len)

        return input_emb, input_mask

    def forward(
        self,
        task_id=None,
        input_ids=None,
        whole_word_ids=None,
        attention_mask=None,
        user_ids=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        head_mask=None,
        decoder_head_mask=None,
        cross_attn_head_mask=None,
        encoder_outputs=None,
        past_key_values=None,
        inputs_embeds=None,
        decoder_inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        if encoder_outputs is None:
            if task_id is None:
                input_emb = self.input_plus_whole_word(input_ids, whole_word_ids)
            else:
                input_emb, attention_mask = self.append_prompt(task_id, input_ids, whole_word_ids, attention_mask, user_ids)
            # Convert encoder inputs in embeddings if needed
            encoder_outputs = self.encoder(
                attention_mask=attention_mask,
                inputs_embeds=input_emb,
                head_mask=head_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        elif return_dict and not isinstance(encoder_outputs, BaseModelOutput):
            encoder_outputs = BaseModelOutput(
                last_hidden_state=encoder_outputs[0],
                hidden_states=encoder_outputs[1] if len(encoder_outputs) > 1 else None,
                attentions=encoder_outputs[2] if len(encoder_outputs) > 2 else None,
            )

        # Forward pass
        outputs = super().forward(
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            head_mask=head_mask,
            decoder_head_mask=decoder_head_mask,
            cross_attn_head_mask=cross_attn_head_mask,
            encoder_outputs=encoder_outputs,
            past_key_values=past_key_values,
            decoder_inputs_embeds=decoder_inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        return outputs
    
    def beam_search(
        self,
        task_id=None,
        input_ids=None,
        whole_word_ids=None,
        attention_mask=None,
        user_ids=None,
        max_length=50,
        num_beams=20,
        num_beam_groups=1,
        early_stopping=True,
        min_length=1,
        diversity_penalty=0.0,
        repetition_penalty=1.0,
        num_return_sequences=20,
        bad_words_ids=None,
    ):
        batch_size = input_ids.size(0)
        decoder_input_ids = torch.ones((num_beams * batch_size, 1), dtype=torch.int64).to(self.model_device)
        decoder_input_ids = decoder_input_ids * self.config.decoder_start_token_id

        if task_id is None:
            input_emb = self.input_plus_fusion_aware_whole_word(input_ids, whole_word_ids)
        else:
            input_emb, attention_mask = self.append_prompt(task_id, input_ids, whole_word_ids, attention_mask, user_ids)
        model_kwargs = {
            "encoder_outputs": self.encoder(
                attention_mask=attention_mask.repeat_interleave(num_beams, dim=0),
                inputs_embeds=input_emb.repeat_interleave(num_beams, dim=0),
                return_dict=True,
            )
        }

        # instantiate beam scorer
        beam_scorer = BeamSearchScorer(
            batch_size=batch_size,
            num_beams=num_beams,
            device=self.model_device,
            num_beam_groups=num_beam_groups,
            num_beam_hyps_to_keep=num_return_sequences,
            do_early_stopping=early_stopping,
        )

        criteria = StoppingCriteriaList()
        criteria.append(MaxLengthCriteria(max_length=max_length))

        # instantiate logits processors
        logits_processor = LogitsProcessorList()
        logits_processor.append(MinLengthLogitsProcessor(min_length, eos_token_id=self.config.eos_token_id))
        if bad_words_ids is not None:
            logits_processor.append(NoBadWordsLogitsProcessor(bad_words_ids, eos_token_id=self.config.eos_token_id))

        if num_beam_groups == 1:
            return super().beam_search(
                decoder_input_ids,
                beam_scorer,
                stopping_criteria=criteria,
                logits_processor=logits_processor,
                **model_kwargs)
        else:
            if diversity_penalty > 0.0:
                logits_processor.append(
                    HammingDiversityLogitsProcessor(
                        diversity_penalty,
                        num_beams=num_beams,
                        num_beam_groups=num_beam_groups,
                    )
                )
            if repetition_penalty != 1.0:
                logits_processor.append(
                    RepetitionPenaltyLogitsProcessor(
                        penalty=repetition_penalty,
                    )
                )

            return super().group_beam_search(
                decoder_input_ids,
                beam_scorer,
                stopping_criteria=criteria,
                logits_processor=logits_processor,
                **model_kwargs)