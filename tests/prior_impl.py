import torch


def ed_calc(x, attention_mask):
    num_queries, max_sequence_length, query_dim = x.shape

    x_expanded_1 = x.unsqueeze(2)
    x_expanded_2 = x.unsqueeze(1)
    pairwise_diff = x_expanded_1 - x_expanded_2

    pairwise_distances = torch.norm(pairwise_diff, dim=3)

    attention_mask_expanded = attention_mask.unsqueeze(2) & attention_mask.unsqueeze(1)
    pairwise_distances = pairwise_distances * attention_mask_expanded

    valid_pairs = attention_mask_expanded.sum(dim=(1, 2)).clamp(min=1)

    ed_sums = pairwise_distances.sum(dim=(1, 2))
    energy = ed_sums / valid_pairs
    return energy

def energy_distance(x, y, attention_mask):
    num_queries, max_sequence_length, query_dim = x.shape
    num_docs, doc_dim = y.shape

    assert query_dim == doc_dim, "Query and document dimensions must match!"

    norm_y = torch.einsum("nd,nd->n", y, y)

    dot_product = torch.einsum("qld,nd->qln", x, y)

    norm_x_tokens = torch.einsum("qld,qld->ql", x, x)
    
    squared_distances = (
        norm_x_tokens.unsqueeze(2) + norm_y.unsqueeze(0).unsqueeze(1) - 2 * dot_product
    )

    squared_distances = squared_distances.clamp(min=0)

    distances = torch.sqrt(squared_distances)

    attention_mask_expanded = attention_mask.unsqueeze(2)
    masked_distances = distances * attention_mask_expanded

    valid_token_counts = attention_mask.sum(dim=1).clamp(min=1).unsqueeze(1)
    ed_sums = masked_distances.sum(dim=1) / valid_token_counts

    ed_queries = ed_calc(x, attention_mask)
    energy_distances = (2 * ed_sums - ed_queries.unsqueeze(1)) * -1

    return energy_distances
	

