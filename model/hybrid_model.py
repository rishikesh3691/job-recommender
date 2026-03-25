import numpy as np

def hybrid_embedding(bert_vec, w2v_vec):
    """Concatenate BERT and Word2Vec embeddings into one vector."""
    return np.concatenate((bert_vec.flatten(), w2v_vec.flatten()))
