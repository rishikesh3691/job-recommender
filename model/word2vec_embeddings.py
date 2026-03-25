from gensim.models import Word2Vec

def train_word2vec(corpus):
    """Train a Word2Vec model on the given corpus."""
    return Word2Vec(corpus, vector_size=100, window=5, min_count=1, workers=4)

def get_word2vec_embedding(model, text):
    """Generate a Word2Vec embedding for the given text."""
    words = text.split()
    vectors = [model.wv[w] for w in words if w in model.wv]
    if not vectors:
        return [0] * model.vector_size
    return sum(vectors) / len(vectors)
