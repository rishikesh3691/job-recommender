from transformers import BertTokenizer, BertModel
import torch

# Load tokenizer and model once
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')

def get_bert_embedding(text: str):
    """Generate a BERT embedding for the given text."""
    inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True)
    outputs = model(**inputs)
    # Average across tokens to get a single vector
    return outputs.last_hidden_state.mean(dim=1).detach().numpy()

if __name__ == "__main__":
    vec = get_bert_embedding("Hello world")
    print(vec.shape)  # Expected (1, 768)
