import re

def clean_text(text):
    """Lowercase and remove non-alphabetic characters."""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text
