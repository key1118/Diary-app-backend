from src.dictionary_score import get_dictionary_score
from src.model_score import get_model_score

def get_sentiment_score(text: str) -> float:
    dic_score = get_dictionary_score(text)
    model_score = get_model_score(text)
    w1, w2 = 0.8, 1.2
    final_score = (dic_score * w1 + model_score * w2) / 2.0
    return final_score
    