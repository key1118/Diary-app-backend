from transformers import BertTokenizer, BertForSequenceClassification
import torch

# 保存済みモデルのパス
MODEL_DIR = "model"

def get_model_score(text: str) -> float:
    """
    モデル軸スコアを0.0〜1.0の範囲で返す。
    """
# トークナイザーとモデルの読み込み
    tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
    model = BertForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()  # 評価モードに切り替え

    # トークナイズ
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)

    # 推論
    with torch.no_grad():
        outputs = model(**inputs)

    # 出力からスコアを取得
    score = outputs.logits.item()
   
    return score

if __name__ == "__main__":
    print(get_model_score("今日は一日とくに何もしなかった"))