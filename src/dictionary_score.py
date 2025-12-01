import os
import MeCab
from pykakasi import kakasi
from transformers import pipeline

def load_list(path):
    """テキストファイルを1行ずつ読み込んでリスト化"""
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def get_base_tokens(text):
    """文を形態素ごとに分割し、各形態素を基本形に変換（UniDic対応）"""
    tagger = MeCab.Tagger()
    node = tagger.parseToNode(text)
    tokens = []

    while node:
        surface = node.surface
        features = node.feature.split(",")
        # UniDicの基本形（見出し語）は通常[10]または[8]
        if len(features) > 10 and features[10] != "*":
            base = features[10]
        elif len(features) > 8 and features[8] != "*":
            base = features[8]
        else:
            base = surface

        # BOS/EOSは除外
        if surface != "":
            tokens.append(base)

        node = node.next
    return tokens

def calc_sentiment_score(pos_score, neg_score):
    total = pos_score + neg_score
    if total == 0:
        return 0.5

    # 感情の強さを0〜1でスケール（例: 3.0以上は最大強度とする）
    intensity = min(total / 3.0, 1.0)

    # ポジティブの割合
    ratio = pos_score / total

    # 中立0.5を基準に、強度で振れ幅を調整
    score = 0.5 + (ratio - 0.5) * intensity
    return round(score, 3)


# --- ファイルパス設定 ---
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DICT_PATH = os.path.join(BASE_DIR, "../dictionary")

positive_words = set(load_list(os.path.join(DICT_PATH, "positive_words.txt")))
mild_positive_words = set(load_list(os.path.join(DICT_PATH, "mild_positive_words.txt")))
negative_words = set(load_list(os.path.join(DICT_PATH, "negative_words.txt")))
mild_negative_words = set(load_list(os.path.join(DICT_PATH, "mild_negative_words.txt")))
intensifiers = set(load_list(os.path.join(DICT_PATH, "intensifiers.txt")))
deintensifiers = set(load_list(os.path.join(DICT_PATH, "deintensifiers.txt")))
negations = set(load_list(os.path.join(DICT_PATH, "negations.txt")))

def get_dictionary_score(text: str) -> float:
    """感情スコア（基本形一致・シンプル構造版）"""
    tokens_all = get_base_tokens(text)  # 否定語や強調語用（表層形）
    # ひらがな変換器の設定
    kakasi_obj = kakasi()
    kakasi_obj.setMode("J", "H")  # 漢字 → ひらがな
    kakasi_obj.setMode("K", "H")  # カタカナ → ひらがな
    kakasi_obj.setMode("H", "H")  # ひらがなはそのまま
    converter = kakasi_obj.getConverter()
    
    hiragana_tokens = [converter.do(t) for t in tokens_all]
    base_score = 0.5
    pos_score = 0.0
    neg_score = 0.0
    weight = 1.0

    # --- 強調・弱調語処理 ---
    for t in hiragana_tokens:
        if t in intensifiers:
            weight = 1.3
        elif t in deintensifiers:
            weight = 0.7

        # --- 感情語スキャン ---
        if t in positive_words:
            pos_score += weight
            weight = 1.0
        if t in mild_positive_words:
            pos_score = pos_score + weight * 0.5
            weight = 1.0
        elif t in negative_words:
            neg_score += weight
            weight = 1.0
        elif t in mild_negative_words:
            neg_score += neg_score + weight * 0.5
            weight = 1.0
        

    # --- 否定語処理（範囲拡張） ---
    for i, t in enumerate(hiragana_tokens):
        if t in negations and i > 0:
            # 否定語の前3語を探索
            window = hiragana_tokens[max(0, i-3):i]

            # 直近のポジ語 or ネガ語を探す
            for w in reversed(window):  # 直近から見ていく
                if w in positive_words:
                    pos_score -= 1
                    neg_score += 1
                    print(f"✔ 否定補正: {w} が {t} により反転（→ ネガティブ）")
                    break
                elif w in negative_words:
                    neg_score -= 1
                    pos_score += 1
                    print(f"✔ 否定補正: {w} が {t} により反転（→ ポジティブ）")
                    break
    
    pairs= [
        ("えいが", "なく")
    ]
    # --- 特殊ペアルール（どちらも含まれていたら固定スコア） ---
    for a, b in pairs:
        if a in hiragana_tokens and b in hiragana_tokens:
            return 0.5

    # --- 共起ルール（5語以内にペアがあるか） ---
    positive_pairs = [
            ("あいであ", "うかぶ"),
            ("きかく", "うかぶ"),
            ("ゆめ", "かなう"),
            ("きぶん", "あがる"),
            ("きもち", "いい"),
            ("きぶん", "すっきり"),
            ("こころ", "のこる"),
            ("もんだい", "かいけつ"),
            ("ちょせん", "せいこう"),
            ("たすけ", "られる"),
            ("ほめ", "られる"),
            ("かんしゃ", "される"),  # 感謝される
            ("つたえ", "られる"),
            ("やりたい", "まよう"),
            ("できる", "かなやむ"),
            ("やってみたい", "なやむ"),
        ]
    
    for a, b in positive_pairs:
        for i, token in enumerate(hiragana_tokens):
            if token == a:
                # aの近傍5語以内にbがあるか確認
                window = hiragana_tokens[max(0, i-7): i+8]
                if b in window:
                    pos_score += 0.5
                    
                    
    positive_scene_pairs = [
        ("よるかぜ", "いい"),
        ("さくら", "さく"),
        ("ゆうやけ", "きれい"),
        ("ほし", "きれい"),
        ("たいよう", "あたたかい"),
        ("そら", "あおい"),
        ("けしき", "うつくしい"),
    ]

    for a, b in positive_scene_pairs:
        if a in hiragana_tokens and b in hiragana_tokens:
            pos_score += 0.3
            
   # --- 共起ルール（5語以内にペアがあるか） ---
    negative_pairs = [
            ("みす", "ちゅうい"),
            ("やるき", "ない"),
            ("しっぱい", "ちゅう"),
        ]
    
    for a, b in negative_pairs:
        for i, token in enumerate(hiragana_tokens):
            if token == a:
                # aの近傍5語以内にbがあるか確認
                window = hiragana_tokens[max(0, i-10): i+11]
                if b in window:
                    neg_score += 1.0
    # --- スコア計算 ---
    return calc_sentiment_score(pos_score, neg_score)

if __name__ == "__main__":
    print(get_dictionary_score("今日は一日とくに何もしなかった"))