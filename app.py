from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from src.sentiment_score import get_sentiment_score
from mangum import Mangum
app = FastAPI()

# --- フロントからの通信許可（CORS設定） ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # あとでフロントのURLだけに絞るのがベター
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- APIエンドポイント ---
@app.post("/analyze")
async def analyze(request: Request):
    data = await request.json()
    text = data.get("text", "")
    score = get_sentiment_score(text)
    return {"text": text, "score": score}
