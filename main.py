from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline, GPT2LMHeadModel, GPT2TokenizerFast
import torch, math

# Load the RoBERTa detector pipeline (text classification)
detector = pipeline("text-classification", model="roberta-base-openai-detector")

# Load GPT-2 for perplexity
gpt2_tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
gpt2_model = GPT2LMHeadModel.from_pretrained("gpt2")

class DetectRequest(BaseModel):
    text: str

class DetectResponse(BaseModel):
    score: float
    label: str
    explanation: str

app = FastAPI()

@app.post("/detect", response_model=DetectResponse)
async def detect(request: DetectRequest):
    text = request.text
    if not text:
        raise HTTPException(status_code=400, detail="Text must be non-empty")
    # Primary model inference
    result = detector(text, truncation=True, padding=True)
    label = result[0]['label']      # "Real" or "Fake"
    score = float(result[0]['score'])  # confidence of that label
    # Interpret label/probability as AI-likelihood
    if label == "Real":
        ai_prob = 1 - score
        final_label = "Human-like"
    else:
        ai_prob = score
        final_label = "AI-generated"
    # Fallback: compute GPT-2 perplexity
    tokens = gpt2_tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
    with torch.no_grad():
        outputs = gpt2_model(**tokens, labels=tokens["input_ids"])
        loss = outputs.loss
    perplexity = math.exp(loss.item())
    # Build explanation
    explanation = (
        f"RoBERTa detector: {final_label} (confidence={ai_prob:.2f}). "
        f"GPT-2 perplexity: {perplexity:.1f} – "
    )
    if perplexity < 30:
        explanation += "text is very predictable (possibly AI-generated)."
    elif perplexity > 100:
        explanation += "text is very diverse (likely human-written)."
    else:
        explanation += "text has moderate predictability."
    return {"score": ai_prob, "label": final_label, "explanation": explanation}
