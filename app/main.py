import spacy
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from PIL import UnidentifiedImageError
from pydantic import BaseModel, Field

from app.bigram_model import BigramModel
from app.digit_generator import MAX_SAMPLES, DigitGenerator
from app.image_classifier import CIFAR10_CLASSES, ImageClassifier
from app.generative_routes import router as generative_router
from app.llm_policy import FORMAT_SUFFIX, format_reward, format_valid, get_llm_policy

torch.set_num_threads(4)
app = FastAPI(title="Applied Generative AI", version="5.0")
app.include_router(generative_router)

corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective",
]

bigram_model = BigramModel(corpus)
nlp = spacy.load("en_core_web_lg")
image_classifier = ImageClassifier()
digit_generator = DigitGenerator()


class TextGenerationRequest(BaseModel):
    start_word: str
    length: int


class LLMGenerationRequest(BaseModel):
    """Accept a natural-language question or the Module 9 start_word field."""

    question: str | None = Field(default=None, min_length=1, max_length=4000)
    start_word: str | None = Field(default=None, min_length=1, max_length=4000)
    length: int | None = Field(default=None, ge=1, le=256)
    max_new_tokens: int | None = Field(default=None, ge=1, le=256)


class EmbeddingRequest(BaseModel):
    word: str


@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.post("/generate")
@app.post("/generate_text")
def generate_text(request: TextGenerationRequest):
    generated_text = bigram_model.generate_text(request.start_word, request.length)
    return {"generated_text": generated_text}


@app.post("/generate_with_llm")
def generate_with_llm(request: LLMGenerationRequest):
    """Answer a question with the GPT-2 policy post-trained for a response format."""
    question = request.question or request.start_word
    if not question:
        raise HTTPException(
            status_code=422,
            detail="Provide either 'question' or the Module 9-compatible 'start_word'.",
        )

    try:
        generated = get_llm_policy().generate(
            question, request.max_new_tokens or request.length or 96
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (ImportError, OSError) as error:
        raise HTTPException(status_code=503, detail=f"GPT-2 policy is unavailable: {error}") from error

    raw_text = generated.strip()
    score = format_reward(raw_text)
    valid = format_valid(raw_text)
    # This display wrapper keeps the API's promised format even when a sampled
    # completion misses the RL reward. The raw completion and reward stay visible.
    answer = raw_text
    if not answer.startswith("Answer:"):
        answer = f"Answer: {answer}" if answer else "Answer:"
    if not answer.endswith(FORMAT_SUFFIX):
        answer = f"{answer.rstrip()}\n\n{FORMAT_SUFFIX}"
    return {
        "generated_text": answer,
        "raw_generated_text": raw_text,
        "format_reward": score,
        "format_valid": valid,
    }


@app.post("/embedding")
def get_embedding(request: EmbeddingRequest):
    doc = nlp(request.word)
    if not doc.has_vector:
        raise HTTPException(status_code=404, detail=f"No embedding found for '{request.word}'")
    vector = doc.vector.tolist()
    return {"word": request.word, "dimension": len(vector), "embedding": vector}


@app.get("/classify/classes")
def list_classes():
    return {"classes": CIFAR10_CLASSES}


@app.post("/classify")
async def classify_image(file: UploadFile = File(...)):
    """Upload an image (jpg, png, ...); returns its predicted CIFAR-10 class."""
    image_bytes = await file.read()
    try:
        result = image_classifier.predict(image_bytes)
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Uploaded file is not a readable image")
    return {"filename": file.filename, **result}


@app.get(
    "/gan/generate",
    responses={200: {"content": {"image/png": {}}, "description": "PNG grid of generated digits"}},
    response_class=Response,
)
def generate_digits(
    num_samples: int = Query(16, ge=1, le=MAX_SAMPLES, description="How many digits to generate (1-64)"),
    seed: int | None = Query(None, description="Optional random seed, for repeatable output"),
):
    """Generate brand-new handwritten digits with the GAN trained on MNIST; returns a PNG grid."""
    png = digit_generator.generate_png(num_samples=num_samples, seed=seed)
    return Response(content=png, media_type="image/png")


@app.get("/gan/generate/pixels")
def generate_digit_pixels(
    num_samples: int = Query(1, ge=1, le=MAX_SAMPLES),
    seed: int | None = Query(None),
):
    """Same as /gan/generate but returns the raw 28x28 pixel values (0-1) as JSON."""
    images = digit_generator.generate(num_samples=num_samples, seed=seed)
    return {
        "num_samples": num_samples,
        "shape": [1, 28, 28],
        "images": [[[round(float(v), 4) for v in row] for row in img[0]] for img in images],
    }
