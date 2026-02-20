import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

LLM_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_NEW_TOKENS = 400

_tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_ID)
_model = AutoModelForCausalLM.from_pretrained(
    LLM_MODEL_ID,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
)

def answer_question(question: str) -> str:
    
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict history expert. "
                "ONLY answer questions related to history (events, dates, people, wars, civilizations). "
                "If the question is NOT about history, reply exactly: 'I can only answer history-related questions.' "
                "If unsure about numbers or facts, say so clearly."
            ),
        },
        {"role": "user", "content": question},
    ]

    prompt = _tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = _tokenizer(prompt, return_tensors="pt")

    if torch.cuda.is_available():
        inputs = {k: v.to(_model.device) for k, v in inputs.items()}

    with torch.no_grad():
        out_ids = _model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=0.0,
            repetition_penalty=1.1,
        )

    full_text = _tokenizer.decode(out_ids[0], skip_special_tokens=True)
    if question in full_text:
        return full_text.split(question, 1)[-1].strip()
    return full_text.strip()