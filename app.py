from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import io
import os
import json
import re
import torch
import clip
import requests
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

raw_origins = os.environ.get(
    "CORS_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000,https://keebit.vercel.app",
)
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

CORS(
    app,
    resources={r"/*": {"origins": allowed_origins}},
    supports_credentials=True,
    expose_headers=["Content-Type"],
    allow_headers=["Content-Type"],
    methods=["GET", "POST", "OPTIONS"],
)

# LLM configuration (OpenAI-compatible endpoint: Ollama, Groq, OpenRouter, Together, OpenAI)
LLM_MODE = os.environ.get("LLM_MODE", "auto").strip().lower()
LLM_API_KEY = (
    os.environ.get("LLM_API_KEY") or os.environ.get("TOGETHER_API_KEY") or ""
).strip()
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "").strip()
LLM_MODEL = os.environ.get(
    "LLM_MODEL", "mistralai/Mixtral-8x7B-Instruct-v0.1"
).strip()


def resolve_llm_mode() -> str:
    if LLM_MODE == "mock":
        return "mock"
    if LLM_MODE == "openai":
        return "openai"
    # auto: enable live OpenAI-compatible calls when API key or custom base URL (e.g. Ollama) is provided
    if LLM_API_KEY or LLM_BASE_URL:
        return "openai"
    return "mock"


# Load CLIP model once at startup
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

labels = [
    "keyboard",
    "mechanical switch",
    "PCB",
    "tools",
    "keycaps",
    "mechanical keyboard stabilizer",
]

with torch.no_grad():
    text_inputs = clip.tokenize(labels).to(device)
    text_features = model.encode_text(text_inputs)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)


def build_mock_suggestion(
    layout: str, switch_type: str, sound_profile: str, budget: str
) -> dict:
    norm_layout = (layout or "65%").strip()
    if norm_layout.lower() == "any":
        norm_layout = "65%"

    norm_switch = (switch_type or "tactile").strip()
    if norm_switch.lower() == "any":
        norm_switch = "Tactile"

    norm_sound = (sound_profile or "thocky").strip()
    if norm_sound.lower() == "any":
        norm_sound = "Thocky"

    norm_budget = (budget or "medium").strip()

    cases_by_layout = {
        "60%": "Tofu60 2.0 Anodized Aluminum Case",
        "65%": "Neo65 Gasket-Mount Aluminum Case",
        "75%": "Rainy75 / MonsGeek M1W V3 Aluminum Case",
        "tkl": "Neo80 / Geonworks Frog TKL Aluminum Case",
        "full": "Keychron Q6 Max Full-Size Aluminum Case",
    }
    switches_by_type = {
        "linear": "Gateron Oil King (55g Linear, Factory Lubed)",
        "tactile": "Gazzew Boba U4T (62g Tactile, Long-Pole)",
        "clicky": "Kailh Box Jade (Thick Click Bar)",
        "silent": "Gazzew Boba U4 Silent Tactile (62g)",
    }
    keycaps_by_sound = {
        "thocky": "Thick 1.6mm Dye-Sub PBT Cherry Profile Keycaps",
        "clacky": "GMK Double-Shot ABS Cherry Profile Keycaps",
        "creamy": "PBTfans Double-Shot PBT Keycaps (with PE Foam)",
        "muted": "OEM Profile Thick PBT Keycaps with O-Rings",
        "silent": "Silent Low-Profile PBT Keycaps",
    }
    price_by_budget = {
        "budget": "$145",
        "low": "$145",
        "medium": "$265",
        "mid": "$265",
        "high": "$420",
        "premium": "$480",
    }

    case_pick = cases_by_layout.get(
        norm_layout.lower(), f"Custom {norm_layout} Gasket-Mount Aluminum Kit"
    )
    switch_pick = switches_by_type.get(
        norm_switch.lower(), f"Custom {norm_switch} Mechanical Switches (x70)"
    )
    keycap_pick = keycaps_by_sound.get(
        norm_sound.lower(), "1.5mm Double-Shot PBT Cherry Profile Keycaps"
    )
    total_price = price_by_budget.get(norm_budget.lower(), "$240")

    return {
        "layout": norm_layout,
        "soundProfile": norm_sound,
        "switchType": norm_switch,
        "budget": norm_budget,
        "intro": f"Recommended {norm_layout} custom build tuned for a {norm_sound.lower()} acoustic profile.",
        "description": (
            f"A balanced {norm_layout} custom keyboard pairing {switch_pick} with a gasket-mount chassis "
            f"to deliver a {norm_sound.lower()} sound signature within a {norm_budget} budget "
            f"(generated locally in mock mode — set LLM_BASE_URL / LLM_API_KEY to use a live LLM)."
        ),
        "totalPrice": total_price,
        "source": "mock",
        "components": {
            "case": case_pick,
            "pcb": f"Hot-Swap {norm_layout} QMK/VIA 1.6mm Non-Flex-Cut PCB",
            "switches": switch_pick,
            "keycaps": keycap_pick,
            "stabilizers": "TX AP Rev 4 Screw-In Stabilizers (Krytox 205g0)",
        },
    }


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "clip_device": device,
            "llm_mode": resolve_llm_mode(),
        }
    )


@app.route("/classify", methods=["POST"])
def classify_image():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    try:
        image = Image.open(io.BytesIO(file.read())).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Invalid image file: {str(e)}"}), 400

    image_tensor = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        image_features = model.encode_image(image_tensor)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        logit_scale = model.logit_scale.exp()
        logits = logit_scale * (image_features @ text_features.T)
        probs = logits.softmax(dim=-1)

    result = {label: float(prob) for label, prob in zip(labels, probs[0])}
    return jsonify(result)


@app.route("/suggest-build", methods=["POST"])
def suggest_build():
    data = request.get_json(silent=True) or {}
    payload = data.get("prompt") if isinstance(data.get("prompt"), dict) else data

    layout = str(payload.get("layout") or "65%")
    switch_type = str(payload.get("switchType") or "tactile")
    sound_profile = str(payload.get("soundProfile") or "thocky")
    budget = str(payload.get("budget") or "medium")

    mode = resolve_llm_mode()
    if mode == "mock":
        return jsonify(
            build_mock_suggestion(layout, switch_type, sound_profile, budget)
        )

    base_url = (LLM_BASE_URL or "https://api.together.xyz/v1").rstrip("/")
    endpoint = f"{base_url}/chat/completions"

    prompt = f"""
You are a mechanical keyboard expert. Suggest a custom keyboard build for:
- Layout: {layout}
- Switch type: {switch_type}
- Sound profile: {sound_profile}
- Budget: {budget}

Ensure all components are compatible and within budget.
Return ONLY a valid JSON object (no markdown, no explanations) with these exact keys:
{{
  "layout": "string",
  "soundProfile": "string",
  "switchType": "string",
  "budget": "string",
  "intro": "string",
  "description": "string",
  "totalPrice": "string",
  "components": {{
    "case": "string",
    "pcb": "string",
    "switches": "string",
    "keycaps": "string",
    "stabilizers": "string"
  }}
}}
""".strip()

    headers = {"Content-Type": "application/json"}
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"

    try:
        upstream = requests.post(
            endpoint,
            headers=headers,
            json={
                "model": LLM_MODEL,
                "messages": [
                    {"role": "system", "content": "You are a keyboard build expert."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.7,
                "max_tokens": 512,
            },
            timeout=60,
        )
    except requests.RequestException as e:
        return jsonify({"error": f"LLM provider request failed: {str(e)}"}), 502

    if not upstream.ok:
        return (
            jsonify(
                {
                    "error": f"LLM provider returned HTTP {upstream.status_code}",
                    "details": upstream.text[:500],
                }
            ),
            502,
        )

    try:
        result = upstream.json()
        raw_response = result["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as e:
        return jsonify({"error": f"Unexpected LLM response structure: {str(e)}"}), 502

    json_match = re.search(r"\{.*\}", raw_response, re.DOTALL)
    if not json_match:
        return jsonify({"error": "No JSON object found in LLM response", "raw": raw_response}), 502

    try:
        parsed = json.loads(json_match.group(0))
        components = parsed.get("components") or {}
        if "swtiches" in components and "switches" not in components:
            components["switches"] = components.pop("swtiches")
        parsed["components"] = components
        parsed["source"] = "llm"
        return jsonify(parsed)
    except Exception as e:
        return jsonify({"error": f"JSON parsing failed: {str(e)}", "raw": raw_response}), 502


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
