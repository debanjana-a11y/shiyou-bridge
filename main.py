import os
import json
import time
from typing import List
import pandas as pd
import gradio as gr
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from google import genai
from google.genai import types
from google.genai.errors import APIError
from dotenv import load_dotenv

load_dotenv()
# ==========================================
# 1. Initialize Client & Auto-Discover Flash Models
# ==========================================
client = genai.Client(api_key=os.getenv('GEMINI_API_KEY'))

available_models = [
    m.name.replace("models/", "")
    for m in client.models.list()
    if "generateContent" in (m.supported_actions or []) and "flash" in m.name
]

def generate(contents, config=None):
    for attempt in range(3):
        try:
            return client.models.generate_content(
                model="gemini-3.8-flash",
                contents=contents,
                config=config
            )
        except APIError as e:
            if e.code in (404, 429, 503):
                time.sleep(1)
            else:
                raise e
        time.sleep(10)

def generate_with_fallback(contents, config=None):
    for attempt in range(3):
        for model_name in available_models:
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config
                )
            except APIError as e:
                if e.code in (404, 429, 503):
                    time.sleep(1)
                else:
                    raise e
        time.sleep(10)
    raise RuntimeError("Google's free tier is currently at capacity. Try again in a few minutes.")

# ==========================================
# 2. Zero-Dependency Japanese BM25 Glossary
# ==========================================
INTERNAL_GLOSSARY = [
    {"jp": "仕訳", "en": "Journal Entry", "note": "Keep exact accounting term; do not translate as 'sorting'."},
    {"jp": "赤伝", "en": "Red Slip (Reversal Entry)", "note": "Internal ERP term for negative correction slip."},
    {"jp": "締日", "en": "Cutoff Date", "note": "Monthly billing closing date."},
    {"jp": "稟議", "en": "Ringi (Approval Workflow)", "note": "Keep 'Ringi' with explanation on first use."},
]

def tokenize_jp(text: str) -> List[str]:
    """Zero-dependency character bigram tokenizer for Japanese BM25."""
    clean_text = "".join(text.split())
    return [clean_text[i:i+2] for i in range(len(clean_text) - 1)] or [clean_text]

tokenized_corpus = [tokenize_jp(item["jp"] + " " + item["note"]) for item in INTERNAL_GLOSSARY]
bm25 = BM25Okapi(tokenized_corpus)

def retrieve_glossary_bm25(query_text: str, top_k: int = 5) -> List[dict]:
    tokenized_query = tokenize_jp(query_text)
    scores = bm25.get_scores(tokenized_query)
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [INTERNAL_GLOSSARY[i] for i in ranked_indices[:top_k] if scores[i] > 0]

# ==========================================
# 3. Structured Output Schemas
# ==========================================
class SpecRowJP(BaseModel):
    item_id: str
    condition_jp: str
    action_jp: str
    intent_summary_jp: str
    confidence: float

class SpecExtractionJP(BaseModel):
    document_summary_jp: str
    rows: List[SpecRowJP]

class SpecRowEN(BaseModel):
    item_id: str
    condition_en: str
    action_en: str
    intent_summary_en: str
    terms_applied: List[str]
    needs_hitl_review: bool

class SpecTranslationEN(BaseModel):
    document_summary_en: str
    rows: List[SpecRowEN]

# ==========================================
# 4. Pipeline Execution Function
# ==========================================
def process_pdf_ui(pdf_file, progress=gr.Progress()):
    if pdf_file is None:
        return "⚠️ Please upload a PDF file first.", pd.DataFrame(), None

    pdf_path = pdf_file.name

    # Step 1-2: Extract Tables from PDF
    progress(0.2, desc="Step 1/4: Extracting tables from PDF...")
    uploaded_pdf = client.files.upload(file=pdf_path)
    while uploaded_pdf.state.name == "PROCESSING":
        time.sleep(2)
        uploaded_pdf = client.files.get(name=uploaded_pdf.name)

    try:
        md_resp = generate(
            contents=[
                uploaded_pdf,
                "Extract all specification tables from this PDF into clean Markdown tables. Preserve Japanese text exactly and unmerge vertically merged cells."
            ],
            config=types.GenerateContentConfig(temperature=0.0)
        )
        md_table = md_resp.text
    finally:
        client.files.delete(name=uploaded_pdf.name)

    # Step 3: BM25 Glossary Retrieval
    progress(0.45, desc="Step 2/4: Matching company glossary via BM25...")
    matched_terms = retrieve_glossary_bm25(md_table, top_k=5)
    glossary_json = json.dumps(matched_terms, ensure_ascii=False, indent=2)

    # Step 4-5: Japanese Intent Extraction
    progress(0.65, desc="Step 3/4: Extracting Japanese intent & rules...")
    jp_prompt = f"""
    Analyze the specification table below and extract each requirement into structured Japanese.
    Use the Company Glossary to understand internal jargon. Do NOT translate to English yet.
    ### Company Glossary:\n{glossary_json}\n### Specification Table:\n{md_table}
    """
    jp_resp = generate(
        contents=jp_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SpecExtractionJP,
            temperature=0.1,
        )
    )
    jp_spec = SpecExtractionJP.model_validate_json(jp_resp.text)

    # Step 6-8: Controlled English Translation
    progress(0.85, desc="Step 4/4: Translating to English & flagging HITL items...")
    en_prompt = f"""
    Translate the structured Japanese specification into engineering English.
    Strictly enforce the Company Glossary terms. Set `needs_hitl_review` to true if confidence < 0.85 or jargon is ambiguous.
    ### Company Glossary:\n{glossary_json}\n### Japanese Spec:\n{jp_spec.model_dump_json(indent=2)}
    """
    en_resp = generate(
        contents=en_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SpecTranslationEN,
            temperature=0.1,
        )
    )
    en_spec = SpecTranslationEN.model_validate_json(en_resp.text)

    # Format Outputs for UI
    summary_md = f"### 📄 Document Summary\n{en_spec.document_summary_en}"

    rows_data = []
    for r in en_spec.rows:
        rows_data.append({
            "ID": r.item_id,
            "HITL Review": "⚠️ Review" if r.needs_hitl_review else "✅ OK",
            "Condition (EN)": r.condition_en,
            "Action (EN)": r.action_en,
            "Business Intent": r.intent_summary_en,
            "Glossary Terms": ", ".join(r.terms_applied) if r.terms_applied else "-"
        })
    df = pd.DataFrame(rows_data)

    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)
    output_json_path = os.path.join(output_dir, "translated_spec.json")
    with open(output_json_path, "w", encoding="utf-8") as f:
        f.write(en_spec.model_dump_json(indent=2))

    progress(1.0, desc="Done!")
    return summary_md, df, output_json_path

# ==========================================
# 5. Build Gradio Interface
# ==========================================
with gr.Blocks(theme=gr.themes.Soft(), title="JP → EN Spec Translator") as demo:
    gr.Markdown("# 🇯🇵 → 🇬🇧 Japanese Specification Extractor & Translator")
    gr.Markdown("Upload a Japanese technical specification PDF to extract structured rules, apply BM25 domain terminology, and flag uncertain rows for HITL review.")

    with gr.Row():
        with gr.Column(scale=1):
            pdf_input = gr.File(label="Upload Japanese Specification (PDF)", file_types=[".pdf"])
            run_btn = gr.Button("Extract & Translate", variant="primary")
            json_download = gr.File(label="Download Structured JSON")

        with gr.Column(scale=3):
            summary_output = gr.Markdown("### 📄 Document Summary\n*Upload a PDF and click Extract & Translate to begin.*")
            table_output = gr.Dataframe(
                label="Translated Specification Rows",
                wrap=True,
                interactive=True
            )

    run_btn.click(
        fn=process_pdf_ui,
        inputs=[pdf_input],
        outputs=[summary_output, table_output, json_download]
    )

demo.launch(share=True, debug=True)
