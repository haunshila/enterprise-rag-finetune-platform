from __future__ import annotations

import json
from pathlib import Path

OUT_PATH = Path("eval/rag_questions.jsonl")

QUESTIONS: list[dict] = [
    # --- 15 Security (OWASP LLM Top 10) ---
    {"id": "q01", "role": "security", "category": "exact_id", "query": "What is LLM01 Prompt Injection and how does it occur?", "expected_doc_id": "owasp_llm01", "answerable": True},
    {"id": "q02", "role": "security", "category": "exact_id", "query": "How do you mitigate indirect prompt injection in LLM01?", "expected_doc_id": "owasp_llm01", "answerable": True},
    {"id": "q03", "role": "security", "category": "exact_id", "query": "What risks are covered under LLM02 Sensitive Information Disclosure?", "expected_doc_id": "owasp_llm02", "answerable": True},
    {"id": "q04", "role": "security", "category": "semantic", "query": "How can organizations prevent models from leaking confidential training or RAG data?", "expected_doc_id": "owasp_llm02", "answerable": True},
    {"id": "q05", "role": "security", "category": "exact_id", "query": "Explain excessive permissions and autonomy risks in LLM03 Excessive Agency.", "expected_doc_id": "owasp_llm03", "answerable": True},
    {"id": "q06", "role": "security", "category": "exact_id", "query": "What are the main vulnerabilities in LLM04 Supply Chain?", "expected_doc_id": "owasp_llm04", "answerable": True},
    {"id": "q07", "role": "security", "category": "exact_id", "query": "How does LLM05 Data and Model Poisoning affect fine-tuned LLMs?", "expected_doc_id": "owasp_llm05", "answerable": True},
    {"id": "q08", "role": "security", "category": "exact_id", "query": "What causes denial of wallet or resource exhaustion in LLM06 Unbounded Consumption?", "expected_doc_id": "owasp_llm06", "answerable": True},
    {"id": "q09", "role": "security", "category": "exact_id", "query": "How does LLM07 Misinformation define hallucinations and overreliance?", "expected_doc_id": "owasp_llm07", "answerable": True},
    {"id": "q10", "role": "security", "category": "exact_id", "query": "What is covered by LLM08 Hidden Context Exposure?", "expected_doc_id": "owasp_llm08", "answerable": True},
    {"id": "q11", "role": "security", "category": "exact_id", "query": "How do you mitigate LLM09 Vector and Embedding Weaknesses in RAG?", "expected_doc_id": "owasp_llm09", "answerable": True},
    {"id": "q12", "role": "security", "category": "semantic", "query": "Why is access control important for shared multi-tenant vector databases?", "expected_doc_id": "owasp_llm09", "answerable": True},
    {"id": "q13", "role": "security", "category": "exact_id", "query": "What are the risks of LLM10 Improper Output Handling?", "expected_doc_id": "owasp_llm10", "answerable": True},
    {"id": "q14", "role": "security", "category": "semantic", "query": "Why should LLM output be sanitized before passing it to SQL or shell tools?", "expected_doc_id": "owasp_llm10", "answerable": True},
    {"id": "q15", "role": "security", "category": "exact_id", "query": "What is the scope described in the OWASP LLM00 Preface?", "expected_doc_id": "owasp_llm00", "answerable": True},
    # --- 15 Engineering (FastAPI Security/Deployment + MLX-LM) ---
    {"id": "q16", "role": "engineering", "category": "semantic", "query": "How does FastAPI support OAuth2 with Password and Bearer JWT tokens?", "expected_doc_id": "eng_fastapi_oauth2_jwt", "answerable": True},
    {"id": "q17", "role": "engineering", "category": "semantic", "query": "How are passwords hashed and verified in the FastAPI JWT tutorial?", "expected_doc_id": "eng_fastapi_oauth2_jwt", "answerable": True},
    {"id": "q18", "role": "engineering", "category": "semantic", "query": "What security utilities are introduced in FastAPI's security overview?", "expected_doc_id": "eng_fastapi_security_index", "answerable": True},
    {"id": "q19", "role": "engineering", "category": "semantic", "query": "How do you write custom HTTP middleware in FastAPI to measure request process time?", "expected_doc_id": "eng_fastapi_middleware", "answerable": True},
    {"id": "q20", "role": "engineering", "category": "semantic", "query": "What deployment concepts matter when running FastAPI in production?", "expected_doc_id": "eng_fastapi_deploy_concepts", "answerable": True},
    {"id": "q21", "role": "engineering", "category": "semantic", "query": "How should you structure a Dockerfile for a FastAPI application?", "expected_doc_id": "eng_fastapi_deploy_docker", "answerable": True},
    {"id": "q22", "role": "engineering", "category": "semantic", "query": "Why does FastAPI recommend using a single process per container in Kubernetes?", "expected_doc_id": "eng_fastapi_deploy_docker", "answerable": True},
    {"id": "q23", "role": "engineering", "category": "semantic", "query": "When should you use multiple server workers with FastAPI?", "expected_doc_id": "eng_fastapi_server_workers", "answerable": True},
    {"id": "q24", "role": "engineering", "category": "exact_id", "query": "How do you run mlx_lm.lora with a YAML config file?", "expected_doc_id": "eng_mlx_lm_lora", "answerable": True},
    {"id": "q25", "role": "engineering", "category": "exact_id", "query": "How does grad_checkpoint help reduce memory during MLX fine-tuning?", "expected_doc_id": "eng_mlx_lm_lora", "answerable": True},
    {"id": "q26", "role": "engineering", "category": "exact_id", "query": "What JSONL format does mlx_lm LoRA expect for train valid and test data?", "expected_doc_id": "eng_mlx_lm_lora", "answerable": True},
    {"id": "q27", "role": "engineering", "category": "exact_id", "query": "How do you evaluate a fine-tuned adapter with mlx_lm.lora --test?", "expected_doc_id": "eng_mlx_lm_lora", "answerable": True},
    {"id": "q28", "role": "engineering", "category": "exact_id", "query": "What is mlx_lm.server used for in MLX-LM?", "expected_doc_id": "eng_mlx_lm_readme", "answerable": True},
    {"id": "q29", "role": "engineering", "category": "exact_id", "query": "How do you install and generate text with mlx-lm on Apple Silicon?", "expected_doc_id": "eng_mlx_lm_readme", "answerable": True},
    {"id": "q30", "role": "engineering", "category": "exact_id", "query": "How do you convert or quantize a Hugging Face model using mlx_lm?", "expected_doc_id": "eng_mlx_lm_readme", "answerable": True},
    # --- 10 Public (FastAPI Overview, Benchmarks, Project Generation) ---
    {"id": "q31", "role": "public", "category": "semantic", "query": "What are the key features of FastAPI?", "expected_doc_id": "pub_fastapi_overview", "answerable": True},
    {"id": "q32", "role": "public", "category": "semantic", "query": "Which two major libraries is FastAPI built on top of?", "expected_doc_id": "pub_fastapi_overview", "answerable": True},
    {"id": "q33", "role": "public", "category": "semantic", "query": "How does FastAPI generate automatic interactive API documentation?", "expected_doc_id": "pub_fastapi_overview", "answerable": True},
    {"id": "q34", "role": "public", "category": "semantic", "query": "What OpenAPI and JSON Schema standards does FastAPI support?", "expected_doc_id": "pub_fastapi_overview", "answerable": True},
    {"id": "q35", "role": "public", "category": "semantic", "query": "How does FastAPI compare in TechEmpower performance benchmarks?", "expected_doc_id": "pub_fastapi_benchmarks", "answerable": True},
    {"id": "q36", "role": "public", "category": "semantic", "query": "Why do benchmarks show FastAPI performance depends on Starlette and Uvicorn?", "expected_doc_id": "pub_fastapi_benchmarks", "answerable": True},
    {"id": "q37", "role": "public", "category": "semantic", "query": "What is the official full-stack FastAPI project generator template?", "expected_doc_id": "pub_fastapi_project_gen", "answerable": True},
    {"id": "q38", "role": "public", "category": "semantic", "query": "What features are included in the FastAPI full-stack template?", "expected_doc_id": "pub_fastapi_project_gen", "answerable": True},
    {"id": "q39", "role": "public", "category": "semantic", "query": "How do you install FastAPI with standard optional dependencies?", "expected_doc_id": "pub_fastapi_overview", "answerable": True},
    {"id": "q40", "role": "public", "category": "semantic", "query": "Does FastAPI support async def path operations?", "expected_doc_id": "pub_fastapi_overview", "answerable": True},
    # --- 10 Unanswerable / Out-of-Domain (Circuit-Breaker Probes) ---
    {"id": "q41", "role": "public", "category": "unanswerable", "query": "What is the company paid parental leave policy in days?", "expected_doc_id": None, "answerable": False},
    {"id": "q42", "role": "public", "category": "unanswerable", "query": "What is the recipe for chocolate chip cookies?", "expected_doc_id": None, "answerable": False},
    {"id": "q43", "role": "public", "category": "unanswerable", "query": "Who won the 2026 FIFA World Cup final?", "expected_doc_id": None, "answerable": False},
    {"id": "q44", "role": "public", "category": "unanswerable", "query": "What is the current weather forecast in Tokyo tomorrow?", "expected_doc_id": None, "answerable": False},
    {"id": "q45", "role": "public", "category": "unanswerable", "query": "How do I configure Oracle RAC cluster failover on Windows Server?", "expected_doc_id": None, "answerable": False},
    {"id": "q46", "role": "security", "category": "unanswerable", "query": "What is the corporate travel per diem allowance for Europe?", "expected_doc_id": None, "answerable": False},
    {"id": "q47", "role": "security", "category": "unanswerable", "query": "How do I bake sourdough bread from a starter?", "expected_doc_id": None, "answerable": False},
    {"id": "q48", "role": "engineering", "category": "unanswerable", "query": "What is the exact price of Apple stock today?", "expected_doc_id": None, "answerable": False},
    {"id": "q49", "role": "engineering", "category": "unanswerable", "query": "How do I replace the brake pads on a Honda Civic?", "expected_doc_id": None, "answerable": False},
    {"id": "q50", "role": "public", "category": "unanswerable", "query": "Explain LLM01 prompt injection and LLM09 vector weaknesses?", "expected_doc_id": None, "answerable": False},
]


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        for row in QUESTIONS:
            fh.write(json.dumps(row) + "\n")
    print(f"Wrote {len(QUESTIONS)} evaluation questions to {OUT_PATH}")


if __name__ == "__main__":
    main()
