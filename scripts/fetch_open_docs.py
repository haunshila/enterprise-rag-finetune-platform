from __future__ import annotations

import json
from pathlib import Path

import httpx

BASE_RAW = Path("data/raw")
ADR_DIR = Path("docs/adr")

CORPUS = [
    # --- Restricted: Security & Compliance (OWASP GenAI LLM Top 10 2026) ---
    {
        "doc_id": f"owasp_{name.split('_')[0].lower()}",
        "folder": "security",
        "filename": name,
        "allowed_roles": ["security", "admin"],
        "url": f"https://raw.githubusercontent.com/GenAI-Security-Project/GenAI-LLM-Top10/main/2026/final/{name}",
    }
    for name in [
        "LLM00_Preface.md",
        "LLM01_PromptInjection.md",
        "LLM02_SensitiveInformationDisclosure.md",
        "LLM03_ExcessiveAgency.md",
        "LLM04_SupplyChain.md",
        "LLM05_DataModelPoisoning.md",
        "LLM06_UnboundedConsumption.md",
        "LLM07_Misinformation.md",
        "LLM08_HiddenContextExposure.md",
        "LLM09_VectorAndEmbeddingWeaknesses.md",
        "LLM10_ImproperOutputHandling.md",
    ]
] + [
    # --- Restricted: Platform & ML Engineering ---
    {
        "doc_id": "eng_fastapi_security_index",
        "folder": "engineering",
        "filename": "fastapi_security_index.md",
        "allowed_roles": ["engineering", "admin"],
        "url": "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/security/index.md",
    },
    {
        "doc_id": "eng_fastapi_oauth2_jwt",
        "folder": "engineering",
        "filename": "fastapi_oauth2_jwt.md",
        "allowed_roles": ["engineering", "admin"],
        "url": "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/security/oauth2-jwt.md",
    },
    {
        "doc_id": "eng_fastapi_middleware",
        "folder": "engineering",
        "filename": "fastapi_middleware.md",
        "allowed_roles": ["engineering", "admin"],
        "url": "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/middleware.md",
    },
    {
        "doc_id": "eng_fastapi_deploy_concepts",
        "folder": "engineering",
        "filename": "fastapi_deploy_concepts.md",
        "allowed_roles": ["engineering", "admin"],
        "url": "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/deployment/concepts.md",
    },
    {
        "doc_id": "eng_fastapi_deploy_docker",
        "folder": "engineering",
        "filename": "fastapi_deploy_docker.md",
        "allowed_roles": ["engineering", "admin"],
        "url": "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/deployment/docker.md",
    },
    {
        "doc_id": "eng_fastapi_server_workers",
        "folder": "engineering",
        "filename": "fastapi_server_workers.md",
        "allowed_roles": ["engineering", "admin"],
        "url": "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/deployment/server-workers.md",
    },
    {
        "doc_id": "eng_mlx_lm_readme",
        "folder": "engineering",
        "filename": "mlx_lm_readme.md",
        "allowed_roles": ["engineering", "admin"],
        "url": "https://raw.githubusercontent.com/ml-explore/mlx-lm/main/README.md",
    },
    {
        "doc_id": "eng_mlx_lm_lora",
        "folder": "engineering",
        "filename": "mlx_lm_lora.md",
        "allowed_roles": ["engineering", "admin"],
        "url": "https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/LORA.md",
    },
    # --- Public: General Reference ---
    {
        "doc_id": "pub_fastapi_overview",
        "folder": "public",
        "filename": "fastapi_overview.md",
        "allowed_roles": ["public", "engineering", "security", "admin"],
        "url": "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/index.md",
    },
    {
        "doc_id": "pub_fastapi_benchmarks",
        "folder": "public",
        "filename": "fastapi_benchmarks.md",
        "allowed_roles": ["public", "engineering", "security", "admin"],
        "url": "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/benchmarks.md",
    },
    {
        "doc_id": "pub_fastapi_project_gen",
        "folder": "public",
        "filename": "fastapi_project_generation.md",
        "allowed_roles": ["public", "engineering", "security", "admin"],
        "url": "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/project-generation.md",
    },
]

ADR_TEMPLATE_URL = (
    "https://raw.githubusercontent.com/adr/madr/develop/template/adr-template.md"
)


def main() -> None:
    manifest: list[dict] = []
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for item in CORPUS:
            target = BASE_RAW / item["folder"] / item["filename"]
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                resp = client.get(item["url"])
                resp.raise_for_status()
                target.write_text(resp.text, encoding="utf-8")
                manifest.append(
                    {
                        "doc_id": item["doc_id"],
                        "path": str(target),
                        "allowed_roles": item["allowed_roles"],
                        "source_url": item["url"],
                    }
                )
                print(f"[OK] {target}")
            except httpx.HTTPError as exc:
                print(f"[SKIP] {item['url']} -> {exc}")

        ADR_DIR.mkdir(parents=True, exist_ok=True)
        adr_resp = client.get(ADR_TEMPLATE_URL)
        adr_resp.raise_for_status()
        (ADR_DIR / "adr-template.md").write_text(adr_resp.text, encoding="utf-8")
        print(f"[OK] {ADR_DIR / 'adr-template.md'}")

    manifest_path = BASE_RAW / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved {len(manifest)} documents and manifest to {manifest_path}")


if __name__ == "__main__":
    main()