#!/usr/bin/env python3
"""Two-stage provenance-preserving LLM extraction pipeline for Assay-Aware BindingDB.

Stage 1 (Evidence Extraction):
    Retrieves verbatim experimental protocol passages from the full-text article
    (and supplementary materials / cited methods papers) given a BindingDB assay
    description.

Stage 2 (Schema-Guided JSON Synthesis):
    Maps the verbatim extracted evidence passages into the assay-specific JSON
    schema (`extraction/schemas/{itc,spr,rba,fpa}.json`) with canonical units
    and strict null handling, followed by schema compliance validation.

Supports three interchangeable generation backends:
  - `anthropic`: Anthropic Messages API (Claude models, as used in the manuscript;
                 requires `ANTHROPIC_API_KEY`).
  - `openai`:    OpenAI-compatible HTTP inference servers (e.g., vLLM; `--api-base`).
  - `local`:     Local Hugging Face Transformers causal/multimodal LLM (`--device`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib import request

from validate_schema import validate_record

ROOT = Path(__file__).resolve().parent
ASSAY_NAMES = {
    "itc": "Isothermal Titration Calorimetry",
    "spr": "Surface Plasmon Resonance",
    "rba": "Radioligand Binding Assay",
    "fpa": "Fluorescence Polarization / Anisotropy Assay",
}


def strip_json_fences(text: str) -> str:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    if m:
        return m.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


def call_anthropic(
    prompt: str,
    model: str,
    api_key: str | None = None,
    max_tokens: int = 4096,
    temperature: float = 0.0,
) -> str:
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY environment variable is required for --backend anthropic")
    url = "https://api.anthropic.com/v1/messages"
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    headers = {
        "Content-Type": "application/json",
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
    }
    req = request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    parts = [blk.get("text", "") for blk in data.get("content", []) if blk.get("type") == "text"]
    return "\n".join(parts)


def call_openai_compatible(
    prompt: str,
    model: str,
    base_url: str,
    api_key: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


class LocalQwenBackend:
    """Local Transformers backend for Qwen3.5 / Qwen2.5 text generation."""

    def __init__(self, model_name: str = "Qwen/Qwen3.5-27B", device: str = "cuda:0") -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        try:
            from transformers import AutoModelForImageTextToText
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_name, torch_dtype=torch.bfloat16, device_map={"": device}
            )
        except Exception:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=torch.bfloat16, device_map={"": device}
            )
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 2048) -> str:
        import torch

        messages = [{"role": "user", "content": prompt}]
        try:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        enc = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tokenizer.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True)


def run_two_step_extraction(
    assay: str,
    paper_text: str,
    assay_description: str,
    generate_fn,
    pmid: int | str | None = None,
) -> dict[str, Any]:
    """Execute Stage 1 (evidence extraction) and Stage 2 (JSON synthesis) for one entry."""
    schema_path = ROOT / "schemas" / f"{assay}.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    stage1_tpl = (ROOT / "prompts" / "evidence_extraction.txt").read_text(encoding="utf-8")
    stage2_tpl = (ROOT / "prompts" / "json_synthesis.txt").read_text(encoding="utf-8")

    # Stage 1: Verbatim evidence extraction
    p1 = stage1_tpl.format(
        assay_full_name=ASSAY_NAMES[assay],
        assay_code=assay.upper(),
        assay_description=assay_description,
    ) + f"\n\n=== FULL-TEXT ARTICLE ===\n{paper_text}\n=== END ARTICLE ===\n"
    raw1 = generate_fn(p1)
    stage1 = json.loads(strip_json_fences(raw1))
    paragraphs = stage1.get("original_paragraph") or {}
    if not paragraphs:
        return {
            "original_paragraph": {},
            "references_previous": stage1.get("references_previous", "none"),
            "structured_description": None,
            "schema_valid": True,
            "schema_errors": [],
        }

    combined = "\n\n".join(f"[{k}]\n{v}" for k, v in paragraphs.items())

    # Stage 2: Schema-guided JSON synthesis
    p2 = stage2_tpl.format(
        assay_full_name=ASSAY_NAMES[assay],
        assay_code=assay.upper(),
        assay_description=assay_description,
        extracted_paragraph=combined,
        schema_json=json.dumps(schema, indent=2),
    )
    raw2 = generate_fn(p2)
    stage2 = json.loads(strip_json_fences(raw2))
    sd = stage2.get("structured_description")
    if isinstance(sd, dict) and pmid is not None and "pmid" not in sd:
        sd_to_validate = {"pmid": str(pmid), **sd}
    else:
        sd_to_validate = sd
    errors = [] if sd is None else validate_record(sd_to_validate, schema)

    return {
        "original_paragraph": paragraphs,
        "references_previous": stage1.get("references_previous", "none"),
        "structured_description": sd if not errors else None,
        "schema_valid": len(errors) == 0,
        "schema_errors": errors,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assay", required=True, choices=list(ASSAY_NAMES))
    ap.add_argument("--input-jsonl", type=Path, required=True, help="JSONL with reactant_set_id, pmid, DESCRIPTION, paper_text")
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--backend", choices=["anthropic", "openai", "local"], default="anthropic")
    ap.add_argument("--model", required=True, help="Model identifier (e.g. Claude model ID, vLLM model name, or HF repo)")
    ap.add_argument("--api-base", default=None, help="OpenAI-compatible base URL (required for --backend openai)")
    ap.add_argument("--device", default="cuda:0", help="Torch device for --backend local")
    ap.add_argument("--strip-evidence", action="store_true", help="Drop original_paragraph from output for public release")
    args = ap.parse_args()

    if args.backend == "anthropic":
        gen = lambda prompt: call_anthropic(prompt, model=args.model)
    elif args.backend == "openai":
        if not args.api_base:
            ap.error("--api-base is required when --backend openai")
        api_key = os.environ.get("OPENAI_API_KEY")
        gen = lambda prompt: call_openai_compatible(prompt, model=args.model, base_url=args.api_base, api_key=api_key)
    else:
        backend = LocalQwenBackend(model_name=args.model, device=args.device)
        gen = backend.generate

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_ok = n_total = 0
    with args.input_jsonl.open("r", encoding="utf-8") as fin, args.out_jsonl.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            item = json.loads(line)
            n_total += 1
            res = run_two_step_extraction(
                assay=args.assay,
                paper_text=item["paper_text"],
                assay_description=item.get("DESCRIPTION", ""),
                generate_fn=gen,
                pmid=item.get("pmid"),
            )
            out = {
                "reactant_set_id": item["reactant_set_id"],
                "pmid": item["pmid"],
                "structured_description": res["structured_description"],
            }
            if not args.strip_evidence:
                out["original_paragraph"] = res["original_paragraph"]
                out["references_previous"] = res["references_previous"]
            if res["structured_description"] is not None:
                n_ok += 1
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(f"[extract] {args.assay.upper()}: extracted {n_ok}/{n_total} valid structured descriptions -> {args.out_jsonl}")


if __name__ == "__main__":
    main()
