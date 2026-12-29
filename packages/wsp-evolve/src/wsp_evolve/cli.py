"""Command-line interface (`wsp`) for wsp-evolve."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from wsp_evolve.catalog import list_catalog_recipes, resolve_recipe_ref, validate_recipe_bundle
from wsp_evolve.core import (
    cache_donor_basis,
    check_compatibility,
    compile_delta,
    generate_spectrum_matched_randctrl,
    resolve_model_dir,
)
from wsp_evolve.evoswarm_bridge import scaffold_evoswarm_project
from wsp_evolve.exporters import get_exporter
from wsp_evolve.proxy import (
    CartridgeProxyServer,
    CartridgeResolver,
    load_proxy_config,
)
from wsp_evolve.publishers import publish_cartridge
from wsp_evolve.schema import load_scorecard


def _cmd_check(args: argparse.Namespace) -> int:
    report = check_compatibility(args.base, args.donors, topk=args.topk, device=args.device)
    print(f"Base: {report.base_id} (arch={report.arch_family}, auto_lora_dtype={report.recommended_lora_dtype})")
    for d in report.donors:
        tag = d.verdict.upper()
        print(
            f"  [{tag:6s}] {d.donor_id}: rel_fro={d.mean_rel_fro*100:.4f}% "
            f"embed={d.embed_mean_rel_fro*100:.4f}% lm_head={d.lm_head_mean_rel_fro*100:.4f}% "
            f"stable_rank={d.mean_stable_rank:.2f} top16={d.mean_top16_energy*100:.1f}%"
        )
        for r in d.reasons:
            print(f"           - {r}")
    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"Saved report -> {out_p}")
    return 0 if report.overall_verdict != "red" else 2


def _cmd_cache_basis(args: argparse.Namespace) -> int:
    out = cache_donor_basis(
        base_model=args.base,
        donor_model=args.donor,
        out_dir=args.out,
        rank=args.rank,
        device=args.device,
        force=args.force,
    )
    print(f"Cached top-{args.rank} SVD basis -> {out}")
    return 0


def _resolve_catalog(args: argparse.Namespace) -> str | None:
    raw = getattr(args, "catalog", "") or os.environ.get("WSP_CATALOG", "")
    return raw.strip() or None


def _cmd_list_recipes(args: argparse.Namespace) -> int:
    entries = list_catalog_recipes(catalog=_resolve_catalog(args))
    if not entries:
        print("No bundled recipes found.")
        return 0
    print(f"{'SLUG':44s} {'RANK':>4s} {'DONORS':>6s} {'GATE':>10s}")
    print("-" * 68)
    for e in entries:
        if e.scorecard is None:
            gate = "unscored"
        else:
            fails = e.scorecard.verify_scorecard_gates(e.recipe)
            gate = "PASS" if not fails else "PRESET"
        print(f"{e.slug:44s} {e.recipe.max_rank:4d} {len(e.recipe.donors):6d} {gate:>10s}")
    return 0


def _cmd_validate_recipe(args: argparse.Namespace) -> int:
    recipe, sc, failures = validate_recipe_bundle(
        args.recipe,
        scorecard_path=args.scorecard,
        require_scorecard_gates=args.require_scorecard_gates,
        catalog=_resolve_catalog(args),
    )
    print(f"Schema OK: {recipe.slug} (sha256={recipe.canonical_sha256()[:12]}, donors={len(recipe.donors)}, max_rank={recipe.max_rank})")
    if sc is not None:
        if failures:
            print(f"Scorecard gates: NOT MET ({'; '.join(failures)})")
        else:
            print("Scorecard gates: PASS")
    return 0


def _parse_donor_basis_args(items: list[str] | None) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Expected name=path for --donor-basis, got {item!r}.")
        k, v = item.split("=", 1)
        out[k.strip()] = Path(v.strip())
    return out


def _cmd_build(args: argparse.Namespace) -> int:
    entry = resolve_recipe_ref(args.recipe, catalog=_resolve_catalog(args))
    recipe = entry.recipe
    donor_bases = _parse_donor_basis_args(args.donor_basis)

    if args.bases_dir:
        broot = Path(args.bases_dir)
        for d in recipe.donors:
            if d.name not in donor_bases:
                direct = broot / d.name
                matches = sorted(broot.glob(f"*{d.name}*"))
                if direct.is_dir() and (direct / "svd_basis.safetensors").exists():
                    donor_bases[d.name] = direct
                elif matches:
                    donor_bases[d.name] = matches[0]

    delta = compile_delta(recipe, donor_bases, device=args.device)
    if args.randctrl_seed is not None:
        delta = generate_spectrum_matched_randctrl(delta, seed=args.randctrl_seed)

    exporter = get_exporter(args.format)
    export_kwargs: dict[str, object] = {}
    if args.format == "peft":
        export_dtype = args.lora_dtype if args.lora_dtype != "auto" else delta.lora_dtype
        export_kwargs["lora_dtype"] = export_dtype
    elif args.format == "merged":
        base_dir = resolve_model_dir(args.base_dir or recipe.base_model.model_id)
        export_dtype = args.lora_dtype if args.lora_dtype != "auto" else "fp32"
        export_kwargs["base_dir"] = base_dir
        export_kwargs["out_dtype"] = export_dtype
        export_kwargs["allow_ulp_loss"] = args.allow_ulp_loss
    elif args.format == "gguf":
        export_dtype = args.lora_dtype if args.lora_dtype != "auto" else delta.lora_dtype
        export_kwargs["lora_dtype"] = export_dtype
        if args.gguf_arch:
            export_kwargs["arch_name"] = args.gguf_arch
        if args.base_dir:
            export_kwargs["base_dir"] = resolve_model_dir(args.base_dir)
    else:
        export_dtype = delta.lora_dtype

    out = exporter.export(delta, args.out, **export_kwargs)
    print(f"Exported {args.format} cartridge ({delta.name}, r={delta.effective_rank}, dtype={export_dtype}) -> {out}")
    return 0


def _cmd_init_evoswarm(args: argparse.Namespace) -> int:
    entry = resolve_recipe_ref(args.recipe, catalog=_resolve_catalog(args))
    out = scaffold_evoswarm_project(args.out_dir, entry.recipe, vllm_url=args.vllm_url)
    print(f"Scaffolded EvoSwarm + Legion multi-cartridge workspace -> {out}")
    return 0


def _cmd_push(args: argparse.Namespace) -> int:
    recipe = None
    scorecard = None
    if args.recipe:
        entry = resolve_recipe_ref(args.recipe, catalog=_resolve_catalog(args))
        recipe = entry.recipe
        scorecard = entry.scorecard
    if args.scorecard:
        scorecard = load_scorecard(args.scorecard)

    res = publish_cartridge(
        args.cartridge,
        args.target,
        provider=args.to,
        tag=args.tag,
        private=args.private,
        token=args.token,
        revision=args.revision,
        commit_message=args.commit_message,
        endpoint_url=args.endpoint_url,
        region=args.region,
        scorecard=scorecard,
        recipe=recipe,
        generate_card=not args.no_card,
        dry_run=args.dry_run,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        prefix = "[dry-run] " if res.dry_run else ""
        print(
            f"{prefix}Published via {res.provider} -> {res.url} "
            f"({len(res.files)} files)"
        )
    return 0


def _cmd_proxy(args: argparse.Namespace) -> int:
    import signal
    import threading

    cfg = load_proxy_config(args.config)
    if args.max_cartridge_mb <= 0:
        raise ValueError(f"--max-cartridge-mb must be > 0, got {args.max_cartridge_mb}.")
    max_bytes = int(args.max_cartridge_mb * 1024 * 1024)
    admin_token = (args.admin_token or os.environ.get("WSP_PROXY_ADMIN_TOKEN", "")).strip()
    allowed_roots = tuple(Path(p).resolve() for p in (args.allow_local_root or []))
    resolver = CartridgeResolver(
        args.cache_dir,
        bases_dir=args.bases_dir or None,
        catalog=_resolve_catalog(args),
        max_cartridge_bytes=max_bytes,
        device=args.device,
        allowed_local_roots=allowed_roots,
    )
    stop_event = threading.Event()

    def _handle_stop(_signum: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    otel_endpoint = (args.otel_endpoint or "").strip() or None
    events_jsonl = (args.events_jsonl or "").strip() or None

    with CartridgeProxyServer(
        cfg,
        resolver,
        host=args.host,
        port=args.port,
        admin_host=args.admin_host,
        admin_port=args.admin_port,
        admin_token=admin_token,
        allow_remote_admin=args.allow_remote_admin,
        events_jsonl=events_jsonl,
        otel_endpoint=otel_endpoint,
    ) as srv:
        print(f"wsp proxy listening on {srv.url} (admin: {srv.admin_url})", flush=True)
        stop_event.wait()
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="wsp", description="Zero-training Weight-Space Programming CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="Run streaming ABI and spectral compatibility gate.")
    p_chk.add_argument("base", help="Base model path or Hugging Face repo ID.")
    p_chk.add_argument("donors", nargs="+", help="One or more donor checkpoint paths or HF repo IDs.")
    p_chk.add_argument("--topk", type=int, default=64)
    p_chk.add_argument("--device", default="auto")
    p_chk.add_argument("--json", default="", help="Optional output JSON report path.")
    p_chk.set_defaults(func=_cmd_check)

    p_cb = sub.add_parser("cache-basis", help="Cache top-k SVD basis for a base->donor pair.")
    p_cb.add_argument("--base", required=True)
    p_cb.add_argument("--donor", required=True)
    p_cb.add_argument("--out", required=True)
    p_cb.add_argument("--rank", type=int, default=64)
    p_cb.add_argument("--device", default="auto")
    p_cb.add_argument("--force", action="store_true")
    p_cb.set_defaults(func=_cmd_cache_basis)

    _catalog_help = (
        "Catalog source: bundled default, local dir/catalog.json, "
        "github:owner/repo[@ref][:subdir], or http(s):// URL (env: WSP_CATALOG)."
    )

    p_ls = sub.add_parser("list-recipes", help="List recipes from a catalog (defaults to bundled recipes/).")
    p_ls.add_argument("--catalog", default="", help=_catalog_help)
    p_ls.set_defaults(func=_cmd_list_recipes)

    p_val = sub.add_parser("validate-recipe", help="Validate recipe YAML and optional scorecard JSON.")
    p_val.add_argument("recipe", help="Recipe slug, local path, or http(s):// URL.")
    p_val.add_argument("--catalog", default="", help=_catalog_help)
    p_val.add_argument("--scorecard", default=None)
    p_val.add_argument(
        "--require-scorecard-gates",
        action="store_true",
        help="Fail unless scorecard.json passes all catalog scorecard gates.",
    )
    p_val.set_defaults(func=_cmd_validate_recipe)

    p_bld = sub.add_parser("build", help="Compile a recipe into a PEFT LoRA, GGUF LoRA, or merged checkpoint.")
    p_bld.add_argument("recipe", help="Recipe slug, local path, or http(s):// URL.")
    p_bld.add_argument("--catalog", default="", help=_catalog_help)
    p_bld.add_argument("--out", required=True)
    p_bld.add_argument("--donor-basis", action="append", help="Mapping name=basis_dir (repeatable).")
    p_bld.add_argument("--bases-dir", default="", help="Directory to auto-match donor basis subdirectories.")
    p_bld.add_argument("--format", choices=("peft", "merged", "gguf"), default="peft")
    p_bld.add_argument(
        "--base-dir",
        default="",
        help="Base model directory (required for --format merged if not local, and for --format gguf on llama-family RoPE permutation).",
    )
    p_bld.add_argument(
        "--gguf-arch",
        default="",
        help="Optional llama.cpp architecture override for --format gguf (e.g. qwen2, llama, gemma2, phi3).",
    )
    p_bld.add_argument("--lora-dtype", choices=("auto", "fp16", "bf16", "fp32"), default="auto")
    p_bld.add_argument("--device", default="auto")
    p_bld.add_argument("--randctrl-seed", type=int, default=None)
    p_bld.add_argument("--allow-ulp-loss", action="store_true")
    p_bld.set_defaults(func=_cmd_build)

    p_evo = sub.add_parser("init-evoswarm", help="Scaffold a 1:1 EvoSwarm + Legion multi-cartridge project.")
    p_evo.add_argument("out_dir")
    p_evo.add_argument("--recipe", default="r1-distill-qwen-1.5b/oe-tapered-safe-r16")
    p_evo.add_argument("--catalog", default="", help=_catalog_help)
    p_evo.add_argument("--vllm-url", default="http://localhost:8000/v1")
    p_evo.set_defaults(func=_cmd_init_evoswarm)

    p_push = sub.add_parser(
        "push",
        help="Publish a compiled cartridge to Hugging Face, GitHub Releases, or S3.",
    )
    p_push.add_argument("cartridge", help="Path to a cartridge directory or single .gguf file.")
    p_push.add_argument(
        "target",
        help="Destination URI (hf://owner/repo, github://owner/repo[@tag], s3://bucket/prefix) or bare path with --to.",
    )
    p_push.add_argument("--to", choices=("", "hf", "github", "s3"), default="")
    p_push.add_argument("--tag", default="", help="Release tag override for GitHub Releases.")
    p_push.add_argument("--private", action="store_true", help="Create private repo (HF) or draft release (GitHub).")
    p_push.add_argument("--endpoint-url", default="", help="Custom S3 endpoint URL (MinIO, R2, Garage, Ceph).")
    p_push.add_argument("--region", default="", help="AWS/S3 region override.")
    p_push.add_argument("--revision", default="", help="Target branch/revision for Hugging Face uploads.")
    p_push.add_argument("--commit-message", default="", help="Commit message for Hugging Face uploads.")
    p_push.add_argument("--scorecard", default="", help="Optional scorecard.json path to include & render in model card.")
    p_push.add_argument("--recipe", default="", help="Optional recipe slug/path for model card provenance.")
    p_push.add_argument("--catalog", default="", help=_catalog_help)
    p_push.add_argument("--no-card", action="store_true", help="Skip auto-generating README.md model card.")
    p_push.add_argument("--token", default="", help="Explicit auth token (defaults to HF_TOKEN / GITHUB_TOKEN / GH_TOKEN).")
    p_push.add_argument("--dry-run", action="store_true", help="Validate and list files without uploading.")
    p_push.add_argument("--json", action="store_true", help="Emit JSON result.")
    p_push.set_defaults(func=_cmd_push)

    p_px = sub.add_parser(
        "proxy",
        help="Run a decoupled lazy-loading LoRA cartridge routing proxy in front of vLLM.",
    )
    p_px.add_argument("--config", required=True, help="Path to routes.yaml configuration.")
    p_px.add_argument("--cache-dir", default="./work/lora-cache", help="Shared cache dir visible to vLLM replicas.")
    p_px.add_argument("--bases-dir", default="", help="Optional cached donor SVD bases dir for on-demand recipe builds.")
    p_px.add_argument("--catalog", default="", help=_catalog_help)
    p_px.add_argument("--host", default="127.0.0.1")
    p_px.add_argument("--port", type=int, default=8081)
    p_px.add_argument("--admin-host", default="127.0.0.1", help="Loopback-only admin bind host (/admin/slots, /admin/swap).")
    p_px.add_argument("--admin-port", type=int, default=8082)
    p_px.add_argument("--admin-token", default="", help="Bearer token for admin endpoints (env: WSP_PROXY_ADMIN_TOKEN; required with --allow-remote-admin).")
    p_px.add_argument("--allow-remote-admin", action="store_true", help="Allow non-loopback --admin-host inside isolated networks (requires --admin-token).")
    p_px.add_argument("--allow-local-root", action="append", default=[], help="Optional directory confining local cartridge/recipe paths (repeatable).")
    p_px.add_argument("--max-cartridge-mb", type=int, default=512, help="Per-file cartridge size cap in MiB.")
    p_px.add_argument("--events-jsonl", default="", help="Optional path to mirror flat JSONL telemetry events.")
    p_px.add_argument(
        "--otel-endpoint",
        default="",
        help="Optional OTLP/HTTP endpoint overriding OTEL_EXPORTER_OTLP_ENDPOINT (base URL or /v1/traces).",
    )
    p_px.add_argument("--device", default="cpu")
    p_px.set_defaults(func=_cmd_proxy)
    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"wsp error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
