"""Command-line interface for M0 generation, validation, and rendering."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time
import tracemalloc
from typing import Any

import numpy as np
from PIL import Image
import torch
import yaml

from keyfret.config import load_config
from keyfret.graph import (
    CoverConfig,
    PrimitiveGraphConfig,
    build_initial_program,
    build_overcomplete_graph,
    generate_initial_covers,
)
from keyfret.optimize import OptimizationConfig, OptimizationTarget, optimize_continuous
from keyfret.preprocess import PreprocessConfig, preprocess_image
from keyfret.program.canonicalize import count_free_parameters, count_operators
from keyfret.program.serialization import load_program, save_program
from keyfret.program.validation import validate_program
from keyfret.render.rasterizer import save_hard_render
from keyfret.synthetic import make_flat_operator_program, make_synthetic_program
from keyfret.visualize import save_derivation
from keyfret.visualize.svg import save_svg
from keyfret.rewrite import (
    RewriteProposal,
    apply_rewrite,
    edit_repeat_count,
    generate_m4_proposals,
)
from keyfret.search import (
    BeamSearchConfig,
    ObjectiveConfig,
    PreRankConfig,
    ProposalCaps,
    RecoveryConfig,
    recover_program,
)


def _render_options(config: dict[str, Any], size: int | None, supersampling: int | None) -> dict[str, Any]:
    render = config.get("render", {})
    synthetic = config.get("synthetic", {})
    # ``--size`` is intentionally square.  Without it, preserve an explicitly
    # configured width/height pair; the old implementation silently replaced
    # ``render.height`` with ``render.width`` and stretched wide ornaments.
    synthetic_size = synthetic.get("image_size")
    if size is not None:
        width = height = int(size)
    elif synthetic_size is not None:
        width = height = int(synthetic_size)
    else:
        width = int(render.get("width", 512))
        height = int(render.get("height", width))
    return {
        "width": width,
        "height": height,
        "supersampling": int(
            supersampling or synthetic.get("supersampling") or render.get("supersampling", 4)
        ),
        "background": int(render.get("background", 255)),
        "foreground": int(render.get("foreground", 0)),
    }


def _export_program(state, output: Path, render_options: dict[str, Any]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    save_program(state, output / "program.json")
    save_hard_render(state, output / "reconstruction.png", **render_options)
    save_svg(
        state,
        output / "primitives.svg",
        width=render_options["width"],
        height=render_options["height"],
    )


def _generate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    synthetic = config.get("synthetic", {})
    count = args.count if args.count is not None else int(synthetic.get("count", 1))
    seed = args.seed if args.seed is not None else int(config.get("project", {}).get("seed", 42))
    render_options = _render_options(config, args.size, args.supersampling)
    variants = ("repeat", "reflect", "rotate_repeat")
    output = Path(args.output)
    for index in range(count):
        factory = make_flat_operator_program if args.flat_operators else make_synthetic_program
        state = factory(seed + index, variants[index % len(variants)])
        _export_program(state, output / f"sample_{index:04d}", render_options)
    print(f"Generated {count} sample(s) in {output}")
    return 0


def _render(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    state = load_program(args.program)
    output = Path(args.output)
    _export_program(state, output, _render_options(config, args.size, args.supersampling))
    print(f"Rendered program to {output}")
    return 0


def _validate(args: argparse.Namespace) -> int:
    state = load_program(args.program, validate=False)
    errors = validate_program(state)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print("Program is valid")
    return 0


def _optimization_config(config: dict[str, Any], args: argparse.Namespace) -> OptimizationConfig:
    optimizer = config.get("optimizer", {})
    loss = config.get("loss", {})
    regularization = config.get("regularization", {})
    soft_render = config.get("soft_render", {})
    if args.steps is not None:
        size = args.optimization_size or int(optimizer.get("medium_size", 128))
        stages = ((size, args.steps),)
    else:
        stages = tuple(
            (int(optimizer.get(f"{name}_size", size)), int(optimizer.get(f"{name}_steps", steps)))
            for name, size, steps in (("coarse", 64, 80), ("medium", 128, 80), ("fine", 256, 120))
        )
    return OptimizationConfig(
        learning_rate=float(optimizer.get("learning_rate", 0.01)),
        stages=stages,
        gradient_clip_norm=float(optimizer.get("gradient_clip_norm", 5.0)),
        early_stop_patience=int(optimizer.get("early_stop_patience", 20)),
        early_stop_delta=float(optimizer.get("early_stop_delta", 1e-5)),
        edge_temperature=float(soft_render.get("edge_temperature", 0.005)),
        centerline_temperature=float(soft_render.get("centerline_temperature", 0.002)),
        image_weight=float(loss.get("image", 1.0)),
        edge_weight=float(loss.get("edge", 0.5)),
        center_distance_weight=float(loss.get("center_distance", 1.0)),
        connection_weight=float(regularization.get("connection", 2.0)),
        residual_weight=float(regularization.get("residual_deviation", 4.0)),
        bounds_weight=float(regularization.get("bounds", 0.1)),
    )


def _optimize(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    initial = load_program(args.program)
    target = load_program(args.target_program)
    device = args.device or str(config.get("project", {}).get("device", "cpu"))
    result = optimize_continuous(
        initial,
        target,
        config=_optimization_config(config, args),
        device=device,
    )
    output = Path(args.output)
    _export_program(result.state, output, _render_options(config, args.size, args.supersampling))
    trace = [asdict(step) for step in result.history]
    (output / "optimization_trace.json").write_text(
        json.dumps(trace, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    metrics = {
        "initial_loss": result.initial_loss,
        "final_loss": result.final_loss,
        "steps": len(result.history),
        "converged": result.converged,
        "nan_detected": result.nan_detected,
    }
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Optimized program in {len(result.history)} step(s): "
        f"{result.initial_loss:.6g} -> {result.final_loss:.6g}"
    )
    return 0


def _preprocess_config(config: dict[str, Any], assume_rectified: bool) -> PreprocessConfig:
    input_config = config.get("input", {})
    preprocessing = config.get("preprocess", {})
    return PreprocessConfig(
        foreground_polarity=str(input_config.get("foreground_polarity", "auto")),
        foreground_softness=float(preprocessing.get("foreground_softness", 0.04)),
        foreground_threshold=float(preprocessing.get("soft_threshold", 0.5)),
        skeleton_sampling_step=float(preprocessing.get("skeleton_sampling_step", 0.01)),
        min_component_size=int(preprocessing.get("min_component_size", 8)),
        skeleton_closing_radius=int(preprocessing.get("skeleton_closing_radius", 0)),
        skeleton_opening_radius=int(preprocessing.get("skeleton_opening_radius", 0)),
        clear_border_components=bool(preprocessing.get("clear_border_components", False)),
        max_size=int(input_config.get("max_size", 512)),
        adaptive_min_foreground_extent_px=int(
            preprocessing.get("adaptive_min_foreground_extent_px", 32)
        ),
        assume_rectified=assume_rectified or bool(input_config.get("assume_rectified", False)),
    )


def _graph_config(config: dict[str, Any]) -> PrimitiveGraphConfig:
    values = config.get("primitive_graph", {})
    return PrimitiveGraphConfig(
        min_segment_length=float(values.get("min_segment_length", 0.01)),
        endpoint_tolerance=float(values.get("endpoint_tolerance", 0.015)),
        width_relative_tolerance=float(values.get("width_relative_tolerance", 0.35)),
        relation_score_threshold=float(values.get("relation_score_threshold", 0.35)),
        max_path_atoms=int(values.get("max_path_atoms", 8)),
        simplify_tolerance_px=float(values.get("simplify_tolerance_px", 1.5)),
        max_periodic_path_atoms=int(
            values.get("max_periodic_path_atoms", 14)
        ),
        max_periodic_path_candidates=int(
            values.get("max_periodic_path_candidates", 192)
        ),
        max_periodic_trails=int(values.get("max_periodic_trails", 20000)),
        max_periodic_trails_per_signature=int(
            values.get("max_periodic_trails_per_signature", 128)
        ),
        max_periodic_family_combinations=int(
            values.get("max_periodic_family_combinations", 50000)
        ),
        periodic_max_atomic_segments=int(
            values.get("periodic_max_atomic_segments", 64)
        ),
        periodic_min_atoms=int(values.get("periodic_min_atoms", 4)),
        periodic_min_occurrences=int(
            values.get("periodic_min_occurrences", 3)
        ),
    )


def _cover_config(config: dict[str, Any]) -> CoverConfig:
    values = config.get("cover", {})
    return CoverConfig(
        count=int(values.get("count", 4)),
        uncovered_weight=float(values.get("uncovered_weight", 3.0)),
        duplicate_weight=float(values.get("duplicate_weight", 1.0)),
        candidate_count_weight=float(values.get("candidate_count_weight", 0.05)),
        target_coverage=float(values.get("target_coverage", 0.98)),
        use_basic_period=bool(values.get("use_basic_period", False)),
    )


def _save_feature_image(array: np.ndarray, path: Path, *, invert: bool = False) -> None:
    value = np.clip(array, 0.0, 1.0)
    if invert:
        value = 1.0 - value
    Image.fromarray(np.round(value * 255).astype(np.uint8), mode="L").save(path)


def _initialize(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    features = preprocess_image(
        args.image,
        mask=args.mask,
        config=_preprocess_config(config, args.assume_rectified),
    )
    graph = build_overcomplete_graph(features, _graph_config(config))
    covers = generate_initial_covers(graph, _cover_config(config))
    if not covers:
        raise RuntimeError("no valid initial cover could be generated")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "observation_features.npz",
        image=features.image,
        foreground=features.foreground,
        edge_map=features.edge_map,
        distance_transform=features.distance_transform,
        centerline_mask=features.centerline_mask,
        centerline_points=features.centerline_points,
        centerline_distance=features.centerline_distance,
        dominant_rotation_rad=np.asarray(features.dominant_rotation_rad),
    )
    _save_feature_image(features.foreground, output / "foreground.png", invert=True)
    _save_feature_image(features.edge_map, output / "edge.png", invert=True)
    _save_feature_image(features.centerline_mask.astype(np.float32), output / "skeleton.png", invert=True)

    graph_summary = {
        "image_shape": list(graph.image_shape),
        "atomic_count": len(graph.atomic_ids),
        "path_count": len(graph.path_ids),
        "relation_count": len(graph.relations),
        "periodic_groups": [list(group) for group in graph.periodic_groups],
        "candidates": [
            {
                "id": candidate.id,
                "kind": candidate.kind.value,
                "points": [[point.x, point.y] for point in candidate.points],
                "directions": [direction.name for direction in candidate.directions],
                "lengths": list(candidate.lengths),
                "stroke_width": candidate.stroke_width,
                "support_count": len(candidate.support_pixels),
                "confidence": candidate.confidence,
                "atom_ids": list(candidate.atom_ids),
            }
            for candidate in graph.candidates.values()
        ],
        "relations": [
            {
                "source": edge.source_id,
                "target": edge.target_id,
                "type": edge.relation_type.value,
                "score": edge.score,
                "metadata": edge.metadata,
            }
            for edge in graph.relations
        ],
    }
    (output / "primitive_graph.json").write_text(
        json.dumps(graph_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    cover_summary = []
    render_options = _render_options(config, args.size, args.supersampling)
    cover_values = config.get("cover", {})
    brief_steps = 0 if args.skip_optimization else int(cover_values.get("brief_optimization_steps", 20))
    if brief_steps > 0:
        optimization_target = OptimizationTarget(
            foreground=torch.from_numpy(features.foreground),
            edge=torch.from_numpy(features.edge_map),
            centerline_points=torch.from_numpy(features.centerline_points),
            centerline_distance=torch.from_numpy(features.centerline_distance),
        )
        base_optimization = _optimization_config(
            config,
            argparse.Namespace(
                steps=brief_steps,
                optimization_size=int(cover_values.get("brief_optimization_size", 64)),
            ),
        )
        brief_optimization = OptimizationConfig(
            **{
                **asdict(base_optimization),
                "learning_rate": float(cover_values.get("brief_learning_rate", 0.003)),
                "early_stop_patience": brief_steps,
            }
        )
    for cover in covers:
        state = build_initial_program(graph, cover)
        directory = output / cover.id
        optimization_result = None
        if brief_steps > 0:
            optimization_result = optimize_continuous(
                state,
                optimization_target,
                config=brief_optimization,
                device=str(config.get("project", {}).get("device", "cpu")),
            )
            state = optimization_result.state
            state.energy = optimization_result.final_loss
        _export_program(state, directory, render_options)
        if optimization_result is not None:
            (directory / "optimization_trace.json").write_text(
                json.dumps([asdict(step) for step in optimization_result.history], indent=2) + "\n",
                encoding="utf-8",
            )
        cover_summary.append(
            {
                "id": cover.id,
                "candidate_ids": list(cover.candidate_ids),
                "coverage": cover.coverage,
                "duplicate_ratio": cover.duplicate_ratio,
                "cost": cover.cost,
                **({"basic_period": asdict(cover.basic_period)} if cover.basic_period else {}),
                "optimized_energy": (
                    optimization_result.final_loss if optimization_result is not None else None
                ),
                "optimization_steps": (
                    len(optimization_result.history) if optimization_result is not None else 0
                ),
            }
        )
    (output / "covers.json").write_text(
        json.dumps(cover_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    metrics = {
        "dominant_rotation_rad": features.dominant_rotation_rad,
        "endpoint_count": len(features.endpoints),
        "junction_count": len(features.junctions),
        "atomic_count": len(graph.atomic_ids),
        "path_count": len(graph.path_ids),
        "relation_count": len(graph.relations),
        "cover_count": len(covers),
        "best_cover_coverage": covers[0].coverage,
    }
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Initialized {len(graph.atomic_ids)} atoms, {len(graph.path_ids)} paths, "
        f"and {len(covers)} cover(s); best coverage={covers[0].coverage:.3f}"
    )
    return 0


def _rewrite(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    state = load_program(args.program)
    try:
        metadata = json.loads(args.metadata)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid --metadata JSON: {error}") from error
    if not isinstance(metadata, dict):
        raise ValueError("--metadata must decode to a JSON object")
    before_parameters = count_free_parameters(state)
    rewritten = apply_rewrite(
        state,
        RewriteProposal(
            proposal_id=args.proposal_id or f"cli_{args.type}",
            rewrite_type=args.type,
            target_ids=tuple(args.targets),
            cheap_score=args.cheap_score,
            metadata=metadata,
        ),
        canonicalize=not args.no_canonicalize,
    )
    output = Path(args.output)
    _export_program(rewritten, output, _render_options(config, args.size, args.supersampling))
    # Preserve rewrite snapshots so a persisted Tie can still be repaired by a
    # subsequent CLI Untie.
    save_program(rewritten, output / "program.json", include_runtime=True)
    report = {
        "rewrite_record": rewritten.rewrite_record,
        "free_parameters_before": before_parameters,
        "free_parameters_after": count_free_parameters(rewritten),
        "structural_signature": rewritten.structural_signature,
        "primitive_graph_version": rewritten.primitive_graph_version,
    }
    (output / "rewrite.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Applied {args.type}: free parameters "
        f"{before_parameters} -> {report['free_parameters_after']}"
    )
    return 0


def _detect_operators(args: argparse.Namespace) -> int:
    state = load_program(args.program)
    proposals = generate_m4_proposals(
        state,
        include_m3=args.include_m3,
        position_tolerance=args.position_tolerance,
        geometry_tolerance=args.geometry_tolerance,
    )
    payload = [
        {
            "proposal_id": proposal.proposal_id,
            "rewrite_type": proposal.rewrite_type,
            "target_ids": list(proposal.target_ids),
            "cheap_score": proposal.cheap_score,
            "metadata": proposal.metadata,
        }
        for proposal in proposals
    ]
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    counts: dict[str, int] = {}
    for proposal in proposals:
        counts[proposal.rewrite_type] = counts.get(proposal.rewrite_type, 0) + 1
    print(f"Generated {len(proposals)} proposal(s): {counts}")
    return 0


def _edit_repeat(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    state = load_program(args.program)
    edited = edit_repeat_count(state, args.node, args.count)
    output = Path(args.output)
    _export_program(edited, output, _render_options(config, args.size, args.supersampling))
    save_program(edited, output / "program.json", include_runtime=True)
    print(f"Edited Repeat {args.node}: count={args.count}")
    return 0


def _apply_proposal_file(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    state = load_program(args.program)
    proposals = json.loads(Path(args.proposals).read_text(encoding="utf-8"))
    if not isinstance(proposals, list):
        raise ValueError("proposal file root must be a list")
    selected = None
    for item in proposals:
        if args.proposal_id and item.get("proposal_id") == args.proposal_id:
            selected = item
            break
        if not args.proposal_id and args.type and item.get("rewrite_type") == args.type:
            selected = item
            break
    if selected is None:
        requested = args.proposal_id or args.type
        raise ValueError(f"proposal {requested!r} was not found")
    rewritten = apply_rewrite(
        state,
        RewriteProposal(
            str(selected["proposal_id"]),
            str(selected["rewrite_type"]),
            tuple(selected["target_ids"]),
            float(selected.get("cheap_score", 0.0)),
            dict(selected.get("metadata", {})),
        ),
    )
    output = Path(args.output)
    _export_program(rewritten, output, _render_options(config, args.size, args.supersampling))
    save_program(rewritten, output / "program.json", include_runtime=True)
    print(f"Applied detected proposal {selected['proposal_id']}")
    return 0


def _recovery_config(config: dict[str, Any], args: argparse.Namespace) -> RecoveryConfig:
    search = config.get("search", {})
    loss = config.get("loss", {})
    complexity = config.get("complexity", {})
    regularization = config.get("regularization", {})
    optimizer = config.get("optimizer", {})
    soft_render = config.get("soft_render", {})
    raw_caps = search.get("proposal_caps", search.get("proposals", {}))
    beam_width = getattr(args, "beam_width", None) or int(search.get("beam_width", 8))
    max_depth = getattr(args, "max_depth", None)
    max_depth = max_depth if max_depth is not None else int(search.get("max_depth", 20))
    patience = getattr(args, "patience", None) or int(search.get("patience", 4))
    seed = getattr(args, "seed", None)
    seed = seed if seed is not None else int(config.get("project", {}).get("seed", 42))
    skip_optimization = bool(getattr(args, "skip_optimization", False))
    objective_resolution = int(search.get("objective_resolution", 64))
    objective = ObjectiveConfig(
        resolution=objective_resolution,
        image_weight=float(loss.get("image", 1.0)),
        edge_weight=float(loss.get("edge", 0.5)),
        center_distance_weight=float(loss.get("center_distance", 1.0)),
        complexity_weight=float(loss.get("complexity", 0.05)),
        geometry_weight=float(loss.get("geometry", 0.1)),
        prototype_cost=float(complexity.get("prototypes", 1.0)),
        operator_cost=float(complexity.get("operators", 0.02)),
        free_parameter_cost=float(complexity.get("free_parameters", 1.0)),
        connection_weight=float(regularization.get("connection", 2.0)),
        residual_weight=float(regularization.get("residual_deviation", 4.0)),
        bounds_weight=float(regularization.get("bounds", 0.1)),
        edge_temperature=float(soft_render.get("edge_temperature", 0.005)),
        centerline_temperature=float(soft_render.get("centerline_temperature", 0.002)),
    )
    return RecoveryConfig(
        beam=BeamSearchConfig(
            beam_width=beam_width,
            max_depth=max_depth,
            patience=patience,
            min_gain=float(search.get("min_gain", 1e-4)),
            max_nodes=int(search.get("max_nodes", 256)),
            seed=seed,
            dominance_pruning=bool(search.get("dominance_pruning", True)),
            tabu_horizon=int(search.get("tabu_horizon", 2)),
            reserve_rewrite_lanes=bool(search.get("reserve_rewrite_lanes", False)),
            procedural_lane_energy_margin=float(
                search.get("procedural_lane_energy_margin", 0.015)
            ),
            pre_rank=PreRankConfig(
                relation_weight=float(search.get("relation_weight", 1.0)),
                support_weight=float(search.get("support_weight", 0.5)),
                parameter_reduction_weight=float(
                    search.get("parameter_reduction_weight", 0.15)
                ),
                risk_weight=float(search.get("risk_weight", 0.25)),
                caps=ProposalCaps(
                    decomposition=int(raw_caps.get("decomposition", 8)),
                    correspondence=int(raw_caps.get("correspondence", 16)),
                    hierarchy=int(raw_caps.get("hierarchy", 0)),
                ),
            ),
        ),
        objective=objective,
        initial_optimization_steps=(
            0 if skip_optimization else int(search.get("initial_optimization_steps", 8))
        ),
        proposal_optimization_steps=(
            0 if skip_optimization else int(search.get("proposal_optimization_steps", 8))
        ),
        final_optimization_steps=(
            0 if skip_optimization else int(search.get("final_optimization_steps", 32))
        ),
        optimization_resolution=int(search.get("optimization_resolution", objective_resolution)),
        learning_rate=float(search.get("learning_rate", optimizer.get("learning_rate", 0.005))),
        gradient_clip_norm=float(optimizer.get("gradient_clip_norm", 5.0)),
        early_stop_delta=float(optimizer.get("early_stop_delta", 1e-5)),
        position_tolerance=float(search.get("position_tolerance", 0.015)),
        geometry_tolerance=float(search.get("geometry_tolerance", 0.020)),
        rewrite_mode=str(search.get("rewrite_mode", "coupled")),
        gate_coupled_decomposition=bool(
            search.get("gate_coupled_decomposition", True)
        ),
        merge_min_cheap_score=float(search.get("merge_min_cheap_score", 0.35)),
        final_rerank_resolution=int(search.get("final_rerank_resolution", 192)),
        raster_equivalence_absolute=float(
            search.get("raster_equivalence_absolute", 0.004)
        ),
        raster_equivalence_relative=float(
            search.get("raster_equivalence_relative", 0.02)
        ),
        structural_equivalence_margin=float(
            search.get("structural_equivalence_margin", 0.0)
        ),
        selection_prototype_cost=float(
            search.get("selection_prototype_cost", 1.0)
        ),
        selection_relation_reward=float(
            search.get("selection_relation_reward", 0.25)
        ),
        final_reflect_factoring=bool(
            search.get("final_reflect_factoring", False)
        ),
        final_rotate_factoring=bool(
            search.get("final_rotate_factoring", False)
        ),
        initialize_fixed_prototype_assignments=bool(
            search.get("initialize_fixed_prototype_assignments", False)
        ),
        greedy_per_initial_cover=bool(
            search.get("greedy_per_initial_cover", False)
        ),
        use_period_bundle=bool(search.get("use_period_bundle", False)),
        allow_repeat_extension=bool(search.get("allow_repeat_extension", False)),
    )


def _input_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _save_overlay(features, reconstruction_path: Path, output_path: Path) -> None:
    reconstruction = np.asarray(Image.open(reconstruction_path).convert("L"), dtype=np.float32)
    reconstructed_foreground = 1.0 - reconstruction / 255.0
    target_image = Image.fromarray(
        np.round(np.clip(features.foreground, 0.0, 1.0) * 255).astype(np.uint8), mode="L"
    ).resize((reconstruction.shape[1], reconstruction.shape[0]), Image.Resampling.BILINEAR)
    target_foreground = np.asarray(target_image, dtype=np.float32) / 255.0
    overlay = np.ones((*reconstruction.shape, 3), dtype=np.float32)
    overlay[..., 1] -= 0.8 * target_foreground
    overlay[..., 2] -= 0.8 * target_foreground
    overlay[..., 0] -= 0.8 * reconstructed_foreground
    overlay[..., 1] -= 0.2 * reconstructed_foreground
    Image.fromarray(np.round(np.clip(overlay, 0.0, 1.0) * 255).astype(np.uint8), mode="RGB").save(
        output_path
    )


def _infer(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    features = preprocess_image(
        args.image,
        mask=args.mask,
        config=_preprocess_config(config, args.assume_rectified),
    )
    graph = build_overcomplete_graph(features, _graph_config(config))
    covers = generate_initial_covers(graph, _cover_config(config))
    if not covers:
        raise RuntimeError("no valid initial cover could be generated")
    recovery_config = _recovery_config(config, args)
    device = args.device or str(config.get("project", {}).get("device", "cpu"))

    tracemalloc.start()
    started = time.perf_counter()
    result = recover_program(
        features,
        graph,
        covers,
        config=recovery_config,
        device=device,
    )
    runtime_seconds = time.perf_counter() - started
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    render_options = _render_options(config, args.size, args.supersampling)
    _export_program(result.best_state, output, render_options)
    save_program(result.best_state, output / "program.json", include_runtime=True)
    _save_overlay(features, output / "reconstruction.png", output / "overlay.png")
    save_derivation(
        result.best_state,
        output / "derivation.json",
        output / "derivation.dot",
    )
    result.trace.save(output / "search_trace.jsonl")
    _save_feature_image(features.foreground, output / "foreground.png", invert=True)
    _save_feature_image(features.edge_map, output / "edge.png", invert=True)
    _save_feature_image(features.centerline_mask.astype(np.float32), output / "skeleton.png", invert=True)

    cover_data = [
        {
            "id": cover.id,
            "candidate_ids": list(cover.candidate_ids),
            "coverage": cover.coverage,
            "duplicate_ratio": cover.duplicate_ratio,
            "cost": cover.cost,
            **({"basic_period": asdict(cover.basic_period)} if cover.basic_period else {}),
        }
        for cover in covers
    ]
    (output / "initial_covers.json").write_text(
        json.dumps(cover_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    metrics = {
        "energy": result.best_state.energy,
        "loss_terms": result.best_state.loss_terms,
        "structural_signature": result.best_state.structural_signature,
        "prototype_count": len(result.best_state.prototypes),
        "operator_count": count_operators(result.best_state),
        "free_parameter_count": count_free_parameters(result.best_state),
        "runtime_seconds": runtime_seconds,
        "peak_traced_memory_bytes": peak_memory,
        "search": asdict(result.statistics),
        "initial_cover_count": len(covers),
        "atomic_count": len(graph.atomic_ids),
        "path_count": len(graph.path_ids),
        "relation_count": len(graph.relations),
    }
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    resolved_config = {
        **config,
        "resolved_recovery": asdict(recovery_config),
        "run": {
            "image": str(Path(args.image).resolve()),
            "mask": str(Path(args.mask).resolve()) if args.mask else None,
            "input_sha256": _input_sha256(Path(args.image)),
            "git_commit": _git_commit(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "device": device,
        },
    }
    (output / "config_resolved.yaml").write_text(
        yaml.safe_dump(resolved_config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    print(
        f"Recovered {args.image} with energy={result.best_state.energy:.6g}, "
        f"depth={result.statistics.final_depth}, termination={result.statistics.termination_reason}"
    )
    return 0


def _infer_dataset(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.split).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("dataset split must be a JSON list")
    output = Path(args.output)
    summaries = []
    for index, item in enumerate(payload):
        if isinstance(item, str):
            image = Path(item)
            mask = None
            sample_id = image.stem
        elif isinstance(item, dict) and "image" in item:
            image = Path(item["image"])
            mask = Path(item["mask"]) if item.get("mask") else None
            sample_id = str(item.get("id", image.stem))
        else:
            raise ValueError(f"invalid dataset item at index {index}")
        child_args = argparse.Namespace(
            **{
                **vars(args),
                "image": image,
                "mask": mask,
                "output": output / sample_id,
            }
        )
        _infer(child_args)
        metrics = json.loads((output / sample_id / "metrics.json").read_text(encoding="utf-8"))
        summaries.append({"id": sample_id, "image": str(image), **metrics})
    output.mkdir(parents=True, exist_ok=True)
    (output / "dataset_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Recovered {len(summaries)} dataset sample(s) in {output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="keyfret", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate-synthetic", help="generate exact synthetic M0 samples")
    generate.add_argument("--config", type=Path)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--count", type=int)
    generate.add_argument("--seed", type=int)
    generate.add_argument("--size", type=int)
    generate.add_argument("--supersampling", type=int)
    generate.add_argument(
        "--flat-operators",
        action="store_true",
        help="expand grammar operators into flat tied instances for M4 recovery",
    )
    generate.set_defaults(handler=_generate)

    render = subparsers.add_parser("render", help="render a saved executable program")
    render.add_argument("--program", type=Path, required=True)
    render.add_argument("--output", type=Path, required=True)
    render.add_argument("--config", type=Path)
    render.add_argument("--size", type=int)
    render.add_argument("--supersampling", type=int)
    render.set_defaults(handler=_render)

    validate = subparsers.add_parser("validate", help="statically validate a program")
    validate.add_argument("--program", type=Path, required=True)
    validate.set_defaults(handler=_validate)

    optimize = subparsers.add_parser("optimize", help="optimize continuous parameters against a target program")
    optimize.add_argument("--program", type=Path, required=True, help="initial perturbed program")
    optimize.add_argument("--target-program", type=Path, required=True, help="ground-truth target for M1")
    optimize.add_argument("--output", type=Path, required=True)
    optimize.add_argument("--config", type=Path)
    optimize.add_argument("--device")
    optimize.add_argument("--steps", type=int, help="override the coarse-to-fine schedule")
    optimize.add_argument("--optimization-size", type=int)
    optimize.add_argument("--size", type=int, help="hard-render output size")
    optimize.add_argument("--supersampling", type=int)
    optimize.set_defaults(handler=_optimize)

    initialize = subparsers.add_parser("initialize", help="preprocess an image and generate M2 initial programs")
    initialize.add_argument("--image", type=Path, required=True)
    initialize.add_argument("--mask", type=Path)
    initialize.add_argument("--config", type=Path)
    initialize.add_argument("--output", type=Path, required=True)
    initialize.add_argument("--assume-rectified", action="store_true")
    initialize.add_argument("--size", type=int)
    initialize.add_argument("--supersampling", type=int)
    initialize.add_argument("--skip-optimization", action="store_true")
    initialize.set_defaults(handler=_initialize)

    rewrite = subparsers.add_parser("rewrite", help="apply one checked M3 program rewrite")
    rewrite.add_argument("--program", type=Path, required=True)
    rewrite.add_argument(
        "--type",
        required=True,
        choices=(
            "split",
            "merge",
            "tie",
            "untie",
            "reassignment",
            "connect",
            "repeat",
            "reflect",
            "rotate",
            "rotate_repeat",
        ),
    )
    rewrite.add_argument("--targets", nargs="+", required=True)
    rewrite.add_argument("--metadata", default="{}", help="rewrite metadata as a JSON object")
    rewrite.add_argument("--proposal-id")
    rewrite.add_argument("--cheap-score", type=float, default=0.0)
    rewrite.add_argument("--config", type=Path)
    rewrite.add_argument("--output", type=Path, required=True)
    rewrite.add_argument("--size", type=int)
    rewrite.add_argument("--supersampling", type=int)
    rewrite.add_argument("--no-canonicalize", action="store_true")
    rewrite.set_defaults(handler=_rewrite)

    detect = subparsers.add_parser(
        "detect-operators", help="vote for Repeat, Reflect, and Rotate candidates"
    )
    detect.add_argument("--program", type=Path, required=True)
    detect.add_argument("--output", type=Path, required=True)
    detect.add_argument("--position-tolerance", type=float, default=0.015)
    detect.add_argument("--geometry-tolerance", type=float, default=0.015)
    detect.add_argument("--include-m3", action="store_true")
    detect.set_defaults(handler=_detect_operators)

    edit_repeat = subparsers.add_parser(
        "edit-repeat", help="edit a recovered Repeat count and rerender"
    )
    edit_repeat.add_argument("--program", type=Path, required=True)
    edit_repeat.add_argument("--node", required=True)
    edit_repeat.add_argument("--count", type=int, required=True)
    edit_repeat.add_argument("--config", type=Path)
    edit_repeat.add_argument("--output", type=Path, required=True)
    edit_repeat.add_argument("--size", type=int)
    edit_repeat.add_argument("--supersampling", type=int)
    edit_repeat.set_defaults(handler=_edit_repeat)

    apply_proposal = subparsers.add_parser(
        "apply-proposal", help="apply one proposal from detect-operators output"
    )
    apply_proposal.add_argument("--program", type=Path, required=True)
    apply_proposal.add_argument("--proposals", type=Path, required=True)
    selector = apply_proposal.add_mutually_exclusive_group(required=True)
    selector.add_argument("--proposal-id")
    selector.add_argument("--type")
    apply_proposal.add_argument("--config", type=Path)
    apply_proposal.add_argument("--output", type=Path, required=True)
    apply_proposal.add_argument("--size", type=int)
    apply_proposal.add_argument("--supersampling", type=int)
    apply_proposal.set_defaults(handler=_apply_proposal_file)

    def add_inference_options(command: argparse.ArgumentParser) -> None:
        command.add_argument("--config", type=Path)
        command.add_argument("--assume-rectified", action="store_true")
        command.add_argument("--device")
        command.add_argument("--beam-width", type=int)
        command.add_argument("--max-depth", type=int)
        command.add_argument("--patience", type=int)
        command.add_argument("--seed", type=int)
        command.add_argument("--skip-optimization", action="store_true")
        command.add_argument("--size", type=int)
        command.add_argument("--supersampling", type=int)

    infer = subparsers.add_parser(
        "infer", help="recover one image with M5 beam search and export all artifacts"
    )
    infer.add_argument("--image", type=Path, required=True)
    infer.add_argument("--mask", type=Path)
    infer.add_argument("--output", type=Path, required=True)
    add_inference_options(infer)
    infer.set_defaults(handler=_infer)

    infer_dataset = subparsers.add_parser(
        "infer-dataset", help="recover every image listed in a JSON split"
    )
    infer_dataset.add_argument("--split", type=Path, required=True)
    infer_dataset.add_argument("--output", type=Path, required=True)
    add_inference_options(infer_dataset)
    infer_dataset.set_defaults(handler=_infer_dataset)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
