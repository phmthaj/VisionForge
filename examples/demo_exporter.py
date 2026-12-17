
"""
VisionForge - Dataset Exporter Demo
====================================

Purpose
-------
Demonstrate dataset export into YOLO, COCO, and VOC.

The demo reuses the synthetic dataset generated
by examples/demo_profiler.py.

Workflow
--------
1. Load the original YOLO dataset.
2. Validate the canonical dataset.
3. Export train and validation splits.
4. Reload each exported dataset.
5. Verify annotation and class preservation.

Run demo_profiler.py before running this script.
"""

import json
import tempfile

from pathlib import Path

from visionforge.tasks.object_detection.data import (
    load_dataset,
    validate_dataset,
    export_dataset,
    ExportConfig,
)


# ==========================================================
# 1. Configuration
# ==========================================================

SOURCE_CONFIG = Path(
    "datasets/demo_profiling/data.yaml"
)

OUTPUT_ROOT = Path(
    "artifacts/demo_exports"
)


# ==========================================================
# 2. Round-trip Verification
# ==========================================================

def verify_round_trip(
    original_dataset,
    exported_dataset,
    report,
):
    """
    Verify that an exported dataset can be reloaded
    into canonical format without unexpected loss.

    VOC is allowed up to one pixel of outward
    coordinate rounding.
    """

    manifest = json.loads(
        Path(report.manifest_path).read_text(
            encoding="utf-8"
        )
    )

    original_samples = {
        sample.image_id: sample
        for sample in original_dataset.samples
    }

    exported_samples = {
        sample.file_path: sample
        for sample in exported_dataset.samples
    }

    original_class_names = {
        item.class_id: item.name
        for item in original_dataset.classes
    }

    exported_class_names = {
        item.class_id: item.name
        for item in exported_dataset.classes
    }

    tolerance = (
        1.000001
        if report.target_format == "voc"
        else 1e-6
    )

    assert len(exported_dataset.samples) == (
        report.total_images
    )

    for record in manifest["images"]:

        source = original_samples[
            record["source_image_id"]
        ]

        exported = exported_samples[
            record["exported_file_path"]
        ]

        assert source.width == exported.width
        assert source.height == exported.height
        assert source.split == exported.split

        assert len(source.annotations) == len(
            exported.annotations
        )

        for source_ann, exported_ann in zip(
            source.annotations,
            exported.annotations,
        ):

            # Compare class names because class IDs
            # may have been remapped during export.
            assert original_class_names[
                source_ann.class_id
            ] == exported_class_names[
                exported_ann.class_id
            ]

            assert (
                source_ann.ignore
                == exported_ann.ignore
            )

            assert (
                source_ann.iscrowd
                == exported_ann.iscrowd
            )

            source_box = source_ann.bbox
            exported_box = exported_ann.bbox

            for field in (
                "xmin",
                "ymin",
                "xmax",
                "ymax",
            ):

                source_value = getattr(
                    source_box,
                    field,
                )

                exported_value = getattr(
                    exported_box,
                    field,
                )

                assert abs(
                    source_value - exported_value
                ) <= tolerance, (
                    f"Bounding box mismatch: "
                    f"{field}, "
                    f"{source_value}, "
                    f"{exported_value}"
                )


# ==========================================================
# 3. Main Demo
# ==========================================================

def main():

    if not SOURCE_CONFIG.is_file():

        raise FileNotFoundError(
            "Demo dataset is missing. Run "
            "python examples/demo_profiler.py first."
        )

    # Load the original dataset, including its
    # unlabeled source pool.
    dataset = load_dataset(
        SOURCE_CONFIG,
        missing_label_policy="unlabeled",
    )

    validation = validate_dataset(dataset)

    if not validation.is_valid:

        raise RuntimeError(
            json.dumps(
                validation.to_summary(),
                indent=2,
            )
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Use a unique directory for each demo run.
    # Previous exports are never overwritten.
    run_dir = Path(
        tempfile.mkdtemp(
            prefix="run_",
            dir=OUTPUT_ROOT,
        )
    )

    print("=" * 60)
    print("VisionForge Dataset Exporter")
    print("=" * 60)

    print("Source dataset:", dataset.name)
    print("Source images:", len(dataset.samples))

    config = ExportConfig(
        splits=("train", "val"),
        image_mode="copy",
    )

    for target_format in (
        "yolo",
        "coco",
        "voc",
    ):

        output_dir = (
            run_dir / target_format
        )

        report = export_dataset(
            dataset=dataset,
            output_dir=output_dir,
            target_format=target_format,
            config=config,
        )

        print(
            f"\nFORMAT: {target_format.upper()}"
        )

        print("Status:", report.status)

        print(
            "Exported images:",
            report.total_images,
        )

        print(
            "Exported annotations:",
            report.total_annotations,
        )

        print(
            "Split counts:",
            report.split_counts,
        )

        print(
            "Class mapping:",
            report.class_mapping,
        )

        # Reload the generated dataset using
        # the existing format-specific loader.
        exported_dataset = load_dataset(
            report.config_path
        )

        # Validate the reloaded dataset.
        exported_validation = validate_dataset(
            exported_dataset
        )

        assert exported_validation.is_valid

        # Compare annotations with the original
        # canonical dataset.
        verify_round_trip(
            original_dataset=dataset,
            exported_dataset=exported_dataset,
            report=report,
        )

        # The unlabeled pool must not be exported.
        assert report.total_images == 6

        assert report.total_annotations == 9

        assert report.split_counts == {
            "train": 4,
            "val": 2,
        }

        print("Round-trip verification: PASSED")

        print(
            "Config:",
            report.config_path,
        )

    print("\nArtifacts:", run_dir)

    print("=" * 60)

    print("All exporter demo checks passed.")


if __name__ == "__main__":
    main()
