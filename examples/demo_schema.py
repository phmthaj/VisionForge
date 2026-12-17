from visionforge.tasks.object_detection.data.schemas import (
    BoundingBox,
    Annotation,
    ClassDefinition,
    ImageSample,
    DetectionDataset,
)


dataset = DetectionDataset(
    dataset_id="traffic_v1",
    name="Traffic Detection",
    root_dir="./datasets/traffic",
    source_format="yolo",

    classes=(
        ClassDefinition(class_id=0, name="car"),
        ClassDefinition(class_id=1, name="person"),
    ),

    samples=(
        ImageSample(
            image_id="image_001",
            file_path="images/train/001.jpg",
            width=640,
            height=480,
            split="train",

            annotations=(
                Annotation(
                    class_id=0,
                    bbox=BoundingBox(
                        xmin=100,
                        ymin=80,
                        xmax=400,
                        ymax=300,
                    ),
                ),
                Annotation(
                    class_id=1,
                    bbox=BoundingBox(
                        xmin=450,
                        ymin=100,
                        xmax=500,
                        ymax=350,
                    ),
                ),
            ),
        ),
    ),
)


print("Dataset:", dataset.name)
print("Images:", dataset.num_images)
print("Classes:", dataset.num_classes)
print("Objects:", dataset.num_objects)

print("\nCanonical JSON:")
print(dataset.model_dump_json(indent=2))