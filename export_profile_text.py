import argparse
import json
from pathlib import Path


DEFAULT_INPUT_FILE = "eedi_task_3_4_selected_students_incorrect_attempts_ocr_ground_truth.json"
DEFAULT_OUTPUT_FILE = "eedi_task_3_4_selected_students_ground_truth_profile_text.json"


def concatenate_ground_truth_descriptions(student_record):
    profile = student_record.get("ground_truth_profile") or []
    descriptions = []

    for item in profile:
        description = item.get("description")
        if description:
            descriptions.append(description.strip())

    return " ".join(descriptions)


def export_ground_truth_profile_text(input_filepath, output_filepath):
    input_path = Path(input_filepath)
    output_path = Path(output_filepath)

    with input_path.open() as input_handle:
        dataset = json.load(input_handle)

    if isinstance(dataset, dict):
        dataset = [dataset]

    exported_records = []
    for student_record in dataset:
        exported_records.append(
            {
                "student_id": student_record["student_id"],
                "ground_truth_profile_text": concatenate_ground_truth_descriptions(student_record),
            }
        )

    with output_path.open("w") as output_handle:
        json.dump(exported_records, output_handle, indent=4)

    print(f"Exported {len(exported_records)} student profiles to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Export student_id plus one concatenated ground-truth profile text field "
            "from the ground-truth-enriched Eedi student dataset."
        )
    )
    parser.add_argument("--input", default=DEFAULT_INPUT_FILE, help="Path to input JSON file")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_FILE, help="Path to output JSON file")
    args = parser.parse_args()

    export_ground_truth_profile_text(args.input, args.output)


if __name__ == "__main__":
    main()
