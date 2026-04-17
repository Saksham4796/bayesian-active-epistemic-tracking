import ast
import base64
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

# Official Azure Blob URL for the NeurIPS 2020 Eedi Challenge Dataset
DATA_URL = "https://dqanonymousdata.blob.core.windows.net/neurips-public/data.zip"
ZIP_FILENAME = Path("eedi_neurips_2020.zip")
EXTRACT_DIR = Path("eedi_raw_data")
DATA_DIR = EXTRACT_DIR / "data"

TRAIN_PATH = DATA_DIR / "train_data" / "train_task_3_4.csv"
QUESTION_META_PATH = DATA_DIR / "metadata" / "question_metadata_task_3_4.csv"
ANSWER_META_PATH = DATA_DIR / "metadata" / "answer_metadata_task_3_4.csv"
SUBJECT_META_PATH = DATA_DIR / "metadata" / "subject_metadata.csv"
STUDENT_META_PATH = DATA_DIR / "metadata" / "student_metadata_task_3_4.csv"
IMAGE_DIR = DATA_DIR / "images"
OUTPUT_FILE = Path("eedi_task_3_4_selected_students_incorrect_attempts_ocr.json")
OCR_CACHE_PATH = Path("eedi_task_3_4_question_ocr_cache.json")
ANSWER_META_CHUNK_SIZE = 250_000
OPTION_LABELS = {
    1: "A",
    2: "B",
    3: "C",
    4: "D",
}

load_dotenv()

OCR_MODEL = os.getenv("EEDI_OCR_MODEL", "gpt-4.1-mini")
OCR_ENABLED = os.getenv("EEDI_ENABLE_OCR", "1") != "0"
OCR_FORCE_REFRESH = os.getenv("EEDI_OCR_FORCE_REFRESH", "0") == "1"
TARGET_EXACT_INCORRECT_COUNTS = tuple(
    sorted(
        int(value.strip())
        for value in os.getenv("EEDI_TARGET_EXACT_INCORRECT_COUNTS", "19,20,21,22").split(",")
        if value.strip()
    )
)


class OCRAnswerOptions(BaseModel):
    A: Optional[str] = None
    B: Optional[str] = None
    C: Optional[str] = None
    D: Optional[str] = None


class OCRExtraction(BaseModel):
    question_text: Optional[str] = None
    answer_options: OCRAnswerOptions = Field(default_factory=OCRAnswerOptions)
    transcription_notes: Optional[str] = None


def download_progress(count, block_size, total_size):
    """Provides a simple progress bar for the download."""
    if total_size <= 0:
        percent = 0
    else:
        percent = min(100, int(count * block_size * 100 / total_size))
    sys.stdout.write(f"\rDownloading dataset... {percent}%")
    sys.stdout.flush()


def fetch_and_extract_data():
    """Downloads and unzips the dataset if it doesn't already exist."""
    if EXTRACT_DIR.exists():
        print(f"Data already exists in {EXTRACT_DIR}/. Skipping download.")
        return

    if not ZIP_FILENAME.exists():
        print(f"Fetching data from {DATA_URL}...")
        urllib.request.urlretrieve(DATA_URL, ZIP_FILENAME, reporthook=download_progress)
        print("\nDownload complete.")

    print("Extracting zip file... This might take a moment.")
    with zipfile.ZipFile(ZIP_FILENAME, "r") as zip_ref:
        zip_ref.extractall(EXTRACT_DIR)
    print(f"Extracted to {EXTRACT_DIR}/")


def parse_subject_ids(subject_value):
    """Question metadata stores SubjectId as a serialized hierarchy list."""
    if pd.isna(subject_value):
        return []

    if isinstance(subject_value, list):
        return [int(subject_id) for subject_id in subject_value]

    if isinstance(subject_value, str):
        try:
            parsed = ast.literal_eval(subject_value)
        except (ValueError, SyntaxError):
            parsed = subject_value
    else:
        parsed = subject_value

    if isinstance(parsed, list):
        return [int(subject_id) for subject_id in parsed]

    return [int(parsed)]


def maybe_int(value):
    return None if pd.isna(value) else int(value)


def maybe_float(value):
    return None if pd.isna(value) else float(value)


def maybe_str(value):
    return None if pd.isna(value) else str(value)


def option_label(option_value):
    return OPTION_LABELS.get(int(option_value))


def build_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    base_url = os.getenv("OPENAI_API_URL") or None
    return OpenAI(api_key=api_key, base_url=base_url)


def encode_image_as_data_url(image_path):
    image_bytes = image_path.read_bytes()
    image_base64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{image_base64}"


def load_ocr_cache():
    if not OCR_CACHE_PATH.exists():
        return {}

    with OCR_CACHE_PATH.open() as cache_handle:
        return json.load(cache_handle)


def save_ocr_cache(cache):
    with OCR_CACHE_PATH.open("w") as cache_handle:
        json.dump(cache, cache_handle, indent=2, sort_keys=True)


def normalize_ocr_record(question_id, ocr_payload):
    answer_options = ocr_payload.get("answer_options") or {}
    normalized_options = {
        "A": maybe_str(answer_options.get("A")),
        "B": maybe_str(answer_options.get("B")),
        "C": maybe_str(answer_options.get("C")),
        "D": maybe_str(answer_options.get("D")),
    }
    return {
        "question_id": int(question_id),
        "question_text": maybe_str(ocr_payload.get("question_text")),
        "answer_options": normalized_options,
        "transcription_notes": maybe_str(ocr_payload.get("transcription_notes")),
        "ocr_model": maybe_str(ocr_payload.get("ocr_model")) or OCR_MODEL,
        "ocr_status": maybe_str(ocr_payload.get("ocr_status")) or "success",
    }


def extract_question_ocr(client, question_id, image_path):
    prompt = (
        "Transcribe this multiple-choice math question image into JSON. "
        "Return the visible question text in question_text and the visible answer choices "
        "under answer_options.A through answer_options.D. "
        "Do not solve the question. "
        "If any text is partially unreadable, preserve the readable part and use [?] for uncertain spans. "
        "Keep mathematical notation faithful in plain text."
    )

    response = client.responses.parse(
        model=OCR_MODEL,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {
                        "type": "input_image",
                        "image_url": encode_image_as_data_url(image_path),
                        "detail": "high",
                    },
                ],
            }
        ],
        text_format=OCRExtraction,
        temperature=0,
        max_output_tokens=1200,
    )

    parsed = response.output_parsed
    if parsed is None:
        raise ValueError(f"OCR parse returned no structured output for question {question_id}.")

    return {
        "question_id": int(question_id),
        "question_text": parsed.question_text,
        "answer_options": parsed.answer_options.model_dump(),
        "transcription_notes": parsed.transcription_notes,
        "ocr_model": OCR_MODEL,
        "ocr_status": "success",
    }


def enrich_questions_with_ocr(questions_df):
    question_ocr = {}

    if questions_df.empty:
        return question_ocr

    if not OCR_ENABLED:
        print("OCR disabled via EEDI_ENABLE_OCR=0. Question text fields will be null.")
        return question_ocr

    client = build_openai_client()
    if client is None:
        print("OPENAI_API_KEY not found. OCR skipped; question text fields will be null.")
        return question_ocr

    cache = load_ocr_cache()
    unique_questions = questions_df[["QuestionId", "question_image_path"]].drop_duplicates().sort_values("QuestionId")

    total_questions = len(unique_questions)
    for index, question in enumerate(unique_questions.itertuples(index=False), start=1):
        question_id = int(question.QuestionId)
        image_path = Path(question.question_image_path)
        cache_key = str(question_id)

        if not OCR_FORCE_REFRESH and cache_key in cache:
            question_ocr[question_id] = normalize_ocr_record(question_id, cache[cache_key])
            continue

        print(f"OCR {index}/{total_questions}: question {question_id}")
        try:
            ocr_record = extract_question_ocr(client, question_id, image_path)
            cache[cache_key] = ocr_record
            question_ocr[question_id] = normalize_ocr_record(question_id, ocr_record)
            save_ocr_cache(cache)
        except Exception as exc:
            print(f"Warning: OCR failed for question {question_id}: {exc}")

    return question_ocr


def load_answer_metadata(answer_ids):
    """
    Filter the large answer metadata table down to the sampled answer attempts.
    The file is keyed only by AnswerId, not by QuestionId.
    """
    answer_id_set = set(int(answer_id) for answer_id in answer_ids)
    matches = []

    usecols = [
        "AnswerId",
        "DateAnswered",
        "Confidence",
        "GroupId",
        "QuizId",
        "SchemeOfWorkId",
    ]

    for chunk in pd.read_csv(ANSWER_META_PATH, usecols=usecols, chunksize=ANSWER_META_CHUNK_SIZE):
        filtered = chunk[chunk["AnswerId"].isin(answer_id_set)].copy()
        if filtered.empty:
            continue

        filtered["AnswerId"] = filtered["AnswerId"].astype("int64")
        matches.append(filtered)

    if not matches:
        return pd.DataFrame(columns=usecols)

    answer_meta = pd.concat(matches, ignore_index=True)
    return answer_meta.drop_duplicates(subset=["AnswerId"], keep="first")


def select_students_by_exact_incorrect_question_counts(train_df):
    incorrect_responses = train_df.loc[train_df["IsCorrect"] == 0].copy()
    if incorrect_responses.empty:
        raise ValueError("No incorrect responses were found in train_task_3_4.csv.")

    per_student_distinct_questions = incorrect_responses.groupby("UserId")["QuestionId"].nunique()
    selected_student_ids = per_student_distinct_questions.loc[
        per_student_distinct_questions.isin(TARGET_EXACT_INCORRECT_COUNTS)
    ].index

    selected_responses = incorrect_responses.loc[incorrect_responses["UserId"].isin(selected_student_ids)].copy()
    selected_responses["student_incorrect_question_count"] = selected_responses["UserId"].map(
        per_student_distinct_questions
    )
    return selected_responses


def prepare_diagnostic_set():
    """
    Process the raw Eedi CSV files into a structured JSON file.

    Dataset notes:
    - This script intentionally builds from the Task 3/4 split only.
    - train_task_3_4.csv contains answer attempts and the selected answer option.
    - answer_metadata_task_3_4.csv is keyed only by AnswerId.
    - question_metadata_task_3_4.csv stores SubjectId as a serialized list.
    - every Task 3/4 QuestionId has a corresponding image in data/images/.
    - OCR text is extracted from question images with a cached OpenAI API call.
    - output is grouped by student for students whose exact incorrect-question
      count is in TARGET_EXACT_INCORRECT_COUNTS.
    """
    print("\nLoading CSVs into Pandas...")

    train_df = pd.read_csv(
        TRAIN_PATH,
        usecols=["QuestionId", "UserId", "AnswerId", "IsCorrect", "CorrectAnswer", "AnswerValue"],
    )
    questions_df = pd.read_csv(QUESTION_META_PATH, dtype={"SubjectId": "string"})
    subjects_df = pd.read_csv(SUBJECT_META_PATH, dtype={"SubjectId": "string"})
    students_df = pd.read_csv(
        STUDENT_META_PATH,
        usecols=["UserId", "Gender", "DateOfBirth", "PremiumPupil"],
    )

    print("Selecting students and incorrect attempts...")

    selected_responses = select_students_by_exact_incorrect_question_counts(train_df)

    questions_df["question_image_filename"] = questions_df["QuestionId"].astype(str) + ".jpg"
    questions_df["question_image_path"] = questions_df["question_image_filename"].map(lambda name: IMAGE_DIR / name)
    questions_df["question_has_image"] = questions_df["question_image_path"].map(lambda path: path.exists())
    questions_df = questions_df.loc[questions_df["question_has_image"]].copy()

    answer_meta_df = load_answer_metadata(selected_responses["AnswerId"].tolist())
    merged_data = selected_responses.merge(answer_meta_df, on="AnswerId", how="left", validate="one_to_one")
    merged_data = merged_data.merge(questions_df, on="QuestionId", how="inner", validate="many_to_one")
    final_set = merged_data.merge(students_df, on="UserId", how="left", validate="many_to_one")
    final_set = final_set.sort_values(["UserId", "QuestionId", "AnswerId"]).reset_index(drop=True)

    subject_lookup = subjects_df.set_index("SubjectId")["Name"].to_dict()
    ocr_questions_df = questions_df.loc[questions_df["QuestionId"].isin(final_set["QuestionId"].unique())].copy()
    question_ocr = enrich_questions_with_ocr(ocr_questions_df)
    students = []
    grouped_attempts = {}

    for _, row in final_set.iterrows():
        subject_ids = parse_subject_ids(row.get("SubjectId"))
        subject_names = [subject_lookup.get(str(subject_id), f"Unknown:{subject_id}") for subject_id in subject_ids]
        leaf_subject_id = subject_ids[-1] if subject_ids else None
        leaf_subject_name = subject_names[-1] if subject_names else None
        student_answer_option = int(row["AnswerValue"])
        correct_answer_option = int(row["CorrectAnswer"])
        student_answer_label = option_label(student_answer_option)
        correct_answer_label = option_label(correct_answer_option)

        image_filename = str(row["question_image_filename"])
        image_exists = bool(row["question_has_image"])
        image_relative_path = str(Path("data") / "images" / image_filename)
        image_path_value = str(row["question_image_path"])
        ocr_record = question_ocr.get(int(row["QuestionId"]), {})
        ocr_answer_options = ocr_record.get("answer_options") or {}

        attempt = {
            "case_id": f"eedi_q{int(row['QuestionId'])}_u{int(row['UserId'])}_a{int(row['AnswerId'])}",
            "question_id": int(row["QuestionId"]),
            "answer_id": int(row["AnswerId"]),
            "student_answer_option": student_answer_option,
            "student_answer_label": student_answer_label,
            "student_answer_value": str(student_answer_option),
            "context": {
                "correct_answer": correct_answer_option,
                "correct_answer_label": correct_answer_label,
                "answer_option_labels": OPTION_LABELS,
                "subject_id": leaf_subject_id,
                "subject_name": leaf_subject_name,
                "subject_ids": subject_ids,
                "subject_names": subject_names,
                "question_image_filename": image_filename,
                "question_image_relative_path": image_relative_path,
                "question_has_image": image_exists,
                "question_image_path": image_path_value,
                "question_text_ocr": maybe_str(ocr_record.get("question_text")),
                "answer_options_ocr": ocr_answer_options,
                "student_answer_text_ocr": maybe_str(ocr_answer_options.get(student_answer_label)),
                "correct_answer_text_ocr": maybe_str(ocr_answer_options.get(correct_answer_label)),
                "ocr_status": maybe_str(ocr_record.get("ocr_status")),
                "ocr_model": maybe_str(ocr_record.get("ocr_model")),
                "ocr_transcription_notes": maybe_str(ocr_record.get("transcription_notes")),
                "date_answered": maybe_str(row.get("DateAnswered")),
                "confidence": maybe_float(row.get("Confidence")),
                "group_id": maybe_int(row.get("GroupId")),
                "quiz_id": maybe_int(row.get("QuizId")),
                "scheme_of_work_id": maybe_int(row.get("SchemeOfWorkId")),
            },
        }

        student_id = int(row["UserId"])
        if student_id not in grouped_attempts:
            grouped_attempts[student_id] = {
                "student_id": student_id,
                "student_profile": {
                    "gender": maybe_int(row.get("Gender")),
                    "date_of_birth": maybe_str(row.get("DateOfBirth")),
                    "premium_pupil": maybe_int(row.get("PremiumPupil")),
                },
                "incorrect_question_count": int(row["student_incorrect_question_count"]),
                "incorrect_attempts": [],
            }

        grouped_attempts[student_id]["incorrect_attempts"].append(attempt)

    for student_id in sorted(grouped_attempts):
        student_record = grouped_attempts[student_id]
        student_record["incorrect_attempt_count"] = len(student_record["incorrect_attempts"])
        students.append(student_record)

    with OUTPUT_FILE.open("w") as output_handle:
        json.dump(students, output_handle, indent=4)

    print(
        f"\nSuccess! Prepared {len(students)} students with exact incorrect-question counts "
        f"in {TARGET_EXACT_INCORRECT_COUNTS}."
    )
    print(f"Included {len(final_set)} incorrect attempts across those students.")
    print(f"Data saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    fetch_and_extract_data()
    prepare_diagnostic_set()
