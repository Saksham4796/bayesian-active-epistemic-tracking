import json
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_API_URL")
)

def extract_holistic_ground_truth(student_data):
    """
    Feeds a student's entire history to the LLM to extract stable, overarching 
    cognitive misconceptions (theta_star) and maps them to specific attempts.
    """
    student_id = student_data["student_id"]
    attempts = student_data["incorrect_attempts"]
    
    # 1. Compile the student's history into a clean string for the prompt
    history_str = ""
    for idx, attempt in enumerate(attempts):
        ctx = attempt["context"]
        history_str += f"--- Attempt {idx + 1} | Case ID: {attempt['case_id']} ---\n"
        history_str += f"Subject: {ctx['subject_name']}\n"
        history_str += f"Question: {ctx['question_text_ocr']}\n"
        # ADDED: Pass the available options to the LLM
        history_str += f"Available Options: {json.dumps(ctx.get('answer_options_ocr', {}))}\n" 
        history_str += f"Correct Answer: {ctx['correct_answer_text_ocr']}\n"
        # FIX: Changed from attempt to ctx
        history_str += f"Student's Incorrect Answer: {ctx['student_answer_text_ocr']}\n\n" 

    # 2. The "Perfect Prompt" for Holistic Cognitive Diagnosis
    prompt = (
        "You are an expert cognitive psychologist and master math educator. Your task is to analyze a "
        "longitudinal dataset of a single middle-school student's math errors to identify their underlying "
        "latent misconceptions (theta_star).\n\n"
        "Do not look at these errors in isolation. Look for systematic patterns, recurring logical flaws, "
        "and conceptual blind spots that span across multiple questions and topics. Pay close attention to the "
        "'Available Options'—the specific incorrect distractor the student chose often reveals the exact nature of their flawed logic.\n\n"
        "STUDENT HISTORY:\n"
        f"{history_str}\n"
        "INSTRUCTIONS:\n"
        "1. Analyze the history and identify the 1 to 3 core, fundamental misconceptions that plague this student.\n"
        "2. For every single Case ID provided in the history, map it to the specific misconception that caused the error. "
        "If an error seems like a careless mistake or an anomaly rather than a deep misconception, label it as 'Slip/Anomaly'.\n"
        "3. You MUST output your response in valid JSON format matching the structure below:\n"
        "{\n"
        "  \"global_misconceptions\": [\n"
        "    {\n"
        "      \"id\": \"M1\",\n"
        "      \"description\": \"1-2 sentence precise description of the structural logical error.\"\n"
        "    }\n"
        "  ],\n"
        "  \"attempt_mappings\": {\n"
        "    \"eedi_q27_u141_a1143973\": \"M1\",\n"
        "    \"eedi_q52_u141_a348475\": \"Slip/Anomaly\"\n"
        "  }\n"
        "}"
    )

    print(f"Analyzing holistic history for Student {student_id} ({len(attempts)} attempts)...")

    try:
        response = client.chat.completions.create(
            model="gpt-5", 
            messages=[{"role": "user", "content": prompt}],
            response_format={ "type": "json_object" },
            temperature=0.1 
        )
        
        return json.loads(response.choices[0].message.content.strip())
        
    except Exception as e:
        print(f"API Error for student {student_id}: {e}")
        return None

def process_dataset(input_filepath, output_filepath):
    print(f"Loading dataset from {input_filepath}...")
    with open(input_filepath, 'r') as f:
        dataset = json.load(f)

    if isinstance(dataset, dict):
        dataset = [dataset]

    print("Generating holistic Ground Truth \u03b8*...")
    
    for student_data in dataset:
        holistic_analysis = extract_holistic_ground_truth(student_data)
        
        if holistic_analysis:
            student_data["ground_truth_profile"] = holistic_analysis.get("global_misconceptions", [])
            
            mappings = holistic_analysis.get("attempt_mappings", {})
            for attempt in student_data["incorrect_attempts"]:
                case_id = attempt["case_id"]
                mapping_id = mappings.get(case_id, "Unknown")
                
                theta_desc = mapping_id
                for m in student_data["ground_truth_profile"]:
                    if m["id"] == mapping_id:
                        theta_desc = m["description"]
                        break
                        
                attempt["ground_truth_theta_star"] = theta_desc

    with open(output_filepath, 'w') as f:
        json.dump(dataset, f, indent=4)
        
    print(f"\nDone! Enriched dataset saved to {output_filepath}")

if __name__ == "__main__":
    INPUT_FILE = "eedi_task_3_4_selected_students_incorrect_attempts_ocr.json"
    OUTPUT_FILE = "eedi_task_3_4_selected_students_incorrect_attempts_ocr_ground_truth.json"
    
    process_dataset(INPUT_FILE, OUTPUT_FILE)
