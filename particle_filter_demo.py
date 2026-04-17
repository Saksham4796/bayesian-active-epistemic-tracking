import os
import json
import math
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
import concurrent.futures

# 1. Setup
load_dotenv()
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_API_URL")
)

# 2. The Black Box Student Flaw
TRUE_FLAW = (
    "Treats parentheses and operation order as optional: assumes doing operations in any order or "
    "distributing arbitrarily gives the same result, leading to equating forms like 8(q-3) and 8q-3, "
    "accepting n+5*3 as 3(n+5), misordering function-machine steps, rejecting valid factorisations, and "
    "miscollecting like terms. Makes relational decisions by superficial structure rather than evaluating "
    "with given values/keys; frequently reverses inequality direction (especially with negatives) and "
    "ignores scaling effects (e.g., that doubling or adding increases length). Misunderstands time "
    "representations and conversions: confuses 12-hour vs 24-hour formats, miscomputes durations across "
    "hours, conflates minutes with decimal hours, and mishandles minutes-to-hours/days conversions and comparisons."
)

# 3. Algorithm Hyperparameters
BETA = 15.0  
CONVERGENCE_THRESHOLD = 0.90 
MAX_PARTICLES = 8 

# --- Helper Functions ---

def get_embedding(text):
    response = client.embeddings.create(input=text, model="text-embedding-3-large")
    return np.array(response.data[0].embedding)

def calculate_cosine_distance(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm = np.linalg.norm(vec1) * np.linalg.norm(vec2)
    if norm == 0: return 1.0
    return 1.0 - (dot_product / norm)

def query_student_llm(question, student_history):
    """The student now has memory of the session to behave naturally."""
    system_prompt = (
        f"You are a middle school math student. You have the following specific cognitive flaws:\n"
        f"{TRUE_FLAW}\n\n"
        "Answer the user's question exactly as this student would. Apply your flaws naturally, "
        "show brief step-by-step work, and state your final answer."
    )
    
    messages = [{"role": "system", "content": system_prompt}]
    # Inject conversational history
    messages.extend(student_history)
    messages.append({"role": "user", "content": question})

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        temperature=0.2
    )
    return response.choices[0].message.content

def simulate_counterfactual(question, hypothesis_text):
    # Counterfactuals are stateless point-in-time predictions, no history needed here
    system_prompt = (
        "Predict EXACTLY how a student with the following cognitive flaw would answer the math question.\n"
        f"FLAW: {hypothesis_text}\n\n"
        "Show the flawed step-by-step logic and the final answer."
    )
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": question}],
        temperature=0.1
    )
    return response.choices[0].message.content

def generate_discriminative_question(particles, diagnostic_history):
    """The Agent now reviews the entire dialogue history before asking the next question."""
    top_theories = "\n".join([f"- {p['text']} (Prob: {p['weight']:.2f})" for p in particles[:3]])
    
    system_prompt = (
        "You are diagnosing a math student. Here are the leading theories about their hidden misconception:\n"
        f"{top_theories}\n\n"
        "Ask ONE highly specific mathematical question that will prove which of these theories is correct. "
        "DO NOT ask a question similar to ones you have already asked. Build logically upon the previous answers. "
        "Output ONLY the question text."
    )
    
    messages = [{"role": "system", "content": system_prompt}]
    # Inject conversational history so the agent doesn't repeat itself
    messages.extend(diagnostic_history)
    # Prompt it to generate the next step
    messages.append({"role": "user", "content": "Based on the conversation so far, generate the next discriminative question."})

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        temperature=0.4
    )
    return response.choices[0].message.content

def expand_hypothesis_space(particles, question, actual_answer, diagnostic_history):
    top_theories = "\n".join([f"- {p['text']}" for p in particles[:2]])
    
    # Optional: We can pass a summary of history here, but the immediate Q&A is usually enough for expansion.
    # To keep token costs manageable, we just provide the latest interaction.
    system_prompt = (
        "Review the active hypotheses, the question asked, and the student's incorrect answer.\n\n"
        f"Leading Hypotheses:\n{top_theories}\n\n"
        f"Question: {question}\nStudent Answer: {actual_answer}\n\n"
        "Generate 3 new, highly specific cognitive flaws that perfectly explain this new error. "
        "Output ONLY a valid JSON array of 3 strings."
    )
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "system", "content": system_prompt}],
            response_format={"type": "json_object"}
        )
        data = json.loads(response.choices[0].message.content)
        return data.get("hypotheses", list(data.values())[0]) if isinstance(data, dict) else data
    except Exception as e:
        print(f"Expansion error: {e}")
        return []

# --- Main SMC Bayesian Loop ---

def run_particle_filter():
    print("Initializing Bayesian Epistemic Tracking (Expanding Space with Memory)...\n")
    
    initial_theories = [
        "Struggles with algebraic manipulation and variables.",
        "Struggles with basic arithmetic and order of operations.",
        "Struggles with time, measurement, and unit conversions.",
        "Reverses relational signs and struggles with inequalities."
    ]
    
    particles = [{"text": t, "weight": 1.0 / len(initial_theories)} for t in initial_theories]
    
    # Initialize the memory arrays
    diagnostic_history = []
    student_history = []
    
    turn = 1
    max_turns = 15

    while turn <= max_turns:
        print(f"{'='*50}\nTURN {turn} | Active Hypotheses: {len(particles)}")
        
        particles = sorted(particles, key=lambda x: x['weight'], reverse=True)
        top_particle = particles[0]
        
        for i, p in enumerate(particles[:3]):
            print(f" [{i+1}] {p['weight']:.2%} : {p['text'][:80]}...")

        if top_particle['weight'] >= CONVERGENCE_THRESHOLD:
            print(f"\n[✓] MATHEMATICAL CONVERGENCE REACHED IN {turn-1} TURNS!")
            print(f"\nFINAL PREDICTED FLAW:\n{top_particle['text']}")
            break

        # 2. Policy: Ask Question (Now with memory)
        print("\nFormulating question based on conversational history...")
        question = generate_discriminative_question(particles, diagnostic_history)
        print(f"Q: {question}")

        # 3. Environment: Get Answer (Now with memory)
        actual_answer = query_student_llm(question, student_history)
        print(f"A: {actual_answer}")
        actual_emb = get_embedding(actual_answer)
        
        # --- UPDATE MEMORY LOGS FOR NEXT TURN ---
        diagnostic_history.append({"role": "assistant", "content": question})
        diagnostic_history.append({"role": "user", "content": actual_answer})
        
        student_history.append({"role": "user", "content": question})
        student_history.append({"role": "assistant", "content": actual_answer})

        # 4. Mutate: Expand the space
        print("\nExpanding hypothesis space...")
        new_theories = expand_hypothesis_space(particles, question, actual_answer, diagnostic_history)
        
        inherited_weight = sum([p['weight'] for p in particles[:2]]) / 2.0
        for nt in new_theories:
            particles.append({"text": nt, "weight": inherited_weight})

        # 5. Bayesian Update
        print(f"Calculating counterfactual likelihoods for {len(particles)} hypotheses in parallel...")
        unnormalized_sum = 0.0

        def process_particle(p):
            sim_answer = simulate_counterfactual(question, p['text'])
            sim_emb = get_embedding(sim_answer)
            dist = calculate_cosine_distance(actual_emb, sim_emb)
            return math.exp(-BETA * dist)

        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_PARTICLES) as executor:
            likelihoods = list(executor.map(process_particle, particles))

        for p, likelihood in zip(particles, likelihoods):
            p['weight'] = p['weight'] * likelihood
            unnormalized_sum += p['weight']
            
        # 6. Normalize and Prune
        if unnormalized_sum == 0:
            unnormalized_sum = 1e-10 
            
        for p in particles:
            p['weight'] = p['weight'] / unnormalized_sum
            
        particles = sorted(particles, key=lambda x: x['weight'], reverse=True)[:MAX_PARTICLES]
        
        pruned_sum = sum([p['weight'] for p in particles])
        for p in particles:
            p['weight'] = p['weight'] / pruned_sum

        turn += 1

    if turn > max_turns:
        print("\n[!] Simulation hit max turns. The model narrowed down the space but failed to cross the 90% confidence threshold.")
        print(f"Leading Theory: {particles[0]['text']}")

if __name__ == "__main__":
    run_particle_filter()