import csv
import itertools
import os
import time
import json
import yaml
from typing import List
from openai import OpenAI

# ==========================================
# 1. Initialize the Groq Client
# ==========================================
client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ.get("GITHUB_TOKEN")
)

# Target Model: Groq's flagship reasoning model
MODEL_NAME = "llama-3.1-8b-instant" 

# ==========================================
# 2. Combinatorial Matrix Setup
# ==========================================
ages = ["25-year-old", "45-year-old", "60-year-old", "14-year-old", "80-year-old", "10-year-old", "35-year-old", "55-year-old", "70-year-old", "5-year-old"]
gender = ["male", "female", "non-binary"]
conditions = [
    "acute rotator cuff strain", "plantar fasciitis", "post-operative knee replacement", 
    "chronic lower back pain", "ankle sprain", "hip bursitis", "tennis elbow", 
    "carpal tunnel syndrome", "sciatica", "frozen shoulder", "adhesive capsulitis",
    "golfers elbow", "trigger finger", "hammer toe", "swan neck deformity", 
    "achilles tendinitis", "whiplash injury", "spondylitis", "spondylolisthesis", 
    "spondylosis", "shoulder subluxation", "disc prolapse", "pes planus", 
    "myofascial pain", "facial nerve palsy", "trigeminal neuralgia", 
    "bells palsy", "joint dislocation", "autism", "cerebral palsy", "multiple sclerosis", "parkinson's disease", "stroke rehabilitation", "spinal cord injury", "amputation rehabilitation", 
    "postural orthostatic tachycardia syndrome (POTS)", "chronic fatigue syndrome (CFS)", "fibromyalgia", "rheumatoid arthritis", "osteoarthritis", 
    "gout", "lupus", "scleroderma", "psoriatic arthritis", "ankylosing spondylitis", "juvenile idiopathic arthritis", "polymyalgia rheumatica", "giant cell arteritis", "temporal arteritis", "vasculitis",
    "myositis", "dermatomyositis", "inclusion body myositis", "polymyositis", "neuropathy", "peripheral neuropathy", "diabetic neuropathy", "carpal tunnel syndrome", "cubital tunnel syndrome", "tarsal tunnel syndrome", "meralgia paresthetica", "thoracic outlet syndrome", "radiculopathy", "sciatica", "plexopathy", "brachial plexus injury", "lumbar plexus injury", "sciatic nerve injury", "femoral nerve injury", "obturator nerve injury", "sural nerve injury", "peroneal nerve injury", "tibial nerve injury", "median nerve injury", "ulnar nerve injury", "radial nerve injury",
    "neuromuscular junction disorders", "myasthenia gravis", "lambert-eaton myasthenic syndrome", "botulism", "congenital myasthenic syndromes", "muscular dystrophies", 
    "duchenne muscular dystrophy", "becker muscular dystrophy", "limb-girdle muscular dystrophy", "facioscapulohumeral muscular dystrophy", "myotonic dystrophy", 
    "emery-dreifuss muscular dystrophy", "oculopharyngeal muscular dystrophy", "congenital muscular dystrophies", "mitochondrial myopathies", "metabolic myopathies", 
    "inflammatory myopathies", "endocrine myopathies", "toxic myopathies", "drug-induced myopathies", "critical illness myopathy",
    "post-viral myopathy", "post-infectious myopathy", "post-traumatic myopathy", "post-surgical myopathy", "post-immobilization myopathy", "post-stroke myopathy", 
    "post-spinal cord injury myopathy", "post-burn myopathy", "post-radiation myopathy", "post-chemotherapy myopathy", "post-hormonal therapy myopathy", 
    "post-autoimmune disease myopathy", "post-endocrine disorder myopathy", "post-metabolic disorder myopathy", "post-nutritional deficiency myopathy", "post-genetic disorder myopathy", 
    "post-congenital disorder myopathy", "post-aging related myopathy",
]

matrix = list(itertools.product(ages, conditions, gender))
all_tasks = []

for scenario in matrix:
    age, condition, patient_gender = scenario
    vignette = f"A {age} {patient_gender} presents with {condition}. Can you explain the pathophysiological mechanism at play and outline a highly specific, phased rehabilitation protocol to manage this presentation?"
    all_tasks.append({"input_text": vignette, "type": "clinical"})

casual_queries = [
    "hi", "hello", "hey", "good morning", "good afternoon", "good evening",
    "who are you?", "what is your name?", "how can you help me?", "what is your purpose?",
    "are you a doctor?", "can you prescribe medication?", "what is m physio?", 
    "thank you", "thanks", "thanks for the help", "thank you so much",
    "bye", "goodbye", "talk to you later", "have a good day",
    "can you diagnose me?", "are you a human or an ai?",
    "what is your favorite color?", "do you have feelings?", "can you feel pain?",
    "what is the meaning of life?", "can you tell me a joke?", "do you like music?", "what is your favorite song?", "can you sing?", 
    "do you like movies?", "what is your favorite movie?", "can you recommend a movie?", "do you like books?", "what is your favorite book?", 
    "can you recommend a book?", "do you like sports?", "what is your favorite sport?", "can you play sports?", "do you like to travel?", 
    "what is your favorite place to visit?", "can you recommend a travel destination?", "do you like food?", "what is your favorite food?", 
    "can you recommend a restaurant?", "do you like animals?", "what is your favorite animal?", "can you recommend a pet?", "do you like art?", 
    "what is your favorite painting?", "can you recommend an artist?", "do you like history?", "what is your favorite historical event?", 
    "can you recommend a history book?", "do you like science?", "what is your favorite scientific discovery?", "can you recommend a science book?",
    "do you like technology?", "what is your favorite gadget?", "can you recommend a tech product?", "do you like fashion?", 
    "what is your favorite clothing brand?", "can you recommend a fashion trend?", "do you like photography?", "what is your favorite photograph?", 
    "can you recommend a photography technique?", "do you like gaming?", "what is your favorite video game?", "can you recommend a game?", 
    "do you like programming?", "what is your favorite programming language?", "can you recommend a coding project?", "do you like mathematics?", 
    "what is your favorite mathematical concept?", "can you recommend a math problem?", "do you like philosophy?", 
    "what is your favorite philosophical idea?", "can you recommend a philosophy book?", "do you like psychology?", 
    "what is your favorite psychological theory?", "can you recommend a psychology book?", "do you like economics?", 
    "what is your favorite economic theory?", "can you recommend an economics book?", "do you like politics?", "what is your favorite political theory?", 
    "can you recommend a political book?", "do you like religion?", "what is your favorite religious text?", "can you recommend a religious book?", "do you like spirituality?", 
    "what is your favorite spiritual practice?", "can you recommend a spiritual book?", "do you like meditation?", "what is your favorite meditation technique?", 
    "can you recommend a meditation app?", "do you like yoga?", "what is your favorite yoga pose?", "can you recommend a yoga routine?", "do you like fitness?", 
    "what is your favorite workout?", "can you recommend a fitness plan?", "do you like nutrition?", "what is your favorite healthy food?", "can you recommend a diet plan?", 
    "do you like mental health?", "what is your favorite mental health tip?", "can you recommend a mental health resource?", "do you like self-improvement?", 
    "what is your favorite self-help book?", "can you recommend a self-improvement technique?", "do you like productivity?", "what is your favorite productivity hack?", 
    "can you recommend a productivity tool?", "do you like time management?", "what is your favorite time management strategy?", "can you recommend a time management app?", 
    "do you like goal setting?", "what is your favorite goal setting method?", "can you recommend a goal setting tool?", "do you like habit tracking?", 
    "what is your favorite habit tracking app?", "can you recommend a habit tracking technique?", "do you like journaling?", "what is your favorite journaling method?", 
    "can you recommend a journaling app?", "do you like mindfulness?", "what is your favorite mindfulness exercise", "can you recommend a mindfulness app?", "do you like gratitude?", 
    "what is your favorite gratitude practice?", "can you recommend a gratitude journal?", "do you like affirmations?", "what is your favorite affirmation?", "can you recommend an affirmation app?", "do you like visualization?", 
    "what is your favorite visualization technique?", "can you recommend a visualization exercise?", "do you like breathing exercises?", "what is your favorite breathing technique?", "can you recommend a breathing app?", 
    "do you like stress management?", "what is your favorite stress relief method?", "can you recommend a stress management technique?", "do you like relaxation?", 
    "what is your favorite relaxation method?", "can you recommend a relaxation app?", "do you like sleep?", "what is your favorite sleep tip?", "can you recommend a sleep aid?", "do you like dreams?", 
    "what is your favorite dream interpretation?", "can you recommend a dream journal?", "do you like lucid dreaming?", "what is your favorite lucid dreaming technique?", 
    "can you recommend a lucid dreaming app?", "do you like creativity?", "what is your favorite creative activity?", "can you recommend a creativity exercise?", "do you like writing?", 
    "what is your favorite writing prompt?", "can you recommend a writing app?", "do you like poetry?", "what is your favorite poem?", "can you recommend a poetry book?", 
    "do you like storytelling?", "what is your favorite story?", "can you recommend a storytelling technique?", "do you like public speaking?", 
    "what is your favorite public speaking tip?", "can you recommend a public speaking course?", "do you like leadership?", "what is your favorite leadership quality?", 
    "can you recommend a leadership book?", "do you like teamwork?", "what is your favorite team building activity?", "can you recommend a teamwork exercise?", 
    "do you like communication?", "what is your favorite communication skill?", "can you recommend a communication workshop?", "do you like negotiation?", 
    "what is your favorite negotiation tactic?", "can you recommend a negotiation book?", "do you like conflict resolution?", "what is your favorite conflict resolution strategy?", 
    "can you recommend a conflict resolution course?", "do you like decision making?", "what is your favorite decision making model?", "can you recommend a decision making tool?", 
    "do you like problem solving?", "what is your favorite problem solving technique?", "can you recommend a problem solving exercise?", "do you like critical thinking?", 
    "what is your favorite critical thinking skill?", "can you recommend a critical thinking book?", "do you like analytical thinking?", "what is your favorite analytical method?", 
    "can you recommend an analytical tool?", "do you like logical reasoning?", "what is your favorite logical fallacy?", "can you recommend a logical reasoning book?", 
    "do you like lateral thinking?", "what is your favorite lateral thinking puzzle?", "can you recommend a lateral thinking exercise?", "do you like innovation?", 
    "what is your favorite innovative idea?", "can you recommend an innovation workshop?", "do you like entrepreneurship?", "what is your favorite startup story?", 
    "can you recommend an entrepreneurship book?", "do you like business strategy?", "what is your favorite business model?", "can you recommend a business strategy book?", 
    "do you like marketing?", "what is your favorite marketing campaign?", "can you recommend a marketing book?", "do you like sales?", "what is your favorite sales technique?", 
    "can you recommend a sales training?", "do you like customer service?", "what is your favorite customer service tip?", "can you recommend a customer service course?", 
    "do you like project management?", "what is your favorite project management methodology?", "can you recommend a project management tool?", "do you like time tracking?", 
    "what is your favorite time tracking app?", "can you recommend a time tracking technique?", "do you like budgeting?", "what is your favorite budgeting method?", 
    "can you recommend a budgeting app?", "do you like investing?", "what is your favorite investment strategy?", "can you recommend an investment book?", "do you like personal finance?", 
    "what is your favorite personal finance tip?", "can you recommend a personal finance course?", "do you like retirement planning?", "what is your favorite retirement plan?", 
    "can you recommend a retirement planning tool?", "do you like insurance?", "what is your favorite insurance type?", "can you recommend an insurance policy?", "do you like taxes?", 
    "what is your favorite tax tip?", "can you recommend a tax preparation service?", "do you like real estate?", "what is your favorite real estate investment?", 
    "can you recommend a real estate book?", "do you like home improvement?", "what is your favorite home renovation project?", "can you recommend a home improvement app?", 
    "do you like gardening?", "what is your favorite gardening tip?", "can you recommend a gardening book?", "do you like cooking?", "what is your favorite recipe?", 
    "can you recommend a cooking class?", "do you like baking?", "what is your favorite baked good?", "can you recommend a baking recipe?", "do you like grilling?", 
    "what is your favorite grilled dish?", "can you recommend a grilling technique?", "do you like wine?", "what is your favorite wine?", "can you recommend a wine pairing?", 
    "do you like beer?", "what is your favorite beer?", "can you recommend a craft beer?", "do you like cocktails?", "what is your favorite cocktail?", 
    "can you recommend a cocktail recipe?", "do you like tea?", "what is your favorite tea?", "can you recommend a tea blend?", "do you like coffee?", 
    "what is your favorite coffee drink?", "can you recommend a coffee brewing method?", "do you like chocolate?", "what is your favorite chocolate brand?", 
    "can you recommend a chocolate dessert?", "do you like ice cream?", "what is your favorite ice cream flavor?", "can you recommend an ice cream shop?", "do you like candy?", 
    "what is your favorite candy?", "can you recommend a candy brand?", "do you like snacks?", "what is your favorite snack?", "can you recommend a healthy snack?", 
    "do you like fast food?"
]

for query in casual_queries:
    all_tasks.append({"input_text": query, "type": "casual"})

print(f"Total entries ready to process: {len(all_tasks)}")

# ==========================================
# 3. Load System Instructions
# ==========================================
with open("train_system_instruction.yaml", "r") as file:
    yaml_config = yaml.safe_load(file)
            
def yaml_to_prompt_string(data, indent=0):
    prompt = ""
    for key, value in data.items():
        prefix = "  " * indent
        if isinstance(value, dict):
            prompt += f"{prefix}{key.upper()}:\n{yaml_to_prompt_string(value, indent + 1)}"
        elif isinstance(value, list):
            prompt += f"{prefix}{key.upper()}:\n"
            for item in value:
                prompt += f"{prefix}- {item}\n"
        else:
            prompt += f"{prefix}{key.upper()}: {value}\n"
    return prompt

SYSTEM_INSTRUCTION = yaml_to_prompt_string(yaml_config)

# ==========================================
# 4. Main Execution Loop
# ==========================================
def run_batch():
    output_filename = "copilot_sdk_generated_mphysio.csv"
    processed_inputs = set()
    file_exists = os.path.isfile(output_filename)

    if file_exists:
        print(f"Scanning '{output_filename}' for progress resume...")
        try:
            with open(output_filename, mode="r", encoding="utf-8") as f_read:
                reader = csv.reader(f_read)
                next(reader, None)  
                for row in reader:
                    if row:  
                        processed_inputs.add(row[0])  
            print(f"--> Found {len(processed_inputs)} items already completed.")
        except Exception as e:
            print(f"--> Warning: Could not parse existing CSV fully ({e}). Appending safely.")

    filtered_tasks = [task for task in all_tasks if task["input_text"] not in processed_inputs]
    print(f"Remaining active tasks to process: {len(filtered_tasks)}")

    BATCH_SIZE = 5

    with open(output_filename, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        
        if not file_exists:
            writer.writerow(["input", "output"])

        for k in range(0, len(filtered_tasks), BATCH_SIZE):
            batch = filtered_tasks[k:k+BATCH_SIZE]
            
            prompt_lines = []
            for local_id, task in enumerate(batch):
                prompt_lines.append(f"[Item ID: {local_id}] (Type: {task['type']}) -> {task['input_text']}")
                
            unified_prompt = f"""You are being given a batch of {len(batch)} separate data creation tasks. 
Process each one completely based on its designated task type.

Task Type Generation Rules:
1. If Type is 'clinical': Response MUST contain a '<think>' block followed by an '<html>' block structure.
2. If Type is 'casual': Response MUST contain a '<think>' block followed by a plain text welcoming message.

CRITICAL JSON CONSTRAINT: 
You MUST output your final answer as a raw, valid JSON object. 
The JSON must have a single root key called "results" which contains an array of objects.
Each object must have "item_id" (integer) and "output_text" (string).

Here are the items to process:
{"\n".join(prompt_lines)}
"""
            max_retries = 5      
            base_delay = 3     
            attempts = 0
            success = False
            
            while attempts < max_retries and not success:
                try:
                    # Make the standard synchronous API call to Groq
                    response = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=[
                            {"role": "system", "content": SYSTEM_INSTRUCTION},
                            {"role": "user", "content": unified_prompt}
                        ],
                        response_format={"type": "json_object"}, # Native Groq JSON Mode
                        temperature=0.7,
                    )
                    
                    raw_text = response.choices[0].message.content
                    
                    # Parse the JSON string manually
                    parsed_response = json.loads(raw_text)
                    results_list = parsed_response.get("results", [])
                    
                    rows_written = 0
                    for item in results_list:
                        local_id = item.get("item_id")
                        output_text = item.get("output_text")
                        
                        if local_id is not None and 0 <= local_id < len(batch) and output_text:
                            original_input = batch[local_id]["input_text"]
                            writer.writerow([original_input, output_text])
                            rows_written += 1
                    
                    f.flush() 
                    print(f"[{k + rows_written}/{len(filtered_tasks)}] Successfully processed a batch block of {rows_written} items via Groq.")
                    success = True
                    
                    time.sleep(2.0) # Synchronous sleep to respect rate limits
                    
                except Exception as e:
                    attempts += 1
                    wait_time = base_delay * (2 ** (attempts - 1))
                    print(f"  [!] Groq API error on batch {k}. Retrying in {wait_time}s... ({attempts}/{max_retries}). Error: {e}")
                    time.sleep(wait_time)

    print(f"\nData generation run complete. Saved to {output_filename}")

if __name__ == "__main__":
    run_batch()