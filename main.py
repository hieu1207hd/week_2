import os, re, json
from groq import Groq
from dotenv import load_dotenv

# Load API key
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

INPUT_DIR = "input_from_an"
MASKED_DIR = "outputs_masked"
JSON_DIR = "outputs_json"

os.makedirs(MASKED_DIR, exist_ok=True)
os.makedirs(JSON_DIR, exist_ok=True)

email_re = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
phone_re = re.compile(r"(\+84[\s\-]?\d{1,2}[\s\-]?\d{3,4}[\s\-]?\d{3,4}|0\d{9,10})")

address_keywords = ["địa chỉ", "address", "quận", "phường", "đường", "street"]
name_keywords = ["tên", "họ và tên", "fullname", "full name", "name"]

def mask_text(text):
    text = email_re.sub("[EMAIL]", text)
    text = phone_re.sub("[PHONE]", text)

    lines = text.splitlines()
    out = []

    for i, line in enumerate(lines):
        low = line.lower().strip()

        # Mask NAME: dòng đầu tiên hoặc chứa từ khóa về tên
        if i == 0 or any(k in low for k in name_keywords):
            out.append("[NAME]")

        # Mask ADDRESS
        elif any(k in low for k in address_keywords):
            out.append("[ADDRESS]")

        else:
            out.append(line)

    return "\n".join(out)


def extract_json_llm(masked_text):
    prompt = f"""
You extract structured info from CV (Vietnamese or English).

skills = Kỹ năng / Skills
experience = Kinh nghiệm / Work experience / Dự án
education = Học vấn / Education 

Return ONLY valid JSON. 
No explanation. 
No markdown. 
No text before or after JSON.
Return ONLY JSON in this format:

{{
  "skills": [],
  "experience": [],
  "education": []
}}

CV:
'''{masked_text}'''
"""

    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    text = completion.choices[0].message.content.strip()

    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError("No JSON returned")

    return json.loads(match.group())


for file in os.listdir(INPUT_DIR):
    if not file.endswith(".txt"):
        continue

    with open(os.path.join(INPUT_DIR, file), "r", encoding="utf-8") as f:
        raw_text = f.read()

    masked_text = mask_text(raw_text)

    with open(os.path.join(MASKED_DIR, file), "w", encoding="utf-8") as f:
        f.write(masked_text)

    try:
        result = extract_json_llm(masked_text)
    except Exception as e:
        print("LLM error:", e)
        result = {"skills": [], "experience": [], "education": []}

    with open(os.path.join(JSON_DIR, file.replace(".txt", ".json")), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("Done:", file)

print("DONE TASK 2")