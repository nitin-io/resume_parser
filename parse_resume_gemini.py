from ast import arguments
import pymupdf
from google import genai
import json
import sys
global resume_path

try:
    resume_path = sys.argv[1]
except IndexError:
    print("missing file path")
    print("exiting...")
    exit()

MAXIMUM_TEXT_LENGTH = 5000
client = genai.Client()
resume_text = ""
doc = pymupdf.open(resume_path)
for page in doc:
    resume_text += page.get_text()

resume_text_length = len(resume_text)
if (resume_text_length > MAXIMUM_TEXT_LENGTH):
    print(f"Warning: Parsing resume with length {resume_text_length}, which is large than {MAXIMUM_TEXT_LENGTH}, extra text will be sliced")
else:
    print(f"Resume Character Count: {resume_text_length}")
prompt = f"""
Extract the following from the given resume text:
- full name (capitalize first letter of first and last name, rest lowercase)
- email
- phone number
- total years of experience (numeric only, if not set to 0)
- country code (only if present in the phone number, without + in front, else null)

Return the answer strictly as a JSON object with keys: name, email, phone, experience, country_code.
Do not include any extra text, comments, or code fences in the response. Only output raw JSON.

Resume:
{resume_text[:MAXIMUM_TEXT_LENGTH]}

"""

try:
    response = client.models.generate_content(
        model="gemini-2.0-flash", contents=prompt
    )

    details = response.text.replace("```json", "").replace("```", "")

    print(json.loads(details))
except Exception as e:
    print(e)
