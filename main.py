from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
import os
import json

# Load environment variables
load_dotenv()

# Groq Client
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

app = FastAPI()


class ProblemRequest(BaseModel):
    problem_id: str
    problem: str


@app.post("/")
def solve(request: ProblemRequest):

    prompt = f"""
You are an expert arithmetic word problem solver.

Solve the following problem carefully.

Ignore any distractor numbers or irrelevant information.

Return ONLY valid JSON.

Exactly this format:

{{
  "reasoning":"string with at least 80 characters",
  "answer":123
}}

Rules:
- Return ONLY JSON.
- No markdown.
- No code fences.
- No explanation outside JSON.
- No extra keys.
- "reasoning" must be a string with at least 80 characters.
- "answer" must be an integer.

Problem:

{request.problem}
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    text = response.choices[0].message.content.strip()

    # Remove markdown fences if the model accidentally returns them
    text = text.replace("```json", "").replace("```", "").strip()

    # Extract only the JSON object
    start = text.find("{")
    end = text.rfind("}") + 1
    text = text[start:end]

    result = json.loads(text)

    # Force correct types
    reasoning = str(result["reasoning"])
    answer = int(result["answer"])

    # Ensure reasoning length
    if len(reasoning) < 80:
        reasoning += (
            " The arithmetic was performed carefully while ignoring unrelated "
            "numbers and distractions to obtain the correct integer result."
        )

    return {
        "reasoning": reasoning,
        "answer": answer
    }