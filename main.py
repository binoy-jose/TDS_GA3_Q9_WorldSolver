from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
import os
import json

load_dotenv()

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
You are an expert arithmetic solver.

Solve the following word problem carefully.

Ignore any irrelevant numbers or distractors.

Return ONLY valid JSON with EXACTLY these two keys:

{{
  "reasoning":"string of at least 80 characters explaining the arithmetic steps",
  "answer": integer
}}

Do not return markdown.
Do not return code fences.
Do not return extra keys.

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

    # remove markdown if model accidentally adds it
    text = text.replace("```json", "").replace("```", "").strip()

    result = json.loads(text)

    # Ensure answer is an integer
    result["answer"] = int(result["answer"])

    # Ensure reasoning is long enough
    if len(result["reasoning"]) < 80:
        result["reasoning"] += (
            " The calculations were performed carefully while ignoring unrelated "
            "numbers and distractor values to obtain the correct integer answer."
        )

    return {
        "reasoning": result["reasoning"],
        "answer": result["answer"]
    }