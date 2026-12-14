import os

from RAG_application.project_env import load_project_env

load_project_env(override=True)
print(os.getenv("MY_KEY"))
print(os.getenv("OPENAI_API_KEY"))
