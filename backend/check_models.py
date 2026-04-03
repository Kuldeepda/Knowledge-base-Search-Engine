# save as check_llm_models.py
from google import genai

client = genai.Client(api_key="AIzaSyD_DsPUtlGpCRbeqm21g_UcqwcPdzdKA-Q")

for m in client.models.list():
    if "generate" in str(m.supported_actions):
        print(m.name)