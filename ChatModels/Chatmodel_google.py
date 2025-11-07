import os
from dotenv import load_dotenv
import google.generativeai as genai

# Load .env file
load_dotenv()

# Get the real key from environment
api_key = os.getenv("GOOGLE_API_KEY")

# Configure client
genai.configure(api_key=api_key)

# Call model
model = genai.GenerativeModel(
    "gemini-2.5-flash",
    generation_config={
        "temperature": 0.7,       # creativity level (0 = deterministic, 1 = more random)
        # "max_output_tokens": 500, # limit number of tokens in output
        "top_p": 0.9,             # nucleus sampling
    }
)

# Generate response
for attempt in range(3):
    response = model.generate_content("Write a 6-line poem about a girl named Pravira and a boy Rudransh""Format the output as 6 numbered bullet points, one line each.")
    print(response.text, flush=True)
