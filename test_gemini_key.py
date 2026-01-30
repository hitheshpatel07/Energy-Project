import os

try:
    from google import genai
except Exception as e:
    print("❌ google-genai SDK not installed:", e)
    raise SystemExit()

KEY = os.getenv("GOOGLE_API_KEY")
if not KEY:
    print("❌ GOOGLE_API_KEY is NOT set in your environment.")
    raise SystemExit()

print("🔍 Using Client-based Gemini API...")

try:
    # Create a client
    client = genai.Client(api_key=KEY)

    # Try generating text
    resp = client.models.generate_content(
        model="gemini-2.0-flash",
        contents="Say OK if my API key works."
    )

    print("✅ API KEY WORKING!")
    print("Model Response:", resp.text)

except Exception as e:
    print("❌ API KEY FAILED:")
    print(e)
