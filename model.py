from openai import OpenAI

baseten_client = OpenAI(
    api_key="AFmFP7vO.Y4bNR9GEz2IBCttIx2BT2UTF3UJKsOIF",
    base_url="https://inference.baseten.co/v1"
)

class BasetenLLM:
    def __init__(self, model="meta-llama/Llama-4-Scout-17B-16E-Instruct"):
        self.model = model
    def invoke(self, prompt: str) -> str:
        try:
            response = baseten_client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,  
                temperature=0.7,
                stream=False
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"⚠️ LLM error: {e}")
            # Provide a fallback response
            if "extract" in prompt.lower():
                return "{}"  # Empty JSON for extraction requests
            elif "fitness" in prompt.lower():
                return "Based on the information provided, I need more details to assess your fitness level. Please provide your age, height, weight, and other health indicators."
            else:
                return "I'm sorry, I couldn't process that request. Please try again."
