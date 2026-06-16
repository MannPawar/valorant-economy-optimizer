import json
import re
try:
    import openai
except ImportError:
    openai = None

class TacticalAgentFailure(Exception):
    """Raised when the LLM shotcaller fails to provide tactical constraints."""
    pass

class ShotcallerAgent:
    def __init__(self, api_base="http://localhost:11434/v1", api_key="ollama", model_name="deepseek-r1:8b"):
        self.api_base = api_base
        self.api_key = api_key
        self.model_name = model_name
        
        if openai:
            self.client = openai.OpenAI(
                base_url=self.api_base,
                api_key=self.api_key
            )
        else:
            self.client = None
            
        self.system_prompt = """
You are the Tactical Shotcaller for a professional Valorant team.
Your job is to analyze the current qualitative state of the match and translate your tactical read into hard mathematical optimization constraints for the team's economy solver.

Output ONLY a raw, pure JSON object with no markdown formatting, no code blocks, and no conversational text.
Your JSON must strictly adhere to the following schema:
{
  "force_buy": boolean (true if the team MUST spend down to 0 this round, overriding savings rules),
  "max_snipers": integer (how many operators the team is allowed to buy, 0 to 2),
  "risk_tolerance_multiplier": float (a value between 0.8 and 1.5; 1.0 is neutral. Higher means willing to risk weak buys for potential upsets),
  "min_bank_next_round": integer (an absolute minimum amount of credits the team must guarantee they carry into the next round, e.g. 15000)
}
Example:
{"force_buy": false, "max_snipers": 1, "risk_tolerance_multiplier": 1.1, "min_bank_next_round": 20000}
"""

    def analyze_situation(self, situation_text):
        """
        Calls the local LLM and parses the tactical constraints.
        Raises TacticalAgentFailure on any endpoint or parsing error.
        """
        if not self.client:
            raise TacticalAgentFailure("OpenAI SDK not installed or client unavailable.")
            
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self.system_prompt.strip()},
                    {"role": "user", "content": situation_text}
                ],
                temperature=0.1
            )
            raw_output = response.choices[0].message.content

            match = re.search(r"\{.*\}", raw_output or "", re.DOTALL)
            if not match:
                raise TacticalAgentFailure(f"No JSON object found in LLM response: {raw_output!r}")
            return json.loads(match.group(0))

        except TacticalAgentFailure:
            raise
        except Exception as e:
            raise TacticalAgentFailure(f"LLM parsing failed or endpoint unreachable: {e}")

if __name__ == "__main__":
    agent = ShotcallerAgent()
    try:
        test_text = "It is round 11, we are down 4-6, the enemy runs double operator setups on this map, and our ultimate economy is weak. We need to save for next round."
        result = agent.analyze_situation(test_text)
        print("Parsed Constraints:")
        print(json.dumps(result, indent=2))
    except TacticalAgentFailure as e:
        print(f"PIPELINE CRITICAL ERROR: {e}")
