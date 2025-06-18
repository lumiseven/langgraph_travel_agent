# client_example.py - Example client to test the travel agent API

import requests
import json
from typing import Dict, Any

import uuid

class TravelAgentClient:
    def __init__(self, base_url: str = "http://localhost:8000", auto_save_session: bool = True):
        self.base_url = base_url
        self.session_id = None
        self.auto_save_session = auto_save_session

    def chat(self, message: str, user_id: str = "demo_user", session_id: str = None) -> Dict[str, Any]:
        """Send a message to the travel agent and get a response."""
        sid = session_id if session_id is not None else self.session_id
        payload = {
            "message": message,
            "user_id": user_id,
            "session_id": sid
        }

        response = requests.post(f"{self.base_url}/chat", json=payload)

        if response.status_code == 200:
            result = response.json()
            # 自动保存 session_id（仅第一次）
            if self.auto_save_session and not self.session_id:
                # 尝试从响应体获取 session_id，如果没有则用 payload 里的
                self.session_id = payload["session_id"]
            return result
        else:
            return {"error": f"Request failed: {response.status_code}", "details": response.text}

def run_example_conversation():
    """Run an example conversation with the travel agent."""
    client = TravelAgentClient(auto_save_session=False)

    print("🌍 Travel Agent Demo")
    print("===================\n")

    # Example conversation flow
    conversations = [
        "I want to plan a trip to Tokyo next month",
        "I'm traveling from San Francisco on March 15th for 5 days",
        "I need a hotel recommendation for 2 guests",
        "What are the top attractions in Tokyo?",
        "What's the weather like there in March?"
    ]

    for i, message in enumerate(conversations, 1):
        # 每次生成唯一 session_id
        session_id = f"session_demo_user_{uuid.uuid4().hex}"
        print(f"👤 User: {message} (session_id: {session_id})")

        response = client.chat(message, session_id=session_id)

        if "error" in response:
            print(f"❌ Error: {response['error']}")
            break

        print(f"🤖 Agent: {response['response']}")

        if response.get('suggestions'):
            print(f"💡 Suggestions: {', '.join(response['suggestions'])}")

        if response.get('booking_options'):
            print(f"🎯 Found {len(response['booking_options'])} booking options")
            for option in response['booking_options'][:2]:  # Show first 2
                if 'name' in option:  # Hotel
                    print(f"   🏨 {option['name']} - ${option.get('price_per_night', 'N/A')}/night")
                elif 'airline' in option:  # Flight
                    print(f"   ✈️  {option['airline']} {option['flight_number']} - ${option.get('price', 'N/A')}")

        if response.get('next_steps'):
            print(f"📋 Next steps: {', '.join(response['next_steps'])}")

        print("-" * 50)

def interactive_mode():
    """Run interactive chat with the travel agent."""
    client = TravelAgentClient()
    # 始终使用同一个 session_id
    session_id = f"session_interactive_{uuid.uuid4().hex}"

    print("🌍 Interactive Travel Agent")
    print("Type 'quit' to exit, 'help' for examples")
    print("=" * 40)

    while True:
        try:
            user_input = input("\n👤 You: ").strip()

            if user_input.lower() == 'quit':
                print("👋 Thanks for using the Travel Agent! Safe travels!")
                break

            if user_input.lower() == 'help':
                print("\n💡 Example requests you can try:")
                examples = [
                    "I want to fly from New York to London next month",
                    "Find me a hotel in Paris for 3 nights",
                    "Plan a weekend trip to Barcelona for 2 people", 
                    "What's the weather like in Rome in April?",
                    "What are the must-see attractions in Tokyo?"
                ]
                for example in examples:
                    print(f"   • {example}")
                continue

            if not user_input:
                continue

            response = client.chat(user_input, session_id=session_id)

            if "error" in response:
                print(f"❌ Error: {response['error']}")
                continue

            print(f"\n🤖 Agent: {response['response']}")

            if response.get('suggestions'):
                print(f"\n💡 I can also help with: {', '.join(response['suggestions'])}")

            if response.get('booking_options'):
                print(f"\n🎯 I found {len(response['booking_options'])} options:")
                for i, option in enumerate(response['booking_options'][:3], 1):
                    if 'name' in option:  # Hotel
                        print(f"   {i}. 🏨 {option['name']} - ${option.get('price_per_night', 'N/A')}/night (⭐{option.get('rating', 'N/A')})")
                    elif 'airline' in option:  # Flight
                        print(f"   {i}. ✈️  {option['airline']} {option['flight_number']} - ${option.get('price', 'N/A')} ({option.get('duration', 'N/A')})")

        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        interactive_mode()
    else:
        run_example_conversation()
        print("\nTo run in interactive mode, use: python client_example.py --interactive")