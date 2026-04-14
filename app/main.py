from __future__ import annotations

import json

from agent import ToolServerAgent


def main() -> None:
    agent = ToolServerAgent()
    print("Harshwal Consulting Agent CLI")
    print("Type 'exit' to quit. Make sure the FastAPI tool server is running on http://127.0.0.1:8000")

    while True:
        user_input = input("\nYou> ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Exiting.")
            break
        if not user_input:
            continue

        for event in agent.run_stream(user_input):
            if event["type"] == "thought":
                print(f"Thought> {event['thought']}")
            elif event["type"] == "tool":
                print(f"Tool> {event['tool']}")
                print(f"Observation> {json.dumps(event['observation'], indent=2)}")
            elif event["type"] == "final":
                print(f"Answer> {event['final_answer']}")


if __name__ == "__main__":
    main()
