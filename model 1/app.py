import argparse
import sys
import logging
from src.agents import ask, get_retriever

logging.basicConfig(level=logging.WARNING)

def main():
    print("=====================================================")
    print(" Explainable Legal AI Assistant — Bangladeshi Law ")
    print("=====================================================")
    print("Type 'exit' or 'quit' to stop.\n")
    
    # Pre-warm the retriever so the user isn't waiting on the first turn
    print("[System] Initializing indexes (this may take a moment on first run)...")
    try:
        retriever = get_retriever()
    except Exception as e:
        print(f"[System Error] Failed to initialize retriever: {e}")
        return

    print("[System] Ready!\n")
    
    session_id = "user_cli_session"

    while True:
        try:
            query = input("You: ")
            if query.lower().strip() in ["exit", "quit"]:
                break
            if not query.strip():
                continue
                
            print("\n[System] Thinking...")
            result = ask(query, session_id=session_id, retriever=retriever)
            
            print(f"\nAssistant: {result.get('answer', '')}")
            
            citations = result.get('citations', [])
            if citations:
                print(f"\n[Citations Verified: {', '.join(citations)}]")
            
            print("\n" + "-" * 50 + "\n")
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\n[Error] {e}\n")

if __name__ == "__main__":
    main()
