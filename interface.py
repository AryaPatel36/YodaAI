# interface.py
from generate import generate_text

if __name__ == "__main__":
    prompt = input("Enter your prompt: ")
    print("\nGenerated Yoda-style text:\n")
    print(generate_text(prompt))
