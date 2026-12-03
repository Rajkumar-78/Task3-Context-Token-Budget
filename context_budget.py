try:
    import tiktoken
    ENCODER = tiktoken.get_encoding("cl100k_base")
    def count_tokens(text):
        return len(ENCODER.encode(text))
    TOKEN_METHOD = "tiktoken cl100k_base"
except Exception:
    def count_tokens(text):
        return int(len(text.split()) * 1.3) + 1
    TOKEN_METHOD = "rough estimate: words x 1.3"

SYSTEM_PROMPT = "You are a careful assistant. Answer only from retrieved context. If unsupported, say you do not know."
QUESTION = "How many casual leave days are provided per year?"
RESERVED_OUTPUT = 500
SIMULATED_CONTEXT_LIMIT = 4000
# Ranked sample chunks: the first contains the answer; later chunks include useful and distracting information.
CHUNKS = [
    "The company provides 12 casual leave days per calendar year. Employees should request casual leave from their manager in advance.",
    "Employees receive 10 sick leave days per calendar year. A medical certificate may be requested after two consecutive working days.",
    "Full-time employees receive 18 annual leave days per calendar year. Annual leave requires manager approval.",
    "The company observes 10 paid public holidays each calendar year.",
    "A maximum of 5 unused annual leave days may be carried forward. Casual leave and sick leave cannot be carried forward.",
    "Remote work is permitted up to 2 days per week for eligible employees with manager approval.",
    "Confidential information must be stored only in approved company systems.",
    "Travel expenses require manager approval before booking. Receipts are due within 10 working days.",
    "The IT service desk verifies employee identity before processing password resets.",
    "Company laptops must be returned on the final working day."
]

def fit_context(chunks, budget):
    """Add chunks in rank order while the total context token budget is not exceeded."""
    selected, used = [], 0
    for chunk in chunks:
        size = count_tokens(chunk)
        if used + size > budget:
            continue
        selected.append(chunk)
        used += size
    return selected, used

def main():
    system_tokens = count_tokens(SYSTEM_PROMPT)
    question_tokens = count_tokens(QUESTION)
    fixed_tokens = system_tokens + question_tokens + RESERVED_OUTPUT
    context_budget = SIMULATED_CONTEXT_LIMIT - fixed_tokens
    print("TOKEN METHOD:", TOKEN_METHOD)
    print("Simulated context limit:", SIMULATED_CONTEXT_LIMIT)
    print(f"System={system_tokens}, question={question_tokens}, reserved output={RESERVED_OUTPUT}")
    print("Available context budget:", context_budget)
    print("\nk | context tokens | answer correct (Y/N)")
    print("-" * 42)
    for k in (2, 5, 10):
        selected, used = fit_context(CHUNKS[:k], context_budget)
        # In this controlled demo the correct fact is present in the first retrieved chunk.
        correct = "12 casual leave days" in " ".join(selected)
        print(f"{k:<2}| {used:<14}| {'Y' if correct else 'N'}")

    print("\nLOST-IN-THE-MIDDLE DEMONSTRATION")
    long_context = [CHUNKS[0]] + CHUNKS[1:9] + ["A distracting unrelated paragraph repeated many times. " * 35] + [CHUNKS[9]]
    selected, used = fit_context(long_context, context_budget)
    print(f"Selected {len(selected)} chunks using {used} context tokens.")
    print("When a relevant fact is buried among many unrelated passages, a model may overlook it.")
    print("Mitigations: retrieve fewer high-quality chunks, rerank, deduplicate, and put the strongest evidence near the beginning/end.")

    print("\nRECOMMENDED 8K CONTEXT BUDGET (example)")
    print("System/developer instructions : 800 tokens (10%)")
    print("Retrieved context             : 4,800 tokens (60%)")
    print("Question + chat history       : 800 tokens (10%)")
    print("Reserved answer                : 1,200 tokens (15%)")
    print("Safety/formatting margin       : 400 tokens (5%)")
    print("Total                          : 8,000 tokens")

if __name__ == "__main__":
    main()
