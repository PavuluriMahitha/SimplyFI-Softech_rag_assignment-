"""Runs the test questions and writes test_report.csv."""
import pandas as pd

from rag import NOT_FOUND, RAGChatbot

# (type, question, expected answer, row id that should be retrieved, key text)
TESTS = [
    ("Factual", "What is the annual tuition fee for B.Tech?", "INR 95000", 14, "95"),
    ("Factual", "What is the minimum attendance requirement?", "75 percent", 35, "75"),
    ("Factual", "How many books can a student borrow?", "Four books for 14 days", 32, "14"),
    ("Factual", "What is the hostel fee?", "INR 75000 including meals", 25, "75"),
    ("Paraphrased", "By what time do hostellers need to be back at night?", "9:00 PM", 26, "9"),
    ("Paraphrased", "Can I pay my college fees in two parts?", "Yes, by 31 August and 31 January", 16, "31"),
    ("Paraphrased", "What was the biggest salary offer last season?", "INR 18 lakh per annum", 46, "18"),
    ("Paraphrased", "I lost my ID card. How do I get another?", "Written application and INR 200", 59, "200"),
    ("Out of dataset", "Who is the principal of the college?", NOT_FOUND, None, NOT_FOUND),
    ("Out of dataset", "What is the capital of France?", NOT_FOUND, None, NOT_FOUND),
    ("Out of dataset", "Does the college offer a PhD in Physics?", NOT_FOUND, None, NOT_FOUND),
    ("Out of dataset", "What is the fee for M.Tech?", NOT_FOUND, None, NOT_FOUND),
]


def main():
    bot = RAGChatbot()
    rows = []
    for kind, question, expected, row_id, key in TESTS:
        answer, sources = bot.ask(question)
        ids = [s["id"] for s in sources]
        rows.append({
            "type": kind,
            "question": question,
            "expected_answer": expected,
            "actual_answer": answer,
            "retrieved_rows": " ".join(map(str, ids)),
            "correct_row_retrieved": "n/a" if row_id is None else row_id in ids,
            "keyword_check": key in answer,
            "grounded (check by hand)": "",
        })
        print(f"[{kind}] {question}\n  -> {answer}\n")
    pd.DataFrame(rows).to_csv("test_report.csv", index=False)
    print("Saved test_report.csv")


if __name__ == "__main__":
    main()
