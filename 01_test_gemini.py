import os
from dotenv import load_dotenv
from google import genai


def main():
    # 1. Φορτώνουμε τις μεταβλητές περιβάλλοντος από το αρχείο .env
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Σφάλμα: Δεν βρέθηκε το GEMINI_API_KEY στο αρχείο .env!")
        return

    # 2. Δημιουργούμε τον client του Gemini (διαβάζει αυτόματα το GEMINI_API_KEY)
    client = genai.Client(api_key=api_key)

    # 3. Στέλνουμε μια απλή δοκιμαστική ερώτηση
    print("Σύνδεση με το Gemini API...")
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents="Πες μου τον πληθυσμό της Ελλάδας το 2024 σε ελληνικά.",
    )

    print("\n--- Απάντηση από το Gemini ---")
    print(response.text)


if __name__ == "__main__":
    main()
