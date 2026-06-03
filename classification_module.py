import csv
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)


def calculate_similarity_scores(original_lyrics: str, generated_lyrics: str):
    original_tokens = nltk.word_tokenize(original_lyrics.lower())
    generated_tokens = nltk.word_tokenize(generated_lyrics.lower())

    chencherry = SmoothingFunction()
    bleu = sentence_bleu([original_tokens], generated_tokens, smoothing_function=chencherry.method1)
    meteor = meteor_score([original_tokens], generated_tokens)

    return bleu, meteor


def classify_lyrics(original_lyrics: str, generated_lyrics: str, t_bleu: float, t_meteor: float):
    bleu, meteor = calculate_similarity_scores(original_lyrics, generated_lyrics)
    is_ai = bleu > t_bleu and meteor > t_meteor
    return is_ai, bleu, meteor


def process_lyrics_dataset(csv_file_path: str, t_bleu: float = 0.35, t_meteor: float = 0.40):
    print(f"Opening data file: {csv_file_path}\n")

    with open(csv_file_path, mode='r', encoding='utf-8') as file:
        reader = csv.DictReader(file)

        for index, row in enumerate(reader, start=1):
            original = row.get('original_lyrics', '').strip()
            generated = row.get('generated_lyrics', '').strip()

            if not original or not generated:
                continue

            is_ai_generated, b_score, m_score = classify_lyrics(original, generated, t_bleu, t_meteor)
            verdict = "AI-GENERATED" if is_ai_generated else "HUMAN-WRITTEN"

            print(f"[Row {index}] processing completed")
            print(f"Original text snippet:  {original[:60]}...")
            print(f"Generated text snippet: {generated[:60]}...")
            print(f"Metrics evaluation:     BLEU: {b_score:.4f} | METEOR: {m_score:.4f}")
            print(f"Classification verdict: {verdict}\n")


if __name__ == "__main__":
    CSV_PATH = "lyrics_summary.csv"

    THRESHOLD_BLEU = 0.30
    THRESHOLD_METEOR = 0.35

    try:
        process_lyrics_dataset(CSV_PATH, t_bleu=THRESHOLD_BLEU, t_meteor=THRESHOLD_METEOR)
    except FileNotFoundError:
        print(f"Error: Could not find the file '{CSV_PATH}'. Please check the path and try again.")