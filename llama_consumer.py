import json
import logging
import time

import evaluate
from kafka import KafkaConsumer
from llama_cpp import Llama
import re
import pandas as pd
import os
import nltk
nltk.download('wordnet')
nltk.download('omw-1.4')

kafka_server = ["192.168.1.16:9092"]

logging.basicConfig(
    filename="consumer_llama.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

def load_model(model_path,chat_format):
    return Llama(model_path=model_path, n_ctx=2048, n_threads=8, chat_format=chat_format, verbose=False)

def generate_lyrics(llm, lyrics, summary):
    target_min = len(lyrics.split())
    target_max = int(1.1 * target_min)

    safe_max_tokens = int(target_max * 2.0)

    output = llm.create_chat_completion(
        messages=[
            {
                "role": "user",
                "content": (
                    f"Write song lyrics based on this summary: '{summary}'.\n"
                    f"CRITICAL CONSTRAINT: The total word count must be between {target_min} and {target_max} words. "
                    f"Structure the song with clear verses and a chorus to hit this length naturally."
                ),
            }
        ],
        max_tokens=safe_max_tokens,
        temperature=0.7,
    )

    return clean_lyrics(output["choices"][0]["message"]["content"])

def clean_lyrics(lyrics):
    clean = re.sub(r"\[.*?\]", "", lyrics)
    clean = re.sub(r"Verse\s*\d*:", "", clean)
    clean = re.sub(r"Chorus\s*\d*:", "", clean)
    clean = re.sub(r"[.,:;!?]", "", clean)

    clean = "\n".join(
        line.strip() for line in clean.splitlines() if line.strip()
    )
    return clean.lower()

csv_file = "lyrics_scores_llama.csv"

if os.path.exists(csv_file):
    df_scores = pd.read_csv(csv_file)
else:
    df_scores = pd.DataFrame(columns=["original_lyrics", "generated_lyrics", "BLEU", "METEOR"])

start_time = time.time()
llama_llm = load_model("E:\Q3_K_M-00001-of-00001.gguf","llama-3")
end_time = time.time()

logging.info(f"Total time to load model: {end_time - start_time}")

consumer = KafkaConsumer(
    "lyrics_topic",
    bootstrap_servers=["192.168.12.76:9092"],
    value_deserializer=lambda v: json.loads(v.decode("utf-8")),
    auto_offset_reset="earliest",
    group_id="consumer_llama_unique",
)
start_time = time.time()
bleu_metric = evaluate.load("bleu")
end_time = time.time()
logging.info(f"Total time to load BLEU: {end_time - start_time}")

start_time = time.time()
meteor_metric = evaluate.load("meteor")
end_time = time.time()
logging.info(f"Total time to load METEOR: {end_time - start_time}")

for msg in consumer:
    value = msg.value
    original_lyrics, summary = value['original'], value['summary']
    lyrics_word_count = original_lyrics.split()

    start_time = time.time()
    generated_lyrics = generate_lyrics(llama_llm,original_lyrics,summary)
    end_time = time.time()

    logging.info(f"Total time to generate new lyrics: {end_time - start_time}")

    predictions_llama = [generated_lyrics]
    references = [original_lyrics]

    start_time = time.time()
    bleu_score_llama = bleu_metric.compute(predictions=predictions_llama, references=references)
    end_time = time.time()
    logging.info(f"Total time to calculate BLEU score: {end_time - start_time}")

    start_time = time.time()
    meteor_score_llama = meteor_metric.compute(predictions=predictions_llama, references=references)
    end_time = time.time()
    logging.info(f"Total time to calculate METEOR score: {end_time - start_time}")

    result = {
        "BLEU": bleu_score_llama["bleu"],
        "METEOR": meteor_score_llama["meteor"]
    }
    df_scores = pd.concat([df_scores, pd.DataFrame([result])], ignore_index=True)
    df_scores.to_csv(csv_file, index=False)

    print(f"Llama: Finished work")

