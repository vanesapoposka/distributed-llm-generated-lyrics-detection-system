import json
import logging
import time
import re
import os

import evaluate
import pandas as pd
import nltk
from kafka import KafkaConsumer
from llama_cpp import Llama

nltk.download("wordnet")
nltk.download("omw-1.4")

logging.basicConfig(
    filename="consumer_mistral.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

def load_model(model_path, chat_format):
    return Llama(
        model_path=model_path,
        n_ctx=2048,
        n_threads=8,
        chat_format=chat_format,
        verbose=False,
    )

def clean_lyrics(lyrics):
    clean = re.sub(r"\[.*?\]", "", lyrics)
    clean = re.sub(r"Verse\s*\d*:", "", clean)
    clean = re.sub(r"Chorus\s*\d*:", "", clean)
    clean = re.sub(r"[.,:;!?]", "", clean)
    clean = "\n".join(line.strip() for line in clean.splitlines() if line.strip())
    return clean.lower()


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


csv_file = "lyrics_scores_mistral.csv"
if os.path.exists(csv_file):
    df_scores = pd.read_csv(csv_file)
else:
    df_scores = pd.DataFrame(columns=["BLEU", "METEOR"])

logging.info(f"Program started at {time.time()}")

t0 = time.time()
mistral_llm = load_model(
    "E:/llm_models/mistral-7b-instruct-v0.1.Q4_K_M.gguf",
    "mistral-instruct",
)
logging.info(f"Model load time: {time.time() - t0:.6f}s")

t0 = time.time()
consumer = KafkaConsumer(
    "lyrics_topic",
    bootstrap_servers=["SERVER::IP::ADDRESS:9092"],
    value_deserializer=lambda v: json.loads(v.decode("utf-8")),
    auto_offset_reset="earliest",
    group_id="consumer_mistral_unique",
)
print(f"Total time for consumer to connect to Kafka: {time.time()-t0}")
t0 = time.time()
bleu_metric = evaluate.load("bleu")
logging.info(f"BLEU load time: {time.time() - t0:.6f}s")

t0 = time.time()
meteor_metric = evaluate.load("meteor")
logging.info(f"METEOR load time: {time.time() - t0:.6f}s")

while True:
    poll_start = time.time()
    records = consumer.poll(timeout_ms=1000)
    poll_end = time.time()

    kafka_poll_wait = poll_end - poll_start
    print(f"Kafka poll wait time: {kafka_poll_wait:.6f}s")

    for tp, msgs in records.items():
        for msg in msgs:
            receive_time = time.time()
            value = msg.value

            produced_time = value.get("produced_at")
            if produced_time:
                kafka_latency = receive_time - produced_time
                print(
                    f"Kafka per-message latency: {kafka_latency:.6f}s"
                )
            else:
                print("Kafka per-message latency: N/A (no producer timestamp)")

            original_lyrics = value["original"]
            summary = value["summary"]

            t0 = time.time()
            generated_lyrics = generate_lyrics(
                mistral_llm, original_lyrics, summary
            )
            generation_time = time.time() - t0
            print(f"Generation time: {generation_time:.6f}s")

            t0 = time.time()
            bleu_score = bleu_metric.compute(
                predictions=[generated_lyrics],
                references=[original_lyrics],
            )
            bleu_time = time.time() - t0
            logging.info(f"BLEU time: {bleu_time:.6f}s")

            t0 = time.time()
            meteor_score = meteor_metric.compute(
                predictions=[generated_lyrics],
                references=[original_lyrics],
            )
            meteor_time = time.time() - t0
            logging.info(f"METEOR time: {meteor_time:.6f}s")

            df_scores = pd.concat(
                [
                    df_scores,
                    pd.DataFrame(
                        [{
                            "BLEU": bleu_score["bleu"],
                            "METEOR": meteor_score["meteor"],
                        }]
                    ),
                ],
                ignore_index=True,
            )
            df_scores.to_csv(csv_file, index=False)

            print("Mistral: Finished work")
