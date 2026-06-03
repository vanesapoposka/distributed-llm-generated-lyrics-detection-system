import json
import logging
import time
import re

import pandas as pd
from kafka import KafkaProducer
from llama_cpp import Llama

kafka_server = ["SERVER::IP::ADDRESS:9092"]

logging.basicConfig(
    filename="producer_mistral.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

def load_model(model_path, chat_format):
    return Llama(
        model_path=model_path,
        n_ctx=2048,
        n_threads=1,
        chat_format=chat_format,
        verbose=False,
    )

def summarize_lyrics(llm, lyrics, max_tokens=256):
    prompt_content = (
        "Analyze the provided song lyrics and generate a highly concise, dense summary "
        "of their core thematic essence. Follow these strict constraints:\n"
        "1. Capture the central narrative arc, emotional tone, and underlying metaphors.\n"
        "2. Do NOT use introductory filler like 'This song is about' or 'The lyrics describe'. "
        "Start directly with the core substance.\n"
        "3. Focus on semantic concepts and thematic depth, avoiding direct quoting of "
        "entire phrases where possible.\n\n"
        f"Lyrics:\n{lyrics}"
    )

    output = llm.create_chat_completion(
        messages=[
            {
                "role": "user",
                "content": prompt_content,
            }
        ],
        max_tokens=max_tokens,
        temperature=0.5,
    )
    return output["choices"][0]["message"]["content"].strip()

def clean_lyrics(lyrics):
    clean = re.sub(r"\[.*?\]", "", lyrics)
    clean = re.sub(r"Verse\s*\d*:", "", clean)
    clean = re.sub(r"Chorus\s*\d*:", "", clean)
    clean = re.sub(r"[.,:;!?]", "", clean)
    clean = "\n".join(line.strip() for line in clean.splitlines() if line.strip())
    return clean.lower()

logging.info(f"Producer started at {time.time()}")

t0 = time.time()
mistral_llm = load_model(
    "E:/llm_models/mistral-7b-instruct-v0.1.Q4_K_M.gguf",
    "mistral-instruct",
)
print(f"Model load time: {time.time() - t0:.6f}s")

t0 = time.time()
producer = KafkaProducer(
    bootstrap_servers=kafka_server,
    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
)
print(f"Producer connection time: {time.time() - t0:.6f}s")

df = pd.read_csv("songs_dataset.csv")

for index, row in df.iterrows():
    logging.info(f"Message {index} started at {time.time()}")

    original_lyrics = clean_lyrics(row["lyrics"])

    t0 = time.time()
    summary = summarize_lyrics(mistral_llm, original_lyrics)
    generation_time = time.time() - t0

    print(
        f"Summary generation time for {index}: {generation_time:.6f}s"
    )

    message = {
        "original": original_lyrics,
        "summary": summary,
        "produced_at": time.time(),
        "producer_index": index,
    }

    producer.send("lyrics_topic", value=message)
    print(f"Message {index} sent at {message['produced_at']}")

    print(f"Sent lyrics and summary for {index} to Kafka")

producer.flush()
producer.close()

logging.info("Producer finished")
