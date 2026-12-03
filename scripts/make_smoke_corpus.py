"""Generate a tiny synthetic Marathi/Hindi/English corpus for smoke-testing the pipeline
offline (no downloads). The text is random recombination of a few sentences: it only
checks that every stage runs, not model quality. Includes planted duplicates, PII and junk.
"""
import json
import os
import random
import sys

MR = ["पुणे हे महाराष्ट्रातील एक महत्त्वाचे शहर आहे आणि येथे अनेक शिक्षण संस्था आहेत.",
      "पावसाळ्यात सह्याद्रीच्या डोंगररांगा हिरव्यागार दिसतात.",
      "शेतकरी सकाळी लवकर उठून शेतात काम करायला जातात.",
      "मराठी भाषेला मोठी साहित्यिक परंपरा आहे आणि अनेक संत कवी होऊन गेले.",
      "गणेशोत्सव हा महाराष्ट्रातील सर्वात लोकप्रिय सण आहे.",
      "विद्यार्थ्यांनी परीक्षेची तयारी नियमितपणे केली पाहिजे.",
      "नदीकाठच्या गावांमध्ये पाण्याची सोय चांगली आहे.",
      "त्यांच्या घरात रोज संध्याकाळी भजन होते."]
HI = ["दिल्ली भारत की राजधानी है और यहाँ कई ऐतिहासिक इमारतें हैं।",
      "बारिश के मौसम में खेतों में हरियाली छा जाती है।",
      "बच्चे सुबह स्कूल जाते हैं और शाम को खेलते हैं।",
      "हिंदी साहित्य में प्रेमचंद का नाम बहुत सम्मान से लिया जाता है।",
      "रेलवे स्टेशन पर यात्रियों की भीड़ लगी हुई थी।",
      "किसान अपनी फसल के लिए अच्छे दाम की उम्मीद करते हैं।",
      "गंगा नदी के किनारे कई प्राचीन मंदिर हैं।",
      "उनके परिवार ने त्योहार के लिए नए कपड़े खरीदे।"]
EN = ["The monsoon brings heavy rain to the western coast of India every year."]


def doc(rng, pool, n):
    return " ".join(rng.choice(pool) for _ in range(n))


def main(out_dir="smoke/raw", n_docs=600, seed=0):
    rng = random.Random(seed)
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for i in range(n_docs):
        lang = "mr" if i % 2 == 0 else "hi"
        text = "\n".join(doc(rng, MR if lang == "mr" else HI, rng.randint(4, 9)) for _ in range(rng.randint(2, 5)))
        if i % 50 == 0:
            text += "\nसंपर्क: test.user@example.com, +91 9876543210"
        rows.append({"text": text, "lang": lang})
    rows += rows[:20]                                    # exact duplicates
    rows.append({"text": "!!!! #### $$$$ " * 40, "lang": "mr"})  # junk
    rows.append({"text": "छोटा", "lang": "hi"})          # too short
    rows.append({"text": doc(rng, EN, 6), "lang": "hi"})  # language mismatch
    with open(os.path.join(out_dir, "corpus.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} docs to {out_dir}/corpus.jsonl")


if __name__ == "__main__":
    main(*sys.argv[1:2])
