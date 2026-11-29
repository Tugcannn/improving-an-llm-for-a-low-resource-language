from datasets import load_from_disk

DATA_DIR = "data/datasets"

tatoeba = load_from_disk(f"{DATA_DIR}/tatoeba_en_tr")
xnli = load_from_disk(f"{DATA_DIR}/xnli_tr")
wiki = load_from_disk(f"{DATA_DIR}/turkish_wikipedia")

print("\n========== TATOEBA EN-TR ==========")
print(tatoeba)
print("Size:", len(tatoeba["test"]))
for i in range(5):
    ex = tatoeba["test"][i]
    print(f"\n[{i}]")
    print("TR:", ex["sentence1"].strip())
    print("EN:", ex["sentence2"].strip())
    print("lang:", ex["lang"])

print("\n========== XNLI TURKISH ==========")
print(xnli)
print("Train:", len(xnli["train"]))
print("Validation:", len(xnli["validation"]))
print("Test:", len(xnli["test"]))
label_map = {0: "entailment", 1: "neutral", 2: "contradiction"}

for i in range(5):
    ex = xnli["test"][i]
    print(f"\n[{i}]")
    print("Premise:", ex["premise"])
    print("Hypothesis:", ex["hypothesis"])
    print("Label:", ex["label"], label_map[ex["label"]])

print("\n========== TURKISH WIKIPEDIA ==========")
print(wiki)
print("Articles:", len(wiki["train"]))

for i in range(3):
    ex = wiki["train"][i]
    print(f"\n[{i}]")
    print("Title:", ex["title"])
    print("Text preview:")
    print(ex["text"][:700].replace("\n", " "))