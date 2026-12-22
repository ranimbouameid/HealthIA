from collections import Counter

from datasets import load_dataset

ds = load_dataset("lavita/MedQuAD", split="train")
print(ds.column_names, len(ds))
for k, v in ds[0].items():
    print(k, "=", str(v)[:150])
for col in ds.column_names:
    if "source" in col:
        print(col, Counter(ds[col]).most_common())
if "answer" in ds.column_names:
    lengths = sorted(len(a or "") for a in ds["answer"])
    print("réponses vides :", sum(1 for x in lengths if x == 0))
    print("longueur médiane :", lengths[len(lengths) // 2], "caractères")