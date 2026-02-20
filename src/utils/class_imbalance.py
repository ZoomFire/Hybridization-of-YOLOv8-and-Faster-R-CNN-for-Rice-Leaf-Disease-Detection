import os
from collections import Counter

def detect_class_imbalance(label_dir, class_names, threshold=0.5):
    counter = Counter()

    if not os.path.exists(label_dir):
        raise FileNotFoundError(f"❌ Label directory not found: {label_dir}")

    for file in os.listdir(label_dir):
        if not file.endswith(".txt"):
            continue

        file_path = os.path.join(label_dir, file)

        # skip empty label files
        if os.path.getsize(file_path) == 0:
            continue

        with open(file_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 1:
                    continue
                cls_id = int(parts[0])
                counter[cls_id] += 1

    if len(counter) == 0:
        print("\n❌ NO VALID LABELS FOUND")
        print("👉 Possible reasons:")
        print(" - labels folder empty")
        print(" - labels not copied during preprocessing")
        print(" - labels are empty / wrong format")
        return []

    max_count = max(counter.values())

    print("\n📊 CLASS DISTRIBUTION\n")

    rare_classes = []

    for cls_id, count in counter.items():
        ratio = count / max_count
        cls_name = class_names[cls_id]

        print(f"{cls_name:20s} | {count:5d} | ratio: {ratio:.2f}")

        if ratio < threshold:
            rare_classes.append(cls_name)

    print("\n⚠ Rare classes:")
    for c in rare_classes:
        print(" -", c)

    return rare_classes
