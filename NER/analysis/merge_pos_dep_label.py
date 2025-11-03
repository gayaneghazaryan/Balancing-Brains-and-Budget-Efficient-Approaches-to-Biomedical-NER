"""
Helper for creating a merged file with the token text, POS, DEP, and label information.
"""
from pathlib import Path


def read_pos_file(path):
    return [line.strip().split("\t") if line.strip() else ("", "") for line in open(path, encoding="utf-8")]


def read_dep_file(path):
    return [line.strip().split("\t") if line.strip() else ("", "") for line in open(path, encoding="utf-8")]


def read_iob_file(path):
    data = []
    with open(path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                data.append(("", ""))
                continue
            if "|" not in line:
                print(f"[!] Malformed IOB line skipped at line {idx}: {repr(line)}")
                continue

            parts = line.split("|")
            if len(parts) != 2:
                print(f"[!] Unexpected format in IOB line {idx}: {repr(line)}")
                continue

            word, label = parts
            word = word.strip()
            label = label.strip()

            if word == "":
                print(f"[!] Skipping empty word at line {idx}: {repr(line)}")
                continue

            data.append((word, label))
    return data


def group_sentences(data):
    sentences = []
    current = []
    for item in data:
        if item == ("", ""):
            if current:
                sentences.append(current)
                current = []
        else:
            current.append(item)
    if current:
        sentences.append(current)
    return sentences


def merge_files(pos_path, dep_path, iob_path, output_path):
    pos_data = read_pos_file(pos_path)
    dep_data = read_dep_file(dep_path)
    iob_data = read_iob_file(iob_path)

    pos_sentences = group_sentences(pos_data)
    dep_sentences = group_sentences(dep_data)
    iob_sentences = group_sentences(iob_data)

    assert len(pos_sentences) == len(dep_sentences) == len(iob_sentences), \
        f"Sentence counts differ: POS={len(pos_sentences)}, DEP={len(dep_sentences)}, IOB={len(iob_sentences)}"

    with open(output_path, "w", encoding="utf-8") as out:
        for i, (pos_sent, dep_sent, iob_sent) in enumerate(zip(pos_sentences, dep_sentences, iob_sentences)):
            if not (len(pos_sent) == len(dep_sent) == len(iob_sent)):
                print(
                    f"[!] Token mismatch in sentence {i}: POS={len(pos_sent)}, DEP={len(dep_sent)}, IOB={len(iob_sent)}")
                continue
            for (w1, pos), (w2, dep), (w3, label) in zip(pos_sent, dep_sent, iob_sent):
                w1, w2, w3 = w1.strip(), w2.strip(), w3.strip()
                assert w1 == w2 == w3, f"Token mismatch: {repr(w1)}, {repr(w2)}, {repr(w3)}"
                out.write(f"{w1}\t{pos}\t{dep}\t{label}\n")
            out.write("\n")


def main():
    base_path = Path("../data-disease")  # Adjust if needed
    splits = ["train", "dev", "test"]

    for split in splits:
        pos_file = base_path / f"word_pos_tags_{split}.txt"
        dep_file = base_path / f"word_dep_{split}.txt"
        iob_file = base_path / f"{split}.iob"
        out_file = base_path / f"word_pos_dep_label_{split}.txt"

        if pos_file.exists() and dep_file.exists() and iob_file.exists():
            merge_files(pos_file, dep_file, iob_file, out_file)
            print(f"[✓] Merged {split} to {out_file}")
        else:
            print(f"[!] Skipping {split} — missing one or more files.")

    # Merge all individual split txts
    merged_output = base_path / "word_pos_dep_label_all.txt"
    with open(merged_output, "w", encoding="utf-8") as out:
        for split in splits:
            split_file = base_path / f"word_pos_dep_label_{split}.txt"
            if split_file.exists():
                with open(split_file, "r", encoding="utf-8") as sf:
                    out.writelines(sf.readlines())
    print(f"[✓] All splits merged into {merged_output}")


if __name__ == "__main__":
    main()
