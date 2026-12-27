"""Build reference-transcript SpokenWOZ contexts for the internal split.

From the repository root, with pandas installed:
    python preprocessing/construire_contextes.py /path/to/data.json

Use ssz1111/SpokenWOZ-Train-Text at the revision in data_splits/split_protocol.json.
The notebook's state and window functions are preserved. The CLI reads the
published split IDs instead of resampling. Output files contain dialogue text
and reference labels. Keep them outside Git and load only trusted pickles.
B0 has no speaker prefix. All other windows end with USER: <current text>.
The tracker prompt is added downstream, not here.

The 15 pickles go to <root>/data/contexts (pass --root to change the
project root). The original Kaggle training and evaluation scripts read
from a mounted notebook output. Set SOURCE there to this same root for
a local run. Training also requires the tokenizer and selector split
artifact. This script only prepares contexts and reference states.
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def flatten_metadata(metadata):
    state = {}

    for domain, domain_data in metadata.items():
        if not isinstance(domain_data, dict):
            continue

        for section in ["semi", "book"]:
            values = domain_data.get(section, {})

            if not isinstance(values, dict):
                continue

            for slot, value in values.items():
                # certains champs book peuvent contenir des listes/dicts
                if slot == "booked":
                    continue

                if value is None:
                    continue

                value = str(value).strip()

                if value == "" or value.lower() in ["not mentioned", "none"]:
                    continue

                state[f"{domain}-{slot}"] = value

    return state

def build_turns(data):
    rows = []
    for dialogue_id, dialogue in data.items():
        log = dialogue["log"]

        for i in range(0, len(log) - 1, 2):
            user_turn = log[i]
            system_turn = log[i + 1]

            user_text = user_turn.get("text", "").strip()
            metadata = system_turn.get("metadata", {})

            state = flatten_metadata(metadata)

            target_state = "; ".join(
                f"{slot}={value}"
                for slot, value in sorted(state.items())
            )

            rows.append({
                "dialogue_id": dialogue_id,
                "user_turn_index": i,
                "user_text": user_text,
                "target_state": target_state,
                "nb_active_slots": len(state)
            })

    return pd.DataFrame(rows)


def build_b0(split_df):
    out = split_df.copy()
    out["B0"] = out["user_text"].fillna("").str.strip()
    return out


def build_b1_for_split(split_df, raw_data):
    rows = []

    for _, row in split_df.iterrows():
        dialogue_id = row["dialogue_id"]
        i = row["user_turn_index"]

        log = raw_data[dialogue_id]["log"]

        parts = []

        # 1 échange précédent complet si disponible
        if i >= 2:
            prev_user = log[i - 2].get("text", "").strip()
            prev_system = log[i - 1].get("text", "").strip()

            parts.append(f"USER: {prev_user}")
            parts.append(f"SYSTEM: {prev_system}")

        # tour utilisateur courant
        current_user = log[i].get("text", "").strip()
        parts.append(f"USER: {current_user}")

        b1_text = "\n".join(parts)

        rows.append({
            **row.to_dict(),
            "B1": b1_text
        })

    return pd.DataFrame(rows)


def build_b2_for_split(split_df, raw_data):
    rows = []

    for _, row in split_df.iterrows():
        dialogue_id = row["dialogue_id"]
        i = row["user_turn_index"]

        log = raw_data[dialogue_id]["log"]
        parts = []

        # Deux échanges précédents complets
        start = max(0, i - 4)

        for j in range(start, i, 2):
            prev_user = log[j].get("text", "").strip()
            prev_system = log[j + 1].get("text", "").strip()

            parts.append(f"USER: {prev_user}")
            parts.append(f"SYSTEM: {prev_system}")

        # Tour utilisateur courant
        current_user = log[i].get("text", "").strip()
        parts.append(f"USER: {current_user}")

        b2_text = "\n".join(parts)

        rows.append({
            **row.to_dict(),
            "B2": b2_text
        })

    return pd.DataFrame(rows)


def build_b4_for_split(split_df, raw_data):
    rows = []

    for _, row in split_df.iterrows():
        dialogue_id = row["dialogue_id"]
        i = row["user_turn_index"]

        log = raw_data[dialogue_id]["log"]
        parts = []

        # 4 échanges précédents complets
        start = max(0, i - 8)

        for j in range(start, i, 2):
            prev_user = log[j].get("text", "").strip()
            prev_system = log[j + 1].get("text", "").strip()

            parts.append(f"USER: {prev_user}")
            parts.append(f"SYSTEM: {prev_system}")

        # Tour utilisateur courant
        current_user = log[i].get("text", "").strip()
        parts.append(f"USER: {current_user}")

        rows.append({
            **row.to_dict(),
            "B4": "\n".join(parts)
        })

    return pd.DataFrame(rows)


def build_bfull_for_split(split_df, raw_data):
    rows = []

    for _, row in split_df.iterrows():
        dialogue_id = row["dialogue_id"]
        i = row["user_turn_index"]

        log = raw_data[dialogue_id]["log"]
        parts = []

        # Tout l'historique avant le tour courant
        for j in range(0, i):
            text = log[j].get("text", "").strip()

            if j % 2 == 0:
                parts.append(f"USER: {text}")
            else:
                parts.append(f"SYSTEM: {text}")

        # Tour utilisateur courant
        current_user = log[i].get("text", "").strip()
        parts.append(f"USER: {current_user}")

        rows.append({
            **row.to_dict(),
            "BFULL": "\n".join(parts)
        })

    return pd.DataFrame(rows)


BUILDERS = {
    "B0": lambda frame, data: build_b0(frame),
    "B1": build_b1_for_split,
    "B2": build_b2_for_split,
    "B4": build_b4_for_split,
    "BFULL": build_bfull_for_split,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_json", type=Path)
    parser.add_argument("--splits", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data_splits")
    parser.add_argument("--root", type=Path,
                        default=Path("/kaggle/working/SpokenWOZ_Context_DST"))
    args = parser.parse_args()
    ids = pd.read_csv(args.splits / "dialogue_partitions.csv", dtype=str)
    protocol = json.loads((args.splits / "split_protocol.json").read_text(encoding="utf-8"))
    if (ids.dialogue_id.duplicated().any() or ids.isna().any().any()
            or ids.partition.value_counts().to_dict() != protocol["partition_sizes"]):
        raise ValueError("Invalid partition identifiers or counts")
    with args.data_json.open(encoding="utf-8") as source:
        data = json.load(source)
    if set(ids.dialogue_id) != set(data):
        raise ValueError("Input IDs differ from the published partition manifest")
    turns = build_turns(data)
    roles = turns.dialogue_id.map(ids.set_index("dialogue_id").partition)
    counts = dict(dst_training=65521, dst_validation=1884, selector_training=5401,
                  selector_calibration=1884, internal_test=9003)
    if roles.value_counts().to_dict() != counts:
        raise ValueError("Unexpected user-turn counts by partition")
    groups = {
        "train": ["dst_training"],
        "validation": ["dst_validation", "selector_training", "selector_calibration"],
        "test": ["internal_test"],
    }
    out = args.root / "data" / "contexts"
    out.mkdir(parents=True, exist_ok=True)
    for split, members in groups.items():
        frame = turns[roles.isin(members)].reset_index(drop=True)
        for budget, builder in BUILDERS.items():
            path = out / f"{split}_{budget.lower()}.pkl"
            builder(frame, data).to_pickle(path)
            print(f"{path}: {len(frame)} turns")


if __name__ == "__main__":
    main()
