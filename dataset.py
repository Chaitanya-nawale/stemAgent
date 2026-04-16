from datasets import load_dataset, DatasetDict

def get_train_val_test_datasets():
    rr_dataset = load_dataset("ScaleAI/researchrubrics")
    complete_dataset = rr_dataset["train"]

    train_test = complete_dataset.train_test_split(test_size=0.30, seed=42)
    val_test = train_test["test"].train_test_split(test_size=0.50, seed=42)

    splits = DatasetDict({
        "train": train_test["train"],
        "validation": val_test["train"],
        "test": val_test["test"],
    })

    print(len(splits["train"]), len(splits["validation"]), len(splits["test"]))
    return splits
