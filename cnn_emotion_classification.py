import torch
from torchvision import transforms
import numpy as np
from PIL import Image
from datasets import load_dataset, Image as DatasetImage
from transformers import (
    ViTForImageClassification,
    ViTImageProcessor,
    TrainingArguments,
    Trainer,
    default_data_collator
)
from sklearn.metrics import accuracy_score, f1_score
from huggingface_hub import notebook_login
notebook_login()

# Загрузка FER-2013 

dataset = load_dataset("imagefolder", data_dir="../fer2013")

# Переименование меток в читаемые названия
label_names = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
label2id = {name: i for i, name in enumerate(label_names)}
id2label = {i: name for i, name in enumerate(label_names)}

# Предобработка изображений 
processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224") # Модель Vit

# Аугментация для обучения
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
])

def apply_transform(example, transform):
    image = example["image"].convert("RGB")
    example["pixel_values"] = transform(image)
    return example

# Применяем трансформации
train_ds = dataset["train"].map(
    lambda x: apply_transform(x, train_transform),
    remove_columns=["image"],
)
val_ds = dataset["test"].map(
    lambda x: apply_transform(x, val_transform),
    remove_columns=["image"],
)

# Модель

model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224",
    num_labels = 7,
    id2label = id2label,
    label2id = label2id,
    ignore_mismatched_sizes=True
)

# Метрики
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }

# Обучение

training_args = TrainingArguments(
    output_dir="./vit-fer2013",
    num_train_epochs=5,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    push_to_hub=True,
    hub_model_id="kertys/vit-fer2013-emotion",  
    hub_strategy="every_save",
    fp16=torch.cuda.is_available(),
    dataloader_num_workers=4,
    remove_unused_columns=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    compute_metrics=compute_metrics,
    data_collator=default_data_collator,
)

trainer.train()

# Сохранение модели
trainer.push_to_hub()
print("Модель сохранена на Hugging Face Hub")
