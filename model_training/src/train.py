# Most of the code is copied from:
# https://github.com/merveenoyan/smol-vision/blob/main/Finetune_ColPali.ipynb
# We had to convert it to a python script, change device handling and fix a bug (see below) related to how peft model is initialized.
# Original code was not calling "prepare_model_for_kbit_training" when using QLoRA

from transformers import BitsAndBytesConfig
import torch

from transformers import ColPaliForRetrieval, ColPaliProcessor
from peft import LoraConfig, get_peft_model
from peft import prepare_model_for_kbit_training
from datasets import DatasetDict, load_dataset
from transformers import Trainer
from colpali_engine.loss import ColbertPairwiseCELoss
from transformers import TrainingArguments
import os

def collate_fn(examples):
    if int(os.environ.get("RANK", "0")) == 0:
        if not hasattr(collate_fn, "_printed"):
            print("collate_fn called; batch size =", len(examples))
            collate_fn._printed = True
            
    texts = []
    images = []
    
    for example in examples:
        texts.append(example["query"])
        images.append(example["image"].convert("RGB"))
        
        batch_images = processor(images=images, return_tensors="pt")
        batch_queries = processor(text=texts, return_tensors="pt")
    return (batch_queries, batch_images)

QLORA_8BIT = False
QLORA_4BIT = True
LORA = False

if QLORA_8BIT:
    bnb_config = BitsAndBytesConfig(
        load_in_8bit=True,
    )
elif QLORA_4BIT:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
else:
    bnb_config = None

print("Loading the model...")

local_rank = int(os.environ.get("LOCAL_RANK", "0"))
torch.cuda.set_device(local_rank)
device_map = {"": local_rank}

model_name = "vidore/colpali-v1.2-hf"
model = ColPaliForRetrieval.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    quantization_config=bnb_config,
    device_map=device_map
).eval()

if QLORA_8BIT or QLORA_4BIT:
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

if QLORA_8BIT or QLORA_4BIT or LORA:
    lora_config = LoraConfig(
        r=8,
        lora_alpha=8,
        lora_dropout=0.1,
        target_modules=['down_proj','o_proj','k_proj','q_proj','gate_proj','up_proj','v_proj'],
        init_lora_weights="gaussian"
    )
    lora_config.inference_mode = False
    model = get_peft_model(model, lora_config)

print("Loading the processor...")
processor = ColPaliProcessor.from_pretrained(model_name)

print("Loading the dataset...")
ds = load_dataset("Metin/ColPali_Dataset")

train_ds = ds["train"]
val_ds = ds["validation"]

class ContrastiveTrainer(Trainer):
    def __init__(self, loss_func, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_func = loss_func

    def compute_loss(self, model, inputs, num_items_in_batch=4, return_outputs=False):
        query_inputs, doc_inputs = inputs
        query_outputs = model(**query_inputs)
        doc_outputs = model(**doc_inputs)
        loss = self.loss_func(query_outputs.embeddings, doc_outputs.embeddings)
        return (loss, (query_outputs, doc_outputs)) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys):
        query_inputs, doc_inputs = inputs # unpack from data collator
        with torch.no_grad():
            query_outputs = model(**query_inputs)
            doc_outputs = model(**doc_inputs)

            loss = self.loss_func(query_outputs.embeddings, doc_outputs.embeddings)
            return loss, None, None

training_args = TrainingArguments(
    output_dir="./colpali_turkish",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    gradient_checkpointing=False,
    logging_strategy="steps",
    eval_strategy="steps",
    eval_steps=78,
    logging_steps=1,
    warmup_steps=100,
    learning_rate=5e-5,
    save_total_limit=1,
    report_to="wandb",
    dataloader_pin_memory=False,
    disable_tqdm=False,
    prediction_loss_only=True
)

trainer = ContrastiveTrainer(
    model=model,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    args=training_args,
    loss_func=ColbertPairwiseCELoss(),
    data_collator=collate_fn
)

trainer.args.remove_unused_columns = False

if int(os.environ.get("RANK", "0")) == 0:
    print("About to start trainer.train()")

trainer.train()

trainer.push_to_hub("Metin/ColPali-Turkish-test-0")