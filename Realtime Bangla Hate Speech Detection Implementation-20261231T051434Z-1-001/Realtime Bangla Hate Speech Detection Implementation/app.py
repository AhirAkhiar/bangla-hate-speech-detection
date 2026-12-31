import gradio as gr
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

# Load the fine-tuned model and tokenizer
model_name = "Raptor-xR/bangla-hate-speech-model"  # Replace with your model repository
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

# Define label mapping
labels = ["Geopolitical", "Personal", "Political", "Religious", "Gender abusive"]

def classify_text(text):
    # Tokenize input text
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)

    # Get model predictions
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=1).squeeze().tolist()

    # Format output
    result = {labels[i]: f"{prob*100:.2f}%" for i, prob in enumerate(probabilities)}
    max_label = labels[torch.argmax(logits, dim=1).item()]
    return f"Predicted Class: {max_label}\nProbabilities:\n" + "\n".join([f"{k}: {v}" for k, v in result.items()])

# Create Gradio interface
iface = gr.Interface(
    fn=classify_text,
    inputs=gr.Textbox(lines=2, placeholder="Enter Bangla text here..."),
    outputs="text",
    title="Bangla Hate Speech Detector",
    description="Enter a Bangla text to classify it as hate speech and see the predicted labels."
)

# Launch the app with settings for Hugging Face Spaces
if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=7860)